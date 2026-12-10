"""Tasks on many more real packages, written by an LLM and kept only when their answer checks out by execution.

The hand-written training sets cover about 95 packages. To widen them, an LLM (mistral-medium-latest on the Mistral
API) proposes packages and writes tasks; nothing it writes is trusted:

  propose   the LLM lists pure-Python PyPI packages with a non-trivial API; packages of every existing set
            (training, development and both test sets) and the standard library are dropped
            -> realgen/packages.txt
  install   which proposed packages install alone on python:3.12-slim (needs network) -> realgen/installed.json
  (build)   docker build -f Dockerfile.realgen -t replscout-realgen:1 .   installs them one by one, then
            `docker run --rm replscout-realgen:1 pip freeze > realgen_requirements.txt` pins what the image holds
  probe     inside the image: which packages import, their version, and a short overview of their public names
            -> realgen/overview.json
  write     the LLM writes five tasks per package, each with a solution that computes an integer `answer`,
            given the package's overview -> realgen/candidates.jsonl
  verify    inside the image without network: each solution runs twice in a fresh interpreter; a task is kept
            when both runs print the same integer, the solution imports the package and calls into it, and the
            answer is not 0 or 1 -> realgen/verified.jsonl
  split     packages are split by a fixed hash into a development set (1 in 8) and a training set; no package
            is in both -> realtrain4_tasks.jsonl, realdev2_tasks.jsonl

    python gen_tasks.py propose|install|probe|write|verify|split
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "realgen"
IMAGE = "replscout-realgen:1"
MODEL = "mistral-medium-latest"
REQUIREMENT_FILES = ["realpkg_requirements.txt", "realtrain_requirements.txt", "realtrain2_requirements.txt",
                     "realtrain3_requirements.txt", "realtest_requirements.txt", "realtest2_requirements.txt"]


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower().strip()


def known_packages(stdlib: bool = True) -> set[str]:
    names = set()
    for f in REQUIREMENT_FILES:
        for line in (HERE / f).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                names.add(_norm(re.split(r"[=<>\[ ]", line.strip())[0]))
    return names | ({_norm(n) for n in sys.stdlib_module_names} if stdlib else set())


def chat(messages: list[dict], temperature: float, json_mode: bool = True) -> str:
    body = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": 16000}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    request = urllib.request.Request("https://api.mistral.ai/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {os.environ['MISTRAL_API_KEY']}",
                                              "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                content = json.load(response)["choices"][0]["message"]["content"]
                if isinstance(content, list):  # newer models answer in parts (thinking, text)
                    content = "".join(part.get("text", "") for part in content if part.get("type") == "text")
                return content
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code not in (429, 500, 502, 503):
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("Mistral API kept failing")


PROPOSE = """List {n} Python packages on PyPI for a benchmark in which a model must learn an unfamiliar library in a
REPL. Each package must: be pure Python or ship wheels for Linux x86_64 with Python 3.12; install with pip and no
system libraries; work fully offline and deterministically (no network, no API keys, no current time needed, no
GPU); have a public API with several functions or classes whose results can be turned into integers (counts,
lengths, sums, positions, numeric results). Prefer small and medium, less famous libraries from many areas:
parsing, text, dates, units, data structures, math, encodings, formats, geometry, colour, validation,
configuration, diffing, graphs, finance, science, games. Do not list any of these: {exclude}.
Answer in JSON: {{"packages": [{{"pypi": "<name on PyPI>", "import": "<import name>", "area": "<area>"}}]}}"""


def propose(n: int = 600) -> None:
    OUT.mkdir(exist_ok=True)
    known = known_packages()
    seen: dict[str, dict] = {}
    for batch in range(n // 40):
        exclude = ", ".join(sorted(known_packages(stdlib=False) | set(seen)))
        try:
            items = json.loads(chat([{"role": "user", "content": PROPOSE.format(n=40, exclude=exclude)}], temperature=0.8)).get("packages", [])
        except (ValueError, RuntimeError) as error:
            print(f"batch {batch}: {error}", file=sys.stderr)
            continue
        for item in items:
            name = _norm(item.get("pypi", ""))
            if name and name not in known and name not in seen and item.get("import"):
                seen[name] = {"pypi": name, "import": item["import"].strip(), "area": item.get("area", "")}
        print(f"batch {batch}: {len(seen)} packages", file=sys.stderr)
    (OUT / "packages.json").write_text(json.dumps(list(seen.values()), indent=1))


def install() -> None:
    """Find the packages that install alone on python:3.12-slim and pin their versions (needs network, docker)."""
    packages = json.loads((OUT / "packages.json").read_text())
    script = (
        "import json,subprocess,sys\n"
        "out={}\n"
        "for p in json.load(open('/w/realgen/packages.json')):\n"
        "    r=subprocess.run([sys.executable,'-m','pip','install','-q','--no-cache-dir',p['pypi']],capture_output=True,timeout=300)\n"
        "    if r.returncode: continue\n"
        "    v=subprocess.run([sys.executable,'-m','pip','show',p['pypi']],capture_output=True,text=True).stdout\n"
        "    out[p['pypi']]=[l.split(': ',1)[1] for l in v.splitlines() if l.startswith('Version: ')][0]\n"
        "json.dump(out,open('/w/realgen/installed.json','w'))\n"
    )
    subprocess.run(["docker", "run", "--rm", "-v", f"{HERE}:/w", "python:3.12-slim", "python", "-c", script], check=True)
    installed = json.loads((OUT / "installed.json").read_text())
    (OUT / "install_list.txt").write_text("".join(f"{k}=={v}\n" for k, v in sorted(installed.items())))
    print(f"{len(installed)} of {len(packages)} packages install alone", file=sys.stderr)


OVERVIEW = r"""
import importlib, inspect, json, sys
out = {}
for p in json.load(open('/w/realgen/packages.json')):
    try:
        m = importlib.import_module(p['import'])
    except Exception as e:
        continue
    names = []
    for n in sorted(dir(m)):
        if n.startswith('_'):
            continue
        try:
            o = getattr(m, n)
        except Exception:
            continue
        kind = 'class' if inspect.isclass(o) else 'function' if callable(o) else 'module' if inspect.ismodule(o) else type(o).__name__
        try:
            sig = str(inspect.signature(o)) if callable(o) else ''
        except (TypeError, ValueError):
            sig = ''
        doc = (inspect.getdoc(o) or '').split('\n')[0][:120] if kind in ('class', 'function') else ''
        names.append(f"{n} [{kind}]{sig[:100]} {doc}")
    out[p['pypi']] = {'import': p['import'], 'doc': (inspect.getdoc(m) or '')[:600], 'names': names[:80]}
json.dump(out, open('/w/realgen/overview.json', 'w'))
"""


def probe() -> None:
    subprocess.run(["docker", "run", "--rm", "--network", "none", "-v", f"{HERE}:/w", IMAGE, "python", "-c", OVERVIEW], check=True)
    print(f"{len(json.loads((OUT / 'overview.json').read_text()))} packages import", file=sys.stderr)


WRITE = """You write tasks for a benchmark in which a model, working in a Python REPL, must use the library `{pypi}`
(import name `{module}`, version {version}) that it may not know. Overview of the package:
{doc}
Public names:
{names}

Write {k} different tasks. Each task:
- is one paragraph that starts with "Using the library, " and ends with "Submit the resulting integer.";
- states every input value inside the text (no files, no network, no randomness, no current date or time);
- needs the package to be solved in a natural way, and uses a different part of its API than the other tasks;
- asks for one integer; when several values are combined, say exactly how, for example "the count multiplied by
  100, plus the length", so that the text can be read only one way;
- comes with a Python solution that imports the package, computes the result with it, and assigns the integer to
  a variable named `answer`.
Answer in JSON: {{"tasks": [{{"task": "...", "solution": "..."}}]}}"""


WRITE_HARD = WRITE.replace("Write {k} different tasks. Each task:", """Write {k} different HARD tasks. A hard task chains
several steps, as a real use of the library does: it uses at least two different functions, classes or methods of
the package, the result of one feeding the next (for example build an object, transform it, then query it), on
input data given in the task, and it reports a number that combines two or three results, with the combination
spelled out. It must not be solvable by plain reasoning or by Python without the package. Each task:""")
HARD = bool(os.environ.get("HARD"))  # HARD=1: the compound tasks (candidates_hard.jsonl -> real-train5 / real-dev3)
TAG = "_hard" if HARD else ""


def write(k: int = 5) -> None:
    overview = json.loads((OUT / "overview.json").read_text())
    versions = {_norm(a): b for a, b in (line.strip().split("==", 1) for line in (HERE / "realgen_requirements.txt").read_text().splitlines() if "==" in line)}
    done = set()
    path = OUT / f"candidates{TAG}.jsonl"
    if path.exists():
        done = {json.loads(line)["library"] for line in path.read_text().splitlines() if line.strip()}

    def one(item):
        pypi, info = item
        prompt = (WRITE_HARD if HARD else WRITE).format(pypi=pypi, module=info["import"], version=versions.get(pypi, "?"), doc=info["doc"] or "(none)",
                              names="\n".join(info["names"]) or "(none)", k=k)
        try:
            tasks = json.loads(chat([{"role": "user", "content": prompt}], temperature=0.5)).get("tasks", [])
        except (ValueError, RuntimeError):
            return []
        return [{"library": pypi, "import": info["import"], "task": t["task"].strip(), "solution": t["solution"]}
                for t in tasks if isinstance(t, dict) and t.get("task") and t.get("solution")]

    with ThreadPoolExecutor(6) as pool, path.open("a") as sink:
        for rows in pool.map(one, [(p, i) for p, i in sorted(overview.items()) if p not in done]):
            for row in rows:
                sink.write(json.dumps(row) + "\n")
            sink.flush()


VERIFY = r"""
import json, subprocess, sys
rows = [json.loads(l) for l in open('/w/realgen/candidates' + TAG + '.jsonl')]
out = []
for i, r in enumerate(rows):
    code = r['solution'] + "\nprint(repr(answer))"
    results = []
    for _ in range(2):
        try:
            p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=20, cwd='/tmp')
            results.append(p.stdout.strip().splitlines()[-1] if p.returncode == 0 and p.stdout.strip() else None)
        except subprocess.TimeoutExpired:
            results.append(None)
    r['answers'] = results
    out.append(r)
json.dump(out, open('/w/realgen/ran' + TAG + '.json', 'w'))
"""


def verify() -> None:
    if not (os.environ.get("REUSE_RAN") and (OUT / f"ran{TAG}.json").exists()):  # REUSE_RAN=1: filter the last run again
        subprocess.run(["docker", "run", "--rm", "--network", "none", "-v", f"{HERE}:/w", IMAGE, "python", "-c", f"TAG = {TAG!r}\n" + VERIFY], check=True)
    kept = []
    for r in json.loads((OUT / f"ran{TAG}.json").read_text()):
        a, b = r["answers"]
        if a is None or a != b or not re.fullmatch(r"-?\d+", a) or int(a) in (0, 1):
            continue
        module = r["import"].split(".")[0]
        if not re.search(rf"\b(import|from)\s+{re.escape(module)}\b", r["solution"]):
            continue
        if not r["task"].startswith("Using the library, "):
            continue
        if "Submit the resulting integer." not in r["task"]:  # the closing sentence is ours to add
            r["task"] = r["task"].rstrip().rstrip(".") + ". Submit the resulting integer."
        kept.append({**r, "answer": int(a)})
    with (OUT / f"verified{TAG}.jsonl").open("w") as sink:
        sink.writelines(json.dumps(r) + "\n" for r in kept)
    print(f"{len(kept)} tasks kept", file=sys.stderr)


def split() -> None:
    rows = [json.loads(line) for line in (OUT / f"verified{TAG}.jsonl").read_text().splitlines() if line.strip()]
    train, dev = [], []
    for r in rows:
        is_dev = int(hashlib.sha256(r["library"].encode()).hexdigest(), 16) % 8 == 0
        (dev if is_dev else train).append(r)
    names = (("realtrain5", "m", "real-train5", train), ("realdev3", "e", "real-dev3", dev)) if HARD else \
        (("realtrain4", "x", "real-train4", train), ("realdev2", "d", "real-dev2", dev))
    for name, prefix, suite, items in names:
        with (HERE / f"{name}_tasks.jsonl").open("w") as sink:
            for seed, r in enumerate(items):
                sink.write(json.dumps({
                    "id": f"{prefix}{seed}", "seed": seed, "suite": suite, "library": r["import"], "kinds": [f"real:{r['library']}"],
                    "steps": 1, "task": r["task"], "solution": r["solution"], "answer": r["answer"], "source": "",
                    "image": IMAGE, "api_reference": "", "template": f"gen:{r['library']}",
                }) + "\n")
        print(f"{name}: {len(items)} tasks on {len({r['library'] for r in items})} packages", file=sys.stderr)


if __name__ == "__main__":
    {"propose": propose, "install": install, "probe": probe, "write": write, "verify": verify, "split": split}[sys.argv[1]]()
