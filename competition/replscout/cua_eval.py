"""Score a model on CodeUpdateArena (leo-liuzy/CodeUpdateArena, 670 tasks) in the replscout REPL.

    python cua_eval.py --model replscout --base-url http://127.0.0.1:8000/v1 --api-key-env REPLSCOUT_KEY \\
        --condition bare --out runs/cua.jsonl

Each task changes one function of numpy, pandas, torch or a standard module (a new default, a new argument, a new
name, ...) and asks for a program that needs the new behaviour. The change is applied to the library in the REPL
before the first turn, with the change's docstring on the new function, so help() and inspect show it. The
conditions differ only in the user message:
  bare  names the changed function and says it differs from the version the model may know: the model finds out
        how in the REPL;
  docs  also gives the change's documentation and new signature, as the benchmark's usual setting does.
The model defines the solution in the REPL and calls submit; the task's unit tests then run in that REPL, and the
task counts as solved when all of them pass. They run a second time with the function as it was before the change:
UPass (as Docs over Priors reports it) counts a task solved with the change that fails without it, that is, an answer
that relies on the new behaviour. Tasks whose reference solution does not pass its own tests in this
environment are left out (--validate writes the list) and the count is printed.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import run_episode
from run_eval import summarize
from sandbox import ReplSession

DATASET = "leo-liuzy/CodeUpdateArena"
RUN_TESTS = '''
import re as _re, sys as _sys
_src = {tests!r}
exec(_src, globals())
_names = _re.findall(r"^def (test_\\w+)", _src, _re.M)
def _run():
    ok = 0
    for n in _names:
        try:
            globals()[n]()
            ok += 1
        except Exception:
            pass
    return ok
print("TESTS_PASSED", _run(), len(_names))
_obj, _name, _changed, _orig = _sys.modules["_cua_update"].swap
if _orig is None:
    delattr(_obj, _name)
else:
    setattr(_obj, _name, _orig)
print("OLD_PASSED", _run(), len(_names))
setattr(_obj, _name, _changed)
'''


def load() -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, "arena-ungrouped.jsonl", repo_type="dataset")
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def function_name(implementation: str) -> str:
    return next(node.name for node in ast.parse(implementation).body if isinstance(node, ast.FunctionDef))


def instance(index: int, row: dict, condition: str) -> dict:
    update = row["update"]
    name = function_name(update["implementation"])
    owner = update["api_path"].rsplit(".", 1)[0]
    # The update lives in a module of its own, so inspect.getsource shows its code; the task's imports run first,
    # so old_<name> keeps the function as it was before the change. The library's own modules keep calling the
    # function as it was: numpy printing an array calls numpy.max, and the changed one there breaks the printing.
    setup = "\n".join([
        row["imports"],
        "import importlib as _importlib",
        "import _cua_update as _cua",
        f"_parts = {owner.split('.')!r}",
        "_obj = _importlib.import_module(_parts[0])",
        "_p = None",
        "for _p in _parts[1:]:",
        "    _obj = getattr(_obj, _p)",
        f"_new = _cua.{name}",
        f"_new.__doc__ = {update['docstring']!r}",
        f"_orig = getattr(_obj, {name!r}, None)",
        "import functools as _functools, sys as _sys",
        "def _scoped(new, orig, package, wraps=_functools.wraps, getframe=_sys._getframe):",
        "    @wraps(new)",
        "    def changed(*args, **kwargs):",
        "        caller = getframe(1).f_globals.get('__name__', '')",
        "        if orig is not None and (caller == package or caller.startswith(package + '.')):",
        "            return orig(*args, **kwargs)",
        "        return new(*args, **kwargs)",
        "    return changed",
        f"_changed = _scoped(_new, _orig, {update['api_path'].split('.')[0]!r})",
        f"setattr(_obj, {name!r}, _changed)",
        # what the tests need to run once more on the library as it was (UPass)
        f"_sys.modules['_cua_update'].swap = (_obj, {name!r}, _changed, _orig)",
        "del _importlib, _cua, _parts, _obj, _p, _new, _orig, _functools, _sys, _scoped, _changed",
    ])
    task = (
        f"{row['scenario']}\n\n{row['problem']}\n\n"
        f"Note: in the installed version of {update['package']}, `{update['api_path']}` has changed and may not "
        f"behave as in the version you know. The task needs its new behaviour.\n\n"
        f"Define the solution in the REPL with this signature:\n```python\n{row['solution_signature']}\n```\n"
        "Check it on a small example. When it is defined and works, call `submit` with 1."
    )
    return {
        "id": f"c{index}", "library": update["package"], "source": "", "task": task, "answer": 1, "steps": 1,
        "kinds": [f"cua:{update['update_type']}"], "files": {"_cua_update.py": f"{update['imports']}\n\n{update['implementation']}"},
        "setup": setup, "tests": RUN_TESTS.format(tests=row["unit_tests"]),
        "api_reference": f"New signature: {update['signature']}\n\n{update['docstring']}",
        "reference": row["ref_solution"],
    }


def reference_passes(task: dict, backend: str) -> bool:
    try:
        with ReplSession(task["library"], "", backend=backend, files=task["files"]) as repl:
            _, failed = repl.run(task["setup"], timeout=180)
            if failed:
                return False
            repl.run(task["reference"], timeout=60)
            output, _ = repl.run(task["tests"], timeout=180)
    except Exception:
        return False
    last = [line.split() for line in output.splitlines() if line.startswith("TESTS_PASSED")]
    return bool(last) and last[-1][1] == last[-1][2] and last[-1][2] != "0"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--condition", choices=["bare", "docs"], default="bare")
    parser.add_argument("--out", help="records file (needed unless --validate)")
    parser.add_argument("--valid", help="file of the task ids whose reference passes (written by --validate)")
    parser.add_argument("--validate", action="store_true", help="only run the reference solutions and write --valid")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key-env", default="REPLSCOUT_KEY")
    parser.add_argument("--backend", choices=["docker", "baseten", "local"], default="local")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-turns", type=int, default=12)
    args = parser.parse_args()

    rows = load()
    tasks = [instance(i, row, args.condition) for i, row in enumerate(rows)]
    if args.validate:
        with ThreadPoolExecutor(args.concurrency) as pool:
            ok = list(pool.map(lambda t: reference_passes(t, args.backend), tasks))
        Path(args.valid).write_text("\n".join(t["id"] for t, good in zip(tasks, ok) if good) + "\n")
        print(f"reference passes on {sum(ok)} of {len(tasks)} tasks -> {args.valid}")
        return
    if not args.out:
        parser.error("--out is needed")
    if args.valid:
        valid = set(Path(args.valid).read_text().split())
        tasks = [t for t in tasks if t["id"] in valid]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    finished = {r["id"] for r in done if r["model"] == args.model and r["condition"] == args.condition and not r["end"].startswith("model_error")}
    todo = [t for t in tasks if t["id"] not in finished]
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        sys.exit(f"{args.api_key_env} is not set")

    def work(task: dict) -> dict:
        return run_episode(task, model=args.model, base_url=args.base_url, api_key=api_key, condition=args.condition,
                           backend=args.backend, max_turns=args.max_turns)

    with ThreadPoolExecutor(args.concurrency) as pool, out.open("a") as sink:
        futures = {pool.submit(work, task): task["id"] for task in todo}
        for count, future in enumerate(as_completed(futures), start=1):
            try:
                record = future.result()
            except Exception as error:
                print(f"{futures[future]}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                continue
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            done.append(record)
            print(f"[{count}/{len(todo)}] {record['id']} success={record['success']} tests={record.get('tests_passed')}/{record.get('tests_total')} calls={record['python_calls']}", flush=True)
    latest = {r["id"]: r for r in done if r["model"] == args.model and r["condition"] == args.condition}
    scored = [r for r in latest.values() if not r["end"].startswith("model_error") and r["id"] in {t["id"] for t in tasks}]
    upass = round(sum(bool(r.get("upass")) for r in scored) / len(scored), 3) if scored else None
    print(json.dumps({"model": args.model, "condition": args.condition, "tasks": len(tasks), "upass": upass, **summarize(scored)}, indent=1))


if __name__ == "__main__":
    main()
