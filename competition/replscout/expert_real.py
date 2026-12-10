"""Expert episodes for real packages, built backwards from a verified solution.

The first versions of this project trained on expert episodes for the made-up libraries, where the generator knows the
solution. Real packages never had them. By now most real-package training tasks have a successful episode (the base
model's, the tuned model's or a teacher's), so the solution code is known. This script turns it into the episode an
expert would have played and runs it again in the REPL, so every tool output is real:

    1. list the public names of the library                         (python)
    2. read the signature and docstring of exactly the names used   (python)
    3. run the solution                                              (python)
    4. submit the answer

A task is kept only if every call runs without an error, the solution uses at least one name of the library, and the
expected answer appears in the output of the solution. Episodes with failed calls contribute only their working cells.

    python expert_real.py --records runs/*.jsonl --out expert.jsonl [--backend local --concurrency 8]
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import suites
from agent import BASE_PROMPT, TOOLS
from sandbox import ReplSession

SUITE_OF = {"q": "real-train", "u": "real-train2", "w": "real-train3", "x": "real-train4", "m": "real-train5"}
LOOKS = re.compile(r"\bhelp\(|\bdir\(|\binspect\.|__doc__|getsource|\bsignature\(|__all__|\bvars\(")
MAX_LINES, MAX_NAMES = 60, 5


def cells(messages: list[dict]) -> list[tuple[str, str]]:
    """(code, output) of every python call of an episode, in order."""
    outputs = {m.get("tool_call_id"): m.get("content") or "" for m in messages if m["role"] == "tool"}
    found = []
    for message in messages:
        for call in message.get("tool_calls") or [] if message["role"] == "assistant" else []:
            function = call.get("function") or {}
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if function.get("name") == "python" and isinstance(arguments, dict) and isinstance(arguments.get("code"), str):
                found.append((arguments["code"], outputs.get(call.get("id"), "")))
    return found


def solution_of(messages: list[dict]) -> str | None:
    """The working, non-inspecting cells of an episode as one script (imports of the dropped cells are kept)."""
    parts, imports = [], []
    for code, output in cells(messages):
        if "Traceback (most recent call last)" in output or re.search(r"^\w*(Error|Exception)\b", output.strip().splitlines()[-1] if output.strip() else "", re.M):
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        assigns = any(isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.FunctionDef)) for n in ast.walk(tree))
        if LOOKS.search(code) and not assigns:
            imports += [ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
            continue
        parts.append(code.strip())
    if not parts:
        return None
    prelude = [line for line in dict.fromkeys(imports) if line not in "\n".join(parts)]
    script = "\n".join(prelude + [""] if prelude else []) + "\n\n".join(parts)
    return script if len(script.splitlines()) <= MAX_LINES else None


def library_names(script: str, library: str) -> tuple[list[str], list[str]]:
    """Dotted names of the library the script uses (in order of use) and the library modules it imports."""
    top = library.split(".")[0]
    tree = ast.parse(script)
    alias, modules, names = {}, [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == top:
                    modules.append(a.name)
                    alias[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == top and node.level == 0:
            modules.append(node.module)
            for a in node.names:
                if a.name != "*":
                    alias[a.asname or a.name] = f"{node.module}.{a.name}"
    from_names = {v for v in alias.values() if "." in v and v not in modules}

    def dotted(node) -> str | None:
        chain = []
        while isinstance(node, ast.Attribute):
            chain.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name) and node.id in alias:
            return ".".join([alias[node.id]] + chain[::-1])
        return None

    for node in ast.walk(tree):
        name = dotted(node) if isinstance(node, (ast.Attribute, ast.Name)) else None
        if name and "._" not in name and name not in modules and name != top:
            names.append(name)
    # keep the longest chains only: `lib.sub.f` makes `lib.sub` redundant
    names = [n for n in dict.fromkeys(names) if not any(o != n and o.startswith(n + ".") for o in names)]
    # a call on a returned object adds its method name to the chain; the docs call below drops what does not resolve
    return names[:MAX_NAMES] if names else sorted(from_names)[:MAX_NAMES], list(dict.fromkeys(modules))


def docs_code(names: list[str], modules: list[str], library: str) -> str:
    top = library.split(".")[0]
    lines = ["import inspect"] + [f"import {m}" for m in modules if m != top]
    pairs = ", ".join(f'("{n}", {n})' for n in names)
    lines += [f"for name, obj in [{pairs}]:", "    if not (callable(obj) or inspect.ismodule(obj)):",
              "        print(name, \"=\", repr(obj))", "        continue",
              "    try:", "        sig = str(inspect.signature(obj))",
              "    except (TypeError, ValueError):", "        sig = \"\"", "    print(name + sig)",
              "    print(inspect.getdoc(obj) or \"(no docstring)\")", "    print()"]
    return "\n".join(lines)


def build(instance: dict, script: str, backend: str, rng: random.Random) -> list[dict] | None:
    library = instance["library"]
    top = library.split(".")[0]
    names, modules = library_names(script, library)
    if not names:
        return None
    steps = [f"import {top}\nprint([name for name in dir({top}) if not name.startswith(\"_\")])"]
    user = f"A Python library named `{library}` is installed (import {library}).\n\n{instance['task']}"
    messages = [{"role": "system", "content": BASE_PROMPT}, {"role": "user", "content": user}]

    def turn(name: str, arguments: dict, output: str) -> None:
        call_id = "".join(rng.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") for _ in range(9))
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}]})
        messages.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": output})

    with ReplSession(library, instance["source"], backend=backend, files=instance.get("files"), image=instance.get("image")) as repl:
        output, failed = repl.run(steps[0])
        if failed:
            return None
        turn("python", {"code": steps[0]}, output if output.strip() else "(no output)")
        # names that do not resolve (a method of a returned object, say) are dropped one at a time
        for _ in range(MAX_NAMES):
            code = docs_code(names, modules, library)
            output, failed = repl.run(code)
            if not failed:
                break
            missing = [n for n in names if n.split(".")[-1] in output.strip().splitlines()[-1]]
            if not missing or len(names) == 1:
                return None
            names = [n for n in names if n != missing[0]]
        else:
            return None
        turn("python", {"code": code}, output if output.strip() else "(no output)")
        output, failed = repl.run(script)
        if failed or not re.search(rf"(?<![\d.]){instance['answer']}(?![\d.])", output):
            return None
        turn("python", {"code": script}, output)
    turn("submit", {"answer": instance["answer"]}, "Answer recorded.")
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--records", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", default="local")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--tries", type=int, default=3, help="successful episodes tried per task")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    scripts: dict[str, list[tuple[int, str]]] = {}
    for path in args.records:
        for line in Path(path).read_text().splitlines():
            record = json.loads(line)
            if not record.get("success") or record["id"][0] not in SUITE_OF:
                continue
            script = solution_of(record["messages"])
            if script:
                scripts.setdefault(record["id"], []).append((len(script), script))
    out = Path(args.out)
    done = {json.loads(line)["id"].split("-")[0] for line in out.read_text().splitlines()} if out.exists() else set()
    todo = [task for task in sorted(scripts) if task not in done][: args.limit or None]
    print(f"{len(scripts)} tasks with a solution script, {len(todo)} to build", flush=True)
    lock = threading.Lock()

    def work(task: str):
        instance = suites.make_instance(SUITE_OF[task[0]], int(task[1:]))
        rng = random.Random(task)
        for _, script in sorted(set(scripts[task]))[: args.tries]:  # shortest first
            try:
                messages = build(instance, script, args.backend, rng)
            except SyntaxError:
                messages = None
            if messages:
                return instance, messages
        return instance, None

    kept = 0
    with ThreadPoolExecutor(args.concurrency) as pool, out.open("a") as sink:
        futures = {pool.submit(work, task): task for task in todo}
        for count, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            try:
                instance, messages = future.result()
            except Exception as error:
                print(f"{task}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                continue
            if messages:
                kept += 1
                with lock:
                    sink.write(json.dumps({"id": f"{task}-expert", "suite": "expert-real", "steps": 1, "kinds": ",".join(map(str, instance["kinds"])),
                                           "messages": json.dumps(messages), "tools": json.dumps(TOOLS)}) + "\n")
                    sink.flush()
            if count % 50 == 0 or count == len(todo):
                print(f"[{count}/{len(todo)}] kept {kept}", flush=True)


if __name__ == "__main__":
    main()
