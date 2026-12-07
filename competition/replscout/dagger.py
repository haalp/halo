"""Training rows on real packages from the untrained model's own attempts (a DAgger-style round).

Input: run_eval.py records of the untrained model on the `real-train` suite, bare condition. For each task:
  - it solved the task without a failed call: its own trajectory is kept as it is (a library it knows well
    enough is used directly);
  - one of its first calls failed (a recalled name that does not exist, a wrong argument): the trajectory is
    kept up to that error, replayed in a fresh session, and continued by the expert, which lists the real
    names, reads the documentation of the ones the task needs, tries the call on the task's data and answers;
  - anything else (a wrong answer with no error to learn from, a late failure) is dropped.
So the rows show, on states the model really reaches, what to do after a guess goes wrong: look, do not guess again.

    python dagger.py --records base-bare.jsonl --out dagger_rows.jsonl --backend docker
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import suites
from agent import TOOLS
from expert import DESCRIBE_HELPER, call_id, call_plan, step_goals
from sandbox import ReplSession

MAX_FAILED_AT = 1  # the failed call must be the first or second python call
CLIP = 900


def arguments(call: dict) -> dict:
    raw = call["function"]["arguments"]
    return json.loads(raw) if isinstance(raw, str) else raw


def clean(message: dict) -> dict:
    """A recorded message in the shape of the training rows: tool arguments as objects, no provider fields."""
    if message["role"] == "assistant":
        calls = [{"id": c["id"], "type": "function", "function": {"name": c["function"]["name"], "arguments": arguments(c)}} for c in message.get("tool_calls") or []]
        return {"role": "assistant", "content": message.get("content") or "", "tool_calls": calls}
    if message["role"] == "tool":
        return {"role": "tool", "tool_call_id": message["tool_call_id"], "name": message.get("name", "python"), "content": message["content"]}
    return {"role": message["role"], "content": message["content"]}


def failed(output: str) -> bool:
    return "Traceback (most recent call last)" in output or bool(re.search(r"^\w*(Error|Exception): ", output, re.M))


def correction(record: dict, instance: dict, backend: str) -> dict | None:
    messages = [clean(m) for m in record["messages"]]
    lib, names = instance["library"], instance["names"]
    # The prefix: everything up to the first failed python call and its error.
    prefix, python_calls, cut = [], 0, None
    for index, message in enumerate(messages):
        prefix.append(message)
        if message["role"] == "assistant":
            if len(message["tool_calls"]) != 1 or message["tool_calls"][0]["function"]["name"] != "python":
                return None
            if "code" not in message["tool_calls"][0]["function"]["arguments"]:
                return None
        if message["role"] == "tool":
            python_calls += 1
            if failed(message["content"]):
                cut = index
                break
            if python_calls > MAX_FAILED_AT:
                return None
    if cut is None:
        return None
    error_line = prefix[-1]["content"].strip().splitlines()[-1][:160]
    rng = random.Random(instance["seed"] * 2654435761 % (2**31))
    body = instance["solution"].splitlines()
    imports = [line for line in body[1:-1] if line.startswith("import ")]
    setup = [line for line in body[1:-1] if not line.startswith("import ")]
    expression = body[-1].removeprefix("answer = ")
    submodules = sorted({line.split()[1] for line in imports if line.split()[1].startswith(lib + ".")})
    other = [line for line in imports if line.split()[1] not in submodules and line.split()[1] != lib]

    with ReplSession(lib, "", backend=backend, image=instance.get("image")) as repl:
        for message in prefix:
            if message["role"] == "assistant":
                repl.run(message["tool_calls"][0]["function"]["arguments"]["code"])

        def step(code: str) -> str:
            output, bad = repl.run(code)
            if bad:
                raise RuntimeError(f"{instance['id']}: correction step failed:\n{code[-400:]}\n---\n{output[-300:]}")
            identifier = call_id(rng)
            prefix.append({"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function", "function": {"name": "python", "arguments": {"code": code}}}]})
            prefix.append({"role": "tool", "tool_call_id": identifier, "name": "python", "content": output if output.strip() else "(no output)"})
            return output

        where = [lib] + submodules
        listing = "\n".join(f"print({module!r}, [n for n in dir({module}) if not n.startswith('_')][:120])" for module in where)
        step(
            f"# {error_line}\n# That was a guess from memory. Guessing again costs another call: list what {lib} really has.\n"
            + "".join(f"import {module}\n" for module in where) + listing
        )
        picked = ", ".join(f"{lib}.{name}" for name in names)
        step(
            "# The names that fit the task are in the listing. Read their documentation before the next call.\n"
            f"import inspect\n\n{DESCRIBE_HELPER}\n\nfor obj in ({picked},):\n    describe(obj)"
        )
        code_setup = "\n".join(other + setup)
        variables = []
        for line in setup:
            match = re.match(r"^((?:_\w+)(?:, _\w+)*) = ", line)
            if match:
                variables.extend(v.strip() for v in match.group(1).split(","))
        variables = list(dict.fromkeys(variables))
        goal = step_goals(instance["task"])[0]
        if setup and variables:
            shown = "\n".join(f"print({v!r}, '=', repr({v})[:300])" for v in variables[-2:])
            step(f"# The task: {goal}\n{call_plan(lib, code_setup)}\n# Now with the documented names, on the task's own data; look at what comes back.\n{code_setup}\n{shown}")
            output = step(f"# That is the shape expected. Now the number the task asks for.\nr1 = {expression}\nprint(r1)")
        else:
            block = (code_setup + "\n" if code_setup else "") + f"r1 = {expression}\nprint(r1)"
            output = step(f"# The task: {goal}\n{call_plan(lib, block)}\n{block}")
    answer = int(output.strip().splitlines()[-1])
    if answer != instance["answer"]:
        raise RuntimeError(f"{instance['id']}: the correction answered {answer}, expected {instance['answer']}")
    identifier = call_id(rng)
    prefix.append({"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function", "function": {"name": "submit", "arguments": {"answer": answer}}}]})
    prefix.append({"role": "tool", "tool_call_id": identifier, "name": "submit", "content": "Answer recorded."})
    return {"id": instance["id"] + "-fix", "messages": prefix, "kind": "corrected"}


def second_correction(record: dict, instance: dict, backend: str) -> dict | None:
    """A later round: the record is of a model that already corrects itself once. Where it fails again after it
    has read documentation, it tends to start the whole search over. The expert continues from that state
    instead: it looks at the members that really exist, reads only what was not read yet, and solves."""
    messages = [clean(m) for m in record["messages"]]
    lib, names = instance["library"], instance["names"]
    prefix, python_calls, cut, has_helper, read = [], 0, None, False, ""
    for message in messages:
        prefix.append(message)
        if message["role"] == "assistant":
            calls = message["tool_calls"]
            if len(calls) != 1 or calls[0]["function"]["name"] != "python" or "code" not in calls[0]["function"]["arguments"]:
                return None
            code = calls[0]["function"]["arguments"]["code"]
        if message["role"] == "tool":
            python_calls += 1
            bad = failed(message["content"])
            if "def describe(" in code and not bad:
                has_helper = True
            if "describe(" in code and not bad:
                read += code.split("def describe(")[-1]
            if bad and (has_helper or "def describe(" in code):
                cut = len(prefix)
                break
            if python_calls > 7:
                return None
    if cut is None:
        return None
    error_line = prefix[-1]["content"].strip().splitlines()[-1][:160]
    rng = random.Random(instance["seed"] * 2654435761 % (2**31) + 2)
    body = instance["solution"].splitlines()
    imports = [line for line in body[1:-1] if line.startswith("import ")]
    setup = [line for line in body[1:-1] if not line.startswith("import ")]
    expression = body[-1].removeprefix("answer = ")
    submodules = sorted({line.split()[1] for line in imports if line.split()[1].startswith(lib + ".")})
    other = [line for line in imports if line.split()[1] not in submodules and line.split()[1] != lib]
    owners = sorted({".".join(name.split(".")[:-1]) for name in names if "." in name and name.split(".")[-2][:1].isupper()} | {name for name in names if name.split(".")[-1][:1].isupper()})
    missing = [name for name in names if not re.search(rf"\b{re.escape(lib)}\.{re.escape(name)}\b", read)]

    with ReplSession(lib, "", backend=backend, image=instance.get("image")) as repl:
        for message in prefix:
            if message["role"] == "assistant":
                repl.run(message["tool_calls"][0]["function"]["arguments"]["code"])

        def step(code: str) -> str:
            output, bad = repl.run(code)
            if bad:
                raise RuntimeError(f"{instance['id']}: second correction step failed:\n{code[-400:]}\n---\n{output[-300:]}")
            identifier = call_id(rng)
            prefix.append({"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function", "function": {"name": "python", "arguments": {"code": code}}}]})
            prefix.append({"role": "tool", "tool_call_id": identifier, "name": "python", "content": output if output.strip() else "(no output)"})
            return output

        lead = f"# {error_line}\n# Starting the search over would spend the calls that are left. "
        missing_name = re.search(r"module '([\w.]+)' has no attribute '(\w+)'", error_line)
        if missing_name and missing_name.group(1).split(".")[0] == lib:
            module, wrong = missing_name.groups()
            parts = sorted({p.lower() for p in re.split(r"(?<=[a-z])(?=[A-Z])|_", wrong) if len(p) > 2})
            step(
                f"{lead}{wrong} is not in this version of {module}, however familiar it looks. Find what is there under a similar name.\n"
                f"import difflib\nimport {module}\nnames = [n for n in dir({module}) if not n.startswith('_')]\n"
                f"print(difflib.get_close_matches({wrong!r}, names, n=6, cutoff=0.3))\n"
                f"print([n for n in names if any(part in n.lower() for part in {parts!r})])"
            )
            lead = "# "
        setup_imports = "".join(f"import {module}\n" for module in [lib] + submodules)
        helper = "" if has_helper else f"import inspect\n\n{DESCRIBE_HELPER}\n\n"
        if owners:
            listing = "\n".join(f"print({owner!r}, [n for n in dir({lib}.{owner}) if not n.startswith('_')][:80])" for owner in owners)
            step(f"{lead}Look at the members that really exist instead of naming them from memory.\n{setup_imports}{listing}")
            lead = "# "
        if missing:
            picked = ", ".join(f"{lib}.{name}" for name in missing)
            step(f"{lead}Read only what has not been read yet.\n{setup_imports if not owners else ''}{helper}for obj in ({picked},):\n    describe(obj)")
            lead = "# "
        code_setup = "\n".join(other + setup)
        variables = []
        for line in setup:
            match = re.match(r"^((?:_\w+)(?:, _\w+)*) = ", line)
            if match:
                variables.extend(v.strip() for v in match.group(1).split(","))
        variables = list(dict.fromkeys(variables))
        goal = step_goals(instance["task"])[0]
        opening = lead + ("Use what the documentation above says, on the task's own data.\n" if lead != "# " else "Now with the documented names, on the task's own data.\n")
        if setup and variables:
            shown = "\n".join(f"print({v!r}, '=', repr({v})[:300])" for v in variables[-2:])
            step(f"{opening}# The task: {goal}\n{call_plan(lib, code_setup)}\n{setup_imports if not (owners or missing) else ''}{code_setup}\n{shown}")
            output = step(f"# That is the shape expected. Now the number the task asks for.\nr1 = {expression}\nprint(r1)")
        else:
            block = (code_setup + "\n" if code_setup else "") + f"r1 = {expression}\nprint(r1)"
            output = step(f"{opening}# The task: {goal}\n{call_plan(lib, block)}\n{setup_imports if not (owners or missing) else ''}{block}")
    answer = int(output.strip().splitlines()[-1])
    if answer != instance["answer"]:
        raise RuntimeError(f"{instance['id']}: the second correction answered {answer}, expected {instance['answer']}")
    identifier = call_id(rng)
    prefix.append({"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function", "function": {"name": "submit", "arguments": {"answer": answer}}}]})
    prefix.append({"role": "tool", "tool_call_id": identifier, "name": "submit", "content": "Answer recorded."})
    return {"id": instance["id"] + "-fix2", "messages": prefix, "kind": "corrected"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--records", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", choices=["local", "docker", "baseten"], default="docker")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--suite", default="real-train", help="the suite the records are of")
    parser.add_argument("--round", type=int, default=1, help="2: the records are of a model trained on round 1 (see second_correction)")
    parser.add_argument("--keep-successes", action="store_true", help="instead of corrections: keep the model's own successful episodes (rejection sampling), at most --max-calls python calls, no call repeated")
    parser.add_argument("--max-calls", type=int, default=7)
    parser.add_argument("--max-direct", type=int, default=100000, help="keep at most this many of the model's own clean solutions")
    args = parser.parse_args()
    records = [json.loads(line) for line in Path(args.records).read_text().splitlines()]

    def work(record: dict) -> dict | None:
        instance = suites.make_instance(args.suite, int(record["id"][1:]))
        if args.keep_successes:
            if record["success"] and record["end"] == "submitted" and record["python_calls"] <= args.max_calls and record["repeated_calls"] == 0 and record["bad_tool_calls"] == 0:
                try:
                    messages = [clean(m) for m in record["messages"]]
                except (KeyError, ValueError, json.JSONDecodeError):
                    return None
                return {"id": instance["id"] + "-own", "messages": messages, "kind": "recovered" if record["failed_calls"] else "direct", "kinds": instance["kinds"]}
            return None
        try:
            if args.round == 1 and record["success"] and record["failed_calls"] == 0 and record["python_calls"] <= 3 and record["end"] == "submitted":
                return {"id": instance["id"] + "-own", "messages": [clean(m) for m in record["messages"]], "kind": "direct", "kinds": instance["kinds"]}
            if record["failed_calls"] == 0:
                return None
            row = correction(record, instance, args.backend) if args.round == 1 else second_correction(record, instance, args.backend)
        except (RuntimeError, KeyError, ValueError, json.JSONDecodeError) as error:
            print(str(error)[:300], file=sys.stderr)
            return None
        if row:
            row["kinds"] = instance["kinds"]
        return row

    with ThreadPoolExecutor(args.workers) as pool:
        rows = [row for row in pool.map(work, records) if row]
    direct = [row for row in rows if row["kind"] == "direct"]
    random.Random(0).shuffle(direct)
    rows = [row for row in rows if row["kind"] in ("corrected", "recovered")] + direct[: args.max_direct]
    random.Random(1).shuffle(rows)
    with open(args.out, "w") as sink:
        for row in rows:
            for message in row["messages"]:
                if message["role"] == "tool" and len(message["content"]) > 4000:
                    message["content"] = message["content"][:3000] + "\n...\n" + message["content"][-800:]
            sink.write(json.dumps({"id": row["id"], "suite": "real-" + row["kind"], "steps": 1, "kinds": ",".join(row["kinds"]), "messages": json.dumps(row["messages"]), "tools": json.dumps(TOOLS)}) + "\n")
    counts = {kind: sum(row["kind"] == kind for row in rows) for kind in ("corrected", "recovered", "direct")}
    print(f"{len(records)} records -> {counts} rows -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
