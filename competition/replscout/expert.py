"""The reference behaviour as executed trajectories: look at an unfamiliar library before using it.

For a generated library the expert lists the public names with their signatures and first doc lines,
reads the full documentation of the names the task needs, asks the library for facts only it can tell
(a registry's entries), then solves and submits. For a standard-library module it solves at once. Every
tool result in a trajectory is the real output of the code above it in a REPL session.
"""

from __future__ import annotations

import random
import re
import string

from agent import BASE_PROMPT, TOOLS
from sandbox import ReplSession

CLIP_MARK = "characters omitted"


def overview_code(lib: str, rng: random.Random) -> str:
    names = f"{lib}.__all__" if rng.random() < 0.6 else f'[n for n in dir({lib}) if not n.startswith("_")]'
    if rng.random() < 0.5:
        return (
            f"import inspect\nimport {lib}\n\n"
            f"# Unfamiliar library: list what it offers before calling anything.\n"
            f"print(({lib}.__doc__ or '').strip().splitlines()[0])\n"
            f"for name in {names}:\n"
            f"    obj = getattr({lib}, name)\n"
            f"    try:\n        sig = str(inspect.signature(obj))\n    except (TypeError, ValueError):\n        sig = ''\n"
            f"    doc = (inspect.getdoc(obj) or '').strip().splitlines()\n"
            f"    print(f\"{{name}}{{sig}} -- {{doc[0] if doc else ''}}\")"
        )
    return (
        f"import {lib}, inspect\n\n"
        f"# I have not seen {lib} before, so first an overview: every public name, its signature, its summary.\n"
        f"def brief(obj):\n"
        f"    try:\n        signature = str(inspect.signature(obj))\n    except (TypeError, ValueError):\n        signature = ''\n"
        f"    lines = (inspect.getdoc(obj) or '').strip().splitlines()\n"
        f"    return signature + ' -- ' + (lines[0] if lines else '')\n\n"
        f"print(({lib}.__doc__ or '').strip().splitlines()[0])\n"
        f"for name in {names}:\n"
        f"    print(name + brief(getattr({lib}, name)))"
    )


def details_code(lib: str, names: list[str], summaries: dict[str, str], rng: random.Random) -> str:
    picked = ", ".join(f"{lib}.{name}" for name in names)
    why = "\n".join(f"#   {name}: {summaries.get(name, '')}" for name in names)
    return (
        f"# From the overview, the names this task needs:\n{why}\n"
        f"# Read their full documentation before using them.\n"
        f"for obj in ({picked}{',' if len(names) == 1 else ''}):\n"
        f"    print('=' * 50)\n"
        f"    print(obj.__name__)\n"
        f"    print(inspect.getdoc(obj))\n"
        f"    if hasattr(obj, '__members__'):\n"
        f"        print('members:', ', '.join(obj.__members__))\n"
        f"    elif inspect.isclass(obj):\n"
        f"        for attr, raw in vars(obj).items():\n"
        f"            if attr.startswith('_'):\n                continue\n"
        f"            if isinstance(raw, property):\n"
        f"                print(f'  .{{attr}} [property] -- {{inspect.getdoc(raw)}}')\n"
        f"            else:\n"
        f"                member = getattr(obj, attr)\n"
        f"                print(f'  .{{attr}}{{inspect.signature(member)}} -- {{inspect.getdoc(member)}}')"
    )


def solve_blocks(instance: dict, rng: random.Random) -> list[str]:
    """The reference solution as one or two REPL calls, written against the library's own name."""
    lib = instance["library"]
    lines = [re.sub(r"\bL\.", f"{lib}.", line) for line in instance["solution"].splitlines()[1:-1]]
    if instance["steps"] == 1:
        return ["# Solve with the documented calls.\n" + "\n".join(lines) + "\nprint(r1)"]
    cut = next(i for i, line in enumerate(lines) if line.startswith("r1 = ")) + 1
    first, second = "\n".join(lines[:cut]), "\n".join(lines[cut:])
    if rng.random() < 0.5:
        return [f"# Step 1.\n{first}\nprint('step 1:', r1)\n\n# Step 2 uses the result of step 1.\n{second}\nprint('step 2:', r2)\nprint(r2)"]
    return [f"# Step 1.\n{first}\nprint(r1)", f"# Step 2 uses r1, which is still defined in this session.\n{second}\nprint(r2)"]


def planned_calls(instance: dict, rng: random.Random) -> list[str]:
    lib = instance["library"]
    if not instance["source"]:
        expression = instance["solution"].splitlines()[1].removeprefix("answer = ")
        return [f"import {lib}\n\n# {lib} is a standard-library module with a familiar API: solve directly.\nresult = {expression}\nprint(result)"]
    names = [name for group in instance["relevant"] for name in group]
    calls = [overview_code(lib, rng), details_code(lib, names, instance["summaries"], rng)]
    probes = [re.sub(r"\bL\.", f"{lib}.", probe) for probe in instance["probes"] if probe]
    if probes:
        calls.append("# The documentation says the entries are only available at run time: ask the library.\n" + "\n".join(probes))
    return calls + solve_blocks(instance, rng)


def call_id(rng: random.Random) -> str:
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(9))


def expert_trajectory(instance: dict, backend: str = "local") -> dict:
    """Run the expert on one instance. Raises if any step fails, is cut, or the answer is wrong."""
    rng = random.Random(instance["seed"] * 2654435761 % (2**31))
    user = f"A Python library named `{instance['library']}` is installed (import {instance['library']}).\n\n{instance['task']}"
    messages = [{"role": "system", "content": BASE_PROMPT}, {"role": "user", "content": user}]
    output = ""
    with ReplSession(instance["library"], instance["source"], backend=backend) as repl:
        for code in planned_calls(instance, rng):
            output, failed = repl.run(code)
            if failed or CLIP_MARK in output:
                raise RuntimeError(f"{instance['id']}: expert step failed or was cut:\n{code}\n---\n{output}")
            identifier = call_id(rng)
            messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function", "function": {"name": "python", "arguments": {"code": code}}}]})
            messages.append({"role": "tool", "tool_call_id": identifier, "name": "python", "content": output})
    answer = int(output.strip().splitlines()[-1])
    if answer != instance["answer"]:
        raise RuntimeError(f"{instance['id']}: expert answered {answer}, expected {instance['answer']}")
    for group in instance["relevant"]:
        for name in group:
            if name not in messages[3]["content"]:
                raise RuntimeError(f"{instance['id']}: {name} is missing from the overview")
    identifier = call_id(rng)
    messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function", "function": {"name": "submit", "arguments": {"answer": answer}}}]})
    messages.append({"role": "tool", "tool_call_id": identifier, "name": "submit", "content": "Answer recorded."})
    return {"id": instance["id"], "messages": messages, "tools": TOOLS, "kinds": instance["kinds"], "steps": instance["steps"]}
