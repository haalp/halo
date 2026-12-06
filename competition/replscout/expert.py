"""The reference behaviour as executed trajectories: look at an unfamiliar library before using it.

For a library it has not seen, the expert lists the public names with their signatures and first doc
lines (descending into submodules), reads the full documentation of the names the task needs (the source
where a function has no docstring), asks the library for facts only it can tell (a registry's entries),
then solves and submits. For a standard-library module it solves at once. Every tool result in a
trajectory is the real output of the code above it in a REPL session.
"""

from __future__ import annotations

import random
import re
import string

from agent import BASE_PROMPT, TOOLS
from sandbox import ReplSession

CLIP_MARK = "characters omitted"

OVERVIEW_HELPERS = [
    '''def overview(module):
    doc = (module.__doc__ or "").strip().splitlines()
    print(f"## {module.__name__}: {doc[0] if doc else ''}")
    for name in getattr(module, "__all__", None) or [n for n in dir(module) if not n.startswith("_")]:
        obj = getattr(module, name)
        if inspect.ismodule(obj):
            print(f"{name}  [module]")
        elif callable(obj):
            try:
                sig = str(inspect.signature(obj))
            except (TypeError, ValueError):
                sig = "(...)"
            first = (inspect.getdoc(obj) or "(no docstring)").strip().splitlines()[0]
            print(f"{name}{sig} -- {first[:90]}")
        else:
            print(f"{name} = {obj!r}")''',
    '''def overview(module):
    """Every public name of a module: kind, signature, first line of its documentation."""
    names = getattr(module, "__all__", None) or [n for n in dir(module) if not n.startswith("_")]
    head = (module.__doc__ or "").strip().split("\\n")[0]
    print("##", module.__name__ + ":", head)
    for name in names:
        obj = getattr(module, name)
        if inspect.ismodule(obj):
            print(name, " [module]")
            continue
        if not callable(obj):
            print(name, "=", repr(obj))
            continue
        try:
            signature = str(inspect.signature(obj))
        except (TypeError, ValueError):
            signature = "(...)"
        summary = (inspect.getdoc(obj) or "(no docstring)").strip().split("\\n")[0][:90]
        print(name + signature, "--", summary)''',
]
OVERVIEW_NOTES = [
    "# {lib} is new to me: list what it offers before calling anything.",
    "# I have not used {lib} before, so first an overview of its public names.",
    "# Unfamiliar library. Look before using it: names, signatures, one-line summaries.",
]
DESCRIBE_HELPER = '''def describe(obj):
    print("=" * 60)
    print(getattr(obj, "__name__", repr(obj)))
    if not callable(obj):
        return
    doc = inspect.getdoc(obj)
    print(doc if doc else inspect.getsource(obj))  # no docstring: read the source instead
    if hasattr(obj, "__members__"):
        print("members:", ", ".join(obj.__members__))
    elif inspect.isclass(obj):
        for attr, raw in vars(obj).items():
            if attr.startswith("_"):
                continue
            if isinstance(raw, property):
                print(f"  .{attr} [property] -- {inspect.getdoc(raw)}")
            else:
                member = getattr(obj, attr)
                print(f"  .{attr}{inspect.signature(member)} -- {inspect.getdoc(member)}")'''


def overview_code(lib: str, rng: random.Random) -> str:
    note = rng.choice(OVERVIEW_NOTES).format(lib=lib)
    return f"import inspect\nimport {lib}\n\n{note}\n{rng.choice(OVERVIEW_HELPERS)}\n\noverview({lib})"


def submodule_code(lib: str, submodules: list[str]) -> str:
    picked = ", ".join(f"{lib}.{sub}" for sub in submodules)
    return f"# The API is in submodules: list each of them with the same helper.\nfor module in ({picked},):\n    overview(module)"


def details_code(lib: str, names: list[str], summaries: dict[str, str], undocumented: list[str], define: bool = True) -> str:
    why = "\n".join(
        f"#   {name}: {summaries.get(name) or ''}" + ("  (no docstring: its source will show)" if name in undocumented else "") for name in names
    )
    picked = ", ".join(f"{lib}.{name}" for name in names)
    helper = f"{DESCRIBE_HELPER}\n\n" if define else ""
    return (
        f"# From the overview, the names this task needs:\n{why}\n"
        f"# Read their full documentation before using them.\n"
        f"{helper}for obj in ({picked},):\n    describe(obj)"
    )


def solve_blocks(instance: dict, rng: random.Random, single: bool = False) -> list[str]:
    """The reference solution as one or two REPL calls, written against the library's own name."""
    lib = instance["library"]
    lines = [re.sub(r"\bL\.", f"{lib}.", line) for line in instance["solution"].splitlines()[1:-1]]
    if instance["steps"] == 1:
        return ["# Solve with the documented calls.\n" + "\n".join(lines) + "\nprint(r1)"]
    cut = next(i for i, line in enumerate(lines) if line.startswith("r1 = ")) + 1
    first, second = "\n".join(lines[:cut]), "\n".join(lines[cut:])
    if single or rng.random() < 0.5:
        return [f"# Step 1.\n{first}\nprint('step 1:', r1)\n\n# Step 2 uses the result of step 1.\n{second}\nprint('step 2:', r2)\nprint(r2)"]
    return [f"# Step 1.\n{first}\nprint(r1)", f"# Step 2 uses r1, which is still defined in this session.\n{second}\nprint(r2)"]


KEYWORD_GUESSES = ["mode", "method", "order", "kind", "option", "strategy", "how", "initial", "offset"]
MISTAKE_NOTES = {
    "name": "# I wrote a name from memory, not one the library defines. Check the real names before retrying.",
    "keyword": "# I guessed a keyword. Check the real signature instead of guessing another one.",
    "protocol": "# I skipped part of how this object is meant to be used. Re-read its documentation.",
}


def plan_mistake(instance: dict, code: str, rng: random.Random) -> tuple[str, str, str] | None:
    """A realistic slip in the solving code: (the wrong code, the kind of slip, the check that exposes it)."""
    lib = instance["library"]
    options = []
    for name, wrong in instance.get("hallucinations", {}).items():
        path = f"{lib}.{name}"
        if re.search(rf"\b{re.escape(path)}\b", code):
            parent = path.rsplit(".", 1)[0]
            bad = re.sub(rf"\b{re.escape(path)}\b", f"{parent}.{wrong}", code)
            options.append((bad, "name", f"print([name for name in dir({parent}) if not name.startswith('_')])"))
    for line in code.splitlines():
        for match in re.finditer(r"\b([a-z_]+)=(?!=)", line):
            callees = re.findall(rf"({re.escape(lib)}\.[\w.]+)\(", line[: match.start()])
            if not callees or line.lstrip().startswith(("#", "print")):
                continue
            keyword = match.group(1)
            guess = rng.choice([g for g in KEYWORD_GUESSES if g != keyword])
            bad_line = line[: match.start()] + guess + "=" + line[match.end():]
            options.append((code.replace(line, bad_line, 1), "keyword", f"print(inspect.signature({callees[-1]}))"))
    if "session" in instance["kinds"]:
        seal = [line for line in code.splitlines() if re.fullmatch(r"_s\.\w+\(\)", line)]
        if seal:
            options.append((code.replace(seal[-1] + "\n", "", 1), "protocol", "print(inspect.getdoc(type(_s)))"))
    return rng.choice(options) if options else None


def call_id(rng: random.Random) -> str:
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(9))


def is_unfamiliar(instance: dict) -> bool:
    return bool(instance.get("source") or instance.get("files"))


def expert_trajectory(instance: dict, backend: str = "local", mistake: bool = False) -> dict:
    """Run the expert on one instance. Raises if a step fails or the answer is wrong.

    With `mistake`, the solving call first goes wrong in a realistic way (a recalled name, a guessed keyword,
    a skipped step), and the trajectory shows the recovery: read the error, check the fact, then fix. The
    wrong call is context only; its index is in `skip_turns`, and no training row ends on it.
    """
    rng = random.Random(instance["seed"] * 2654435761 % (2**31))
    lib = instance["library"]
    user = f"A Python library named `{lib}` is installed (import {lib}).\n\n{instance['task']}"
    messages = [{"role": "system", "content": BASE_PROMPT}, {"role": "user", "content": user}]
    seen = ""
    skip_turns: list[int] = []

    with ReplSession(lib, instance.get("source", ""), backend=backend, files=instance.get("files")) as repl:

        def step(code: str, allow_clip: bool = False) -> str | None:
            output, failed = repl.run(code)
            if failed:
                raise RuntimeError(f"{instance['id']}: expert step failed:\n{code}\n---\n{output}")
            if CLIP_MARK in output and not allow_clip:
                return None
            identifier = call_id(rng)
            messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function", "function": {"name": "python", "arguments": {"code": code}}}]})
            messages.append({"role": "tool", "tool_call_id": identifier, "name": "python", "content": output if output.strip() else "(no output)"})
            return output

        if not is_unfamiliar(instance):
            expression = instance["solution"].splitlines()[1].removeprefix("answer = ")
            output = step(f"import {lib}\n\n# {lib} is a standard-library module with a familiar API: solve directly.\nresult = {expression}\nprint(result)")
        else:
            seen += step(overview_code(lib, rng), allow_clip=True)
            if instance.get("submodules"):
                seen += step(submodule_code(lib, instance["submodules"]), allow_clip=True)
            names = [name for group in instance["relevant"] for name in group]
            undocumented = instance.get("undocumented", [])
            if step(details_code(lib, names, instance["summaries"], undocumented)) is None:
                # Too long for one reply: one name per call; the first call also defines the helper.
                for index, name in enumerate(names):
                    step(details_code(lib, [name], instance["summaries"], undocumented, define=index == 0), allow_clip=True)
            probes = [re.sub(r"\bL\.", f"{lib}.", probe) for probe in instance.get("probes", []) if probe]
            if probes:
                step("# The documentation says the entries are only available at run time: ask the library.\n" + "\n".join(probes))
            output = ""
            planned = plan_mistake(instance, solve_blocks(instance, rng, single=True)[0], rng) if mistake else None
            if planned is not None:
                good = solve_blocks(instance, rng, single=True)[0]
                bad, kind, check = planned
                wrong_output, failed = repl.run(bad)
                if failed and CLIP_MARK not in wrong_output:
                    identifier = call_id(rng)
                    skip_turns.append(len(messages))
                    messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function", "function": {"name": "python", "arguments": {"code": bad}}}]})
                    messages.append({"role": "tool", "tool_call_id": identifier, "name": "python", "content": wrong_output})
                    error_line = wrong_output.strip().splitlines()[-1]
                    step(f"# {error_line}\n{MISTAKE_NOTES[kind]}\n{check}", allow_clip=True)
                    output = step("# Corrected with what the check showed.\n" + good.split("\n", 1)[1] if good.startswith("#") else good)
                else:
                    planned = None
            if planned is None:
                for block in solve_blocks(instance, rng):
                    output = step(block)
            for name in names:
                if name.split(".")[-1] not in seen:
                    raise RuntimeError(f"{instance['id']}: {name} is missing from the overview")
    answer = int(output.strip().splitlines()[-1])
    if answer != instance["answer"]:
        raise RuntimeError(f"{instance['id']}: expert answered {answer}, expected {instance['answer']}")
    identifier = call_id(rng)
    messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function", "function": {"name": "submit", "arguments": {"answer": answer}}}]})
    messages.append({"role": "tool", "tool_call_id": identifier, "name": "submit", "content": "Answer recorded."})
    return {"id": instance["id"], "messages": messages, "tools": TOOLS, "kinds": instance["kinds"], "steps": instance["steps"], "skip_turns": skip_turns}
