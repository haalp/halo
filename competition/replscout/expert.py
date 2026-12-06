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
    '''def overview(module, start=0, stop=None):
    doc = (module.__doc__ or "").strip().splitlines()
    print(f"## {module.__name__}: {doc[0] if doc else ''}")
    names = getattr(module, "__all__", None) or [n for n in dir(module) if not n.startswith("_")]
    for name in names[start:stop]:
        try:
            obj = getattr(module, name)
        except AttributeError:
            continue  # listed, but not really there
        if inspect.ismodule(obj):
            print(f"{name}  [module]")
        elif callable(obj):
            try:
                sig = str(inspect.signature(obj))[:160]
            except (TypeError, ValueError):
                sig = "(...)"
            # The first paragraph, not the first line: a summary sentence often wraps.
            first = " ".join((inspect.getdoc(obj) or "(no docstring)").strip().split("\\n\\n")[0].split())
            print(f"{name}{sig} -- {first[:120]}")
        else:
            print(f"{name} = {repr(obj)[:80]}")''',
    '''def overview(module, start=0, stop=None):
    """Public names of a module (or names[start:stop] of them): kind, signature, first paragraph of the doc."""
    names = getattr(module, "__all__", None) or [n for n in dir(module) if not n.startswith("_")]
    head = (module.__doc__ or "").strip().split("\\n")[0]
    print("##", module.__name__ + ":", head)
    for name in names[start:stop]:
        try:
            obj = getattr(module, name)
        except AttributeError:
            continue  # listed, but not really there
        if inspect.ismodule(obj):
            print(name, " [module]")
            continue
        if not callable(obj):
            print(name, "=", repr(obj)[:80])
            continue
        try:
            signature = str(inspect.signature(obj))[:160]
        except (TypeError, ValueError):
            signature = "(...)"
        # A summary sentence often wraps over two lines, so take the whole first paragraph.
        paragraph = (inspect.getdoc(obj) or "(no docstring)").strip().split("\\n\\n")[0]
        print(name + signature, "--", " ".join(paragraph.split())[:120])''',
]
OVERVIEW_NOTES = [
    "# {lib} is new to me: list what it offers before calling anything.",
    "# I have not used {lib} before, so first an overview of its public names.",
    "# Unfamiliar library. Look before using it: names, signatures, one-line summaries.",
]
DESCRIBE_HELPER = '''def signature(obj):
    try:
        return str(inspect.signature(obj))[:200]  # a default value can be very long
    except (TypeError, ValueError):
        return "(...)"  # compiled code may carry no signature


def describe(obj):
    print("=" * 60)
    name = getattr(obj, "__name__", repr(obj))
    if inspect.ismodule(obj):
        print(name, "is a module; its public names:", [n for n in dir(obj) if not n.startswith("_")][:40])
        return
    if not callable(obj):
        print(name, "=", repr(obj)[:200])
        return
    print(name + signature(obj))
    doc = inspect.getdoc(obj)
    if doc:
        print(doc)
    else:
        try:
            print(inspect.getsource(obj))  # no docstring: read the source instead
        except (OSError, TypeError):
            print("(no docstring, and no Python source: compiled code. Try it on a small input.)")
    if hasattr(obj, "__members__"):
        print("members:", ", ".join(obj.__members__))
    elif inspect.isclass(obj):
        for attr, raw in vars(obj).items():
            if attr.startswith("_"):
                continue
            member = getattr(obj, attr, raw)
            if isinstance(raw, property):
                print(f"  .{attr} [property] -- {inspect.getdoc(raw)}")
            elif callable(member):
                print(f"  .{attr}{signature(member)} -- {inspect.getdoc(member)}")
            else:
                print(f"  .{attr} = {repr(member)[:120]}")'''
PIECE_BREAKS = re.compile(
    r",\s+(?=(?:then|and|with|visiting|express|keeping|leaving|dropping|stamp|record)\b)"
    r"|\s+(?=(?:and report|and compute|and give|and fold|under the|using windows)\b)"
)


def task_pieces(goal: str) -> str:
    """A goal sentence as a list of its parts, one comment line each: stated before the code that meets them,
    so that no part of the request is skipped."""
    pieces = [re.sub(r"^(?:then|and)\s+", "", piece.strip()) for piece in PIECE_BREAKS.split(goal) if piece.strip()]
    return "# The task asks to:\n" + "\n".join(f"#   - {piece}" for piece in pieces)


def step_goals(task: str) -> list[str]:
    single = re.match(r"Using the library, (.*)\. Submit the resulting integer\.$", task, re.S)
    if single:
        return [single.group(1)]
    return [re.sub(r"^(?:using the library, |then )", "", match) for match in re.findall(r"Step \d: (.*)\.\n", task)]


def overview_code(lib: str, rng: random.Random) -> str:
    note = rng.choice(OVERVIEW_NOTES).format(lib=lib)
    return f"import inspect\nimport {lib}\n\n{note}\n{rng.choice(OVERVIEW_HELPERS)}\n\noverview({lib})"


def submodule_code(lib: str, submodules: list[str]) -> str:
    picked = ", ".join(f"{lib}.{sub}" for sub in submodules)
    return f"# The API is in submodules: list each of them with the same helper.\nfor module in ({picked},):\n    overview(module)"


def read_overview(lib: str, output: str) -> dict[str, str]:
    """What the overview printed for each name, keyed by its path below the library: the only facts the
    notes of the next step may state, since a note that knew more would teach guessing."""
    facts: dict[str, str] = {}
    prefix = ""
    for line in output.splitlines():
        if line.startswith("## "):
            module = line[3:].split(":")[0].strip()
            prefix = module[len(lib) + 1 :] + "." if module.startswith(lib + ".") else ""
            continue
        constant = re.match(r"^(\w+) = (.*)$", line)
        documented = re.match(r"^(\w+)(?:\(.*?)? -- (.*)$", line)
        if constant:
            facts[prefix + constant.group(1)] = f"= {constant.group(2)}  (a constant: what uses it should say what it means)"
        elif documented:
            text = documented.group(2)
            facts[prefix + documented.group(1)] = "(no docstring)  nothing documented fits better, so read its source" if text == "(no docstring)" else text
    return facts


def details_code(lib: str, names: list[str], facts: dict[str, str], define: bool = True) -> str:
    why = "\n".join(f"#   {name}: {facts.get(name, '')}" for name in names)
    picked = ", ".join(f"{lib}.{name}" for name in names)
    helper = f"{DESCRIBE_HELPER}\n\n" if define else ""
    return (
        f"# From the overview, the names this task may need (reading one too many costs less than missing one):\n{why}\n"
        f"# Read their full documentation before using them.\n"
        f"{helper}for obj in ({picked},):\n    describe(obj)"
    )


STOP_WORDS = set("a an the of to in for with and or from by on is it its as at be this that one each into not no all any".split())


def near_candidate(task: str, names: list[str], facts: dict[str, str]) -> str | None:
    """A name from the overview that the task does not need but whose summary reads close to it: the expert
    reads it too, and then says it is not needed, so that reading candidates and choosing among them is shown."""
    def words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z]{3,}", text.lower())} - STOP_WORDS

    target = words(task) | set().union(*(words(facts.get(name, "")) for name in names))
    best, best_score = None, 1
    for name, fact in sorted(facts.items()):
        if name in names or fact.startswith("=") or "Removed in" in fact or "Raised" in fact or "(no docstring)" in fact:
            continue
        score = len(words(fact) & target)
        if score > best_score:
            best, best_score = name, score
    return best


def unused_notes(lib: str, docs: str, code: str, extra: str | None = None) -> str:
    """What the session read in full and the solution does not use, each with the line that documents it."""
    notes = []
    for block in re.split(r"^=+$", docs, flags=re.M):
        lines = [line for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        top = re.match(r"\w+", lines[0])
        if not top:
            continue
        members = [re.match(r"^  \.(\w+)(\(.*?\))?(?: \[property\])? -- (.*)$", line) for line in lines[1:]]
        members = [m for m in members if m]
        used_top = re.search(rf"\b{re.escape(top.group(0))}\b", code) is not None
        used = [m for m in members if re.search(rf"\b{re.escape(m.group(1))}\b", code)]
        mentioned = set(re.findall(r"\.(\w+)", block))
        if not used_top and not used and any(re.search(rf"\.{re.escape(name)}\b", code) for name in mentioned):
            continue  # used through attributes that its documentation names
        if not used_top and not used:
            # A class that the code never names is usually what a factory returns: only a class read as an
            # extra candidate is reported; functions and constants read and left out always are.
            if top.group(0)[0].isupper() and top.group(0) != extra:
                continue
            summary = lines[1].strip() if len(lines) > 1 else ""
            notes.append(f"#   {top.group(0)} -- {summary[:90]}")
            continue
        for m in members:
            if m not in used:
                notes.append(f"#   .{m.group(1)} of {top.group(0)} -- {m.group(3)[:90]}")
    if not notes:
        return ""
    return "# Read above, checked against the task, and not needed for it:\n" + "\n".join(notes) + "\n"


def call_plan(lib: str, code: str) -> str:
    """The library calls of a piece of code in order, as one comment line: the plan stated before acting."""
    calls = re.findall(rf"\b{re.escape(lib)}(?:\.\w+)+(?=\()|(?<=[\w)\]])\.\w+(?=\()", code)
    merged: list[list] = []
    for call in calls:
        call = call[len(lib) + 1 :] if call.startswith(lib + ".") else call
        if merged and merged[-1][0] == call:
            merged[-1][1] += 1
        else:
            merged.append([call, 1])
    return "# Calls, in order: " + " -> ".join(name + (f" x{count}" if count > 1 else "") for name, count in merged)


def grounded_plan(plan: list, docs: str) -> str:
    """Each part of the request with the documented element that meets it and the line that documents it.
    The line is copied from what the session printed, never from what the generator knows."""
    lines = ["# The task, part by part, and what the documentation gives for each:"]
    doc_lines = [line.strip() for line in docs.splitlines() if line.strip() and not line.startswith("=====")]
    for piece, element, key in plan:
        lines.append(f"#   - {piece}")
        evidence = next((line for line in doc_lines if key and key in line), "")
        lines.append(f"#       -> {element}" + (f"   [doc: {evidence[:110]}]" if evidence else ""))
    return "\n".join(lines)


def solve_blocks(instance: dict, rng: random.Random, single: bool = False, docs: str | None = None) -> list[str]:
    """The reference solution as one or two REPL calls, written against the library's own name. Each call
    first states what the task asks for, tied to the documentation when `docs` (what the session has printed
    about the library) is given, and then the library calls that will do it."""
    lib = instance["library"]
    lines = [re.sub(r"\bL\.", f"{lib}.", line) for line in instance["solution"].splitlines()[1:-1]]
    goals = step_goals(instance["task"])
    plans = instance.get("plans") or [[] for _ in goals]
    if docs is not None and not any(plans) and instance.get("relevant") and instance["steps"] == 1:
        names = instance["relevant"][0]
        plans = [[[goals[0], ", ".join(names), names[0] + "("]]]

    def intro(index: int) -> str:
        if docs is not None and index < len(plans) and plans[index]:
            return grounded_plan(plans[index], docs)
        return task_pieces(goals[index])

    if instance["steps"] == 1:
        body = "\n".join(lines)
        return [f"{intro(0)}\n{call_plan(lib, body)}\n{body}\nprint(r1)"]
    cut = next(i for i, line in enumerate(lines) if line.startswith("r1 = ")) + 1
    first, second = "\n".join(lines[:cut]), "\n".join(lines[cut:])
    if single or rng.random() < 0.5:
        return [
            f"# Step 1.\n{intro(0)}\n{call_plan(lib, first)}\n{first}\nprint('step 1:', r1)\n\n"
            f"# Step 2 uses the result of step 1.\n{intro(1)}\n{call_plan(lib, second)}\n{second}\nprint('step 2:', r2)\nprint(r2)"
        ]
    return [
        f"# Step 1.\n{intro(0)}\n{call_plan(lib, first)}\n{first}\nprint(r1)",
        f"# Step 2 uses r1, which is still defined in this session.\n{intro(1)}\n{call_plan(lib, second)}\n{second}\nprint(r2)",
    ]


def split_arguments(text: str) -> list[str]:
    """Top-level arguments of a call's argument text."""
    parts, depth, quote, start = [], 0, "", 0
    for index, ch in enumerate(text):
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    return parts


def swapped_call(lib: str, line: str) -> tuple[str, str] | None:
    """`line` with the two positional arguments of its first library call exchanged, and that callee."""
    match = re.search(rf"\b{re.escape(lib)}(?:\.\w+)+\(", line)
    if not match:
        return None
    depth, end = 1, match.end()
    while end < len(line) and depth:
        depth += {"(": 1, ")": -1}.get(line[end], 0)
        end += 1
    arguments = split_arguments(line[match.end() : end - 1])
    if len(arguments) != 2 or any(re.match(r"^[a-z_]+=(?!=)", argument) for argument in arguments):
        return None
    return line[: match.end()] + f"{arguments[1]}, {arguments[0]}" + line[end - 1 :], match.group(0)[:-1]


KEYWORD_GUESSES = ["mode", "method", "order", "kind", "option", "strategy", "how", "initial", "offset"]
MISTAKE_NOTES = {
    "name": "# I wrote a name from memory, not one the library defines. Check the real names before retrying.",
    "keyword": "# I guessed a keyword. Check the real signature instead of guessing another one.",
    "protocol": "# I skipped part of how this object is meant to be used. Re-read its documentation.",
    "order": "# The call did not take its arguments as I passed them. Check the real signature before retrying.",
}


def plan_mistake(instance: dict, code: str, rng: random.Random) -> list[tuple[str, str, str]]:
    """Realistic slips in the solving code, in random order: (the wrong code, the kind of slip, the check that
    exposes it). Some may not fail when run (two arguments of one type exchanged); the caller tries them in turn."""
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
    for line in code.splitlines():
        swapped = None if line.lstrip().startswith(("#", "print")) else swapped_call(lib, line)
        if swapped:
            options.append((code.replace(line, swapped[0], 1), "order", f"print(inspect.signature({swapped[1]}))"))
    rng.shuffle(options)
    # The plan line of a wrong call names what that call really does.
    fixed = []
    for bad, kind, check in options:
        lines = bad.splitlines()
        for index, line in enumerate(lines):
            if line.startswith("# Calls, in order: "):
                body = "\n".join(lines[index + 1 :]).split("\n\n# Step 2")[0]
                lines[index] = call_plan(lib, body)
        fixed.append(("\n".join(lines), kind, check))
    return fixed


def call_id(rng: random.Random) -> str:
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(9))


def is_unfamiliar(instance: dict) -> bool:
    return bool(instance.get("source") or instance.get("files"))


def real_trajectory(instance: dict, backend: str = "local") -> dict:
    """The expert on a real third-party package: list it, read what the task needs, try the calls on the task's
    own data and look at what comes back, and only then compute the answer. The answer is whatever the pinned
    package returns in the session."""
    rng = random.Random(instance["seed"] * 2654435761 % (2**31))
    lib, names = instance["library"], instance["names"]
    user = f"A Python library named `{lib}` is installed (import {lib}).\n\n{instance['task']}"
    messages = [{"role": "system", "content": BASE_PROMPT}, {"role": "user", "content": user}]
    body = instance["solution"].splitlines()
    imports = [line for line in body[1:-1] if line.startswith("import ")]
    setup = [line for line in body[1:-1] if not line.startswith("import ")]
    expression = body[-1].removeprefix("answer = ")
    submodules = sorted({line.split()[1] for line in imports if line.split()[1].startswith(lib + ".")})

    with ReplSession(lib, "", backend=backend, image=instance.get("image")) as repl:

        def step(code: str) -> str:
            output, failed = repl.run(code)
            if failed:
                raise RuntimeError(f"{instance['id']}: expert step failed:\n{code}\n---\n{output}")
            identifier = call_id(rng)
            messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function", "function": {"name": "python", "arguments": {"code": code}}}]})
            messages.append({"role": "tool", "tool_call_id": identifier, "name": "python", "content": output if output.strip() else "(no output)"})
            return output

        seen = step(overview_code(lib, rng))
        if CLIP_MARK in seen:
            words = sorted({part for name in names for part in re.split(r"[._]", name.lower()) if len(part) > 2})
            seen += step(
                "# The listing is too long to read whole. Search the names for words from the task instead.\n"
                f"names = [n for n in dir({lib}) if not n.startswith('_')]\n"
                f"print(len(names), [n for n in names if any(word in n.lower() for word in {words!r})])"
            )
        if submodules:
            seen += step(
                f"# The top level of {lib} holds little: list its submodules.\nimport pkgutil\n"
                f"print([m.name for m in pkgutil.iter_modules({lib}.__path__)])"
            )
        facts = read_overview(lib, seen)
        why = []
        for name in names:
            note = facts.get(name, "")
            if name == lib:
                note = (note + "  " if note else "") + f"(it has the module's own name: call it as {lib}.{lib})"
            why.append(f"#   {name}" + (f": {note}" if note else ""))
        picked = ", ".join(f"{lib}.{name}" for name in names)
        lead = "".join(f"import {sub}\n" for sub in submodules)
        head = "# What this task may need, from what was listed:\n" + "\n".join(why) + "\n# Read the documentation before calling anything.\n"
        docs, failed = repl.run(f"{lead}{DESCRIBE_HELPER}\n\nfor obj in ({picked},):\n    describe(obj)")
        if failed:
            raise RuntimeError(f"{instance['id']}: describe failed: {docs}")
        if CLIP_MARK in docs and len(names) > 1:
            for index, name in enumerate(names):
                prefix = (head + lead + DESCRIBE_HELPER + "\n\n") if index == 0 else ""
                step(f"{prefix}describe({lib}.{name})")
        else:
            step(f"{head}{lead}{DESCRIBE_HELPER}\n\nfor obj in ({picked},):\n    describe(obj)")

        other = [line for line in imports if line.split()[1] not in submodules and line.split()[1] != lib]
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
            step(
                f"# The task: {goal}\n{call_plan(lib, code_setup)}\n"
                "# Make the calls on the task's own data and look at what comes back before building on it.\n"
                f"{code_setup}\n{shown}"
            )
            output = step(f"# That is the shape expected. Now the number the task asks for.\nr1 = {expression}\nprint(r1)")
        else:
            block = (code_setup + "\n" if code_setup else "") + f"r1 = {expression}\nprint(r1)"
            output = step(f"# The task: {goal}\n{call_plan(lib, block)}\n{block}")
    answer = int(output.strip().splitlines()[-1])
    identifier = call_id(rng)
    messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function", "function": {"name": "submit", "arguments": {"answer": answer}}}]})
    messages.append({"role": "tool", "tool_call_id": identifier, "name": "submit", "content": "Answer recorded."})
    return {"id": instance["id"], "messages": messages, "tools": TOOLS, "kinds": instance["kinds"], "steps": 1, "skip_turns": []}


def expert_trajectory(instance: dict, backend: str = "local", mistake: bool = False) -> dict:
    """Run the expert on one instance. Raises if a step fails or the answer is wrong.

    With `mistake`, the solving call first goes wrong in a realistic way (a recalled name, a guessed keyword,
    a skipped step), and the trajectory shows the recovery: read the error, check the fact, then fix. The
    wrong call is context only; its index is in `skip_turns`, and no training row ends on it.
    """
    if instance.get("names") is not None and instance.get("image"):
        return real_trajectory(instance, backend=backend)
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
            def listing(code: str, module: str) -> str:
                """An overview call; when its output was cut in the middle, the same listing again in two halves."""
                output = step(code, allow_clip=True)
                if CLIP_MARK not in output:
                    return output
                names = f'getattr({module}, "__all__", None) or [n for n in dir({module}) if not n.startswith("_")]'
                first = step(f"# The listing was cut in the middle. Print it again in two halves.\nnames = {names}\noverview({module}, 0, len(names) // 2)", allow_clip=True)
                second = step(f"overview({module}, len(names) // 2, None)", allow_clip=True)
                return first + second

            seen += listing(overview_code(lib, rng), lib)
            for index, sub in enumerate(instance.get("submodules", [])):
                note = "# The API is in submodules: list each of them with the same helper.\n" if index == 0 else ""
                seen += listing(f"{note}overview({lib}.{sub})", f"{lib}.{sub}")
            names = [name for group in instance["relevant"] for name in group]
            facts = read_overview(lib, seen)
            read = list(names)
            extra = near_candidate(instance["task"], names, facts) if rng.random() < 0.6 else None
            if extra:
                read.insert(rng.randrange(len(read) + 1), extra)
            docs = step(details_code(lib, read, facts))
            if docs is None:
                # Too long for one reply: one name per call; the first call also defines the helper.
                docs = "\n".join(step(details_code(lib, [name], facts, define=index == 0), allow_clip=True) for index, name in enumerate(read))
            solution_code = re.sub(r"\bL\.", f"{lib}.", instance["solution"])
            leftover = unused_notes(lib, docs, solution_code, extra.split(".")[-1] if extra else None)
            probes = [re.sub(r"\bL\.", f"{lib}.", probe) for probe in instance.get("probes", []) if probe]
            if probes:
                docs += "\n" + step("# The documentation says the entries are only available at run time: ask the library.\n" + "\n".join(probes))
            output = ""
            planned = None
            good = solve_blocks(instance, rng, single=True, docs=docs)[0]
            # A slip is a hasty attempt: it lists the parts of the task but ties none of them to the documentation.
            hasty = solve_blocks(instance, rng, single=True)[0]
            for bad, kind, check in plan_mistake(instance, hasty, rng)[:3] if mistake else []:
                wrong_output, failed = repl.run(bad)
                if not failed or CLIP_MARK in wrong_output:
                    continue  # this slip raised nothing: it is not shown, and the next call redoes the work anyway
                planned = kind
                identifier = call_id(rng)
                skip_turns.append(len(messages))
                messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function", "function": {"name": "python", "arguments": {"code": bad}}}]})
                messages.append({"role": "tool", "tool_call_id": identifier, "name": "python", "content": wrong_output})
                error_line = wrong_output.strip().splitlines()[-1]
                step(f"# {error_line}\n{MISTAKE_NOTES[kind]}\n{check}", allow_clip=True)
                output = step("# Corrected with what the check showed.\n" + good)
                break
            if planned is None:
                for index, block in enumerate(solve_blocks(instance, rng, docs=docs)):
                    output = step((leftover if index == 0 else "") + block)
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
