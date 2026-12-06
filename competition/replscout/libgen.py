"""Procedural generator of Python libraries nobody has seen, tasks on them and their reference answers.

Every instance is a pure function of its seed: a module with random identifiers and library-specific
arithmetic, a task that states a goal without naming any identifier, and the integer that a correct use
of the library yields. The arithmetic depends on private constants, so the answer cannot be guessed and
has to come from calling the library (or from reading its source and repeating it exactly).
"""

from __future__ import annotations

import builtins
import keyword
import pydoc
import random
import sys
import types
from dataclasses import dataclass, field

CONSONANTS = "bdfgklmnprstvz"
VOWELS = "aeiou"
CODAS = ["", "", "", "n", "r", "x", "l", "s", "k", "m"]
PRIMES = [7919, 8191, 9973, 10007, 12289, 15401, 20011, 30011, 40009, 65521]
DATA_PARAMS = ["values", "items", "seq", "data", "numbers", "xs", "series", "samples"]
MODE_PARAMS = ["mode", "rule", "policy", "scheme", "variant", "strategy", "style", "plan"]


class Names:
    """Pronounceable identifiers that collide with nothing in Python and with no earlier name."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.used = set(dir(builtins)) | set(keyword.kwlist) | set(sys.stdlib_module_names)

    def word(self, low: int = 2, high: int = 3) -> str:
        while True:
            parts = []
            for _ in range(self.rng.randint(low, high)):
                parts.append(self.rng.choice(CONSONANTS) + self.rng.choice(VOWELS) + self.rng.choice(CODAS))
            name = "".join(parts)
            if name not in self.used and len(name) >= 4:
                self.used.add(name)
                return name

    def cls(self) -> str:
        return self.word().capitalize()

    def const(self) -> str:
        return self.word(1, 2).upper()

    def pick(self, options: list[str]) -> str:
        free = [o for o in options if o not in self.used]
        name = self.rng.choice(free) if free else self.word()
        self.used.add(name)
        return name


@dataclass
class Feature:
    kind: str
    source: str
    summary: dict[str, str]  # public name -> one-line summary, for the module overview
    make_task: callable  # (rng, link) -> (goal text, reference code that ends in an int expression)
    extra_doc: str = ""  # facts only reachable at run time, added to the reference in the docs condition
    probe: str = ""  # code that asks the library for those facts, written against the alias L


@dataclass
class Link:
    """An integer produced by an earlier step, used as one parameter of the next step."""

    code: str
    text: str


@dataclass
class Context:
    rng: random.Random
    names: Names
    lib: str
    error: str
    mix: str
    helpful: bool
    features: list[Feature] = field(default_factory=list)


def int_list(rng: random.Random, low: int = 4, high: int = 7) -> list[int]:
    return [rng.randint(1, 60) for _ in range(rng.randint(low, high))]


def bind(link: Link | None, rng: random.Random, low: int, high: int, what: str) -> tuple[str, str]:
    """One integer parameter: a literal, or the earlier step's result folded into the legal range."""
    if link is None:
        value = rng.randint(low, high)
        return str(value), f"{what} {value}"
    span = high - low + 1
    return f"(({link.code}) % {span} + {low})", f"{what} equal to ({link.text} modulo {span}) plus {low}"


def feature_reducer(ctx: Context) -> Feature:
    n, rng = ctx.names, ctx.rng
    fn, data, mode, start = n.word(), n.pick(DATA_PARAMS), n.pick(MODE_PARAMS), n.pick(["start", "origin", "base", "init"])
    modes = [n.word(1, 2) for _ in range(3)]
    rules = [
        ("in the order given", "list(%s)"),
        ("from the last element to the first", "list(reversed(%s))"),
        ("in ascending order of value", "sorted(%s)"),
    ]
    order = list(range(3))
    rng.shuffle(order)
    lines = "\n".join(f'      "{modes[i]}" - visits the elements {rules[order[i]][0]}' for i in range(3))
    branches = "\n".join(
        f'    {"if" if i == 0 else "elif"} {mode} == "{modes[i]}":\n        order = {rules[order[i]][1] % data}' for i in range(3)
    )
    known = ", ".join(repr(m) for m in modes) if ctx.helpful else "see the documentation"
    source = f'''
def {fn}({data}, *, {mode}="{modes[0]}", {start}=0):
    """Fold a sequence of integers into one integer code.

    {mode} is keyword-only and selects the visiting order:
{lines}
    {start} is the integer the fold begins from (default 0).
    """
{branches}
    else:
        raise {ctx.error}("unknown {mode}: %r ({known})" % ({mode},))
    acc = {start}
    for x in order:
        acc = {ctx.mix}(acc, x)
    return acc
'''

    def make_task(task_rng: random.Random, link: Link | None):
        values = int_list(task_rng)
        which = task_rng.randrange(3)
        start_code, start_text = bind(link, task_rng, 0, 9, "a starting value")
        goal = (
            f"fold the integers {values} into a single code, visiting the elements {rules[order[which]][0]}, "
            f"with {start_text}"
        )
        make_task.plan = [
            (f"fold the integers {values} into a single code", f"{fn}({data}, *, {mode}=..., {start}=...)", f"{fn}("),
            (f"visiting the elements {rules[order[which]][0]}", f'{mode}="{modes[which]}"', f'"{modes[which]}"'),
            (f"with {start_text}", f"{start}=...", f"{start} is"),
        ]
        return goal, f'L.{fn}({values}, {mode}="{modes[which]}", {start}={start_code})'

    return Feature("reducer", source, {fn: "fold a sequence of integers into one code"}, make_task)


def feature_window(ctx: Context) -> Feature:
    n, rng = ctx.names, ctx.rng
    cfg, factory, fn, data = n.cls(), n.word(), n.word(), n.pick(DATA_PARAMS)
    width, stride = n.pick(["width", "span", "size", "reach"]), n.pick(["stride", "hop", "step", "jump"])
    cfg_param = n.pick(["cfg", "conf", "settings", "opts"])
    cfg_first = rng.random() < 0.5
    params = f"{cfg_param}, {data}" if cfg_first else f"{data}, {cfg_param}"
    hint = f"; build one with {cfg}.{factory}(...)" if ctx.helpful else ""
    source = f'''
class {cfg}:
    """Window settings for {fn}().

    Instances come from {cfg}.{factory}({width}, {stride}=1); calling {cfg}() directly raises.
    {width}: how many consecutive elements each window holds.
    {stride}: how far the window moves between two windows.
    """

    def __init__(self, *args, **kwargs):
        if kwargs.pop("_token", None) is not {cfg}:
            raise TypeError("{cfg}() is not public{hint}")
        self.{width}, self.{stride} = args

    @classmethod
    def {factory}(cls, {width}, {stride}=1):
        """Return the settings for windows of {width} elements that advance by {stride}."""
        if {width} < 1 or {stride} < 1:
            raise {ctx.error}("{width} and {stride} must be positive")
        return cls({width}, {stride}, _token=cls)


def {fn}({params}):
    """Windowed digest of a sequence of integers.

    Slides a window over {data} as {cfg_param} (a {cfg}) describes, sums each full window and folds the
    sums, first window first, into one integer. Argument order: ({params}).
    """
    if not isinstance({cfg_param}, {cfg}):
        raise TypeError("{cfg_param} must be a {cfg}, got %s" % type({cfg_param}).__name__)
    acc = 1
    for i in range(0, len({data}) - {cfg_param}.{width} + 1, {cfg_param}.{stride}):
        acc = {ctx.mix}(acc, sum({data}[i:i + {cfg_param}.{width}]))
    return acc
'''

    def make_task(task_rng: random.Random, link: Link | None):
        values = int_list(task_rng, 6, 9)
        width_code, width_text = bind(link, task_rng, 2, 4, "a window size")
        hop = task_rng.randint(1, 3)
        goal = (
            f"compute the windowed digest of {values} using windows with {width_text} "
            f"that advance by {hop} element{'s' if hop > 1 else ''} each time"
        )
        config = f"L.{cfg}.{factory}({width_code}, {hop})"
        call = f"L.{fn}({config}, {values})" if cfg_first else f"L.{fn}({values}, {config})"
        make_task.plan = [
            (f"compute the windowed digest of {values}", f"{fn}({params})", "Argument order"),
            (f"using windows with {width_text}", f"{cfg}.{factory}({width}, {stride}=1), not {cfg}() itself", f"{factory}("),
            (f"that advance by {hop} each time", f"{stride}={hop}", f"{stride}:"),
        ]
        return goal, call

    summary = {cfg: f"window settings for {fn}()", fn: "windowed digest of a sequence"}
    return Feature("window", source, summary, make_task)


def feature_session(ctx: Context) -> Feature:
    n, rng = ctx.names, ctx.rng
    sess, opener, push, seal, total = n.cls(), n.word(), n.word(1, 2), n.word(1, 2), n.word(1, 2)
    label = n.pick(["label", "tag", "channel", "name_"])
    as_property = rng.random() < 0.5
    read = f"self.{total}" if as_property else f"self.{total}()"
    decorator = "    @property\n" if as_property else ""
    how = f"read the attribute .{total}" if as_property else f"call .{total}()"
    early = f"call .{seal}() before reading .{total}" if ctx.helpful else "not sealed"
    source = f'''
class {sess}:
    """Accumulator bound to a text label. Obtain one from {opener}({label}).

    Protocol: call .{push}(value) once per integer, then .{seal}() exactly once, then {how}.
    Reading the result before sealing raises, and so does pushing after sealing.
    The label changes the result: two accumulators with different labels disagree.
    """

    def __init__(self, {label}):
        self._acc = sum(ord(c) for c in str({label})) + len(str({label}))
        self._sealed = False

    def {push}(self, value):
        """Add one integer."""
        if self._sealed:
            raise {ctx.error}("already sealed")
        self._acc = {ctx.mix}(self._acc, int(value))
        return self

    def {seal}(self):
        """Finish the accumulation. Required before the result is read."""
        self._sealed = True
        self._acc = {ctx.mix}(self._acc, 7)
        return None

{decorator}    def {total}(self):
        """The sealed result, an integer."""
        if not self._sealed:
            raise {ctx.error}("{early}")
        return self._acc


def {opener}({label}):
    """Open a {sess} for the given text label."""
    if not isinstance({label}, str):
        raise TypeError("{label} must be a str")
    return {sess}({label})
'''

    def make_task_statements(task_rng: random.Random, link: Link | None):
        values = int_list(task_rng, 3, 6)
        if link is None:
            tag = "".join(task_rng.choice("abcdefghjkmnpqrstuvwxyz") for _ in range(4))
            tag_code, tag_text = repr(tag), f'the text label "{tag}"'
        else:
            tag_code, tag_text = f"str({link.code})", f"a text label that is the decimal digits of {link.text}"
        goal = f"feed the integers {values}, in that order, into an accumulator opened with {tag_text} and report its sealed result"
        tail = f"_s.{total}" if as_property else f"_s.{total}()"
        setup = [f"_s = L.{opener}({tag_code})"] + [f"_s.{push}({v})" for v in values] + [f"_s.{seal}()"]
        make_task_statements.plan = [
            (f"an accumulator opened with {tag_text}", f"{opener}({label})", f"{opener}("),
            (f"feed the integers {values}, in that order", f".{push}(value), once per integer", f".{push}(value)"),
            ("report its sealed result", f".{seal}() once, then " + (f"the attribute .{total}" if as_property else f".{total}()"), f".{seal}()"),
        ]
        return goal, ("\n".join(setup), tail)

    summary = {opener: f"open a {sess} accumulator", sess: "accumulator with a push / seal / read protocol"}
    return Feature("session", source, summary, make_task_statements)


def feature_units(ctx: Context) -> Feature:
    n, rng = ctx.names, ctx.rng
    unit, handle, load, score = n.cls(), n.cls(), n.word(), n.word()
    members = [n.const() for _ in range(3)]
    scales = [("whole units", 1), ("tenths of a unit", 10), ("hundredths of a unit", 100)]
    order = list(range(3))
    rng.shuffle(order)
    raw, unit_param, bias = n.pick(["raw", "text", "line", "payload"]), n.pick(["unit", "scale", "grain"]), n.pick(["bias", "offset", "shift"])
    member_lines = "\n".join(f"    {members[i]}: the readings are {scales[order[i]][0]}" for i in range(3))
    member_defs = "\n".join(f"    {members[i]} = {scales[order[i]][1]}" for i in range(3))
    example = f", e.g. {unit}.{members[0]}" if ctx.helpful else ""
    source = f'''
class {unit}(enum.Enum):
    """What the numbers of a raw reading line mean.

{member_lines}
    """

{member_defs}


class {handle}:
    """Parsed readings. Created by {load}(); pass it to {score}()."""

    def __init__(self, cells):
        self._cells = cells

    def __repr__(self):
        return "<{handle} of %d readings>" % len(self._cells)


def {load}({raw}, {unit_param}):
    """Parse a line of comma-separated integers into a {handle}.

    {unit_param} must be a member of {unit} and says what the numbers mean.
    """
    if not isinstance({unit_param}, {unit}):
        raise TypeError("{unit_param} must be a {unit} member{example}")
    return {handle}([int(part) * (1000 // {unit_param}.value) for part in {raw}.split(",")])


def {score}({handle.lower()}, {bias}=0):
    """Integer score of a {handle}. {bias} (default 0) is added to every reading first."""
    if not isinstance({handle.lower()}, {handle}):
        raise TypeError("expected a {handle} from {load}(), got %s" % type({handle.lower()}).__name__)
    acc = 3
    for cell in {handle.lower()}._cells:
        acc = {ctx.mix}(acc, cell + {bias})
    return acc
'''

    def make_task(task_rng: random.Random, link: Link | None):
        values = int_list(task_rng, 3, 5)
        line = ",".join(map(str, values))
        which = task_rng.randrange(3)
        bias_code, bias_text = bind(link, task_rng, 0, 9, "a bias")
        goal = (
            f'parse the reading line "{line}", whose numbers are {scales[order[which]][0]}, '
            f"and compute its score with {bias_text}"
        )
        make_task.plan = [
            (f'parse the reading line "{line}"', f"{load}({raw}, {unit_param})", f"{load}("),
            (f"whose numbers are {scales[order[which]][0]}", f"{unit}.{members[which]}", f"{members[which]}:"),
            (f"compute its score with {bias_text}", f"{score}(<the parsed readings>, {bias}=...)", f"{score}("),
        ]
        return goal, f'L.{score}(L.{load}("{line}", L.{unit}.{members[which]}), {bias_code})'

    summary = {unit: "meaning of the numbers in a reading line", load: f"parse a reading line into a {handle}", score: f"score of a {handle}", handle: "parsed readings"}
    return Feature("units", source, summary, make_task)


def feature_token(ctx: Context) -> Feature:
    n, rng = ctx.names, ctx.rng
    fn, text, key = n.word(), n.pick(["text", "word", "phrase", "message"]), n.pick(["key", "salt", "pin", "nonce"])
    key_first = rng.random() < 0.5
    params = f"{key}, {text}" if key_first else f"{text}, {key}"
    source = f'''
def {fn}({params}):
    """Integer token of a lowercase text under an integer {key} between 0 and 25.

    Argument order: ({params}). Both arguments are positional and required.
    """
    if not isinstance({text}, str) or not isinstance({key}, int):
        raise TypeError("{fn}({params}): {text} is a str and {key} is an int")
    if not 0 <= {key} <= 25:
        raise {ctx.error}("{key} out of range")
    acc = {key} + 11
    for ch in {text}:
        acc = {ctx.mix}(acc, (ord(ch) - 97 + {key}) % 26)
    return acc
'''

    def make_task(task_rng: random.Random, link: Link | None):
        word = "".join(task_rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(task_rng.randint(4, 7)))
        key_code, key_text = bind(link, task_rng, 0, 25, "a key")
        goal = f'compute the integer token of the text "{word}" under {key_text}'
        call = f'L.{fn}({key_code}, "{word}")' if key_first else f'L.{fn}("{word}", {key_code})'
        make_task.plan = [(f'the integer token of the text "{word}" under {key_text}', f"{fn}({params}), in that order", "Argument order")]
        return goal, call

    return Feature("token", source, {fn: "integer token of a text under a key"}, make_task)


def feature_registry(ctx: Context) -> Feature:
    n, rng = ctx.names, ctx.rng
    lister, describe, getter = n.word(), n.word(), n.word()
    data, extra = n.pick(DATA_PARAMS), n.pick(["offset", "delta", "nudge", "lift"])
    transforms = [
        ("reverses the sequence before folding it", "list(reversed(v))"),
        ("drops repeated values, keeping first occurrences, before folding", "list(dict.fromkeys(v))"),
        ("keeps only the even values before folding", "[x for x in v if x % 2 == 0]"),
        ("squares every value before folding", "[x * x for x in v]"),
    ]
    rng.shuffle(transforms)
    keys = [n.word(1, 2) for _ in transforms]
    table = "\n".join(f'    "{k}": ("{t[0]}", lambda v: {t[1]}),' for k, t in zip(keys, transforms))
    reg = "_" + n.word()
    known = f"; known names: %s" if ctx.helpful else ""
    known_args = f" % (name, sorted({reg}))" if ctx.helpful else " % (name,)"
    source = f'''
{reg} = {{
{table}
}}


def {lister}():
    """Names of the registered transforms, as a sorted list of str."""
    return sorted({reg})


def {describe}(name):
    """One sentence saying what the registered transform called name does."""
    if name not in {reg}:
        raise {ctx.error}("no transform named %r{known}"{known_args})
    return {reg}[name][0]


def {getter}(name):
    """Return the registered transform called name as a callable.

    The callable takes ({data}, {extra}=0): it transforms the sequence, adds {extra} to each remaining
    value and folds the values into one integer. The names are not listed here: ask {lister}() and
    {describe}(name).
    """
    if name not in {reg}:
        raise {ctx.error}("no transform named %r{known}"{known_args})
    shape = {reg}[name][1]

    def run({data}, {extra}=0):
        acc = 5
        for x in shape(list({data})):
            acc = {ctx.mix}(acc, x + {extra})
        return acc

    return run
'''

    def make_task(task_rng: random.Random, link: Link | None):
        values = [task_rng.randint(1, 12) for _ in range(task_rng.randint(6, 9))]
        which = task_rng.randrange(len(transforms))
        off_code, off_text = bind(link, task_rng, 0, 9, "an added per-value amount")
        goal = f"apply to {values} the registered transform that {transforms[which][0]}, with {off_text}"
        make_task.plan = [
            (f"the registered transform that {transforms[which][0]}", f'{getter}("{keys[which]}")', f"{keys[which]} ->"),
            (f"apply it to {values} with {off_text}", f"<that callable>({data}, {extra}=...)", "The callable takes"),
        ]
        return goal, f'L.{getter}("{keys[which]}")({values}, {off_code})'

    extra_doc = "Registered transforms:\n" + "\n".join(f'  "{k}": {t[0]}' for k, t in sorted(zip(keys, transforms)))
    summary = {lister: "names of the registered transforms", describe: "what a registered transform does", getter: "a registered transform as a callable"}
    probe = f"for name in L.{lister}():\n    print(name, \"->\", L.{describe}(name))"
    return Feature("registry", source, summary, make_task, extra_doc, probe)


FEATURES = [feature_reducer, feature_window, feature_session, feature_units, feature_token, feature_registry]


def distractors(ctx: Context, count: int) -> tuple[str, dict[str, str]]:
    n, rng = ctx.names, ctx.rng
    templates = [
        ("{f}(a, b)", "Fold b into a once and return the integer.", "return {mix}(int(a), int(b))", "fold one integer into another"),
        ("{f}(text)", "Number of distinct letters in a text.", "return len(set(text))", "count distinct letters"),
        ("{f}({d})", "Largest gap between neighbouring elements of a sequence.", "return max((abs(q - p) for p, q in zip({d}, {d}[1:])), default=0)", "largest neighbour gap"),
        ("{f}({d}, limit=10)", "Clamp every element of a sequence to at most limit; returns a list.", "return [min(x, limit) for x in {d}]", "clamp a sequence"),
        ("{f}({d})", "Plain checksum of a sequence: the sum of its elements modulo 997. Not a fold.", "return sum({d}) % 997", "plain checksum (not a fold)"),
        ("{f}(n)", "The n-th value of the library's internal counter sequence.", "return {mix}(n, n)", "internal counter sequence"),
        ("{f}(text, width=8)", "Pad a text on the left with dots to width characters.", "return text.rjust(width, '.')", "left-pad a text"),
        ("{f}({d})", "Return the sequence with neighbouring duplicates collapsed; returns a list.", "return [x for i, x in enumerate({d}) if i == 0 or {d}[i - 1] != x]", "collapse neighbouring duplicates"),
    ]
    rng.shuffle(templates)
    source, summary = "", {}
    for signature, doc, body, short in templates[:count]:
        f, d = n.word(), rng.choice(DATA_PARAMS)
        source += f'\n\ndef {signature.format(f=f, d=d)}:\n    """{doc}"""\n    {body.format(d=d, mix=ctx.mix)}\n'
        summary[f] = short
    if ctx.features and rng.random() < 0.7:
        target = rng.choice(sorted(ctx.features[0].summary))
        f = n.word()
        source += f'\n\ndef {f}(*args, **kwargs):\n    """Removed in 2.0. Raises; use {target} instead."""\n    raise {ctx.error}("{f} was removed in 2.0; use {target}")\n'
        summary[f] = f"removed; use {target}"
    return source, summary


def build_library(seed: int) -> dict:
    rng = random.Random(seed * 7919 + 13)
    names = Names(rng)
    ctx = Context(rng, names, lib=names.word(2, 3), error=names.cls() + "Error", mix="_" + names.word(1, 2), helpful=rng.random() < 0.7)
    a, b, m = rng.randrange(3, 99, 2), rng.randrange(1, 999), rng.choice(PRIMES)
    chosen = rng.sample(FEATURES, rng.randint(3, 5))
    for make in chosen:
        ctx.features.append(make(ctx))
    extra_source, extra_summary = distractors(ctx, rng.randint(3, 6))
    blocks = [f.source for f in ctx.features] + [extra_source]
    rng.shuffle(blocks)
    summary = dict(extra_summary)
    for f in ctx.features:
        summary.update(f.summary)
    public = sorted(summary)
    if rng.random() < 0.5:
        overview = "\n".join(f"  {name}: {summary[name]}" for name in public)
        module_doc = f"{ctx.lib}: integer codes for sequences, texts and readings.\n\nOverview:\n{overview}\n"
    else:
        module_doc = f"{ctx.lib}: integer codes for sequences, texts and readings.\n"
    header = (
        f'"""{module_doc}"""\n\nimport enum\n\n__all__ = {public + [ctx.error]!r}\n\n\n'
        f'class {ctx.error}(Exception):\n    """Raised for invalid use of {ctx.lib}."""\n\n\n'
        f"def {ctx.mix}(acc, x):\n    return (acc * {a} + x + {b}) % {m}\n"
    )
    source = header + "\n".join(blocks)
    return {"name": ctx.lib, "source": source, "features": ctx.features, "helpful": ctx.helpful}


def load_module(name: str, source: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__file__ = f"{name}.py"
    exec(compile(source, f"{name}.py", "exec"), module.__dict__)
    return module


def api_reference(module: types.ModuleType, features: list[Feature]) -> str:
    """What the docs condition puts in the prompt: the library's pydoc page plus run-time-only facts."""
    text = pydoc.render_doc(module, renderer=pydoc.plaintext)
    extra = "\n".join(f.extra_doc for f in features if f.extra_doc)
    return text + ("\n" + extra + "\n" if extra else "")


def run_reference(module: types.ModuleType, steps: list) -> tuple[int, str]:
    """Execute the reference solution; returns the answer and the solution as source text."""
    scope = {"L": module}
    lines = [f"import {module.__name__} as L"]
    for index, reference in enumerate(steps, start=1):
        if isinstance(reference, tuple):
            setup, expression = reference
            exec(setup, scope)
            lines.append(setup)
        else:
            expression = reference
        scope[f"r{index}"] = eval(expression, scope)
        lines.append(f"r{index} = {expression}")
    lines.append(f"answer = r{len(steps)}")
    return scope[f"r{len(steps)}"], "\n".join(lines)


def make_instance(seed: int, steps: int | None = None) -> dict:
    """One task. steps is 1 or 2 (a second step takes one parameter from the first step's result)."""
    library = build_library(seed)
    rng = random.Random(seed * 104729 + 7)
    steps = steps or (1 if rng.random() < 0.5 else 2)
    used = rng.sample(library["features"], steps)
    goals, references, plans, link = [], [], [], None
    for index, feature in enumerate(used, start=1):
        goal, reference = feature.make_task(rng, link)
        goals.append(goal)
        plans.append([list(piece) for piece in getattr(feature.make_task, "plan", [])])
        references.append(reference)
        link = Link(code=f"r{index}", text=f"the result of step {index}")
    module = load_module(library["name"], library["source"])
    answer, solution = run_reference(module, references)
    if steps == 1:
        task = f"Using the library, {goals[0]}. Submit the resulting integer."
    else:
        task = (
            f"Step 1: using the library, {goals[0]}.\n"
            f"Step 2: then {goals[1]}.\n"
            f"Submit the integer that step 2 produces."
        )
    return {
        "id": f"s{seed}",
        "seed": seed,
        "library": library["name"],
        "source": library["source"],
        "task": task,
        "answer": answer,
        "solution": solution,
        "api_reference": api_reference(module, library["features"]),
        "kinds": [f.kind for f in used],
        "relevant": [sorted(f.summary) for f in used],
        "probes": [f.probe for f in used],
        "summaries": {name: text for f in used for name, text in f.summary.items()},
        "plans": plans,
        "steps": steps,
        "helpful_errors": library["helpful"],
        "public_names": len(module.__all__),
    }


if __name__ == "__main__":
    import json

    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    instance = make_instance(seed)
    print(instance["source"])
    print("=" * 80)
    print(instance["task"])
    print("-" * 80)
    print(instance["solution"])
    print("answer:", instance["answer"])
    print(json.dumps({k: instance[k] for k in ("kinds", "steps", "helpful_errors", "public_names")}))
