"""Second generator profile: more kinds of API, package layouts, undocumented functions, and held-out kinds.

libgen.py stays as it is, so its seeds keep producing the same libraries. This profile adds
  - three more API kinds for training (a ledger class, an immutable grid, selector callbacks),
  - three kinds that only the `heldout` suite uses (a quantity type with operators, a fluent pipeline,
    a library-wide configuration switch), so a model trained on the `train` suite has never seen them,
  - libraries laid out as packages whose API sits in submodules,
  - functions shipped without a docstring, whose behaviour is only in their source.
"""

from __future__ import annotations

import importlib
import pydoc
import random
import re
import shutil
import sys
import tempfile
import threading
from pathlib import Path

from libgen import (
    DATA_PARAMS,
    PRIMES,
    Context,
    Feature,
    Link,
    Names,
    bind,
    distractors,
    feature_reducer,
    feature_registry,
    feature_session,
    feature_token,
    feature_units,
    feature_window,
    int_list,
)

WORDS = ["amber", "birch", "cedar", "delta", "ember", "fjord", "glade", "heron", "inlet", "juniper", "kelp", "lumen", "moss", "nectar", "onyx", "plume"]
IMPORT_LOCK = threading.Lock()


def feature_ledger(ctx: Context) -> Feature:
    n = ctx.names
    book, post, balance, audit = n.cls(), n.word(1, 2), n.word(1, 2), n.word()
    credit, debit = n.const(), n.const()
    currency, kind = n.pick(["currency", "denom", "code_", "unit_"]), n.pick(["kind", "side", "direction", "sign"])
    source = f'''
{credit} = "{credit.lower()}"
{debit} = "{debit.lower()}"


class {book}:
    """Ledger for one currency code. Create it directly: {book}({currency}).

    .{post}(amount, {kind}) records one entry; {kind} is {credit} (money in) or {debit} (money out).
    .{balance}() is the plain balance: money in minus money out.
    .{audit}() is the audit code of the entries in the order they were recorded; it depends on the currency code.
    """

    def __init__(self, {currency}):
        self._seed = sum(ord(c) for c in str({currency}))
        self._entries = []

    def {post}(self, amount, {kind}):
        """Record one entry of a positive integer amount."""
        if {kind} not in ({credit}, {debit}):
            raise {ctx.error}("{kind} must be {credit} or {debit}")
        self._entries.append(int(amount) if {kind} == {credit} else -int(amount))

    def {balance}(self):
        """Money in minus money out."""
        return sum(self._entries)

    def {audit}(self):
        """Audit code of the recorded entries."""
        acc = self._seed
        for entry in self._entries:
            acc = {ctx.mix}(acc, entry % 1000)
        return acc
'''

    def make_task(rng: random.Random, link: Link | None):
        code = "".join(rng.choice("abcdefghjkmnpqrstuvwxyz") for _ in range(3))
        first_code, first_text = bind(link, rng, 1, 50, "an amount")
        entries = [(first_code, first_text.replace("an amount", "").strip(), rng.random() < 0.6)]
        for _ in range(rng.randint(2, 4)):
            amount = rng.randint(1, 50)
            entries.append((str(amount), str(amount), rng.random() < 0.5))
        told = ", then ".join(f"money {'in' if is_in else 'out'} of {text}" for _, text, is_in in entries)
        goal = f'open a ledger for the currency code "{code}", record {told}, and report its audit code'
        setup = [f'_b = L.{book}("{code}")'] + [f"_b.{post}({amount}, L.{credit if is_in else debit})" for amount, _, is_in in entries]
        make_task.plan = [
            (f'open a ledger for the currency code "{code}"', f"{book}({currency})", "Create it directly"),
            ("record the entries in the order given", f".{post}(amount, {credit}) for money in, .{post}(amount, {debit}) for money out", f".{post}(amount, {kind})"),
            ("report its audit code", f".{audit}()", f".{audit}()"),
        ]
        return goal, ("\n".join(setup), f"_b.{audit}()")

    summary = {book: "ledger for one currency code", credit: "marks money in", debit: "marks money out"}
    return Feature("ledger", source, summary, make_task)


def feature_grid(ctx: Context) -> Feature:
    n = ctx.names
    grid, from_rows, turn, flip, signature = n.cls(), n.word(), n.word(1, 2), n.word(1, 2), n.word()
    source = f'''
class {grid}:
    """Rectangular grid of integers. Build one with {grid}.{from_rows}(rows) from a list of equal-length rows.

    A grid never changes. .{turn}(quarter_turns=1) returns a NEW grid rotated clockwise by that many quarter
    turns, and .{flip}() returns a NEW grid mirrored left to right.
    .{signature}() is the integer signature: the cells folded row by row, each row left to right.
    """

    def __init__(self, rows, _token=None):
        if _token is not {grid}:
            raise TypeError("use {grid}.{from_rows}(rows)")
        self._rows = [list(row) for row in rows]

    @classmethod
    def {from_rows}(cls, rows):
        """Build a grid from a list of equal-length rows of integers."""
        if len({{len(row) for row in rows}}) != 1:
            raise {ctx.error}("rows differ in length")
        return cls(rows, _token=cls)

    def {turn}(self, quarter_turns=1):
        """A new grid, rotated clockwise by quarter_turns quarter turns."""
        rows = self._rows
        for _ in range(quarter_turns % 4):
            rows = [list(row) for row in zip(*rows[::-1])]
        return {grid}(rows, _token={grid})

    def {flip}(self):
        """A new grid, mirrored left to right."""
        return {grid}([row[::-1] for row in self._rows], _token={grid})

    def {signature}(self):
        """Integer signature of the grid."""
        acc = len(self._rows)
        for row in self._rows:
            for cell in row:
                acc = {ctx.mix}(acc, cell)
        return acc
'''

    def make_task(rng: random.Random, link: Link | None):
        height, width = rng.randint(2, 3), rng.randint(2, 4)
        rows = [[rng.randint(1, 40) for _ in range(width)] for _ in range(height)]
        turns_code, turns_text = bind(link, rng, 1, 3, "a number of clockwise quarter turns")
        flip_first = rng.random() < 0.5
        if flip_first:
            goal = f"take the grid with rows {rows}, mirror it left to right, then rotate it by {turns_text}, and report the signature of the result"
            expression = f"L.{grid}.{from_rows}({rows}).{flip}().{turn}({turns_code}).{signature}()"
        else:
            goal = f"take the grid with rows {rows}, rotate it by {turns_text}, then mirror it left to right, and report the signature of the result"
            expression = f"L.{grid}.{from_rows}({rows}).{turn}({turns_code}).{flip}().{signature}()"
        moves = [("mirror it left to right", f".{flip}(), which returns a new grid", f".{flip}()"), (f"rotate it by {turns_text}", f".{turn}(quarter_turns), which returns a new grid", f".{turn}(")]
        make_task.plan = [(f"take the grid with rows {rows}", f"{grid}.{from_rows}(rows)", f"{from_rows}(rows)")] + (moves if flip_first else moves[::-1]) + [
            ("report the signature of the result", f".{signature}() on the last grid", f".{signature}()")
        ]
        return goal, expression

    return Feature("grid", source, {grid: "rectangular grid of integers that never changes"}, make_task)


def feature_selector(ctx: Context) -> Feature:
    n, rng = ctx.names, ctx.rng
    rank, key, salt = n.word(), n.pick(["key", "by", "using", "selector"]), n.pick(["salt", "nudge", "start", "bump"])
    selectors = [n.word() for _ in range(3)]
    rules = [
        ("by length", "len(word)"),
        ("by their last letter", "word[-1]"),
        ("by how many vowels they hold", "sum(ch in 'aeiou' for ch in word)"),
    ]
    order = list(range(3))
    rng.shuffle(order)
    selector_defs = "\n\n".join(
        f'def {selectors[i]}(word):\n    """Selector for {rank}(): orders words {rules[order[i]][0]}."""\n    return {rules[order[i]][1]}\n' for i in range(3)
    )
    listed = ", ".join(selectors)
    source = f'''
{selector_defs}

def {rank}(words, *, {key}, {salt}=0):
    """Order a list of lowercase words and return the integer code of the resulting order.

    {key} is a required keyword argument: one of this library's selector functions ({listed}).
    Ties are broken alphabetically. {salt} (default 0) is added to every word's contribution.
    """
    if {key} not in ({listed}):
        raise {ctx.error}("{key} must be one of this library's selectors")
    acc = 17
    for word in sorted(words, key=lambda w: ({key}(w), w)):
        acc = {ctx.mix}(acc, len(word) * 31 + ord(word[0]) + {salt})
    return acc
'''

    def make_task(task_rng: random.Random, link: Link | None):
        words = task_rng.sample(WORDS, task_rng.randint(4, 6))
        which = task_rng.randrange(3)
        salt_code, salt_text = bind(link, task_rng, 0, 9, "a per-word added amount")
        goal = f"order the words {words} {rules[order[which]][0]} (ties alphabetically) and report the code of that order, with {salt_text}"
        make_task.plan = [
            (f"order the words {words} {rules[order[which]][0]} (ties alphabetically)", f"{key}={selectors[which]}", f"{selectors[which]}("),
            ("report the code of that order", f"{rank}(words, *, {key}, {salt}=0)", f"{rank}("),
            (f"with {salt_text}", f"{salt}=...", f"{salt} (default"),
        ]
        return goal, f"L.{rank}({words}, {key}=L.{selectors[which]}, {salt}={salt_code})"

    summary = {rank: "order words with a selector and return the order's code", **{s: f"selector for {rank}()" for s in selectors}}
    return Feature("selector", source, summary, make_task)


def feature_quantity(ctx: Context) -> Feature:
    n, rng = ctx.names, ctx.rng
    quantity, make, convert, code = n.cls(), n.word(), n.word(1, 2), n.word()
    units = [n.word(1, 2) for _ in range(3)]
    factors = [1, rng.choice([6, 12, 20]), rng.choice([50, 144, 360])]
    table = "{" + ", ".join(f'"{u}": {f}' for u, f in zip(units, factors)) + "}"
    private = "_" + n.word()
    source = f'''
{private} = {table}


class {quantity}:
    """An amount in one of the library's units. Create one with {make}(value, unit_name).

    Units: "{units[0]}" is the base unit, one "{units[1]}" is {factors[1]} {units[0]}, one "{units[2]}" is {factors[2]} {units[0]}.
    Two amounts add with + whatever their units; the sum is expressed in the left operand's unit.
    .{convert}(unit_name) returns the same amount expressed in another unit.
    .{code}() is the integer code of the amount; it depends on the unit the amount is expressed in.
    """

    def __init__(self, base, unit):
        self._base, self._unit = base, unit

    def __add__(self, other):
        if not isinstance(other, {quantity}):
            return NotImplemented
        return {quantity}(self._base + other._base, self._unit)

    def {convert}(self, unit_name):
        """The same amount, expressed in unit_name."""
        if unit_name not in {private}:
            raise {ctx.error}("unknown unit %r" % (unit_name,))
        return {quantity}(self._base, unit_name)

    def {code}(self):
        """Integer code of the amount in its current unit."""
        return {ctx.mix}({ctx.mix}(len(self._unit), self._base % 9973), {private}[self._unit])

    def __repr__(self):
        return "<{quantity} %g %s>" % (self._base / {private}[self._unit], self._unit)


def {make}(value, unit_name):
    """Create a {quantity} of value (an integer) in the unit called unit_name."""
    if unit_name not in {private}:
        raise {ctx.error}("unknown unit %r" % (unit_name,))
    return {quantity}(int(value) * {private}[unit_name], unit_name)
'''

    def make_task(task_rng: random.Random, link: Link | None):
        a_unit, b_unit, target = (task_rng.choice(units) for _ in range(3))
        a_code, a_text = bind(link, task_rng, 1, 20, "a value")
        b_value = task_rng.randint(1, 20)
        goal = f'add an amount with {a_text} in the unit "{a_unit}" and an amount of {b_value} in the unit "{b_unit}", express the sum in the unit "{target}", and report its code'
        return goal, f'(L.{make}({a_code}, "{a_unit}") + L.{make}({b_value}, "{b_unit}")).{convert}("{target}").{code}()'

    summary = {make: f"create a {quantity} from a value and a unit name", quantity: "an amount in one of the library's units"}
    return Feature("quantity", source, summary, make_task)


def feature_chain(ctx: Context) -> Feature:
    n = ctx.names
    start, pipe, scale, evens, head, run = n.word(), n.cls(), n.word(1, 2), n.word(1, 2), n.word(1, 2), n.word(1, 2)
    data = n.pick(DATA_PARAMS)
    source = f'''
class {pipe}:
    """Pipeline over a sequence of integers, begun with {start}({data}).

    Every step returns the pipeline itself, so steps chain, and they apply in the order they were called:
      .{scale}(k)   multiply every value by k
      .{evens}()    drop the values that are odd at that point
      .{head}(k)    keep only the first k values
    .{run}() ends the pipeline and folds what is left into one integer.
    """

    def __init__(self, values):
        self._values = list(values)

    def {scale}(self, k):
        """Multiply every value by k."""
        self._values = [value * k for value in self._values]
        return self

    def {evens}(self):
        """Drop the odd values."""
        self._values = [value for value in self._values if value % 2 == 0]
        return self

    def {head}(self, k):
        """Keep the first k values."""
        self._values = self._values[:k]
        return self

    def {run}(self):
        """Fold the remaining values into one integer."""
        acc = 23
        for value in self._values:
            acc = {ctx.mix}(acc, value)
        return acc


def {start}({data}):
    """Begin a {pipe} over a sequence of integers."""
    return {pipe}({data})
'''

    def make_task(rng: random.Random, link: Link | None):
        values = int_list(rng, 6, 9)
        k_code, k_text = bind(link, rng, 2, 5, "a factor")
        keep = rng.randint(2, 4)
        steps = [
            (f"multiply every value by {k_text}", f".{scale}({k_code})"),
            ("drop the values that are odd at that point", f".{evens}()"),
            (f"keep only the first {keep} values", f".{head}({keep})"),
        ]
        rng.shuffle(steps)
        goal = f"run a pipeline over {values} that will " + ", then ".join(text for text, _ in steps) + ", and report what it folds to"
        return goal, f"L.{start}({values})" + "".join(call for _, call in steps) + f".{run}()"

    summary = {start: f"begin a {pipe} over a sequence", pipe: "pipeline of chained steps over a sequence"}
    return Feature("chain", source, summary, make_task)


def feature_configure(ctx: Context) -> Feature:
    n, rng = ctx.names, ctx.rng
    configure, compute, current = n.word(), n.word(), n.word()
    level, data, pad = n.pick(["level", "compat", "profile", "era"]), n.pick(DATA_PARAMS), n.pick(["pad", "extra", "tail", "plus"])
    levels = [n.word(1, 2) for _ in range(3)]
    rules = [
        ("the values are used as given", "list({d})"),
        ("every value is halved (integer division) first", "[x // 2 for x in {d}]"),
        ("every value is replaced by its distance from 50 first", "[abs(x - 50) for x in {d}]"),
    ]
    order = list(range(3))
    rng.shuffle(order)
    state = "_" + n.word()
    lines = "\n".join(f'      "{levels[i]}" - {rules[order[i]][0]}' for i in range(3))
    branches = "\n".join(
        f'    {"if" if i == 0 else "elif"} {state}["level"] == "{levels[i]}":\n        values = {rules[order[i]][1].format(d=data)}' for i in range(3)
    )
    default = next(i for i in range(3) if order[i] == 0)
    source = f'''
{state} = {{"level": "{levels[default]}"}}


def {configure}(*, {level}):
    """Set the library-wide compatibility level that {compute}() works under. It stays set until changed.

    Levels:
{lines}
    The level at import time is "{levels[default]}".
    """
    if {level} not in ({", ".join(repr(name) for name in levels)}):
        raise {ctx.error}("unknown {level} %r" % ({level},))
    {state}["level"] = {level}


def {current}():
    """Name of the compatibility level in force."""
    return {state}["level"]


def {compute}({data}, {pad}=0):
    """Digest of a sequence of integers under the compatibility level in force (see {configure}).

    {pad} (default 0) is added to the digest's starting value.
    """
{branches}
    acc = 29 + {pad}
    for x in values:
        acc = {ctx.mix}(acc, x)
    return acc
'''

    def make_task(task_rng: random.Random, link: Link | None):
        values = int_list(task_rng, 5, 8)
        which = task_rng.choice([i for i in range(3) if order[i] != 0])
        pad_code, pad_text = bind(link, task_rng, 0, 9, "a starting-value addition")
        goal = f"compute the digest of {values} under the compatibility level in which {rules[order[which]][0]}, with {pad_text}"
        return goal, (f'L.{configure}({level}="{levels[which]}")', f"L.{compute}({values}, {pad_code})")

    summary = {configure: "set the library-wide compatibility level", compute: "digest of a sequence under the level in force", current: "name of the level in force"}
    return Feature("configure", source, summary, make_task)


def feature_batches(ctx: Context) -> Feature:
    n = ctx.names
    split, stamp, combine = n.word(), n.word(), n.word()
    data, size = n.pick(DATA_PARAMS), n.pick(["size", "width", "count", "per"])
    source = f'''
def {split}({data}, {size}):
    """Yield consecutive batches of a sequence as tuples of {size} elements; the last batch may be shorter.

    This is a generator: iterate over it, or pass it to list().
    """
    if {size} < 1:
        raise {ctx.error}("{size} must be positive")
    for start in range(0, len({data}), {size}):
        yield tuple({data}[start:start + {size}])


def {stamp}(batch):
    """Integer stamp of one batch (a tuple from {split}())."""
    if not isinstance(batch, tuple):
        raise TypeError("{stamp}() takes one batch, a tuple from {split}()")
    acc = len(batch)
    for x in batch:
        acc = {ctx.mix}(acc, x)
    return acc


def {combine}(stamps):
    """Fold a list of batch stamps, in order, into one integer."""
    acc = 41
    for value in stamps:
        acc = {ctx.mix}(acc, value % 1000)
    return acc
'''

    def make_task(rng: random.Random, link: Link | None):
        values = int_list(rng, 7, 10)
        size_code, size_text = bind(link, rng, 2, 4, "a batch size")
        goal = f"split {values} into consecutive batches with {size_text}, stamp every batch, and fold the stamps in order into one integer"
        make_task.plan = [
            (f"split {values} into consecutive batches with {size_text}", f"{split}({data}, {size}), a generator", f"{split}("),
            ("stamp every batch", f"{stamp}(batch) for each batch", f"{stamp}("),
            ("fold the stamps in order into one integer", f"{combine}(<list of stamps>)", f"{combine}("),
        ]
        return goal, f"L.{combine}([L.{stamp}(batch) for batch in L.{split}({values}, {size_code})])"

    summary = {split: "yield consecutive batches of a sequence", stamp: "integer stamp of one batch", combine: "fold batch stamps into one integer"}
    return Feature("batches", source, summary, make_task)


def feature_options(ctx: Context) -> Feature:
    n = ctx.names
    options, parse, checksum = n.cls(), n.word(), n.word()
    sep, keep, fold_case = n.pick(["sep", "delimiter", "split_on", "cut"]), n.pick(["keep_blank", "blanks", "keep_empty", "allow_empty"]), n.pick(["upper", "shout", "capitals", "loud"])
    source = f'''
@dataclasses.dataclass(frozen=True, kw_only=True)
class {options}:
    """How {parse}() reads a line. Every field is keyword-only.

    {sep}: the text that separates two fields (default ",").
    {keep}: keep fields that are empty after trimming spaces (default False: they are dropped).
    {fold_case}: turn every field to upper case (default False).
    """

    {sep}: str = ","
    {keep}: bool = False
    {fold_case}: bool = False


def {parse}(line, options):
    """Split a line into trimmed fields as options (a {options}) says; returns a list of str."""
    if not isinstance(options, {options}):
        raise TypeError("options must be a {options}")
    fields = [field.strip() for field in line.split(options.{sep})]
    if not options.{keep}:
        fields = [field for field in fields if field]
    return [field.upper() for field in fields] if options.{fold_case} else fields


def {checksum}(fields):
    """Integer checksum of a list of fields, in order."""
    acc = len(fields)
    for field in fields:
        acc = {ctx.mix}(acc, sum(ord(ch) for ch in field) % 997)
    return acc
'''

    def make_task(rng: random.Random, link: Link | None):
        separator = rng.choice([";", "|", "/", ":"])
        fields = [rng.choice(WORDS) if rng.random() < 0.8 else "" for _ in range(rng.randint(4, 6))]
        line = f" {separator} ".join(fields)
        keep_blank, upper = rng.random() < 0.5, rng.random() < 0.5
        said = f'reading the line "{line}" as fields separated by "{separator}", {"keeping" if keep_blank else "dropping"} empty fields'
        said += ", with every field turned to upper case" if upper else ", leaving the case of the fields as it is"
        arguments = [f'{sep}="{separator}"'] + ([f"{keep}=True"] if keep_blank else []) + ([f"{fold_case}=True"] if upper else [])
        goal = f"compute the checksum of the fields obtained by {said}"
        make_task.plan = [
            (f'fields separated by "{separator}"', f'{options}({sep}="{separator}", ...)', f"{sep}:"),
            (f"{'keeping' if keep_blank else 'dropping'} empty fields", f"{keep}=True" if keep_blank else f"{keep} left at its default, False", f"{keep}:"),
            ("every field turned to upper case" if upper else "the case of the fields left as it is", f"{fold_case}=True" if upper else f"{fold_case} left at its default, False", f"{fold_case}:"),
            (f'read the line "{line}" into fields', f"{parse}(line, <the options>)", f"{parse}("),
            ("compute the checksum of the fields", f"{checksum}(<the fields>)", f"{checksum}("),
        ]
        return goal, f'L.{checksum}(L.{parse}("{line}", L.{options}({", ".join(arguments)})))'

    summary = {options: f"how {parse}() reads a line", parse: "split a line into trimmed fields", checksum: "integer checksum of a list of fields"}
    return Feature("options", source, summary, make_task)


def feature_subclass(ctx: Context) -> Feature:
    n = ctx.names
    base, weight, score = n.cls(), n.word(1, 2), n.word()
    data, lift = n.pick(DATA_PARAMS), n.pick(["lift", "bonus", "extra", "raise_"])
    source = f'''
class {base}:
    """Base class of scoring rules. Subclass it and define .{weight}(self, value), which returns an integer
    for one integer; then pass an instance of your subclass to {score}().

    {base} itself cannot be used as a rule: its .{weight}() raises NotImplementedError.
    """

    def {weight}(self, value):
        """The integer weight of one value. Define this in a subclass."""
        raise NotImplementedError("define {weight}(self, value) in a subclass of {base}")


def {score}(rule, {data}, {lift}=0):
    """Score a sequence of integers with a rule (an instance of a {base} subclass).

    Each value contributes rule.{weight}(value) plus {lift} (default 0), folded in order into one integer.
    """
    if not isinstance(rule, {base}):
        raise TypeError("rule must be an instance of a {base} subclass")
    acc = 53
    for value in {data}:
        acc = {ctx.mix}(acc, int(rule.{weight}(value)) + {lift})
    return acc
'''
    rules = [
        ("twice the value", "2 * value"),
        ("the value plus 3", "value + 3"),
        ("the remainder of the value divided by 7", "value % 7"),
        ("the square of the value", "value * value"),
        ("1 for an even value and 0 for an odd one", "1 if value % 2 == 0 else 0"),
    ]

    def make_task(rng: random.Random, link: Link | None):
        values = int_list(rng, 4, 7)
        text, expression = rng.choice(rules)
        lift_code, lift_text = bind(link, rng, 0, 9, "an added amount per value")
        goal = f"score {values} with a rule whose weight for a value is {text}, with {lift_text}"
        setup = f"class _Rule(L.{base}):\n    def {weight}(self, value):\n        return {expression}"
        make_task.plan = [
            (f"a rule whose weight for a value is {text}", f"a subclass of {base} that defines .{weight}(self, value)", f".{weight}("),
            (f"score {values} with it, with {lift_text}", f"{score}(<an instance of the subclass>, {data}, {lift}=...)", f"{score}("),
        ]
        return goal, (setup, f"L.{score}(_Rule(), {values}, {lift_code})")

    summary = {base: f"base class of scoring rules for {score}()", score: "score a sequence with a rule"}
    return Feature("subclass", source, summary, make_task)


def feature_scope(ctx: Context) -> Feature:
    n = ctx.names
    opener, collector, add, result = n.word(), n.cls(), n.word(1, 2), n.word(1, 2)
    label = n.pick(["label", "tag", "title", "name_"])
    source = f'''
class {collector}:
    """Collector of integers, used as a context manager: `with {opener}({label}) as c: c.{add}(value)`.

    The result exists only after the with-block has ended: read the attribute .{result} then.
    Reading .{result} inside the block, or adding after it, raises. The label changes the result.
    """

    def __init__(self, {label}):
        self._acc = 7 + sum(ord(ch) for ch in str({label}))
        self._state = "new"

    def __enter__(self):
        self._state = "open"
        return self

    def __exit__(self, *exc):
        self._state = "closed"
        self._acc = {ctx.mix}(self._acc, 13)
        return False

    def {add}(self, value):
        """Add one integer. Only inside the with-block."""
        if self._state != "open":
            raise {ctx.error}("{add}() works only inside the with-block")
        self._acc = {ctx.mix}(self._acc, int(value))

    @property
    def {result}(self):
        """The collected result, available after the with-block."""
        if self._state != "closed":
            raise {ctx.error}("the result exists only after the with-block has ended")
        return self._acc


def {opener}({label}):
    """Return a {collector} for the given text label, to be used in a with-statement."""
    return {collector}({label})
'''

    def make_task(rng: random.Random, link: Link | None):
        values = int_list(rng, 3, 6)
        if link is None:
            tag = "".join(rng.choice("abcdefghjkmnpqrstuvwxyz") for _ in range(4))
            tag_code, tag_text = repr(tag), f'the text label "{tag}"'
        else:
            tag_code, tag_text = f"str({link.code})", f"a text label that is the decimal digits of {link.text}"
        goal = f"collect the integers {values}, in that order, in a collector opened with {tag_text}, and report its result"
        adds = "\n".join(f"    _c.{add}({value})" for value in values)
        make_task.plan = [
            (f"a collector opened with {tag_text}", f"with {opener}({label}) as c:", f"{opener}("),
            (f"collect the integers {values}, in that order", f"c.{add}(value) inside the with-block", f".{add}("),
            ("report its result", f"the attribute .{result}, read after the with-block has ended", f".{result}"),
        ]
        return goal, (f"with L.{opener}({tag_code}) as _c:\n{adds}", f"_c.{result}")

    summary = {opener: f"return a {collector} for a with-statement", collector: "collector of integers, a context manager"}
    return Feature("scope", source, summary, make_task)



TRAIN_KINDS = [feature_reducer, feature_window, feature_session, feature_units, feature_token, feature_registry, feature_ledger, feature_grid, feature_selector]
# Four more kinds for training rows only (the `wide` suite). The `train` and `heldout` suites keep drawing from
# TRAIN_KINDS, so the libraries of their seeds, and every number measured on them, stay what they were.
WIDE_KINDS = TRAIN_KINDS + [feature_batches, feature_options, feature_subclass, feature_scope]
HELDOUT_KINDS = [feature_quantity, feature_chain, feature_configure]
# Plain functions whose behaviour can be read off their source, so their docstring may be withheld.
STRIPPABLE = {"reducer", "token", "window", "selector", "configure"}
MAIN_FUNCTION_SUMMARIES = ("fold a sequence", "integer token", "windowed digest", "order words", "digest of a sequence under")


STOPWORDS = {"a", "an", "the", "of", "for", "with", "and", "to", "in", "one", "that", "under", "into", "its"}


def plausible_name(real: str, summary: str) -> str:
    """The descriptive name a model would guess for something with this summary (never the real one)."""
    words = [w for w in re.findall(r"[a-z]+", summary.lower()) if w not in STOPWORDS][:2] or ["compute"]
    guess = "".join(w.capitalize() for w in words) if real[0].isupper() else "_".join(words)
    return guess if guess != real else guess + ("X" if real[0].isupper() else "_value")


def strip_docstring(source: str, name: str) -> str | None:
    """`source` with the docstring of the top-level function `name` removed, or None if it has none."""
    pattern = re.compile(rf'(^def {re.escape(name)}\(.*?\):\n)    """.*?"""\n', re.S | re.M)
    stripped, count = pattern.subn(r"\1", source, count=1)
    return stripped if count else None


def qualify(code: str, mapping: dict[str, str]) -> str:
    """Rewrite `L.name` as `L.sub.name` for the names that live in a submodule."""
    for name, path in mapping.items():
        if path != name:
            code = re.sub(rf"\bL\.{re.escape(name)}\b", f"L.{path}", code)
    return code


def import_library(name: str, files: dict[str, str]):
    """Import a generated library from a throwaway directory. Returns (module, cleanup)."""
    root = Path(tempfile.mkdtemp(prefix="libgen2-"))
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module(name)
    finally:
        sys.path.remove(str(root))

    def cleanup():
        for key in [key for key in sys.modules if key == name or key.startswith(name + ".")]:
            del sys.modules[key]
        shutil.rmtree(root, ignore_errors=True)

    return module, cleanup


def make_instance(seed: int, suite: str = "train", steps: int | None = None) -> dict:
    """One task of the second profile. suite: `train` (nine kinds), `wide` (thirteen, for training rows) or `heldout`."""
    rng = random.Random(seed * 7919 + {"train": 101, "heldout": 211, "wide": 307}[suite])
    names = Names(rng)
    ctx = Context(rng, names, lib=names.word(2, 3), error=names.cls() + "Error", mix="_" + names.word(1, 2), helpful=rng.random() < 0.7)
    a, b, m = rng.randrange(3, 99, 2), rng.randrange(1, 999), rng.choice(PRIMES)
    if suite == "train":
        makers = rng.sample(TRAIN_KINDS, rng.randint(3, 5))
        required: list = []
    elif suite == "wide":
        makers = rng.sample(WIDE_KINDS, rng.randint(3, 5))
        required = []
    elif suite == "heldout":
        required = rng.sample(HELDOUT_KINDS, rng.randint(1, 2))
        makers = required + rng.sample(TRAIN_KINDS, rng.randint(2, 3))
        rng.shuffle(makers)
    else:
        raise ValueError(f"unknown suite {suite!r}")
    features = []
    for make in makers:
        feature = make(ctx)
        features.append(feature)
        ctx.features.append(feature)
    held = [f for f, make in zip(features, makers) if make in required]
    extra_source, extra_summary = distractors(ctx, rng.randint(3, 6))

    # The task: one or two steps; a held-out suite's first step is always on a held-out kind.
    task_rng = random.Random(seed * 104729 + 17)
    steps = steps or (1 if task_rng.random() < 0.5 else 2)
    if held:
        first = task_rng.choice(held)
        used = [first] + ([task_rng.choice([f for f in features if f is not first])] if steps == 2 else [])
        if steps == 2 and task_rng.random() < 0.5:
            used.reverse()
    else:
        used = task_rng.sample(features, steps)

    # Withhold one docstring in a quarter of the libraries, from a function the task needs.
    undocumented: list[str] = []
    if rng.random() < 0.25:
        for feature in used:
            mains = [name for name, text in feature.summary.items() if text.startswith(MAIN_FUNCTION_SUMMARIES)]
            stripped = strip_docstring(feature.source, mains[0]) if mains and feature.kind in STRIPPABLE else None
            if stripped is not None:
                feature.source = stripped
                undocumented.append(mains[0])
                break

    blocks = [(f.source, sorted(f.summary)) for f in features] + [(extra_source, sorted(extra_summary))]
    rng.shuffle(blocks)
    summary = dict(extra_summary)
    for feature in features:
        summary.update(feature.summary)
    core = f"def {ctx.mix}(acc, x):\n    return (acc * {a} + x + {b}) % {m}\n"
    error = f'class {ctx.error}(Exception):\n    """Raised for invalid use of {ctx.lib}."""\n'
    tagline = f"{ctx.lib}: integer codes for sequences, texts, grids and records."
    mapping: dict[str, str] = {}
    submodules: list[str] = []
    if rng.random() < 0.35:
        submodules = [names.word(1, 2) for _ in range(rng.randint(2, 3))]
        buckets: dict[str, list] = {sub: [] for sub in submodules}
        for index, block in enumerate(blocks):
            buckets[submodules[index % len(submodules)]].append(block)
        files = {f"{ctx.lib}/_core.py": f"{error}\n\n{core}"}
        topics = ["sequence codes", "text and record codes", "grid and reading codes"]
        for index, sub in enumerate(submodules):
            public = sorted(name for _, block_names in buckets[sub] for name in block_names)
            for name in public:
                mapping[name] = f"{sub}.{name}"
            body = "\n".join(source for source, _ in buckets[sub])
            files[f"{ctx.lib}/{sub}.py"] = (
                f'"""{ctx.lib}.{sub}: {topics[index]}."""\n\nimport dataclasses\nimport enum\n\nfrom ._core import {ctx.error}, {ctx.mix}\n\n__all__ = {public!r}\n{body}'
            )
        imports = ", ".join(submodules)
        files[f"{ctx.lib}/__init__.py"] = (
            f'"""{tagline}\n\nThe API lives in the submodules: {imports}.\n"""\n\nfrom . import {imports}\nfrom ._core import {ctx.error}\n\n'
            f"__all__ = {submodules + [ctx.error]!r}\n"
        )
    else:
        public = sorted(summary)
        for name in public:
            mapping[name] = name
        if rng.random() < 0.5:
            overview = "\n".join(f"  {name}: {summary[name]}" for name in public)
            module_doc = f"{tagline}\n\nOverview:\n{overview}\n"
        else:
            module_doc = f"{tagline}\n"
        body = "\n".join(source for source, _ in blocks)
        files = {f"{ctx.lib}.py": f'"""{module_doc}"""\n\nimport dataclasses\nimport enum\n\n__all__ = {public + [ctx.error]!r}\n\n\n{error}\n\n{core}{body}'}

    goals, references, plans, link = [], [], [], None
    for index, feature in enumerate(used, start=1):
        goal, reference = feature.make_task(task_rng, link)
        goals.append(goal)
        plans.append([list(piece) for piece in getattr(feature.make_task, "plan", [])])
        if isinstance(reference, tuple):
            reference = (qualify(reference[0], mapping), qualify(reference[1], mapping))
        else:
            reference = qualify(reference, mapping)
        references.append(reference)
        link = Link(code=f"r{index}", text=f"the result of step {index}")

    with IMPORT_LOCK:
        module, cleanup = import_library(ctx.lib, files)
        try:
            scope = {"L": module}
            lines = [f"import {ctx.lib} as L"]
            for index, reference in enumerate(references, start=1):
                if isinstance(reference, tuple):
                    exec(reference[0], scope)
                    lines.append(reference[0])
                    reference = reference[1]
                scope[f"r{index}"] = eval(reference, scope)
                lines.append(f"r{index} = {reference}")
            answer = scope[f"r{len(references)}"]
            lines.append(f"answer = r{len(references)}")
            pages = [pydoc.render_doc(module, renderer=pydoc.plaintext)]
            pages += [pydoc.render_doc(getattr(module, sub), renderer=pydoc.plaintext) for sub in submodules]
        finally:
            cleanup()
    extra = "\n".join(f.extra_doc for f in used if f.extra_doc)
    if steps == 1:
        task = f"Using the library, {goals[0]}. Submit the resulting integer."
    else:
        task = f"Step 1: using the library, {goals[0]}.\nStep 2: then {goals[1]}.\nSubmit the integer that step 2 produces."
    prefix = {"train": "t", "heldout": "h", "wide": "w"}[suite]
    return {
        "id": f"{prefix}{seed}", "seed": seed, "suite": suite, "library": ctx.lib, "source": "", "files": files,
        "task": task, "answer": int(answer), "solution": "\n".join(lines),
        "api_reference": "\n".join(pages) + ("\n" + extra + "\n" if extra else ""),
        "kinds": [f.kind for f in used], "steps": steps,
        "relevant": [[mapping[name] for name in sorted(f.summary)] for f in used],
        "summaries": {mapping[name]: text for f in used for name, text in f.summary.items()},
        "probes": [qualify(f.probe, mapping) for f in used],
        "submodules": submodules, "undocumented": [mapping[name] for name in undocumented],
        "helpful_errors": ctx.helpful, "public_names": len(summary),
        "hallucinations": {mapping[name]: plausible_name(name, text) for f in used for name, text in f.summary.items() if not name.isupper()},
        # Per step: (a part of the request, the documented element that meets it, text to find its documentation by).
        "plans": plans,
    }


if __name__ == "__main__":
    instance = make_instance(int(sys.argv[1]) if len(sys.argv) > 1 else 1, sys.argv[2] if len(sys.argv) > 2 else "train")
    for path, content in instance["files"].items():
        print(f"##### {path}\n{content}")
    print("=" * 80)
    print(instance["task"])
    print(instance["solution"], "->", instance["answer"])
    print({key: instance[key] for key in ("kinds", "relevant", "submodules", "undocumented")})
