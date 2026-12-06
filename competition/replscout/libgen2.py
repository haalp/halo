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



def feature_vector(ctx: Context) -> Feature:
    n = ctx.names
    vec, make, scale, code = n.cls(), n.word(), n.word(1, 2), n.word()
    source = f"""
class {vec}:
    \"\"\"A fixed-length vector of integers. Create one with {make}(components).

    Vectors of equal length add with + and subtract with -, component by component; both return a new vector.
    .{scale}(factor) returns a new vector with every component multiplied by factor.
    .{code}() is the integer code of the vector's components, in order.
    \"\"\"

    def __init__(self, components):
        self._c = tuple(int(x) for x in components)

    def _check(self, other):
        if not isinstance(other, {vec}) or len(other._c) != len(self._c):
            raise {ctx.error}("vectors must have equal length")

    def __add__(self, other):
        self._check(other)
        return {vec}(a + b for a, b in zip(self._c, other._c))

    def __sub__(self, other):
        self._check(other)
        return {vec}(a - b for a, b in zip(self._c, other._c))

    def {scale}(self, factor):
        \"\"\"A new vector, every component multiplied by factor.\"\"\"
        return {vec}(a * factor for a in self._c)

    def {code}(self):
        \"\"\"Integer code of the components.\"\"\"
        acc = len(self._c)
        for a in self._c:
            acc = {ctx.mix}(acc, a % 997)
        return acc

    def __repr__(self):
        return "<{vec} %r>" % (self._c,)


def {make}(components):
    \"\"\"Create a {vec} from a sequence of integers.\"\"\"
    return {vec}(components)
"""

    def make_task(rng: random.Random, link: Link | None):
        size = rng.randint(3, 4)
        a, b = [rng.randint(1, 30) for _ in range(size)], [rng.randint(1, 30) for _ in range(size)]
        factor_code, factor_text = bind(link, rng, 2, 6, "a factor")
        minus = rng.random() < 0.5
        scale_first = rng.random() < 0.5
        verb, sign = ("subtract", "-") if minus else ("add", "+")
        if link is None and rng.random() < 0.35:
            goal = f"{verb} the vector {b} {'from' if minus else 'to'} the vector {a}, and report the code of the result"
            expression = f"(L.{make}({a}) {sign} L.{make}({b})).{code}()"
            steps = [(f"{verb} the vector {b} {'from' if minus else 'to'} the vector {a}", f"<vector> {sign} <vector>", "add with +")]
        elif scale_first:
            goal = f"multiply the vector {a} by {factor_text}, then {verb} the vector {b} {'from' if minus else 'to'} it, and report the code of the result"
            expression = f"(L.{make}({a}).{scale}({factor_code}) {sign} L.{make}({b})).{code}()"
            steps = [(f"multiply the vector {a} by {factor_text}", f".{scale}(factor), which returns a new vector", f".{scale}(factor)"), (f"{verb} the vector {b}", f"<vector> {sign} <vector>", "add with +")]
        else:
            goal = f"{verb} the vector {b} {'from' if minus else 'to'} the vector {a}, then multiply the result by {factor_text}, and report the code of the result"
            expression = f"(L.{make}({a}) {sign} L.{make}({b})).{scale}({factor_code}).{code}()"
            steps = [(f"{verb} the vector {b} {'from' if minus else 'to'} the vector {a}", f"<vector> {sign} <vector>", "add with +"), (f"multiply the result by {factor_text}", f".{scale}(factor), which returns a new vector", f".{scale}(factor)")]
        make_task.plan = [("make the two vectors", f"{make}(components)", f"{make}(")] + steps + [("report the code of the result", f".{code}() on the final vector", f".{code}()")]
        return goal, expression

    summary = {make: f"create a {vec} from a sequence of integers", vec: "a fixed-length vector of integers"}
    return Feature("vector", source, summary, make_task)


def feature_meter(ctx: Context) -> Feature:
    n, rng = ctx.names, ctx.rng
    meter, set_mode, feed, read = n.cls(), n.word(), n.word(1, 2), n.word(1, 2)
    modes = [n.word(1, 2) for _ in range(3)]
    rules = [("every reading counts as it is", "x"), ("every reading is capped at 20", "min(x, 20)"), ("every reading counts double", "2 * x")]
    order = list(range(3))
    rng.shuffle(order)
    default = next(i for i in range(3) if order[i] == 0)
    lines = "\n".join(f'      "{modes[i]}" - {rules[order[i]][0]}' for i in range(3))
    branches = "\n".join(f'        {"if" if i == 0 else "elif"} self._mode == "{modes[i]}":\n            x = {rules[order[i]][1]}' for i in range(3))
    source = f"""
class {meter}:
    \"\"\"A meter that takes integer readings. Create it with {meter}().

    .{set_mode}(name) chooses how the readings that follow are counted; it applies to later readings only:
{lines}
    A new meter starts in mode "{modes[default]}".
    .{feed}(value) takes one reading. .{read}() is the integer the meter shows.
    \"\"\"

    def __init__(self):
        self._mode = "{modes[default]}"
        self._acc = 31

    def {set_mode}(self, name):
        \"\"\"Choose how later readings are counted.\"\"\"
        if name not in ({", ".join(repr(m) for m in modes)}):
            raise {ctx.error}("unknown mode %r" % (name,))
        self._mode = name

    def {feed}(self, value):
        \"\"\"Take one integer reading, counted as the current mode says.\"\"\"
        x = int(value)
{branches}
        self._acc = {ctx.mix}(self._acc, x)

    def {read}(self):
        \"\"\"The integer the meter shows.\"\"\"
        return self._acc
"""

    def make_task(task_rng: random.Random, link: Link | None):
        values = int_list(task_rng, 4, 6)
        which = task_rng.choice([i for i in range(3) if order[i] != 0])
        first_code, first_text = bind(link, task_rng, 1, 40, "a first reading")
        if link is None and task_rng.random() < 0.3:
            goal = f"take {first_text} and then the readings {values}, in that order, on a new meter where {rules[0][0]}, and report what the meter shows"
            setup = [f"_m = L.{meter}()", f"_m.{feed}({first_code})"] + [f"_m.{feed}({v})" for v in values]
            make_task.plan = [
                (f"a new meter where {rules[0][0]}", f'{meter}() alone: a new meter is already in mode "{modes[default]}", which is that one', "A new meter starts"),
                ("take the readings in the order given", f".{feed}(value), once per reading", f".{feed}(value)"),
                ("report what the meter shows", f".{read}()", f".{read}()"),
            ]
            return goal, ("\n".join(setup), f"_m.{read}()")
        goal = f"take {first_text} and then the readings {values}, in that order, on a meter set so that {rules[order[which]][0]}, and report what the meter shows"
        setup = [f"_m = L.{meter}()", f'_m.{set_mode}("{modes[which]}")', f"_m.{feed}({first_code})"] + [f"_m.{feed}({v})" for v in values]
        make_task.plan = [
            (f"a meter set so that {rules[order[which]][0]}", f'{meter}(), then .{set_mode}("{modes[which]}") before any reading', f'"{modes[which]}" -'),
            ("take the readings in the order given", f".{feed}(value), once per reading", f".{feed}(value)"),
            ("report what the meter shows", f".{read}()", f".{read}()"),
        ]
        return goal, ("\n".join(setup), f"_m.{read}()")

    return Feature("meter", source, {meter: "a meter that takes integer readings"}, make_task)


def feature_builder(ctx: Context) -> Feature:
    n = ctx.names
    builder, product, start, set_size, set_tag, build, stamp = n.cls(), n.cls(), n.word(), n.word(), n.word(), n.word(1, 2), n.word()
    source = f"""
class {product}:
    \"\"\"A finished label. Made by {builder}.{build}(); it cannot be created directly.

    .{stamp}(values) is the integer stamp of a sequence of integers under this label.
    \"\"\"

    def __init__(self, size, tag, _token=None):
        if _token is not {builder}:
            raise TypeError("a {product} comes from {builder}.{build}()")
        self._size, self._tag = size, tag

    def {stamp}(self, values):
        \"\"\"Integer stamp of a sequence of integers under this label.\"\"\"
        acc = self._size * 7 + sum(ord(ch) for ch in self._tag)
        for x in values:
            acc = {ctx.mix}(acc, x)
        return acc


class {builder}:
    \"\"\"Step-by-step maker of a {product}. Get one from {start}().

    Call .{set_size}(n) and .{set_tag}(text), in either order, then .{build}() to get the {product}.
    The setters return nothing. .{build}() raises until both have been called.
    \"\"\"

    def __init__(self):
        self._size = self._tag = None

    def {set_size}(self, n):
        \"\"\"Set the label's size, a positive integer.\"\"\"
        self._size = int(n)

    def {set_tag}(self, text):
        \"\"\"Set the label's tag, a text.\"\"\"
        self._tag = str(text)

    def {build}(self):
        \"\"\"Return the finished {product}.\"\"\"
        if self._size is None or self._tag is None:
            raise {ctx.error}("set the size and the tag before building")
        return {product}(self._size, self._tag, _token={builder})


def {start}():
    \"\"\"Return a new {builder}.\"\"\"
    return {builder}()
"""

    def make_task(rng: random.Random, link: Link | None):
        values = int_list(rng, 4, 6)
        tag = "".join(rng.choice("abcdefghjkmnpqrstuvwxyz") for _ in range(4))
        size_code, size_text = bind(link, rng, 1, 9, "a size")
        goal = f'make a label with {size_text} and the tag "{tag}", and report the stamp of {values} under that label'
        setup = f'_k = L.{start}()\n_k.{set_size}({size_code})\n_k.{set_tag}("{tag}")\n_label = _k.{build}()'
        make_task.plan = [
            (f'make a label with {size_text} and the tag "{tag}"', f"{start}(), .{set_size}(n), .{set_tag}(text), then .{build}()", f".{set_size}(n)"),
            (f"report the stamp of {values} under that label", f".{stamp}(values) on what .{build}() returned", f".{stamp}(values)"),
        ]
        return goal, (setup, f"_label.{stamp}({values})")

    summary = {start: f"return a new {builder}", builder: f"step-by-step maker of a {product}", product: "a finished label"}
    return Feature("builder", source, summary, make_task)


def feature_relay(ctx: Context) -> Feature:
    n = ctx.names
    pack, shift, unpack, packet = n.word(), n.word(), n.word(), n.cls()
    data, amount = n.pick(DATA_PARAMS), n.pick(["amount", "by", "delta", "steps"])
    source = f"""
class {packet}:
    \"\"\"A packed sequence. Made by {pack}(); changed by {shift}(); turned back into a list by {unpack}().\"\"\"

    def __init__(self, cells):
        self._cells = tuple(cells)

    def __repr__(self):
        return "<{packet} of %d cells>" % len(self._cells)


def {pack}({data}):
    \"\"\"Pack a sequence of integers into a {packet}.\"\"\"
    return {packet}({ctx.mix}(index, int(x)) for index, x in enumerate({data}))


def {shift}(packet, {amount}):
    \"\"\"Return a new {packet} whose cells moved {amount} places to the right, wrapping around. Takes a {packet}, not a list.\"\"\"
    if not isinstance(packet, {packet}):
        raise TypeError("{shift}() takes a {packet} from {pack}()")
    k = {amount} % len(packet._cells) if packet._cells else 0
    return {packet}(packet._cells[-k:] + packet._cells[:-k] if k else packet._cells)


def {unpack}(packet):
    \"\"\"Turn a {packet} back into a list of integers (not the original values: the packed ones).\"\"\"
    if not isinstance(packet, {packet}):
        raise TypeError("{unpack}() takes a {packet}")
    return list(packet._cells)
"""

    def make_task(rng: random.Random, link: Link | None):
        values = int_list(rng, 5, 8)
        k_code, k_text = bind(link, rng, 1, 4, "a number of places")
        position = rng.choice(["first", "last"])
        goal = f"pack {values}, move the packed cells to the right by {k_text}, unpack the result, and report its {position} element"
        index = 0 if position == "first" else -1
        make_task.plan = [
            (f"pack {values}", f"{pack}({data})", f"{pack}("),
            (f"move the packed cells to the right by {k_text}", f"{shift}(<the packet>, {amount})", f"{shift}("),
            ("unpack the result", f"{unpack}(<the shifted packet>), a list", f"{unpack}("),
            (f"report its {position} element", f"index [{index}] of that list", ""),
        ]
        return goal, f"L.{unpack}(L.{shift}(L.{pack}({values}), {k_code}))[{index}]"

    summary = {pack: f"pack a sequence into a {packet}", shift: f"move the cells of a {packet} to the right", unpack: f"turn a {packet} back into a list", packet: "a packed sequence"}
    return Feature("relay", source, summary, make_task)


def feature_pager(ctx: Context) -> Feature:
    n = ctx.names
    fetch, page, items, cursor = n.word(), n.cls(), n.word(1, 2), n.word(1, 2)
    source_name, per = n.pick(["source", "feed", "stream", "origin"]), n.pick(["per_page", "limit", "chunk", "batch"])
    source = f"""
class {page}:
    \"\"\"One page of results from {fetch}().

    .{items} is the list of integers on this page.
    .{cursor} is the cursor of the following page, or None when this is the last page.
    \"\"\"

    def __init__(self, values, following):
        self.{items} = values
        self.{cursor} = following


def {fetch}({source_name}, {cursor}=None, *, {per}=3):
    \"\"\"Return one {page} of the results for a source name (a text).

    Pass no cursor for the first page, then the .{cursor} of each page to get the next one, until it is None.
    {per} is keyword-only: how many integers a page holds (default 3).
    \"\"\"
    seed = sum(ord(ch) for ch in str({source_name}))
    total = 5 + seed % 6
    start = 0 if {cursor} is None else int({cursor})
    if not 0 <= start < total:
        raise {ctx.error}("bad cursor %r" % ({cursor},))
    values = [{ctx.mix}(seed, index) % 500 for index in range(start, min(start + {per}, total))]
    return {page}(values, start + {per} if start + {per} < total else None)
"""

    def make_task(rng: random.Random, link: Link | None):
        name = "".join(rng.choice("abcdefghjkmnpqrstuvwxyz") for _ in range(5))
        per_code, per_text = bind(link, rng, 2, 4, "a page size")
        goal = f'read every page of the results for the source "{name}", with {per_text}, and report the sum of all the integers on all the pages'
        setup = (
            f'_total, _cursor = 0, None\nwhile True:\n    _page = L.{fetch}("{name}", _cursor, {per}={per_code})\n'
            f"    _total += sum(_page.{items})\n    _cursor = _page.{cursor}\n    if _cursor is None:\n        break"
        )
        make_task.plan = [
            (f'read every page of the results for the source "{name}"', f"{fetch}({source_name}, {cursor}) again and again, passing each page's .{cursor}, until it is None", f".{cursor} is"),
            (f"with {per_text}", f"{per}=... (keyword-only)", f"{per} is keyword-only"),
            ("report the sum of all the integers on all the pages", f"add up .{items} of every page", f".{items} is"),
        ]
        return goal, (setup, "_total")

    summary = {fetch: f"return one {page} of the results for a source", page: f"one page of results from {fetch}()"}
    return Feature("pager", source, summary, make_task)


def feature_lookup(ctx: Context) -> Feature:
    n = ctx.names
    table, load, get, missing, default = n.cls(), n.word(), n.word(1, 2), n.cls() + "Missing", n.pick(["default", "fallback", "otherwise", "instead"])
    source = f"""
class {missing}({ctx.error}):
    \"\"\"Raised by {table}.{get}() for a key the table does not hold, when no {default} was given.\"\"\"


class {table}:
    \"\"\"A table from text keys to integer codes. Build it with {load}(pairs).

    .{get}(key) returns the code stored for key and raises {missing} for a key the table does not hold.
    .{get}(key, {default}=n) returns n for such a key instead of raising.
    \"\"\"

    def __init__(self, pairs):
        self._codes = {{str(key): {ctx.mix}(len(str(key)), int(value)) for key, value in pairs}}

    def {get}(self, key, **options):
        \"\"\"The code stored for key; see the class documentation for what happens to an unknown key.\"\"\"
        unknown = set(options) - {{"{default}"}}
        if unknown:
            raise TypeError("{get}() got an unexpected keyword argument %r" % sorted(unknown)[0])
        if key in self._codes:
            return self._codes[key]
        if "{default}" in options:
            return options["{default}"]
        raise {missing}(key)


def {load}(pairs):
    \"\"\"Build a {table} from (key, value) pairs: text keys, integer values.\"\"\"
    return {table}(pairs)
"""

    def make_task(rng: random.Random, link: Link | None):
        keys = rng.sample(WORDS, 4)
        pairs = [(key, rng.randint(1, 90)) for key in keys[:3]]
        asked = [keys[0], keys[3], keys[2]]
        rng.shuffle(asked)
        fallback_code, fallback_text = bind(link, rng, 1, 50, "the number")
        goal = f"build a table from the pairs {pairs}, look up the keys {asked} counting {fallback_text} for any key the table does not hold, and report the sum of the three results"
        make_task.plan = [
            (f"build a table from the pairs {pairs}", f"{load}(pairs)", f"{load}("),
            (f"look up the keys {asked}", f".{get}(key)", f".{get}(key) returns"),
            (f"counting {fallback_text} for any key the table does not hold", f".{get}(key, {default}=n), which returns n instead of raising", f"{default}=n"),
            ("report the sum of the three results", "sum(...)", ""),
        ]
        return goal, (f"_t = L.{load}({pairs})", f"sum(_t.{get}(key, {default}={fallback_code}) for key in {asked})")

    summary = {load: f"build a {table} from (key, value) pairs", table: "a table from text keys to integer codes", missing: f"raised by {table}.{get}() for an unknown key"}
    return Feature("lookup", source, summary, make_task)



def feature_seeded(ctx: Context) -> Feature:
    n = ctx.names
    reseed, draw, state = n.word(), n.word(), n.word(1, 2)
    param = n.pick(["seed", "start", "state", "origin"])
    source = f"""
_position = [1]


def {reseed}({param}):
    \"\"\"Move the library-wide generator to a position (a positive integer). It stays there until moved or drawn from.\"\"\"
    if int({param}) < 1:
        raise {ctx.error}("the position must be positive")
    _position[0] = int({param})


def {draw}(count=1):
    \"\"\"Draw count integers from the library-wide generator and return their sum. Every draw advances the generator.

    What is drawn depends on where the generator stands: call {reseed}() first for a known starting position.
    At import time the generator stands at position 1.
    \"\"\"
    total = 0
    for _ in range(count):
        _position[0] = {ctx.mix}(_position[0], 7) + 1
        total += _position[0] % 1000
    return total


def {state}():
    \"\"\"The generator's current position.\"\"\"
    return _position[0]
"""

    def make_task(rng: random.Random, link: Link | None):
        seed_code, seed_text = bind(link, rng, 1, 90, "the position")
        first, second = rng.randint(1, 4), rng.randint(1, 4)
        twice = rng.random() < 0.5
        if twice:
            goal = f"move the library's generator to {seed_text}, draw {first} integers, then draw {second} more, and report the sum of that second draw only"
            setup = f"L.{reseed}({seed_code})\nL.{draw}({first})"
            expression = f"L.{draw}({second})"
            steps = [(f"draw {first} integers", f"{draw}({first}), which advances the generator; its result is not wanted", "Every draw advances"), (f"then draw {second} more and report the sum of that second draw only", f"{draw}({second})", f"{draw}(")]
        else:
            goal = f"move the library's generator to {seed_text}, draw {first} integers from it, and report their sum"
            setup, expression = f"L.{reseed}({seed_code})", f"L.{draw}({first})"
            steps = [(f"draw {first} integers and report their sum", f"{draw}({first})", "return their sum")]
        make_task.plan = [(f"move the library's generator to {seed_text}", f"{reseed}({param}), as its own statement, before any draw", f"call {reseed}() first")] + steps
        return goal, (setup, expression)

    summary = {reseed: "move the library-wide generator to a position", draw: "draw integers from the library-wide generator", state: "the generator's current position"}
    return Feature("seeded", source, summary, make_task)


def feature_record(ctx: Context) -> Feature:
    n = ctx.names
    record, make, change, code = n.cls(), n.word(), n.word(1, 2), n.word(1, 2)
    fields = [n.word(1, 2) for _ in range(3)]
    source = f"""
class {record}:
    \"\"\"An unchangeable record with three integer fields: {fields[0]}, {fields[1]}, {fields[2]}. Create one with {make}().

    The fields can be read as attributes but not assigned: assigning raises.
    .{change}(**fields) returns a NEW record with the named fields replaced; the record it is called on stays as it was.
    .{code}() is the integer code of the record.
    \"\"\"

    __slots__ = ("_values",)

    def __init__(self, values):
        object.__setattr__(self, "_values", dict(values))

    def __getattr__(self, name):
        values = object.__getattribute__(self, "_values")
        if name in values:
            return values[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        raise {ctx.error}("a {record} cannot be changed in place; use .{change}()")

    def {change}(self, **fields):
        \"\"\"A new record with the named fields replaced.\"\"\"
        unknown = set(fields) - set(self._values)
        if unknown:
            raise TypeError("unknown field %r" % sorted(unknown)[0])
        return {record}({{**self._values, **{{key: int(value) for key, value in fields.items()}}}})

    def {code}(self):
        \"\"\"Integer code of the record.\"\"\"
        acc = 17
        for key in ({fields[0]!r}, {fields[1]!r}, {fields[2]!r}):
            acc = {ctx.mix}(acc, self._values[key])
        return acc


def {make}({fields[0]}, {fields[1]}, {fields[2]}):
    \"\"\"Create a {record} from its three integer fields, in this order.\"\"\"
    return {record}({{{fields[0]!r}: int({fields[0]}), {fields[1]!r}: int({fields[1]}), {fields[2]!r}: int({fields[2]})}})
"""

    def make_task(rng: random.Random, link: Link | None):
        values = [rng.randint(1, 60) for _ in range(3)]
        which = rng.randrange(3)
        new_code, new_text = bind(link, rng, 1, 80, "the value")
        original = link is None and rng.random() < 0.3
        described = ", ".join(f"{name} {value}" for name, value in zip(fields, values))
        if original:
            other = rng.randrange(3)
            goal = f"make a record with {described}, make a second record from it in which {fields[which]} is {new_text}, and report the code of the first record plus the {fields[other]} of the second"
            setup = f"_a = L.{make}({values[0]}, {values[1]}, {values[2]})\n_b = _a.{change}({fields[which]}={new_code})"
            expression = f"_a.{code}() + _b.{fields[other]}"
            last = (f"report the code of the first record plus the {fields[other]} of the second", f".{code}() on the first, the attribute .{fields[other]} of the second", "read as attributes")
        else:
            goal = f"make a record with {described}, change its {fields[which]} to {new_text}, and report the code of the changed record"
            setup = f"_a = L.{make}({values[0]}, {values[1]}, {values[2]})\n_b = _a.{change}({fields[which]}={new_code})"
            expression = f"_b.{code}()"
            last = ("report the code of the changed record", f".{code}() on what .{change}() returned, not on the first record", f".{code}() is")
        make_task.plan = [
            (f"make a record with {described}", f"{make}({fields[0]}, {fields[1]}, {fields[2]})", f"{make}("),
            (f"{fields[which]} becomes {new_text}", f".{change}({fields[which]}=...), which returns a new record", "returns a NEW record"),
            last,
        ]
        return goal, (setup, expression)

    return Feature("record", source, {make: f"create a {record} from its three integer fields", record: "an unchangeable record with three integer fields"}, make_task)


def feature_stack(ctx: Context) -> Feature:
    n = ctx.names
    stack, push, pop, peek = n.cls(), n.word(1, 2), n.word(1, 2), n.word(1, 2)
    source = f"""
class {stack}:
    \"\"\"A pile of integers. Create it with {stack}().

    .{push}(value) puts a value on top and returns nothing.
    .{pop}() removes the top value and returns its code; an empty pile raises.
    .{peek}() returns the code of the whole pile, bottom to top, without changing it.
    \"\"\"

    def __init__(self):
        self._items = []

    def {push}(self, value):
        \"\"\"Put an integer on top.\"\"\"
        self._items.append(int(value))

    def {pop}(self):
        \"\"\"Remove the top value and return its code.\"\"\"
        if not self._items:
            raise {ctx.error}("the pile is empty")
        return {ctx.mix}(len(self._items), self._items.pop())

    def {peek}(self):
        \"\"\"Code of the whole pile, bottom to top.\"\"\"
        acc = 29
        for value in self._items:
            acc = {ctx.mix}(acc, value)
        return acc
"""

    def make_task(rng: random.Random, link: Link | None):
        values = int_list(rng, 3, 5)
        last_code, last_text = bind(link, rng, 1, 60, "the value")
        removed = rng.randint(1, 2)
        whole = rng.random() < 0.5
        if whole:
            goal = f"put the values {values} and then {last_text} on a new pile, in that order, remove the top {removed}, and report the code of the pile that is left"
            setup = [f"_p = L.{stack}()"] + [f"_p.{push}({v})" for v in values] + [f"_p.{push}({last_code})"] + [f"_p.{pop}()"] * removed
            expression = f"_p.{peek}()"
            tail = [(f"remove the top {removed}", f".{pop}(), {removed} time(s); what it returns is not wanted here", f".{pop}() removes"), ("report the code of the pile that is left", f".{peek}()", f".{peek}() returns")]
        else:
            goal = f"put the values {values} and then {last_text} on a new pile, in that order, remove the top {removed} values one at a time, and report the code returned by the last removal"
            setup = [f"_p = L.{stack}()"] + [f"_p.{push}({v})" for v in values] + [f"_p.{push}({last_code})"] + [f"_p.{pop}()"] * (removed - 1)
            expression = f"_p.{pop}()"
            tail = [(f"remove the top {removed} values one at a time and report the code returned by the last removal", f".{pop}() {removed} time(s), keeping the last return value", f".{pop}() removes")]
        make_task.plan = [("put the values on a new pile, in that order", f"{stack}(), then .{push}(value) once per value", f".{push}(value)")] + tail
        return goal, ("\n".join(setup), expression)

    return Feature("stack", source, {stack: "a pile of integers"}, make_task)



TRAIN_KINDS = [feature_reducer, feature_window, feature_session, feature_units, feature_token, feature_registry, feature_ledger, feature_grid, feature_selector]
# Four more kinds for training rows only (the `wide` suite). The `train` and `heldout` suites keep drawing from
# TRAIN_KINDS, so the libraries of their seeds, and every number measured on them, stay what they were.
WIDE_KINDS = TRAIN_KINDS + [feature_batches, feature_options, feature_subclass, feature_scope]
# Six further kinds, also for training rows only (the `broad` suite).
BROAD_KINDS = WIDE_KINDS + [feature_vector, feature_meter, feature_builder, feature_relay, feature_pager, feature_lookup, feature_seeded, feature_record, feature_stack]
HELDOUT_KINDS = [feature_quantity, feature_chain, feature_configure]
# ---------------------------------------------------------------------------------------------------------
# Kinds of the final test (`final` suite). Written after the training kinds were fixed and never used for
# training rows or for choosing what to train on.

def feature_style(ctx: Context) -> Feature:
    n, rng = ctx.names, ctx.rng
    style, render = n.cls(), n.word()
    members = [n.word(1, 2).upper() for _ in range(3)]
    rules = [("in the order given", "list(values)"), ("in reversed order", "list(values)[::-1]"), ("in ascending order", "sorted(values)")]
    order = list(range(3))
    rng.shuffle(order)
    lines = "\n".join(f"      {members[i]}: the values are taken {rules[order[i]][0]}" for i in range(3))
    branches = "\n".join(f"    {'if' if i == 0 else 'elif'} style is {style}.{members[i]}:\n        seq = {rules[order[i]][1]}" for i in range(3))
    body = "\n".join(f"    {members[i]} = {i + 1}" for i in range(3))
    source = f"""
class {style}(enum.Enum):
    \"\"\"How {render}() takes its values.

{lines}
    \"\"\"

{body}


def {render}(values, style):
    \"\"\"Integer code of a sequence of integers. style must be a member of {style}; a text is not accepted.\"\"\"
    if not isinstance(style, {style}):
        raise TypeError("style must be a {style} member, not %s" % type(style).__name__)
{branches}
    acc = 3
    for x in seq:
        acc = {ctx.mix}(acc, x)
    return acc
"""

    def make_task(task_rng: random.Random, link: Link | None):
        values = int_list(task_rng, 4, 6)
        which = task_rng.randrange(3)
        first_code, first_text = bind(link, task_rng, 1, 60, "a leading value")
        goal = f"compute the code of the sequence made of {first_text} followed by {values}, with the values taken {rules[order[which]][0]}"
        make_task.plan = [(goal, f"{render}(values, {style}.{members[which]})", f"{members[which]}:")]
        return goal, f"L.{render}([{first_code}] + {values}, L.{style}.{members[which]})"

    return Feature("style", source, {render: "integer code of a sequence of integers", style: f"how {render}() takes its values"}, make_task)


def feature_span(ctx: Context) -> Feature:
    n = ctx.names
    span, parse, join, width, code = n.cls(), n.word(), n.word(1, 2), n.word(1, 2), n.word(1, 2)
    source = f"""
class {span}:
    \"\"\"A closed range of integers. Create one from a text with {span}.{parse}("low..high").

    .{join}(other) returns the smallest {span} that covers both.
    .{width} (an attribute, not a method) is how many integers the range holds.
    .{code} (an attribute, not a method) is the integer code of the range.
    \"\"\"

    def __init__(self, low, high, _token=None):
        if _token is not {span}:
            raise TypeError('create a {span} with {span}.{parse}("low..high")')
        self._low, self._high = low, high

    @classmethod
    def {parse}(cls, text):
        \"\"\"Create a {span} from a text such as "3..9".\"\"\"
        low, _, high = str(text).partition("..")
        low, high = int(low), int(high)
        if low > high:
            raise {ctx.error}("low is above high in %r" % (text,))
        return cls(low, high, _token={span})

    def {join}(self, other):
        \"\"\"The smallest {span} covering this one and other.\"\"\"
        return {span}(min(self._low, other._low), max(self._high, other._high), _token={span})

    @property
    def {width}(self):
        \"\"\"How many integers the range holds.\"\"\"
        return self._high - self._low + 1

    @property
    def {code}(self):
        \"\"\"Integer code of the range.\"\"\"
        return {ctx.mix}({ctx.mix}(11, self._low), self._high)
"""

    def make_task(rng: random.Random, link: Link | None):
        a_low, b_low = rng.randint(1, 30), rng.randint(40, 70)
        a_high, b_high = a_low + rng.randint(2, 9), b_low + rng.randint(2, 9)
        extra_code, extra_text = bind(link, rng, 1, 20, "the number")
        wanted = rng.choice(["width", "code"])
        if wanted == "width":
            goal = f'take the ranges "{a_low}..{a_high}" and "{b_low}..{b_high}", find the smallest range covering both, and report how many integers it holds plus {extra_text}'
            expression = f'L.{span}.{parse}("{a_low}..{a_high}").{join}(L.{span}.{parse}("{b_low}..{b_high}")).{width} + {extra_code}'
        else:
            goal = f'take the ranges "{a_low}..{a_high}" and "{b_low}..{b_high}", find the smallest range covering both, and report its code plus {extra_text}'
            expression = f'L.{span}.{parse}("{a_low}..{a_high}").{join}(L.{span}.{parse}("{b_low}..{b_high}")).{code} + {extra_code}'
        make_task.plan = [(goal, f"{span}.{parse}(text), .{join}(other), then the attribute", f".{join}(other)")]
        return goal, expression

    return Feature("span", source, {span: "a closed range of integers"}, make_task)


def feature_hub(ctx: Context) -> Feature:
    n = ctx.names
    hub, on, emit, digest = n.cls(), n.word(1, 2), n.word(), n.word()
    source = f"""
class {hub}:
    \"\"\"Calls the handlers registered for a topic. Create it with {hub}().

    .{on}(topic, handler) registers handler, a function of one integer that returns an integer, for a topic (a text).
    .{emit}(topic, value) calls every handler registered for the topic with value; a topic without handlers raises.
    .{digest}() is the integer code of everything the handlers have returned so far, in order.
    \"\"\"

    def __init__(self):
        self._handlers, self._acc = {{}}, 5

    def {on}(self, topic, handler):
        \"\"\"Register a handler (a function of one integer) for a topic.\"\"\"
        if not callable(handler):
            raise TypeError("handler must be callable")
        self._handlers.setdefault(str(topic), []).append(handler)

    def {emit}(self, topic, value):
        \"\"\"Call the topic's handlers with value. Returns nothing.\"\"\"
        if topic not in self._handlers:
            raise {ctx.error}("no handler for topic %r" % (topic,))
        for handler in self._handlers[topic]:
            self._acc = {ctx.mix}(self._acc, int(handler(value)))

    def {digest}(self):
        \"\"\"Integer code of what the handlers returned so far.\"\"\"
        return self._acc
"""

    def make_task(rng: random.Random, link: Link | None):
        values = int_list(rng, 3, 5)
        topic = rng.choice(WORDS)
        k_code, k_text = bind(link, rng, 2, 9, "the number")
        times = rng.random() < 0.5
        what = f"returns its argument multiplied by {k_text}" if times else f"returns its argument plus {k_text}"
        op = "*" if times else "+"
        goal = f'on a new hub, register for the topic "{topic}" a handler that {what}, send the values {values} to that topic one at a time, in that order, and report the hub\'s code of what the handlers returned'
        setup = f'_h = L.{hub}()\n_h.{on}("{topic}", lambda x: x {op} {k_code})\n' + "\n".join(f'_h.{emit}("{topic}", {v})' for v in values)
        make_task.plan = [(goal, f"{hub}(), .{on}(topic, handler), .{emit}(topic, value) per value, .{digest}()", f".{on}(topic, handler)")]
        return goal, (setup, f"_h.{digest}()")

    return Feature("hub", source, {hub: "calls the handlers registered for a topic"}, make_task)


def feature_tree(ctx: Context) -> Feature:
    n, rng = ctx.names, ctx.rng
    node, root, child, names, weight = n.cls(), n.word(), n.word(1, 2), n.word(1, 2), n.word(1, 2)
    labels = rng.sample(WORDS, 6)
    tree = {labels[0]: {labels[2]: {}, labels[3]: {}}, labels[1]: {labels[4]: {}, labels[5]: {}}}
    source = f"""
_TREE = {tree!r}


class {node}:
    \"\"\"A node of the library's built-in tree. Get the top node from {root}().

    .{names}() lists the names of the nodes directly below this one, sorted.
    .{child}(name) returns the node of that name directly below this one; it goes one level down only.
    .{weight}(bonus=0) is the node's integer weight, which depends on the whole path from the top.
    \"\"\"

    def __init__(self, below, path):
        self._below, self._path = below, path

    def {names}(self):
        \"\"\"Sorted names of the nodes directly below.\"\"\"
        return sorted(self._below)

    def {child}(self, name):
        \"\"\"The node called name, one level down.\"\"\"
        if name not in self._below:
            raise {ctx.error}("no node %r below %r" % (name, "/".join(self._path) or "<top>"))
        return {node}(self._below[name], self._path + (name,))

    def {weight}(self, bonus=0):
        \"\"\"Integer weight of this node; bonus is added to the result.\"\"\"
        acc = 13
        for part in self._path:
            acc = {ctx.mix}(acc, sum(ord(ch) for ch in part))
        return acc + bonus


def {root}():
    \"\"\"Return the top {node} of the built-in tree.\"\"\"
    return {node}(_TREE, ())
"""

    def make_task(task_rng: random.Random, link: Link | None):
        top = task_rng.choice(labels[:2])
        leaf = task_rng.choice(sorted(tree[top]))
        bonus_code, bonus_text = bind(link, task_rng, 1, 30, "a bonus")
        goal = f'in the library\'s built-in tree, go from the top node to the node "{top}" and from there to the node "{leaf}" below it, and report that node\'s weight with {bonus_text}'
        make_task.plan = [(goal, f'{root}().{child}("{top}").{child}("{leaf}").{weight}(bonus)', f".{child}(name)")]
        return goal, f'L.{root}().{child}("{top}").{child}("{leaf}").{weight}({bonus_code})'

    return Feature("tree", source, {root: f"return the top {node} of the built-in tree", node: "a node of the library's built-in tree"}, make_task)


FINAL_KINDS = [feature_style, feature_span, feature_hub, feature_tree]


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
    rng = random.Random(seed * 7919 + {"train": 101, "heldout": 211, "wide": 307, "broad": 401, "final": 503}[suite])
    names = Names(rng)
    ctx = Context(rng, names, lib=names.word(2, 3), error=names.cls() + "Error", mix="_" + names.word(1, 2), helpful=rng.random() < 0.7)
    a, b, m = rng.randrange(3, 99, 2), rng.randrange(1, 999), rng.choice(PRIMES)
    if suite == "train":
        makers = rng.sample(TRAIN_KINDS, rng.randint(3, 5))
        required: list = []
    elif suite in ("wide", "broad"):
        makers = rng.sample(WIDE_KINDS if suite == "wide" else BROAD_KINDS, rng.randint(3, 5))
        required = []
    elif suite in ("heldout", "final"):
        required = rng.sample(HELDOUT_KINDS if suite == "heldout" else FINAL_KINDS, rng.randint(1, 2))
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
    prefix = {"train": "t", "heldout": "h", "wide": "w", "broad": "b", "final": "f"}[suite]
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
