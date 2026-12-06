"""Tasks on real third-party packages (pinned in realpkg_requirements.txt), installed in the sandbox image.

Nothing here is generated or renamed: the model meets the package as published. The reference solution of a
task is run inside the image to get its answer (see build_real.py), so every answer is what the pinned
version really returns. No task of this file and no package of it is ever used for training rows.
"""

from __future__ import annotations

import random

WORDS = ["harbor", "lantern", "meadow", "quartz", "saffron", "thimble", "walnut", "zephyr", "orchid", "pebble", "ribbon", "cobalt"]
IMAGE = "replscout-real:1"


def _ints(rng, low, high, a=1, b=60):
    return [rng.randint(a, b) for _ in range(rng.randint(low, high))]


# Each template: rng -> (import name, goal, setup code, integer expression).

def sqids_roundtrip(rng):
    xs, n = _ints(rng, 3, 4, 1, 900), rng.randint(8, 14)
    return "sqids", f"encode the numbers {xs} into one id with a minimum id length of {n}, and report the sum of the character codes (ord) of that id", f"_s = sqids.Sqids(min_length={n})", f"sum(ord(c) for c in _s.encode({xs}))"


def sqids_alphabet(rng):
    xs = _ints(rng, 2, 3, 1, 500)
    alphabet = "".join(rng.sample("abcdefghijkmnpqrstuvwxyz23456789", 20))
    return "sqids", f'encode the numbers {xs} into one id using the custom alphabet "{alphabet}", and report the sum of the character codes (ord) of that id', f'_s = sqids.Sqids(alphabet="{alphabet}")', f"sum(ord(c) for c in _s.encode({xs}))"


def sqids_decode(rng):
    xs = _ints(rng, 3, 5, 1, 900)
    import sqids
    token = sqids.Sqids().encode(xs)
    return "sqids", f'decode the id "{token}" (made with the default settings) back into its numbers and report the sum of the squares of those numbers', "_s = sqids.Sqids()", f'sum(x * x for x in _s.decode("{token}"))'


def portion_union(rng):
    a, b = rng.randint(1, 20), rng.randint(30, 50)
    c, d = rng.randint(a + 2, b + 5), rng.randint(60, 90)
    e = rng.randint(100, 120)
    return "portion", f"take the union of the closed intervals [{a}, {b}], [{c}, {d}] and [{e}, {e + 7}], and report how many separate (atomic) intervals the union consists of multiplied by 1000, plus the upper bound of its first atomic interval", f"_u = portion.closed({a}, {b}) | portion.closed({c}, {d}) | portion.closed({e}, {e + 7})", "len(_u) * 1000 + _u[0].upper"


def portion_complement(rng):
    a, b, c, d = sorted(rng.sample(range(1, 200), 4))
    return "portion", f"within the closed interval [0, 200], remove the open intervals ({a}, {b}) and ({c}, {d}), and report how many atomic intervals remain multiplied by 1000, plus the lower bound of the last remaining atomic interval", f"_r = portion.closed(0, 200) - portion.open({a}, {b}) - portion.open({c}, {d})", "len(_r) * 1000 + _r[-1].lower"


def portion_contains(rng):
    xs = _ints(rng, 8, 12, 1, 100)
    a, b, c, d = sorted(rng.sample(range(1, 100), 4))
    return "portion", f"count how many of the numbers {xs} lie in the half-open interval [{a}, {b}) or in the half-open interval ({c}, {d}]", f"_i = portion.closedopen({a}, {b}) | portion.openclosed({c}, {d})", f"sum(1 for x in {xs} if x in _i)"


def bidict_inverse(rng):
    keys = rng.sample(WORDS, 5)
    vals = rng.sample(range(10, 99), 5)
    pairs = dict(zip(keys, vals))
    new = rng.choice([v for v in range(10, 99) if v not in vals])
    return "bidict", f"make a bidirectional mapping from {pairs}, then set the key \"{keys[0]}\" to the value {new}, and report the sum of the lengths of the keys that the inverse mapping gives for the values {new} and {vals[2]}", f'_b = bidict.bidict({pairs})\n_b["{keys[0]}"] = {new}', f"len(_b.inverse[{new}]) + len(_b.inverse[{vals[2]}])"


def bidict_forceput(rng):
    keys = rng.sample(WORDS, 4)
    vals = rng.sample(range(10, 99), 4)
    pairs = dict(zip(keys, vals))
    return "bidict", f'make a bidirectional mapping from {pairs}, then associate the key "{keys[0]}" with the value {vals[1]} even though that value is already taken (overwriting whatever conflicts), and report the number of items left in the mapping multiplied by 100, plus the sum of its values', f'_b = bidict.bidict({pairs})\n_b.forceput("{keys[0]}", {vals[1]})', "len(_b) * 100 + sum(_b.values())"


def textdistance_lev(rng):
    a, b = rng.sample(WORDS, 2)
    c, d = rng.sample(WORDS, 2)
    return "textdistance", f'compute the Damerau-Levenshtein distance between "{a}" and "{b}", multiply it by 100, and add the Hamming distance between "{c}" and "{d}"', "", f'textdistance.damerau_levenshtein("{a}", "{b}") * 100 + textdistance.hamming("{c}", "{d}")'


def textdistance_jaro(rng):
    a, b = rng.sample(WORDS, 2)
    return "textdistance", f'compute the Jaro-Winkler similarity between "{a}" and "{b}", multiply it by 10000 and round to the nearest integer', "", f'round(textdistance.jaro_winkler("{a}", "{b}") * 10000)'


def textdistance_lcs(rng):
    a, b = rng.sample(WORDS, 2)
    c, d = rng.sample(WORDS, 2)
    return "textdistance", f'report the length of the longest common subsequence of "{a}" and "{b}" multiplied by 10, plus the length of the longest common substring of "{c}{a}" and "{d}{a}"', "", f'len(textdistance.lcsseq("{a}", "{b}")) * 10 + len(textdistance.lcsstr("{c}{a}", "{d}{a}"))'


def croniter_next(rng):
    minute, hour = rng.choice([0, 15, 30, 45]), rng.randint(0, 23)
    dow = rng.choice(["mon", "tue", "wed", "thu", "fri", "sat", "sun"])
    day, month = rng.randint(1, 28), rng.randint(1, 12)
    k = rng.randint(2, 5)
    return "croniter", f'for the cron expression "{minute} {hour} * * {dow}", starting from {2025}-{month:02d}-{day:02d} 00:00 (no time zone), find the {k}th matching time after the start and report its day of the month multiplied by 100, plus its month', f'import datetime\n_it = croniter.croniter("{minute} {hour} * * {dow}", datetime.datetime(2025, {month}, {day}))\nfor _ in range({k}):\n    _t = _it.get_next(datetime.datetime)', "_t.day * 100 + _t.month"


def croniter_count(rng):
    step = rng.choice([7, 11, 13, 17, 25])
    h1 = rng.randint(1, 10)
    h2 = h1 + rng.randint(3, 9)
    return "croniter", f'count how many times the cron expression "*/{step} {h1}-{h2} * * *" matches from 2025-03-10 00:00 up to and including 2025-03-12 00:00 (no time zone; the start itself does not count)', f'import datetime\n_n = sum(1 for _ in croniter.croniter_range(datetime.datetime(2025, 3, 10, 0, 1), datetime.datetime(2025, 3, 12), "*/{step} {h1}-{h2} * * *"))', "_n"


def croniter_prev(rng):
    dom = rng.choice([1, 5, 13, 20, 28])
    month, day = rng.randint(2, 12), rng.randint(1, 28)
    return "croniter", f'for the cron expression "30 6 {dom} * *", find the most recent matching time strictly before 2025-{month:02d}-{day:02d} 00:00 (no time zone) and report its month multiplied by 100, plus its ISO weekday number (Monday is 1)', f'import datetime\n_t = croniter.croniter("30 6 {dom} * *", datetime.datetime(2025, {month}, {day})).get_prev(datetime.datetime)', "_t.month * 100 + _t.isoweekday()"


def orderedset_ops(rng):
    xs, ys = _ints(rng, 7, 10, 1, 20), _ints(rng, 5, 8, 1, 20)
    k = rng.randint(0, 2)
    return "ordered_set", f"make an ordered set from {xs} (keeping first occurrences, in order), remove from it every value that occurs in {ys}, keeping the order, and report the element at position {k} of the result multiplied by 100, plus the size of the result", f"_o = ordered_set.OrderedSet({xs}) - ordered_set.OrderedSet({ys})", f"(_o[{k}] if len(_o) > {k} else 0) * 100 + len(_o)"


def orderedset_index(rng):
    ws = [rng.choice(WORDS) for _ in range(rng.randint(8, 12))]
    target = ws[-1]
    return "ordered_set", f'make an ordered set from the words {ws} (first occurrences, in order) and report the position (index) of "{target}" in it multiplied by 10, plus the number of distinct words', f"_o = ordered_set.OrderedSet({ws})", f'_o.index("{target}") * 10 + len(_o)'


def multiset_ops(rng):
    xs, ys = _ints(rng, 8, 12, 1, 6), _ints(rng, 6, 10, 1, 6)
    return "multiset", f"treat {xs} and {ys} as multisets (bags) and report the size, counting repeats, of their intersection multiplied by 100, plus the size, counting repeats, of their union (where the union takes the larger multiplicity of each element)", f"_a, _b = multiset.Multiset({xs}), multiset.Multiset({ys})", "len(_a & _b) * 100 + len(_a | _b)"


def multiset_diff(rng):
    xs, ys = _ints(rng, 9, 13, 1, 5), _ints(rng, 4, 7, 1, 5)
    v = rng.randint(1, 5)
    return "multiset", f"treat {xs} and {ys} as multisets (bags), subtract the second from the first (multiplicities do not go below zero), and report the multiplicity of {v} in the result multiplied by 100, plus the number of distinct elements left", f"_d = multiset.Multiset({xs}) - multiset.Multiset({ys})", f"_d[{v}] * 100 + len(_d.distinct_elements())"


def natsort_order(rng):
    names = [f"{rng.choice(['img', 'file', 'run'])}{rng.randint(1, 120)}.{rng.choice(['png', 'txt'])}" for _ in range(rng.randint(6, 9))]
    k = rng.randint(1, 3)
    return "natsort", f"sort the file names {names} in natural order (so that numbers inside the names compare as numbers) and report the number contained in the name at position {k} (counting from 0) of the sorted list", f"_n = natsort.natsorted({names})", f'int("".join(ch for ch in _n[{k}] if ch.isdigit()))'


def natsort_version(rng):
    vs = list({f"{rng.randint(1, 3)}.{rng.randint(0, 12)}.{rng.randint(0, 20)}" for _ in range(8)})
    return "natsort", f"sort the version strings {vs} in natural order and report, for the last one of the sorted list, its three numbers combined as major*10000 + minor*100 + patch", f"_v = natsort.natsorted({vs})[-1].split('.')", "int(_v[0]) * 10000 + int(_v[1]) * 100 + int(_v[2])"


def inflect_words(rng):
    n = rng.randint(1001, 99999)
    return "inflect", f"spell the number {n} out in English words and report the number of characters of that text (including spaces, commas and hyphens)", "_p = inflect.engine()", f"len(_p.number_to_words({n}))"


def inflect_plural(rng):
    nouns = rng.sample(["goose", "matrix", "criterion", "wolf", "ox", "analysis", "cactus", "mouse", "datum", "leaf", "child", "person"], 5)
    return "inflect", f"form the plural of each of the nouns {nouns} and report the total number of letters of the five plurals", "_p = inflect.engine()", f"sum(len(_p.plural(w)) for w in {nouns})"


def inflect_ordinal(rng):
    n = rng.randint(21, 999)
    return "inflect", f"write {n} as an ordinal in English words (like 'twenty-first') and report the number of characters of that text", "_p = inflect.engine()", f"len(_p.number_to_words(_p.ordinal({n})))"


def intervaltree_overlap(rng):
    spans = []
    for _ in range(rng.randint(6, 9)):
        a = rng.randint(0, 80)
        spans.append((a, a + rng.randint(3, 25)))
    p, q = sorted(rng.sample(range(5, 95), 2))
    q += 1
    return "intervaltree", f"put the half-open intervals {spans} into an interval tree and report how many of them overlap the range [{p}, {q}) multiplied by 100, plus how many of them contain the point {p}", f"_t = intervaltree.IntervalTree.from_tuples({spans})", f"len(_t.overlap({p}, {q})) * 100 + len(_t.at({p}))"


def intervaltree_merge(rng):
    spans = []
    for _ in range(rng.randint(6, 9)):
        a = rng.randint(0, 90)
        spans.append((a, a + rng.randint(3, 15)))
    return "intervaltree", f"put the half-open intervals {spans} into an interval tree, merge all overlapping intervals, and report the number of intervals left multiplied by 1000, plus the total length they cover", f"_t = intervaltree.IntervalTree.from_tuples({spans})\n_t.merge_overlaps()", "len(_t) * 1000 + sum(i.end - i.begin for i in _t)"


def parse_extract(rng):
    w, a, b = rng.choice(WORDS), rng.randint(10, 999), rng.randint(10, 999)
    line = f"item {w} costs {a} units, stock {b}"
    return "parse", f'from the text "{line}", which follows the pattern "item <word> costs <integer> units, stock <integer>", extract the two integers with a format-string style pattern (not a regular expression) and report their product modulo 100003', f'_r = parse.parse("item {{name}} costs {{price:d}} units, stock {{stock:d}}", "{line}")', '_r["price"] * _r["stock"] % 100003'


def parse_findall(rng):
    pairs = [(rng.choice("abcdef"), rng.randint(1, 99)) for _ in range(rng.randint(4, 6))]
    text = "; ".join(f"{k}={v}" for k, v in pairs)
    return "parse", f'in the text "{text}", find every occurrence of the pattern "<letter>=<integer>" with a format-string style pattern (not a regular expression) and report the sum of the integers whose letter is "a", "b" or "c", plus 1000 times the number of occurrences found', f'_f = list(parse.findall("{{k:l}}={{v:d}}", "{text}"))', '1000 * len(_f) + sum(r["v"] for r in _f if r["k"] in "abc")'


def glom_path(rng):
    data = {"store": {"shelves": [{"id": i, "box": {"count": rng.randint(1, 50), "tag": rng.choice(WORDS)}} for i in range(rng.randint(3, 5))]}}
    return "glom", f"given the nested data {data}, use a declarative path specification (not manual loops) to collect the 'count' of the 'box' of every shelf, and report the sum of the counts multiplied by 10, plus the number of shelves", f"_c = glom.glom({data}, ('store.shelves', ['box.count']))", "sum(_c) * 10 + len(_c)"


def glom_default(rng):
    rows = [{"name": rng.choice(WORDS), **({"meta": {"score": rng.randint(1, 90)}} if rng.random() < 0.6 else {})} for _ in range(rng.randint(5, 7))]
    d = rng.randint(1, 9)
    return "glom", f"given the list {rows}, read 'meta.score' of every row with a declarative path specification, using {d} for rows where that path is missing, and report the sum", f"_c = glom.glom({rows}, [glom.Coalesce('meta.score', default={d})])", "sum(_c)"


def pyrsistent_evolve(rng):
    xs = _ints(rng, 5, 8)
    i, v = rng.randrange(len(xs)), rng.randint(100, 200)
    return "pyrsistent", f"make a persistent (immutable) vector from {xs}, make from it a second vector in which position {i} holds {v} and to which {v + 1} has been appended, and report the sum of the first vector multiplied by 1000, plus the sum of the second", f"_a = pyrsistent.pvector({xs})\n_b = _a.set({i}, {v}).append({v + 1})", "sum(_a) * 1000 + sum(_b)"


def pyrsistent_map(rng):
    keys = rng.sample(WORDS, 4)
    data = {k: rng.randint(1, 50) for k in keys}
    return "pyrsistent", f'make a persistent (immutable) map from {data}, make from it a second map without the key "{keys[0]}" and with the key "extra" set to 7, and report the size of the first map multiplied by 1000, plus the sum of the values of the second', f'_a = pyrsistent.pmap({data})\n_b = _a.remove("{keys[0]}").set("extra", 7)', "len(_a) * 1000 + sum(_b.values())"


def boltons_chunk(rng):
    xs, k = _ints(rng, 9, 14), rng.randint(3, 5)
    return "boltons", f"split {xs} into consecutive chunks of {k} elements (the last chunk may be shorter) with the package's iteration utilities, and report the number of chunks multiplied by 1000, plus the largest chunk sum", f"import boltons.iterutils\n_c = boltons.iterutils.chunked({xs}, {k})", "len(_c) * 1000 + max(sum(c) for c in _c)"


def boltons_window(rng):
    xs, k = _ints(rng, 8, 12), rng.randint(2, 4)
    return "boltons", f"slide a window of {k} consecutive elements over {xs} with the package's iteration utilities and report how many windows are strictly increasing multiplied by 100, plus the number of windows", f"import boltons.iterutils\n_w = boltons.iterutils.windowed({xs}, {k})", "sum(1 for w in _w if all(a < b for a, b in zip(w, w[1:]))) * 100 + len(_w)"


def bigtree_depth(rng):
    names = rng.sample(WORDS, 8)
    paths, used = [], 0
    for _ in range(rng.randint(2, 4)):
        length = rng.randint(1, 3)
        chain = names[used:used + length]
        used += length
        if not chain:
            break
        paths.extend("root/" + "/".join(chain[:k]) for k in range(1, len(chain) + 1))
    rng.shuffle(paths)
    return "bigtree", f"build a tree from the path strings {paths} and report the maximum depth of the tree (the root has depth 1) multiplied by 100, plus the number of leaves", f"_r = bigtree.list_to_tree({paths})", "_r.max_depth * 100 + len(list(_r.leaves))"


def bigtree_find(rng):
    names = rng.sample(WORDS, 6)
    paths = [f"top/{names[0]}/{names[1]}", f"top/{names[0]}/{names[2]}", f"top/{names[3]}/{names[4]}/{names[5]}"]
    target = rng.choice([names[1], names[2], names[5], names[4]])
    return "bigtree", f'build a tree from the path strings {paths}, find the node named "{target}", and report its depth (the root has depth 1) multiplied by 100, plus the number of its siblings', f'_r = bigtree.list_to_tree({paths})\n_n = bigtree.find_name(_r, "{target}")', "_n.depth * 100 + len(list(_n.siblings))"


def whenever_add(rng):
    month, day, hour = rng.randint(1, 12), rng.randint(1, 28), rng.randint(0, 23)
    months, hours = rng.randint(1, 9), rng.randint(5, 40)
    return "whenever", f"take the date and time 2025-{month:02d}-{day:02d} {hour:02d}:00 in the time zone Europe/Istanbul, add {months} calendar months and then {hours} hours, convert the result to the time zone America/New_York, and report its day of the month multiplied by 100, plus its hour", f'_z = whenever.ZonedDateTime(2025, {month}, {day}, {hour}, tz="Europe/Istanbul").add(months={months}).add(hours={hours}).to_tz("America/New_York")', "_z.day * 100 + _z.hour"


def whenever_diff(rng):
    m1, d1, m2, d2 = rng.randint(1, 6), rng.randint(1, 28), rng.randint(7, 12), rng.randint(1, 28)
    return "whenever", f"report the number of whole hours between 2025-{m1:02d}-{d1:02d} 09:00 in the time zone Europe/Paris and 2025-{m2:02d}-{d2:02d} 09:00 in the time zone Asia/Tokyo", f'_d = whenever.ZonedDateTime(2025, {m2}, {d2}, 9, tz="Asia/Tokyo") - whenever.ZonedDateTime(2025, {m1}, {d1}, 9, tz="Europe/Paris")', 'int(_d.total("hours"))'


def quantiphy_scale(rng):
    a, b = rng.randint(2, 900), rng.randint(2, 900)
    p1, p2 = rng.choice(["k", "M", "m", "u"]), rng.choice(["k", "M", "m", "u"])
    return "quantiphy", f'read the quantities "{a} {p1}Hz" and "{b} {p2}Hz" (SI scale prefixes), add their values in Hz, and report the sum rounded to the nearest integer, modulo 1000003', f'_s = quantiphy.Quantity("{a} {p1}Hz") + quantiphy.Quantity("{b} {p2}Hz")', "round(float(_s)) % 1000003"


def quantiphy_render(rng):
    v = rng.randint(1200, 98000000)
    return "quantiphy", f'render the value {v} with the unit "V" using an SI scale prefix and the package\'s default precision, and report the sum of the character codes (ord) of the rendered text', f'_t = str(quantiphy.Quantity({v}, "V"))', "sum(ord(c) for c in _t)"


TEMPLATES = [
    sqids_roundtrip, sqids_alphabet, sqids_decode, portion_union, portion_complement, portion_contains,
    bidict_inverse, bidict_forceput, textdistance_lev, textdistance_jaro, textdistance_lcs,
    croniter_next, croniter_count, croniter_prev, orderedset_ops, orderedset_index, multiset_ops, multiset_diff,
    natsort_order, natsort_version, inflect_words, inflect_plural, inflect_ordinal,
    intervaltree_overlap, intervaltree_merge, parse_extract, parse_findall, glom_path, glom_default,
    pyrsistent_evolve, pyrsistent_map, boltons_chunk, boltons_window, bigtree_depth, bigtree_find,
    whenever_add, whenever_diff, quantiphy_scale, quantiphy_render,
]


def make_task(seed: int) -> dict:
    """The task of a seed, without its answer (build_real.py runs the solution in the image to get it)."""
    template = TEMPLATES[seed % len(TEMPLATES)]
    rng = random.Random(seed * 6151 + 29)
    package, goal, setup, expression = template(rng)
    lines = [f"import {package}"] + ([setup] if setup else []) + [f"answer = {expression}"]
    return {
        "id": f"p{seed}", "seed": seed, "suite": "real", "library": package, "kinds": [f"real:{package}"], "steps": 1,
        "task": f"Using the library, {goal}. Submit the resulting integer.", "solution": "\n".join(lines),
        "source": "", "image": IMAGE, "api_reference": "", "template": template.__name__,
    }
