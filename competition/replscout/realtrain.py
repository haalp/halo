"""Training tasks on real third-party packages (realtrain_requirements.txt). None of these packages is in
realpkg.py, the test side: the two files share no package.

A template returns (import name, goal, setup code, integer expression, the names the solution needs, written
as paths below the import name). The expert reads those names in the session before it solves the task.
"""

from __future__ import annotations

import random

WORDS = ["harbor", "lantern", "meadow", "quartz", "saffron", "thimble", "walnut", "zephyr", "orchid", "pebble", "ribbon", "cobalt"]
IMAGE = "replscout-realtrain:1"


def _ints(rng, low, high, a=1, b=60):
    return [rng.randint(a, b) for _ in range(rng.randint(low, high))]


def mi_chunked(rng):
    xs, k = _ints(rng, 9, 14), rng.randint(3, 5)
    return "more_itertools", f"split {xs} into consecutive chunks of {k} elements (the last may be shorter) and report the number of chunks multiplied by 1000, plus the largest chunk sum", f"_c = list(more_itertools.chunked({xs}, {k}))", "len(_c) * 1000 + max(sum(c) for c in _c)", ["chunked"]


def mi_pairwise_runs(rng):
    xs = sorted(set(_ints(rng, 9, 14, 1, 25)))
    return "more_itertools", f"group the sorted numbers {xs} into runs of consecutive integers and report the number of runs multiplied by 100, plus the length of the longest run", f"_g = [list(g) for g in more_itertools.consecutive_groups({xs})]", "len(_g) * 100 + max(len(g) for g in _g)", ["consecutive_groups"]


def mi_partition(rng):
    xs, k = _ints(rng, 8, 12), rng.randint(2, 5)
    return "more_itertools", f"split {xs} into the values not divisible by {k} and the values divisible by {k} in one call, and report the sum of the first group multiplied by 1000, plus the sum of the second", f"_no, _yes = more_itertools.partition(lambda x: x % {k} == 0, {xs})", "sum(_no) * 1000 + sum(_yes)", ["partition"]


def toolz_frequencies(rng):
    ws = [rng.choice(WORDS[:6]) for _ in range(rng.randint(9, 14))]
    return "toolz", f"count how often each word occurs in {ws} and report the highest count multiplied by 100, plus the number of distinct words", f"_f = toolz.frequencies({ws})", "max(_f.values()) * 100 + len(_f)", ["frequencies"]


def toolz_groupby(rng):
    xs, k = _ints(rng, 9, 13), rng.randint(3, 5)
    return "toolz", f"group the numbers {xs} by their remainder modulo {k} and report the size of the largest group multiplied by 1000, plus the sum of the group with remainder 0 (0 if there is none)", f"_g = toolz.groupby(lambda x: x % {k}, {xs})", "max(len(v) for v in _g.values()) * 1000 + sum(_g.get(0, []))", ["groupby"]


def toolz_sliding(rng):
    xs, k = _ints(rng, 8, 12), rng.randint(2, 4)
    return "toolz", f"slide a window of {k} consecutive elements over {xs} and report the largest window sum multiplied by 100, plus the number of windows", f"_w = list(toolz.sliding_window({k}, {xs}))", "max(sum(w) for w in _w) * 100 + len(_w)", ["sliding_window"]


def sorted_list(rng):
    xs, v = _ints(rng, 9, 13, 1, 99), rng.randint(1, 99)
    return "sortedcontainers", f"keep the numbers {xs} in a sorted list, add {v} to it, and report the position at which {v} first appears multiplied by 100, plus the element at position 2", f"_s = sortedcontainers.SortedList({xs})\n_s.add({v})", f"_s.index({v}) * 100 + _s[2]", ["SortedList"]


def sorted_irange(rng):
    xs = _ints(rng, 10, 14, 1, 99)
    a, b = sorted(rng.sample(range(1, 99), 2))
    return "sortedcontainers", f"keep the numbers {xs} in a sorted list and report how many of them lie between {a} and {b} inclusive multiplied by 1000, plus the sum of those", f"_r = list(sortedcontainers.SortedList({xs}).irange({a}, {b}))", "len(_r) * 1000 + sum(_r)", ["SortedList", "SortedList.irange"]


def cachetools_lru(rng):
    keys = [rng.choice("abcdefg") for _ in range(rng.randint(9, 13))]
    size = rng.randint(2, 4)
    return "cachetools", f"put the keys {keys}, in that order, into a least-recently-used cache that holds at most {size} items (the value of a key is its position in the list, counting from 0; assigning a key again counts as using it), and report the sum of the values left in the cache multiplied by 10, plus the number of items left", f"_c = cachetools.LRUCache(maxsize={size})\nfor _i, _k in enumerate({keys}):\n    _c[_k] = _i", "sum(_c.values()) * 10 + len(_c)", ["LRUCache"]


def cachetools_lfu(rng):
    keys = [rng.choice("abcde") for _ in range(rng.randint(10, 14))]
    size = rng.randint(2, 3)
    return "cachetools", f"go through the keys {keys} in order with a least-frequently-used cache that holds at most {size} items: for each key, read it if it is in the cache, otherwise store it with the value 1; then report the number of keys from 'a' to 'e' that are in the cache at the end multiplied by 100, plus the cache's current size", f"_c = cachetools.LFUCache(maxsize={size})\nfor _k in {keys}:\n    if _k in _c:\n        _c[_k]\n    else:\n        _c[_k] = 1", "sum(1 for k in 'abcde' if k in _c) * 100 + _c.currsize", ["LFUCache"]


def funcy_distinct(rng):
    ws = [rng.choice(WORDS) for _ in range(rng.randint(9, 13))]
    return "funcy", f"remove the repeated words from {ws}, keeping first occurrences in order, and report the number of words left multiplied by 100, plus the length of the last one", f"_d = funcy.ldistinct({ws})", "len(_d) * 100 + len(_d[-1])", ["ldistinct"]


def funcy_partition(rng):
    xs, n, step = _ints(rng, 9, 13), rng.randint(2, 3), rng.randint(1, 2)
    return "funcy", f"take groups of {n} consecutive elements of {xs}, each group starting {step} element(s) after the previous one and incomplete groups dropped, and report the number of groups multiplied by 1000, plus the sum of the last group", f"_p = funcy.lpartition({n}, {step}, {xs})", "len(_p) * 1000 + sum(_p[-1])", ["lpartition"]


def pydash_get(rng):
    data = {"a": {"b": [{"c": rng.randint(1, 90)}, {"c": rng.randint(1, 90)}, {"d": rng.randint(1, 90)}]}}
    d = rng.randint(1, 9)
    return "pydash", f"in the nested data {data}, read the paths 'a.b[0].c', 'a.b[1].c' and 'a.b[2].c' with a path-based getter that returns {d} for a missing path, and report the sum", f"_v = [pydash.get({data}, p, {d}) for p in ('a.b[0].c', 'a.b[1].c', 'a.b[2].c')]", "sum(_v)", ["get"]


def pydash_chunk(rng):
    ws = [rng.choice(WORDS) for _ in range(rng.randint(7, 10))]
    return "pydash", f"convert each of the words {ws} to its count of letters, keep the unique counts in order of first appearance, and report their sum multiplied by 10, plus how many unique counts there are; use the package's collection helpers for the unique step", f"_u = pydash.uniq([len(w) for w in {ws}])", "sum(_u) * 10 + len(_u)", ["uniq"]


def box_dots(rng):
    data = {"server": {"ports": [rng.randint(1000, 9000) for _ in range(3)], "limits": {"cpu": rng.randint(1, 16), "mem": rng.randint(1, 64)}}}
    return "box", f"wrap the nested data {data} in an object that allows attribute access to keys, and through attribute access report the second port plus the cpu limit multiplied by the mem limit", f"_b = box.Box({data})", "_b.server.ports[1] + _b.server.limits.cpu * _b.server.limits.mem", ["Box"]


def dpath_search(rng):
    data = {"x": {"a": {"n": rng.randint(1, 50)}, "b": {"n": rng.randint(1, 50)}, "c": {"m": rng.randint(1, 50)}}, "y": {"a": {"n": rng.randint(1, 50)}}}
    return "dpath", f"in the nested data {data}, collect with a glob-style path every value stored under a key 'n' that is exactly two levels below 'x', and report the sum of the values multiplied by 10, plus how many there are", f"_v = dpath.values({data}, 'x/*/n')", "sum(_v) * 10 + len(_v)", ["values"]


def dpath_set(rng):
    data = {"a": {"k": rng.randint(1, 20), "j": rng.randint(1, 20)}, "b": {"k": rng.randint(1, 20)}, "c": {"k": rng.randint(1, 20)}}
    v = rng.randint(100, 200)
    return "dpath", f"in the nested data {data}, set every existing value matching the glob-style path '*/k' to {v} in place, and report how many values were changed multiplied by 1000, plus the sum of all the values in the data afterwards", f"_d = {data}\n_n = dpath.set(_d, '*/k', {v})", "_n * 1000 + sum(v for inner in _d.values() for v in inner.values())", ["set"]


def jmespath_filter(rng):
    rows = [{"name": rng.choice(WORDS), "qty": rng.randint(1, 30), "price": rng.randint(1, 50)} for _ in range(rng.randint(5, 7))]
    k = rng.randint(8, 20)
    return "jmespath", f"query the data {{'items': {rows}}} with a JMESPath expression for the prices of the items whose qty is above {k}, and report the sum of those prices multiplied by 10, plus how many there are", f"_p = jmespath.search('items[?qty > `{k}`].price', {{'items': {rows}}})", "sum(_p) * 10 + len(_p)", ["search"]


def jmespath_sort(rng):
    rows = [{"name": w, "score": rng.randint(1, 99)} for w in rng.sample(WORDS, rng.randint(5, 7))]
    return "jmespath", f"query the list {rows} with a JMESPath expression for the name of the entry with the highest score, and report the length of that name multiplied by 100, plus that entry's score", f"_m = jmespath.search('max_by(@, &score)', {rows})", "len(_m['name']) * 100 + _m['score']", ["search"]


def dateutil_relative(rng):
    month, day, months = rng.randint(1, 12), rng.randint(28, 31), rng.randint(1, 11)
    try_day = min(day, [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1])
    return "dateutil", f"take the date 2025-{month:02d}-{try_day:02d}, add {months} calendar months (clamping to the end of the month when needed) and then move to the next Friday on or after that date, and report the resulting day of the month multiplied by 100, plus the month", f"import datetime\nimport dateutil.relativedelta\n_d = datetime.date(2025, {month}, {try_day}) + dateutil.relativedelta.relativedelta(months={months}) + dateutil.relativedelta.relativedelta(weekday=dateutil.relativedelta.FR)", "_d.day * 100 + _d.month", ["relativedelta.relativedelta"]


def dateutil_rrule(rng):
    month, count = rng.randint(1, 9), rng.randint(4, 9)
    return "dateutil", f"list the first {count} occurrences of a rule that repeats every 2 weeks on Tuesday and Thursday, starting from 2025-{month:02d}-01, and report the day of the month of the last occurrence multiplied by 100, plus its month", f"import datetime\nimport dateutil.rrule\n_r = list(dateutil.rrule.rrule(dateutil.rrule.WEEKLY, interval=2, byweekday=(dateutil.rrule.TU, dateutil.rrule.TH), dtstart=datetime.datetime(2025, {month}, 1), count={count}))", "_r[-1].day * 100 + _r[-1].month", ["rrule.rrule"]


def humanize_size(rng):
    n = rng.randint(2000, 9_000_000_000)
    return "humanize", f"render {n} bytes as a human-readable size with binary (1024-based) units, and report the sum of the character codes (ord) of the rendered text", f"_t = humanize.naturalsize({n}, binary=True)", "sum(ord(c) for c in _t)", ["naturalsize"]


def humanize_intword(rng):
    n = rng.randint(1_200_000, 98_000_000_000)
    return "humanize", f"render the number {n} in words such as '1.2 million' and the number {n % 100000 + 1000} with thousands separators, and report the total number of characters of the two texts", f"_a, _b = humanize.intword({n}), humanize.intcomma({n % 100000 + 1000})", "len(_a) + len(_b)", ["intword", "intcomma"]


def num2words_ordinal(rng):
    n = rng.randint(101, 9999)
    return "num2words", f"spell {n} out in English as an ordinal (like 'forty-second') and report the number of characters of that text", f"_t = num2words.num2words({n}, to='ordinal')", "len(_t)", ["num2words"]


def num2words_lang(rng):
    n = rng.randint(21, 999)
    lang = rng.choice(["de", "fr", "es", "tr"])
    return "num2words", f"spell {n} out in words in the language with code '{lang}' and report the number of characters of that text", f"_t = num2words.num2words({n}, lang='{lang}')", "len(_t)", ["num2words"]


def roman_roundtrip(rng):
    n = rng.randint(40, 3900)
    value, text = rng.randint(40, 3900), ""
    for amount, symbol in [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]:
        while value >= amount:
            text, value = text + symbol, value - amount
    return "roman", f'write {n} as a Roman numeral and read the Roman numeral "{text}" as a number, and report the length of the first multiplied by 10000, plus the second', f'_a, _b = roman.toRoman({n}), roman.fromRoman("{text}")', "len(_a) * 10000 + _b", ["toRoman", "fromRoman"]


def slugify_text(rng):
    ws = rng.sample(WORDS, 4)
    text = f"{ws[0].title()} & {ws[1].upper()}: {ws[2]}'s  {ws[3]}!"
    n = rng.randint(12, 22)
    return "slugify", f'turn the text "{text}" into a URL slug of at most {n} characters that is cut at a word boundary, and report the length of the slug multiplied by 100, plus its number of hyphens', f'_s = slugify.slugify("{text}", max_length={n}, word_boundary=True)', "len(_s) * 100 + _s.count('-')", ["slugify"]


def base58_check(rng):
    data = bytes(rng.randint(0, 255) for _ in range(rng.randint(4, 8))).hex()
    return "base58", f'encode the bytes given by the hex string "{data}" in Base58 with a checksum (Base58Check) and report the sum of the byte values of the encoded result', f'_e = base58.b58encode_check(bytes.fromhex("{data}"))', "sum(_e)", ["b58encode_check"]


def hashids_encode(rng):
    xs, n = _ints(rng, 2, 4, 1, 900), rng.randint(8, 14)
    salt = rng.choice(WORDS)
    return "hashids", f'encode the numbers {xs} into one hash id with the salt "{salt}" and a minimum length of {n}, and report the sum of the character codes (ord) of the id', f'_h = hashids.Hashids(salt="{salt}", min_length={n})', f"sum(ord(c) for c in _h.encode(*{xs}))", ["Hashids"]


def bitstring_fields(rng):
    a, b, c = rng.randint(0, 15), rng.randint(0, 4095), rng.randint(0, 65535)
    return "bitstring", f"pack three unsigned integers into one bit string: {a} in 4 bits, {b} in 12 bits and {c} in 16 bits, in that order; then report the value of the bits at positions 8 to 23 (counting from 0, end exclusive) read as an unsigned integer", f"_b = bitstring.pack('uint:4, uint:12, uint:16', {a}, {b}, {c})", "_b[8:24].uint", ["pack", "BitArray"]


def bitstring_count(rng):
    hx = "".join(rng.choice("0123456789abcdef") for _ in range(rng.randint(6, 10)))
    k = rng.randint(1, 5)
    return "bitstring", f'take the bits of the hex string "{hx}", rotate them to the left by {k} bits, and report the number of one-bits multiplied by 100000, plus the value of the first 12 bits after the rotation read as an unsigned integer', f'_b = bitstring.BitArray(hex="{hx}")\n_b.rol({k})', "_b.count(1) * 100000 + _b[:12].uint", ["BitArray", "BitArray.rol"]


def simpleeval_names(rng):
    a, b, c = rng.randint(2, 30), rng.randint(2, 30), rng.randint(2, 9)
    return "simpleeval", f'safely evaluate the expression "(width + height) * depth - width % depth" with width={a}, height={b} and depth={c}, without Python\'s eval, and report the result', f'_v = simpleeval.simple_eval("(width + height) * depth - width % depth", names={{"width": {a}, "height": {b}, "depth": {c}}})', "_v", ["simple_eval"]


def anytree_height(rng):
    names = rng.sample(WORDS, 6)
    return "anytree", f"build a tree in which '{names[0]}' is the root, '{names[1]}' and '{names[2]}' are its children, '{names[3]}' and '{names[4]}' are children of '{names[1]}', and '{names[5]}' is a child of '{names[4]}'; report the height of the root multiplied by 100, plus the number of leaves, multiplied by 10, plus the depth of '{names[5]}'", f"_n = {{}}\n_n[0] = anytree.Node('{names[0]}')\n_n[1] = anytree.Node('{names[1]}', parent=_n[0])\n_n[2] = anytree.Node('{names[2]}', parent=_n[0])\n_n[3] = anytree.Node('{names[3]}', parent=_n[1])\n_n[4] = anytree.Node('{names[4]}', parent=_n[1])\n_n[5] = anytree.Node('{names[5]}', parent=_n[4])", "(_n[0].height * 100 + len(_n[0].leaves)) * 10 + _n[5].depth", ["Node"]


def treelib_paths(rng):
    names = rng.sample(WORDS, 5)
    return "treelib", f"build a tree with the root '{names[0]}', its children '{names[1]}' and '{names[2]}', and '{names[3]}' and '{names[4]}' as children of '{names[2]}' (use each name as both tag and identifier); report the depth of the tree multiplied by 100, plus the number of leaves, multiplied by 10, plus the number of nodes in the subtree rooted at '{names[2]}'", f"_t = treelib.Tree()\n_t.create_node('{names[0]}', '{names[0]}')\n_t.create_node('{names[1]}', '{names[1]}', parent='{names[0]}')\n_t.create_node('{names[2]}', '{names[2]}', parent='{names[0]}')\n_t.create_node('{names[3]}', '{names[3]}', parent='{names[2]}')\n_t.create_node('{names[4]}', '{names[4]}', parent='{names[2]}')", f"(_t.depth() * 100 + len(_t.leaves())) * 10 + _t.subtree('{names[2]}').size()", ["Tree"]


def webcolors_hex(rng):
    name = rng.choice(["teal", "navy", "olive", "maroon", "silver", "purple", "orange", "fuchsia", "lime", "aqua"])
    r, g, b = rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)
    return "webcolors", f"look up the RGB components of the CSS colour named '{name}' and convert the RGB triple ({r}, {g}, {b}) to a hex colour string; report the sum of the three components of the first multiplied by 10000, plus the sum of the character codes (ord) of the hex string", f"_a = webcolors.name_to_rgb('{name}')\n_b = webcolors.rgb_to_hex(({r}, {g}, {b}))", "(_a.red + _a.green + _a.blue) * 10000 + sum(ord(c) for c in _b)", ["name_to_rgb", "rgb_to_hex"]


def tabulate_width(rng):
    rows = [[rng.choice(WORDS), rng.randint(1, 99999)] for _ in range(rng.randint(3, 5))]
    fmt = rng.choice(["github", "grid", "simple", "pipe"])
    return "tabulate", f"render the rows {rows} as a text table with the headers 'name' and 'qty' in the '{fmt}' format, and report the number of lines of the table multiplied by 1000, plus the length of its first line", f"_t = tabulate.tabulate({rows}, headers=['name', 'qty'], tablefmt='{fmt}').splitlines()", "len(_t) * 1000 + len(_t[0])", ["tabulate"]


def unidecode_text(rng):
    text = rng.choice(["Çağrı Öztürk İstanbul'da", "Žluťoučký kůň úpěl", "Ærøskøbing smørrebrød", "Dvořák à Zürich", "Łódź Gdańsk Kraków"])
    return "unidecode", f'transliterate the text "{text}" to plain ASCII and report the sum of the character codes (ord) of the result', f'_t = unidecode.unidecode("{text}")', "sum(ord(c) for c in _t)", ["unidecode"]


def inflection_case(rng):
    ws = rng.sample(WORDS, 3)
    camel = ws[0].title() + ws[1].title() + ws[2].title()
    return "inflection", f'convert the name "{camel}" to snake_case and then turn that into a dash-separated form, and also form the plural of "{ws[2]}"; report the length of the dashed form multiplied by 100, plus the length of the plural', f'_a = inflection.dasherize(inflection.underscore("{camel}"))\n_b = inflection.pluralize("{ws[2]}")', "len(_a) * 100 + len(_b)", ["underscore", "dasherize", "pluralize"]


def semver_bump(rng):
    a, b, c = rng.randint(0, 5), rng.randint(0, 20), rng.randint(0, 30)
    o = f"{rng.randint(0, 5)}.{rng.randint(0, 20)}.{rng.randint(0, 30)}"
    return "semver", f'parse the version "{a}.{b}.{c}", bump its minor part, and compare the bumped version with "{o}"; report the bumped version as major*10000 + minor*100 + patch, plus 500000 if the bumped version is greater than "{o}"', f'_v = semver.Version.parse("{a}.{b}.{c}").bump_minor()', f'_v.major * 10000 + _v.minor * 100 + _v.patch + (500000 if _v > semver.Version.parse("{o}") else 0)', ["Version", "Version.bump_minor"]


def packaging_spec(rng):
    vs = [f"{rng.randint(1, 3)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}" for _ in range(8)] + [f"2.{rng.randint(0, 9)}rc1"]
    lo, hi = rng.randint(0, 4), rng.randint(5, 9)
    return "packaging", f'count how many of the versions {vs} satisfy the specifier ">=1.{lo},<2.{hi}" (pre-releases excluded, as by default), and report that count multiplied by 100, plus the number of versions in the list that are pre-releases', f'import packaging.specifiers\nimport packaging.version\n_s = packaging.specifiers.SpecifierSet(">=1.{lo},<2.{hi}")', f"len(list(_s.filter({vs}))) * 100 + sum(1 for v in {vs} if packaging.version.Version(v).is_prerelease)", ["specifiers.SpecifierSet", "version.Version"]


def furl_query(rng):
    w = rng.sample(WORDS, 3)
    a, b = rng.randint(1, 99), rng.randint(1, 99)
    url = f"https://example.com/{w[0]}/{w[1]}?page={a}&size={b}&tag={w[2]}"
    return "furl", f'parse the URL "{url}", add the path segment "extra", remove the query parameter "tag" and set "page" to {a + 1}, and report the length of the resulting URL multiplied by 1000, plus the sum of its remaining integer query values', f'_f = furl.furl("{url}")\n_f.path.add("extra")\n_f.args.pop("tag")\n_f.args["page"] = {a + 1}', "len(_f.url) * 1000 + sum(int(v) for v in _f.args.values())", ["furl"]


def jellyfish_codes(rng):
    a, b = rng.sample(WORDS, 2)
    return "jellyfish", f'compute the Soundex code of "{a}" and the Metaphone code of "{b}", and the Levenshtein distance between "{a}" and "{b}"; report the sum of the character codes (ord) of the two codes multiplied by 100, plus the distance', f'_s, _m, _d = jellyfish.soundex("{a}"), jellyfish.metaphone("{b}"), jellyfish.levenshtein_distance("{a}", "{b}")', "sum(ord(c) for c in _s + _m) * 100 + _d", ["soundex", "metaphone", "levenshtein_distance"]


def isodate_duration(rng):
    d, h, m = rng.randint(1, 20), rng.randint(1, 23), rng.randint(1, 59)
    w = rng.randint(1, 4)
    return "isodate", f'parse the ISO 8601 durations "P{d}DT{h}H{m}M" and "P{w}W", add them, and report the total number of minutes', f'_t = isodate.parse_duration("P{d}DT{h}H{m}M") + isodate.parse_duration("P{w}W")', "int(_t.total_seconds() // 60)", ["parse_duration"]


def arrow_shift(rng):
    month, day, hour = rng.randint(1, 12), rng.randint(1, 28), rng.randint(0, 23)
    weeks, hours = rng.randint(1, 9), rng.randint(5, 40)
    return "arrow", f"take 2025-{month:02d}-{day:02d} {hour:02d}:00 in the time zone Europe/Istanbul, shift it forward by {weeks} weeks and {hours} hours, convert it to the time zone Asia/Tokyo, and report its day of the month multiplied by 100, plus its hour", f"_a = arrow.get(2025, {month}, {day}, {hour}, tzinfo='Europe/Istanbul').shift(weeks={weeks}, hours={hours}).to('Asia/Tokyo')", "_a.day * 100 + _a.hour", ["get", "Arrow.shift", "Arrow.to"]


def arrow_floor(rng):
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    return "arrow", f"take 2025-{month:02d}-{day:02d} 15:45 UTC, move to the end of its week (weeks start on Monday) and report the day of the month multiplied by 100, plus the month, of that moment", f"_a = arrow.get(2025, {month}, {day}, 15, 45).ceil('week')", "_a.day * 100 + _a.month", ["get", "Arrow.ceil"]


def deepdiff_count(rng):
    a = {"name": rng.choice(WORDS), "tags": rng.sample(WORDS, 3), "size": {"w": rng.randint(1, 9), "h": rng.randint(1, 9)}, "v": 1}
    b = {"name": a["name"], "tags": a["tags"][:2] + [rng.choice(WORDS)], "size": {"w": a["size"]["w"] + 1, "h": a["size"]["h"]}, "extra": True}
    return "deepdiff", f"compare the nested data {a} with {b} and report the number of changed values multiplied by 100, plus the number of added dictionary items, multiplied by 10, plus the number of removed dictionary items", f"_d = deepdiff.DeepDiff({a}, {b})", "(len(_d.get('values_changed', {})) * 100 + len(_d.get('dictionary_item_added', []))) * 10 + len(_d.get('dictionary_item_removed', []))", ["DeepDiff"]


def mergedeep_merge(rng):
    a = {"x": {"n": rng.randint(1, 50), "list": _ints(rng, 2, 3)}, "y": rng.randint(1, 50)}
    b = {"x": {"m": rng.randint(1, 50), "list": _ints(rng, 2, 3)}, "y": rng.randint(1, 50)}
    return "mergedeep", f"deep-merge {b} into a copy of {a} with the strategy that concatenates lists instead of replacing them, and report the length of the merged list multiplied by 1000, plus the sum of all the other integer values of the result", f"_m = mergedeep.merge({{}}, {a}, {b}, strategy=mergedeep.Strategy.ADDITIVE)", "len(_m['x']['list']) * 1000 + _m['x']['n'] + _m['x']['m'] + _m['y']", ["merge", "Strategy"]


def transitions_machine(rng):
    events = [rng.choice(["heat", "cool"]) for _ in range(rng.randint(4, 7))]
    return "transitions", f"model a material with the states solid, liquid and gas (starting as solid), where the trigger 'heat' moves solid to liquid and liquid to gas, and the trigger 'cool' moves gas to liquid and liquid to solid, and a trigger that does not apply in the current state is ignored; send the triggers {events} in order and report the length of the final state's name multiplied by 100, plus the number of triggers that caused a transition", f"class _M:\n    pass\n_m = _M()\n_k = transitions.Machine(model=_m, states=['solid', 'liquid', 'gas'], initial='solid', ignore_invalid_triggers=True)\n_k.add_transition('heat', 'solid', 'liquid')\n_k.add_transition('heat', 'liquid', 'gas')\n_k.add_transition('cool', 'gas', 'liquid')\n_k.add_transition('cool', 'liquid', 'solid')\n_n = sum(1 for e in {events} if _m.trigger(e))", "len(_m.state) * 100 + _n", ["Machine", "Machine.add_transition"]


def pint_convert(rng):
    a, b = rng.randint(2, 90), rng.randint(2, 90)
    return "pint", f"add {a} miles and {b} kilometers as physical quantities, express the sum in meters, and report it rounded to the nearest integer", f"_u = pint.UnitRegistry()\n_q = ({a} * _u.mile + {b} * _u.kilometer).to(_u.meter)", "round(_q.magnitude)", ["UnitRegistry", "Quantity.to"]


def pint_speed(rng):
    d, t = rng.randint(50, 900), rng.randint(2, 40)
    return "pint", f"divide {d} kilometers by {t} minutes as physical quantities, express the speed in miles per hour, and report it multiplied by 100 and rounded to the nearest integer", f"_u = pint.UnitRegistry()\n_q = ({d} * _u.kilometer / ({t} * _u.minute)).to('mile / hour')", "round(_q.magnitude * 100)", ["UnitRegistry", "Quantity.to"]


def mpmath_digits(rng):
    n, k = rng.randint(2, 97), rng.randint(30, 60)
    return "mpmath", f"compute the square root of {n} to {k} significant decimal digits and report the sum of the digits of the first {k} significant digits", f"mpmath.mp.dps = {k + 5}\n_s = mpmath.nstr(mpmath.sqrt({n}), {k})", "sum(int(ch) for ch in _s if ch.isdigit())", ["sqrt", "nstr", "mp"]


def munch_attr(rng):
    data = {"job": {"retries": rng.randint(1, 9), "steps": [{"cost": rng.randint(1, 50)}, {"cost": rng.randint(1, 50)}]}}
    return "munch", f"convert the nested data {data} into objects whose keys can be read as attributes (recursively, including dictionaries inside lists), and through attribute access report the retries multiplied by 100, plus the sum of the step costs", f"_m = munch.munchify({data})", "_m.job.retries * 100 + sum(s.cost for s in _m.job.steps)", ["munchify"]


def schema_validate(rng):
    rows = [{"id": rng.choice([rng.randint(1, 99), str(rng.randint(1, 99))]), "name": rng.choice([rng.choice(WORDS), ""])} for _ in range(rng.randint(5, 8))]
    return "schema", f"check each of the records {rows} against a schema that requires 'id' to be an int and 'name' to be a non-empty str, and report the number of valid records multiplied by 100, plus the sum of the ids of the valid ones", f"_s = schema.Schema({{'id': int, 'name': schema.And(str, len)}})\n_ok = [r for r in {rows} if _s.is_valid(r)]", "len(_ok) * 100 + sum(r['id'] for r in _ok)", ["Schema", "And"]


def attrs_evolve(rng):
    a, b, c = rng.randint(1, 50), rng.randint(1, 50), rng.randint(51, 99)
    return "attrs", f"define a frozen class Point with integer fields x and y using the package's decorator, make Point({a}, {b}), make a copy of it in which y is {c}, and report the sum of the fields of the original multiplied by 1000, plus the sum of the values of the copy converted to a dict", f"@attrs.frozen\nclass Point:\n    x: int\n    y: int\n_p = Point({a}, {b})\n_q = attrs.evolve(_p, y={c})", "(_p.x + _p.y) * 1000 + sum(attrs.asdict(_q).values())", ["frozen", "evolve", "asdict"]


TEMPLATES = [
    mi_chunked, mi_pairwise_runs, mi_partition, toolz_frequencies, toolz_groupby, toolz_sliding, sorted_list, sorted_irange,
    cachetools_lru, cachetools_lfu, funcy_distinct, funcy_partition, pydash_get, pydash_chunk, box_dots, dpath_search, dpath_set,
    jmespath_filter, jmespath_sort, dateutil_relative, dateutil_rrule, humanize_size, humanize_intword, num2words_ordinal,
    num2words_lang, roman_roundtrip, slugify_text, base58_check, hashids_encode, bitstring_fields, bitstring_count,
    simpleeval_names, anytree_height, treelib_paths, webcolors_hex, tabulate_width, unidecode_text, inflection_case,
    semver_bump, packaging_spec, furl_query, jellyfish_codes, isodate_duration, arrow_shift, arrow_floor, deepdiff_count,
    mergedeep_merge, transitions_machine, pint_convert, pint_speed, mpmath_digits, munch_attr, schema_validate, attrs_evolve,
]


def make_task(seed: int) -> dict:
    template = TEMPLATES[seed % len(TEMPLATES)]
    rng = random.Random(seed * 6151 + 31)
    package, goal, setup, expression, names = template(rng)
    lines = [f"import {package}"] + ([setup] if setup else []) + [f"answer = {expression}"]
    return {
        "id": f"q{seed}", "seed": seed, "suite": "real-train", "library": package, "kinds": [f"real:{package}"], "steps": 1,
        "task": f"Using the library, {goal}. Submit the resulting integer.", "solution": "\n".join(lines),
        "source": "", "image": IMAGE, "api_reference": "", "template": template.__name__, "names": names,
    }
