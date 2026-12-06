"""A second set of training tasks on real packages (realtrain2_requirements.txt), disjoint from realtrain.py
and from realpkg.py. The model trained on the first round never saw these packages, so its attempts on them
show where it still goes wrong after one correction: dagger.py --round 2 turns those into rows."""

from __future__ import annotations

import random

WORDS = ["harbor", "lantern", "meadow", "quartz", "saffron", "thimble", "walnut", "zephyr", "orchid", "pebble", "ribbon", "cobalt"]
IMAGE = "replscout-realtrain2:1"


def _ints(rng, low, high, a=1, b=60):
    return [rng.randint(a, b) for _ in range(rng.randint(low, high))]


def nx_shortest(rng):
    nodes = list("abcdefg")
    edges = sorted({tuple(sorted(rng.sample(nodes, 2))) for _ in range(11)})
    weighted = [(u, v, rng.randint(1, 9)) for u, v in edges]
    weighted += [(nodes[i], nodes[i + 1], rng.randint(5, 12)) for i in range(6)]
    return "networkx", f"build an undirected weighted graph from the (node, node, weight) triples {weighted} (a later triple for the same pair replaces the earlier weight) and report the total weight of the cheapest path from 'a' to 'g' multiplied by 100, plus the number of nodes on that path", f"_g = networkx.Graph()\n_g.add_weighted_edges_from({weighted})\n_p = networkx.shortest_path(_g, 'a', 'g', weight='weight')", "networkx.path_weight(_g, _p, weight='weight') * 100 + len(_p)", ["Graph", "Graph.add_weighted_edges_from", "shortest_path", "path_weight"]


def nx_components(rng):
    edges = sorted({tuple(sorted(rng.sample(range(1, 15), 2))) for _ in range(rng.randint(7, 10))})
    return "networkx", f"build an undirected graph from the edges {edges} and report the number of connected components multiplied by 100, plus the size of the largest component", f"_g = networkx.Graph({edges})\n_c = list(networkx.connected_components(_g))", "len(_c) * 100 + max(len(c) for c in _c)", ["Graph", "connected_components"]


def nx_topo(rng):
    order = rng.sample(range(1, 9), 8)
    edges = sorted({(order[i], order[j]) for i in range(8) for j in range(i + 1, 8) if rng.random() < 0.3})
    edges = edges or [(order[0], order[1])]
    return "networkx", f"build a directed graph from the edges {edges} and report the length (number of edges) of its longest path multiplied by 100, plus the number of nodes with no incoming edge", f"_g = networkx.DiGraph({edges})", "networkx.dag_longest_path_length(_g) * 100 + sum(1 for n, d in _g.in_degree() if d == 0)", ["DiGraph", "dag_longest_path_length", "DiGraph.in_degree"]


def pyparsing_sum(rng):
    items = [(rng.choice(WORDS), rng.randint(1, 99)) for _ in range(rng.randint(4, 6))]
    text = ", ".join(f"{w}:{n}" for w, n in items)
    return "pyparsing", f'parse the text "{text}" with a grammar for a comma-separated list of word:integer pairs (not with split or regular expressions), and report the sum of the integers multiplied by 10, plus the number of pairs', f'_pair = pyparsing.Group(pyparsing.Word(pyparsing.alphas) + pyparsing.Suppress(":") + pyparsing.Word(pyparsing.nums))\n_r = pyparsing.DelimitedList(_pair).parse_string("{text}", parse_all=True)', "sum(int(p[1]) for p in _r) * 10 + len(_r)", ["Word", "Group", "Suppress", "DelimitedList"]


def sqlparse_tokens(rng):
    cols = rng.sample(WORDS, 3)
    table = rng.choice(WORDS)
    n = rng.randint(1, 90)
    sql = f"select {cols[0]}, {cols[1]} from {table} where {cols[2]} > {n}; delete from {table} where {cols[0]} = {n}; update {table} set {cols[1]} = {n}"
    return "sqlparse", f'split the SQL text "{sql}" into its statements with an SQL parser and report the number of statements multiplied by 1000, plus the total length of the statement types (such as SELECT) of all the statements', f'_s = sqlparse.parse("{sql}")', "len(_s) * 1000 + sum(len(s.get_type()) for s in _s)", ["parse"]


def sqlparse_format(rng):
    cols = rng.sample(WORDS, 3)
    table = rng.choice(WORDS)
    sql = f"select {cols[0]}, {cols[1]}, {cols[2]} from {table} where {cols[0]} = 1 and {cols[1]} = 2 order by {cols[2]}"
    return "sqlparse", f'format the SQL text "{sql}" with keywords in upper case and with reindentation, and report the number of lines of the result multiplied by 1000, plus the number of upper-case letters in it', f'_f = sqlparse.format("{sql}", keyword_case="upper", reindent=True)', "len(_f.splitlines()) * 1000 + sum(1 for ch in _f if ch.isupper())", ["format"]


def pypika_query(rng):
    cols = rng.sample(WORDS, 3)
    table = rng.choice(WORDS)
    n, k = rng.randint(1, 90), rng.randint(2, 20)
    return "pypika", f"build, with a query builder (not by writing the string), an SQL query that selects the columns {cols[0]} and {cols[1]} from the table {table} where {cols[2]} is greater than {n}, ordered by {cols[0]}, limited to {k} rows; report the length of the query text", f"_t = pypika.Table('{table}')\n_q = pypika.Query.from_(_t).select(_t.{cols[0]}, _t.{cols[1]}).where(_t.{cols[2]} > {n}).orderby(_t.{cols[0]}).limit({k})", "len(str(_q))", ["Query", "Table"]


def jsonpatch_apply(rng):
    doc = {"name": rng.choice(WORDS), "tags": rng.sample(WORDS, 3), "size": {"w": rng.randint(1, 9), "h": rng.randint(1, 9)}}
    v = rng.randint(10, 99)
    patch = [{"op": "replace", "path": "/size/w", "value": v}, {"op": "add", "path": "/tags/1", "value": "new"}, {"op": "remove", "path": "/name"}]
    return "jsonpatch", f"apply the JSON Patch {patch} to the document {doc} and report the number of top-level keys of the result multiplied by 1000, plus its size.w multiplied by 10, plus the position of 'new' in its tags", f"_r = jsonpatch.apply_patch({doc}, {patch})", "len(_r) * 1000 + _r['size']['w'] * 10 + _r['tags'].index('new')", ["apply_patch"]


def jsonpatch_make(rng):
    a = {"x": rng.randint(1, 9), "y": [1, 2, 3], "z": {"k": rng.randint(1, 9)}}
    b = {"x": a["x"] + 1, "y": [1, 3], "z": {"k": a["z"]["k"], "m": 1}, "w": True}
    return "jsonpatch", f"compute the JSON Patch that turns {a} into {b} and report the number of operations in it multiplied by 100, plus the number of those operations whose op is 'add'", f"_p = jsonpatch.make_patch({a}, {b})\n_ops = list(_p)", "len(_ops) * 100 + sum(1 for o in _ops if o['op'] == 'add')", ["make_patch", "JsonPatch"]


def jsonpointer_resolve(rng):
    doc = {"a": [{"b": rng.randint(1, 99)}, {"b": rng.randint(1, 99), "c/d": rng.randint(1, 99)}], "e~f": rng.randint(1, 99)}
    return "jsonpointer", f"in the document {doc}, resolve the JSON Pointers '/a/0/b', '/a/1/c~1d' and '/e~0f' and report the sum of the three values", f"_v = [jsonpointer.resolve_pointer({doc}, p) for p in ('/a/0/b', '/a/1/c~1d', '/e~0f')]", "sum(_v)", ["resolve_pointer"]


def jsonschema_errors(rng):
    rows = [{"id": rng.choice([rng.randint(1, 99), str(rng.randint(1, 99))]), "tags": rng.choice([["a"], [], ["a", "b", "c", "d"]]), **({"name": rng.choice(WORDS)} if rng.random() < 0.7 else {})} for _ in range(rng.randint(4, 6))]
    schema = {"type": "object", "required": ["id", "name"], "properties": {"id": {"type": "integer"}, "tags": {"type": "array", "minItems": 1, "maxItems": 3}}}
    return "jsonschema", f"validate each of the records {rows} against the JSON Schema {schema} and report the total number of validation errors over all the records multiplied by 100, plus the number of records with no error", f"_v = jsonschema.Draft202012Validator({schema})\n_e = [len(list(_v.iter_errors(r))) for r in {rows}]", "sum(_e) * 100 + sum(1 for n in _e if n == 0)", ["Draft202012Validator", "Draft202012Validator.iter_errors"]


def tomlkit_edit(rng):
    a, b = rng.randint(1, 99), rng.randint(1, 99)
    name = rng.choice(WORDS)
    text = f'# settings\\n[server]\\nport = {a}  # main\\nname = \\"{name}\\"\\n\\n[limits]\\ncpu = {b}\\n'
    return "tomlkit", f'parse the TOML text "{text}" in a way that keeps its comments, set server.port to {a + 100} and add limits.mem = {b + 1}, write it back to text, and report the length of the new text multiplied by 10, plus the number of "#" characters in it', f'_d = tomlkit.parse("{text}")\n_d["server"]["port"] = {a + 100}\n_d["limits"]["mem"] = {b + 1}\n_t = tomlkit.dumps(_d)', "len(_t) * 10 + _t.count('#')", ["parse", "dumps"]


def yaml_load(rng):
    a, b, c = rng.randint(1, 99), rng.randint(1, 99), rng.randint(1, 99)
    text = f"base: &b\\n  x: {a}\\n  y: {b}\\nitems:\\n  - <<: *b\\n    y: {c}\\n  - *b\\n"
    return "yaml", f'load the YAML text "{text}" safely (it uses an anchor, aliases and a merge key) and report the sum of all x and y values of the two entries of items', f'_d = yaml.safe_load("{text}")', "sum(e['x'] + e['y'] for e in _d['items'])", ["safe_load"]


def prettytable_render(rng):
    rows = [[rng.choice(WORDS), rng.randint(1, 9999)] for _ in range(rng.randint(3, 5))]
    return "prettytable", f"make a text table with the columns 'name' and 'qty' and the rows {rows}, left-align the 'name' column, sort the rows by 'qty', and report the number of lines of the rendered table multiplied by 1000, plus the position of the first letter of the smallest-qty row's name within its line", f"_t = prettytable.PrettyTable(['name', 'qty'])\n_t.add_rows({rows})\n_t.align['name'] = 'l'\n_t.sortby = 'qty'\n_l = _t.get_string().splitlines()", f"len(_l) * 1000 + _l[3].index(min({rows}, key=lambda r: r[1])[0])", ["PrettyTable", "PrettyTable.add_rows", "PrettyTable.get_string"]


def rapidfuzz_best(rng):
    choices = rng.sample(WORDS, 6)
    target = rng.choice(choices)
    typo = target[:2] + target[3:] + "x"
    return "rapidfuzz", f'among the words {choices}, find the best fuzzy match for "{typo}" using the plain similarity ratio, and report its position in the list multiplied by 1000, plus its score rounded to the nearest integer', f'_m = rapidfuzz.process.extractOne("{typo}", {choices}, scorer=rapidfuzz.fuzz.ratio)', "_m[2] * 1000 + round(_m[1])", ["process.extractOne", "fuzz.ratio"]


def rapidfuzz_distance(rng):
    a, b = rng.sample(WORDS, 2)
    c, d = rng.sample(WORDS, 2)
    return "rapidfuzz", f'compute the Levenshtein distance between "{a}" and "{b}" multiplied by 100, plus the length of the longest common subsequence similarity (LCSseq similarity) between "{c}" and "{d}"', "", f'rapidfuzz.distance.Levenshtein.distance("{a}", "{b}") * 100 + rapidfuzz.distance.LCSseq.similarity("{c}", "{d}")', ["distance.Levenshtein", "distance.LCSseq"]


def pygtrie_prefix(rng):
    words = rng.sample(WORDS, 7) + ["harp", "hard", "mead", "quart"]
    prefix = rng.choice(["ha", "me", "qu", "h", "m"])
    return "pygtrie", f'store the words {words} in a character trie, each with its length as the value, and report the number of stored words that start with "{prefix}" multiplied by 100, plus the sum of their values', f'_t = pygtrie.CharTrie()\nfor _w in {words}:\n    _t[_w] = len(_w)\n_v = _t.values(prefix="{prefix}")', "len(_v) * 100 + sum(_v)", ["CharTrie", "CharTrie.values"]


def pygtrie_longest(rng):
    keys = ["a", "ab", "abc", "b", "bc", "bcd", "abd"]
    stored = rng.sample(keys, 5)
    query = rng.choice(["abcde", "bcdef", "abdxy", "bxyz"])
    return "pygtrie", f'store the keys {stored} in a character trie, each with its length as the value, and report the length of the longest stored key that is a prefix of "{query}" (0 if there is none)', f'_t = pygtrie.CharTrie()\nfor _w in {stored}:\n    _t[_w] = len(_w)\n_s = _t.longest_prefix("{query}")', "len(_s.key) if _s else 0", ["CharTrie", "CharTrie.longest_prefix"]


def tinydb_query(rng):
    rows = [{"name": rng.choice(WORDS), "qty": rng.randint(1, 50), "tag": rng.choice("abc")} for _ in range(rng.randint(6, 9))]
    k = rng.randint(10, 35)
    return "tinydb", f"insert the records {rows} into an in-memory document database and query it for the records whose qty is above {k} and whose tag is 'a' or 'b'; report the number of matches multiplied by 1000, plus the sum of their qty", f"import tinydb.storages\n_db = tinydb.TinyDB(storage=tinydb.storages.MemoryStorage)\n_db.insert_multiple({rows})\n_q = tinydb.Query()\n_m = _db.search((_q.qty > {k}) & ((_q.tag == 'a') | (_q.tag == 'b')))", "len(_m) * 1000 + sum(r['qty'] for r in _m)", ["TinyDB", "Query", "storages.MemoryStorage"]


def haversine_km(rng):
    a = (round(rng.uniform(-60, 60), 2), round(rng.uniform(-170, 170), 2))
    b = (round(rng.uniform(-60, 60), 2), round(rng.uniform(-170, 170), 2))
    return "haversine", f"compute the great-circle distance between the (latitude, longitude) points {a} and {b} in nautical miles and report it rounded to the nearest integer", "", f"round(haversine.haversine({a}, {b}, unit=haversine.Unit.NAUTICAL_MILES))", ["haversine", "Unit"]


def holidays_count(rng):
    country = rng.choice(["US", "DE", "FR", "TR", "JP"])
    year = rng.choice([2023, 2024, 2025])
    return "holidays", f"count the public holidays of the country with code {country} in {year}, and report that count multiplied by 100, plus the number of them that fall on a Saturday or Sunday", f"_h = holidays.country_holidays('{country}', years={year})", "len(_h) * 100 + sum(1 for d in _h if d.weekday() >= 5)", ["country_holidays"]


def convertdate_hebrew(rng):
    y, m, d = rng.randint(1990, 2030), rng.randint(1, 12), rng.randint(1, 28)
    return "convertdate", f"convert the Gregorian date {y}-{m:02d}-{d:02d} to the Hebrew calendar and to the Islamic calendar, and report the Hebrew year multiplied by 10000, plus the Islamic month multiplied by 100, plus the Islamic day", f"import convertdate.hebrew\nimport convertdate.islamic\n_a = convertdate.hebrew.from_gregorian({y}, {m}, {d})\n_b = convertdate.islamic.from_gregorian({y}, {m}, {d})", "_a[0] * 10000 + _b[1] * 100 + _b[2]", ["hebrew.from_gregorian", "islamic.from_gregorian"]


def pycountry_lookup(rng):
    codes = rng.sample(["TR", "DE", "JP", "BR", "ZA", "NO", "IN", "MX", "KR", "EG"], 4)
    return "pycountry", f"look up the countries with the two-letter codes {codes} and report the sum of their numeric ISO codes multiplied by 100, plus the total length of their three-letter codes' first letters' alphabet positions (a=1 ... z=26)", f"_c = [pycountry.countries.get(alpha_2=code) for code in {codes}]", "sum(int(c.numeric) for c in _c) * 100 + sum(ord(c.alpha_3[0].lower()) - 96 for c in _c)", ["countries"]


def titlecase_text(rng):
    ws = rng.sample(WORDS, 4)
    text = f"the {ws[0]} of the {ws[1]} and a {ws[2]} in an {ws[3]}"
    return "titlecase", f'put the text "{text}" in title case following English style rules for small words, and report the number of upper-case letters in the result multiplied by 100, plus the number of words that stay entirely lower-case', f'_t = titlecase.titlecase("{text}")', "sum(1 for ch in _t if ch.isupper()) * 100 + sum(1 for w in _t.split() if w.islower())", ["titlecase"]


def emoji_codes(rng):
    names = rng.sample([":red_heart:", ":thumbs_up:", ":rocket:", ":fire:", ":sparkles:", ":snowflake:", ":sun:", ":pizza:"], 3)
    text = f"go {names[0]} now {names[1]} or {names[2]}"
    return "emoji", f'replace the emoji shortcodes in the text "{text}" with the actual emoji, and report the number of emoji in the result multiplied by 1000, plus the length of the result', f'_t = emoji.emojize("{text}")', "emoji.emoji_count(_t) * 1000 + len(_t)", ["emojize", "emoji_count"]


def wcwidth_cells(rng):
    text = rng.choice(["コンニチハ world", "한국어 text", "中文 and ascii", "ＦＵＬＬ width", "café 日本"]) + " " + rng.choice(WORDS)
    return "wcwidth", f'report the number of terminal cells the text "{text}" occupies when printed (wide characters take two cells), multiplied by 100, plus the number of its characters that are two cells wide', "", f'wcwidth.wcswidth("{text}") * 100 + sum(1 for ch in "{text}" if wcwidth.wcwidth(ch) == 2)', ["wcswidth", "wcwidth"]


def stdnum_check(rng):
    base = [str(rng.randint(100000000, 999999999)) + "0" for _ in range(3)]
    return "stdnum", f"for each of the digit strings {base}, compute the Luhn check digit that would have to be appended to it, and report the three check digits read as one three-digit number; then add 1000 for each of the original strings that is itself valid under the Luhn checksum", "import stdnum.luhn", f"int(''.join(stdnum.luhn.calc_check_digit(s) for s in {base})) + 1000 * sum(1 for s in {base} if stdnum.luhn.is_valid(s))", ["luhn.calc_check_digit", "luhn.is_valid"]


def bitarray_ops(rng):
    a = "".join(rng.choice("01") for _ in range(rng.randint(12, 18)))
    b = "".join(rng.choice("01") for _ in range(len(a)))
    return "bitarray", f'take the bit strings "{a}" and "{b}", compute their bitwise XOR, and report the number of one-bits in the result multiplied by 100, plus the position of the first one-bit in the result (use -1 if there is none)', f'_x = bitarray.bitarray("{a}") ^ bitarray.bitarray("{b}")', "_x.count(1) * 100 + _x.find(1)", ["bitarray"]


def isoweek_days(rng):
    year, week = rng.randint(2020, 2027), rng.randint(1, 52)
    return "isoweek", f"take ISO week {week} of {year} and the week 5 weeks after it, and report the day of the month of the first week's Thursday multiplied by 10000, plus the later week's Sunday as month*100 + day", f"_w = isoweek.Week({year}, {week})\n_l = _w + 5", "_w.thursday().day * 10000 + _l.sunday().month * 100 + _l.sunday().day", ["Week"]


def pytimeparse_sum(rng):
    parts = [f"{rng.randint(1, 5)}h{rng.randint(1, 59)}m", f"{rng.randint(1, 3)} days, {rng.randint(1, 23)}:{rng.randint(10, 59)}:{rng.randint(10, 59)}", f"{rng.randint(1, 90)} mins", f"{rng.randint(1, 4)}w {rng.randint(1, 6)}d"]
    chosen = rng.sample(parts, 3)
    return "pytimeparse", f"parse each of the time expressions {chosen} into seconds and report the sum", "", f"sum(int(pytimeparse.parse(t)) for t in {chosen})", ["parse"]


def humanfriendly_size(rng):
    sizes = [f"{rng.randint(1, 900)} {rng.choice(['KB', 'MB', 'KiB', 'MiB', 'GB'])}" for _ in range(3)]
    return "humanfriendly", f"parse each of the sizes {sizes} into bytes (KB is 1000 bytes, KiB is 1024 bytes) and report the sum modulo 1000003", "", f"sum(humanfriendly.parse_size(s) for s in {sizes}) % 1000003", ["parse_size"]


def humanfriendly_span(rng):
    n = rng.randint(4000, 900000)
    return "humanfriendly", f"render {n} seconds as a human-readable time span and report the number of characters of that text multiplied by 100, plus the number of commas in it", f"_t = humanfriendly.format_timespan({n})", "len(_t) * 100 + _t.count(',')", ["format_timespan"]


TEMPLATES = [
    nx_shortest, nx_components, nx_topo, pyparsing_sum, sqlparse_tokens, sqlparse_format, pypika_query, jsonpatch_apply,
    jsonpatch_make, jsonpointer_resolve, jsonschema_errors, tomlkit_edit, yaml_load, prettytable_render, rapidfuzz_best,
    rapidfuzz_distance, pygtrie_prefix, pygtrie_longest, tinydb_query, haversine_km, holidays_count, convertdate_hebrew,
    pycountry_lookup, titlecase_text, emoji_codes, wcwidth_cells, stdnum_check, bitarray_ops, isoweek_days, pytimeparse_sum,
    humanfriendly_size, humanfriendly_span,
]


def make_task(seed: int) -> dict:
    template = TEMPLATES[seed % len(TEMPLATES)]
    rng = random.Random(seed * 6151 + 37)
    package, goal, setup, expression, names = template(rng)
    lines = [f"import {package}"] + ([setup] if setup else []) + [f"answer = {expression}"]
    return {
        "id": f"u{seed}", "seed": seed, "suite": "real-train2", "library": package, "kinds": [f"real:{package}"], "steps": 1,
        "task": f"Using the library, {goal}. Submit the resulting integer.", "solution": "\n".join(lines),
        "source": "", "image": IMAGE, "api_reference": "", "template": template.__name__, "names": names,
    }
