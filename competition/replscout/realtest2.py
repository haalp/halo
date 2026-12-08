"""A second, fresh final test on real third-party packages (realtest2_requirements.txt).

Written on 8 December, after the first real-package test (realtest.py) had been used to diagnose v14, and before any
model was run on it. None of its packages is in realpkg.py, realtrain.py, realtrain2.py, realtrain3.py or realtest.py,
and no row of any training set comes from it. It is run once per model for the report; nothing is tuned on it. Before any model ran on it, two task texts were
reworded so that they read one way only (dmp_match, hyperlink_click); their answers did not change.
"""

from __future__ import annotations

import random

WORDS = ["harbor", "lantern", "meadow", "quartz", "saffron", "thimble", "walnut", "zephyr", "orchid", "pebble", "ribbon", "cobalt"]
IMAGE = "replscout-realtest2:1"


def dmp_distance(rng):
    a = " ".join(rng.sample(WORDS, 4))
    words = a.split()
    words[rng.randrange(4)] = rng.choice(WORDS)
    if rng.random() < 0.5:
        words.insert(rng.randrange(5), rng.choice(WORDS))
    b = " ".join(words)
    return "diff_match_patch", f"compute a character-level diff that turns \"{a}\" into \"{b}\", apply the package's semantic cleanup to it, and report the Levenshtein distance the package computes from the cleaned diff multiplied by 100, plus the number of insertion parts in the cleaned diff", "_m = diff_match_patch.diff_match_patch()\n_d = _m.diff_main(" + repr(a) + ", " + repr(b) + ")\n_m.diff_cleanupSemantic(_d)", "_m.diff_levenshtein(_d) * 100 + sum(1 for op, _ in _d if op == 1)"


def dmp_patch(rng):
    a = " ".join(rng.sample(WORDS, 6))
    b = a.replace(a.split()[2], rng.choice(WORDS).upper())
    c = a + " " + rng.choice(WORDS)
    return "diff_match_patch", f"make patches that turn \"{a}\" into \"{b}\", apply them to the different text \"{c}\", and report the number of patches multiplied by 1000, plus the length of the patched text", "_m = diff_match_patch.diff_match_patch()\n_p = _m.patch_make(" + repr(a) + ", " + repr(b) + ")\n_t, _ok = _m.patch_apply(_p, " + repr(c) + ")", "len(_p) * 1000 + len(_t)"


def voluptuous_count(rng):
    records = []
    for _ in range(rng.randint(5, 8)):
        r = {}
        if rng.random() < 0.85:
            r["age"] = rng.choice([rng.randint(10, 80), str(rng.randint(20, 40))])
        if rng.random() < 0.7:
            r["name"] = rng.choice([rng.choice(WORDS), rng.randint(1, 9)])
        records.append(r)
    lo, hi = rng.randint(16, 21), rng.randint(55, 70)
    return "voluptuous", f"validate each of the records {records} against a schema of the package in which 'age' is a required int between {lo} and {hi} inclusive and 'name' an optional str (no other keys allowed), and report the number of records that pass multiplied by 10, plus the number that fail", f"_s = voluptuous.Schema({{voluptuous.Required('age'): voluptuous.All(int, voluptuous.Range(min={lo}, max={hi})), voluptuous.Optional('name'): str}})\ndef _ok(r):\n    try:\n        _s(r)\n        return True\n    except voluptuous.Invalid:\n        return False\n_v = [_ok(r) for r in {records!r}]", "sum(_v) * 10 + sum(not x for x in _v)"


def cron_words(rng):
    expr = rng.choice(["*/5 * * * *", "0 9 * * 1-5", "30 18 1 * *", "15 2 * * 0", "0 */3 * * *", "45 6 1,15 * *", "0 0 1 1 *", "10 22 * * 5"])
    return "cron_descriptor", f"describe the cron expression \"{expr}\" in English with the package's default options, and report the number of words of the description multiplied by 100, plus its number of characters", f"_t = cron_descriptor.get_description({expr!r})", "len(_t.split()) * 100 + len(_t)"


def pathspec_match(rng):
    patterns = rng.sample(["*.log", "build/", "!keep.log", "docs/**/*.md", "/config.yml", "tmp*", "__pycache__/"], 4)
    paths = rng.sample(["app.log", "keep.log", "build/out.bin", "src/build/x.o", "docs/a/b/readme.md", "docs/top.md", "config.yml", "src/config.yml", "tmpfile", "src/tmp1/a.py", "src/__pycache__/m.pyc", "main.py"], 8)
    return "pathspec", f"using the gitignore-style patterns {patterns} with the package (git's own matching rules), report how many of the paths {paths} are ignored multiplied by 100, plus the number that are not", f"_s = pathspec.GitIgnoreSpec.from_lines({patterns!r})\n_m = [_s.match_file(p) for p in {paths!r}]", "sum(_m) * 100 + sum(not x for x in _m)"


def construct_parse(rng):
    a, b = rng.randint(256, 65535), rng.randint(0, 255)
    s = rng.choice(WORDS)
    raw = a.to_bytes(2, "big") + bytes([b]) + bytes([len(s)]) + s.encode()
    return "construct", f"declare with the package a structure of an unsigned big-endian 16-bit field a, an unsigned 8-bit field b and a UTF-8 string prefixed by its unsigned 8-bit length, parse the bytes given by the hex string \"{raw.hex()}\" with it, and report a multiplied by 1000, plus b, plus 10**9 times the length of the string", f"_s = construct.Struct('a' / construct.Int16ub, 'b' / construct.Int8ub, 's' / construct.PascalString(construct.Int8ub, 'utf8'))\n_r = _s.parse(bytes.fromhex({raw.hex()!r}))", "_r.a * 1000 + _r.b + 10**9 * len(_r.s)"


def semver_select(rng):
    vs = sorted({f"{rng.randint(1, 3)}.{rng.randint(0, 9)}.{rng.randint(0, 20)}" for _ in range(9)})
    lo = rng.choice([v for v in vs if v.startswith(("1.", "2."))] or vs[:1])
    major = int(lo.split(".")[0])
    req = f">={lo},<{major + 1}.0.0"
    return "semantic_version", f"among the versions {vs}, keep those matching the requirement \"{req}\" in the package's simple specification syntax, and report the number of matching versions multiplied by 100, plus the patch number of the highest matching one", f"_s = semantic_version.SimpleSpec({req!r})\n_m = [v for v in map(semantic_version.Version, {vs!r}) if v in _s]", "len(_m) * 100 + max(_m).patch"


def cerberus_errors(rng):
    schema = {"name": {"type": "string", "minlength": 4, "required": True}, "age": {"type": "integer", "min": 18}, "email": {"type": "string", "regex": "^[a-z]+@[a-z]+\\.com$"}, "tags": {"type": "list", "maxlength": 2}}
    doc = {"name": rng.choice(["Al", "Ada", rng.choice(WORDS)]), "age": rng.choice([15, 30, "40"]), "email": rng.choice(["ada@mail.com", "Ada@mail.com", "bob@site.org"])}
    if rng.random() < 0.6:
        doc["tags"] = rng.sample(WORDS, rng.randint(1, 4))
    if rng.random() < 0.4:
        doc["extra"] = 1
    return "cerberus", f"validate the document {doc} against the schema {schema} (written in the package's rule syntax; unknown fields are not allowed) with the package's validator, and report the number of fields that have errors multiplied by 10, plus 1 if the document is valid", f"_v = cerberus.Validator({schema!r})\n_ok = _v.validate({doc!r})", "len(_v.errors) * 10 + int(_ok)"


def docstring_counts(rng):
    params = rng.sample(["path", "mode", "retries", "timeout", "verbose", "encoding"], rng.randint(1, 4))
    raises = rng.sample(["ValueError", "KeyError", "OSError"], rng.randint(0, 2))
    lines = ["Open a resource and read it.", "", "Args:"] + [f"    {p}: The {p} to use." for p in params]
    if rng.random() < 0.6:
        lines += ["", "Returns:", "    The content as text."]
    if raises:
        lines += ["", "Raises:"] + [f"    {r}: When the {r[:-5].lower()} case happens." for r in raises]
    doc = "\n".join(lines)
    return "docstring_parser", f"parse the Google-style docstring {doc!r} with the package and report the number of parameters it documents multiplied by 100, plus the number of exceptions it documents multiplied by 10, plus 1 if it documents a return value", f"_d = docstring_parser.parse({doc!r})", "len(_d.params) * 100 + len(_d.raises) * 10 + int(_d.returns is not None)"


def itsdangerous_sign(rng):
    value, key = "-".join(rng.sample(WORDS, 2)), rng.choice(WORDS) + str(rng.randint(10, 99))
    return "itsdangerous", f"sign the text \"{value}\" with the package's plain (not timestamped) signer using the secret key \"{key}\" and default settings, and report the sum of the character codes (ord) of the signature part after the separator, plus 1000 times the length of the whole signed text", f"_s = itsdangerous.Signer({key!r}).sign({value!r}).decode()\n_sig = _s.rsplit('.', 1)[1]", "sum(map(ord, _sig)) + 1000 * len(_s)"


def uritemplate_expand(rng):
    template = rng.choice(["https://api.example.com/users/{user}/repos{?page,per_page,sort}", "https://example.com/search{?q,lang}{&tags*}", "https://example.com{/path*}{?x,y}"])
    variables = {"user": rng.choice(WORDS), "page": rng.randint(1, 9), "sort": rng.choice(["name", "date"]), "q": " ".join(rng.sample(WORDS, 2)), "lang": "en", "tags": rng.sample(WORDS, 2), "path": rng.sample(WORDS, 2), "x": rng.randint(1, 9)}
    return "uritemplate", f"expand the URI template \"{template}\" with the variables {variables} using the package, and report the number of characters of the result multiplied by 10, plus the number of '&' characters in it", f"_u = uritemplate.expand({template!r}, {variables!r})", "len(_u) * 10 + _u.count('&')"


def hyperlink_edit(rng):
    url = f"https://{rng.choice(WORDS)}.example.org/a/b/c?x={rng.randint(1, 9)}&y={rng.choice(WORDS)}#top"
    seg, key, val = rng.choice(WORDS), rng.choice(["page", "lang", "x"]), rng.choice(WORDS)
    return "hyperlink", f"with the package's URL objects, parse \"{url}\", add the path segment \"{seg}\" as a child, set the query parameter {key} to \"{val}\" (replacing any existing value), drop the fragment, and report the number of characters of the resulting text multiplied by 10, plus the number of query parameters", f"_u = hyperlink.URL.from_text({url!r}).child({seg!r}).set({key!r}, {val!r}).replace(fragment='')", "len(_u.to_text()) * 10 + len(_u.query)"


def geodesic_km(rng):
    lat1, lon1, lat2, lon2 = rng.uniform(-60, 60), rng.uniform(-170, 170), rng.uniform(-60, 60), rng.uniform(-170, 170)
    lat1, lon1, lat2, lon2 = (round(x, 2) for x in (lat1, lon1, lat2, lon2))
    return "geographiclib", f"compute the geodesic between ({lat1}, {lon1}) and ({lat2}, {lon2}) (latitude, longitude in degrees) on the WGS84 ellipsoid with the package, and report the distance in whole kilometres (rounded down) multiplied by 1000, plus the initial azimuth in whole degrees (rounded down after bringing it into 0 to 360)", f"import geographiclib.geodesic\n_g = geographiclib.geodesic.Geodesic.WGS84.Inverse({lat1}, {lon1}, {lat2}, {lon2})", "int(_g['s12'] // 1000) * 1000 + int(_g['azi1'] % 360)"


def word2number_sum(rng):
    phrases = rng.sample(["two thousand and forty five", "nineteen", "three hundred twelve", "one million two hundred thousand", "eighty eight", "seven thousand seven", "sixty", "four hundred and four", "twelve thousand three hundred"], 4)
    return "word2number", f"convert each of the English number phrases {phrases} to an integer with the package and report the sum", "from word2number import w2n", f"sum(w2n.word_to_num(p) for p in {phrases!r})"


def spell_fix(rng):
    words = rng.sample(["speling", "langauge", "recieve", "adress", "begining", "calender", "definately", "goverment", "hapen", "occured", "untill", "wierd"], 4)
    return "spellchecker", f"with the package's English spell checker, find the most likely correction of each of the words {words}, and report the total number of characters of the corrections multiplied by 10, plus the number of words whose correction differs from the word itself", f"_c = [spellchecker.SpellChecker().correction(w) for w in {words!r}]", f"sum(map(len, _c)) * 10 + sum(c != w for c, w in zip(_c, {words!r}))"


def jsonmerge_append(rng):
    base = {"count": rng.randint(1, 9), "tags": rng.sample(WORDS, 2), "meta": {"a": 1}}
    head = {"count": rng.randint(10, 30), "tags": rng.sample(WORDS, rng.randint(1, 3)), "meta": {"b": 2}}
    schema = {"properties": {"tags": {"mergeStrategy": "append"}}}
    return "jsonmerge", f"merge {head} into {base} with the package, using the schema {schema} so that the 'tags' lists are appended instead of replaced, and report the number of tags in the result multiplied by 1000, plus the value of 'count' multiplied by 10, plus the number of keys in 'meta'", f"_r = jsonmerge.merge({base!r}, {head!r}, {schema!r})", "len(_r['tags']) * 1000 + _r['count'] * 10 + len(_r['meta'])"


def grapheme_count(rng):
    parts = rng.sample(["é", "\U0001F44D\U0001F3FD", "\U0001F1F9\U0001F1F7", "\U0001F468‍\U0001F469‍\U0001F467", "a", "ñ", "ñ", "क्ष"], 5)
    text = "".join(parts) + rng.choice(WORDS)
    return "grapheme", f"count the user-perceived characters (grapheme clusters) of the text {text!r} with the package, and report that count multiplied by 100, plus the number of Python code points of the text", "", f"grapheme.length({text!r}) * 100 + len({text!r})"


def asteval_program(rng):
    a, b, n = rng.randint(2, 9), rng.randint(2, 9), rng.randint(3, 8)
    prog = f"total = 0\nfor i in range({n}):\n    total += i * {a}\nresult = total * {b} + len([x for x in range({n}) if x % 2])"
    return "asteval", f"run the program {prog!r} in the package's safe expression interpreter and report the value of the variable 'result' that it leaves in the interpreter's symbol table", f"_i = asteval.Interpreter()\n_i({prog!r})", "_i.symtable['result']"


def dmp_match(rng):
    text = " ".join(rng.sample(WORDS, 6))
    word = rng.choice(text.split())
    i = rng.randrange(len(word) - 1)
    typo = word[:i] + word[i + 1] + word[i] + word[i + 2:]
    loc = max(0, text.index(word) + rng.randint(-3, 3))
    return "diff_match_patch", f"use the package's fuzzy matching (default settings) to find the best location of the pattern \"{typo}\" in the text \"{text}\", expected near position {loc}, and report that location multiplied by 10, plus the remainder of the text's length divided by 10", "_m = diff_match_patch.diff_match_patch()", f"_m.match_main({text!r}, {typo!r}, {loc}) * 10 + len({text!r}) % 10"


def voluptuous_coerce(rng):
    rec = {"n": str(rng.randint(10, 99)), "tags": rng.sample(WORDS, rng.randint(1, 4)), "ratio": str(rng.randint(1, 9)) + ".5"}
    return "voluptuous", f"validate the record {rec} with a schema of the package that coerces 'n' to int, coerces 'ratio' to float and requires 'tags' to be a list of str, and report the validated n multiplied by 100, plus the number of tags, plus 10 times the integer part of the validated ratio", "_s = voluptuous.Schema({'n': voluptuous.Coerce(int), 'ratio': voluptuous.Coerce(float), 'tags': [str]})\n_r = _s(" + repr(rec) + ")", "_r['n'] * 100 + len(_r['tags']) + 10 * int(_r['ratio'])"


def cron_12h(rng):
    expr = rng.choice(["30 18 1 * *", "15 2 * * 0", "45 6 1,15 * *", "10 22 * * 5", "0 13 * 6 *", "5 0 * * 1-5"])
    return "cron_descriptor", f"describe the cron expression \"{expr}\" in English with the package, with its 24-hour time format option switched off (12-hour times), and report the number of characters of the description multiplied by 10, plus the number of digits in it", f"_o = cron_descriptor.Options()\n_o.use_24hour_time_format = False\n_t = cron_descriptor.ExpressionDescriptor({expr!r}, _o).get_description()", "len(_t) * 10 + sum(c.isdigit() for c in _t)"


def pathspec_plain(rng):
    patterns = rng.sample(["*.tmp", "data/**", "**/cache", "*.py[co]", "out*/", "secret.txt"], 3)
    paths = rng.sample(["a.tmp", "x/y.tmp", "data/raw/1.csv", "src/data/2.csv", "cache", "lib/cache", "m.pyc", "m.pyo", "m.py", "output/r.bin", "outline.md", "secret.txt", "doc/secret.txt"], 8)
    return "pathspec", f"build the package's path specification from the gitwildmatch patterns {patterns} and report how many of the paths {paths} it matches multiplied by 100, plus the index (0-based) of the first matched path in that list, or 99 if none matches", f"_s = pathspec.PathSpec.from_lines('gitwildmatch', {patterns!r})\n_m = [_s.match_file(p) for p in {paths!r}]", "sum(_m) * 100 + (_m.index(True) if any(_m) else 99)"


def construct_build(rng):
    items = [rng.randint(0, 65535) for _ in range(rng.randint(2, 5))]
    return "construct", f"declare with the package a structure of an unsigned 8-bit count n followed by an array of n unsigned little-endian 16-bit integers, build bytes from n = {len(items)} and the items {items}, and report the length of the bytes multiplied by 10**6, plus the sum of all the byte values", f"_s = construct.Struct('n' / construct.Int8ub, 'items' / construct.Array(construct.this.n, construct.Int16ul))\n_b = _s.build(dict(n={len(items)}, items={items!r}))", "len(_b) * 10**6 + sum(_b)"


def semver_sort(rng):
    vs = rng.sample(["1.0.0", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-rc.1", "0.9.9", "1.0.1", "1.1.0-alpha", "2.0.0-rc.1"], 7)
    target = rng.choice(vs)
    return "semantic_version", f"sort the versions {vs} with the package's precedence rules (pre-releases sort before the release) and report the 0-based position of \"{target}\" in ascending order multiplied by 100, plus the number of pre-release versions in the list", f"_v = sorted(map(semantic_version.Version, {vs!r}))", f"[str(x) for x in _v].index({target!r}) * 100 + sum(1 for x in _v if x.prerelease)"


def cerberus_normalize(rng):
    a, c = str(rng.randint(10, 99)), rng.randint(1, 9)
    d = rng.randint(2, 9)
    doc = {"a": a, "c": c} if rng.random() < 0.5 else {"a": a}
    schema = {"a": {"type": "integer", "coerce": "int_coerce"}, "b": {"type": "integer", "default": d}, "c": {"type": "integer", "default": 0}}
    return "cerberus", f"normalize the document {doc} with the package's validator for a schema where 'a' is an integer coerced from text with int, 'b' an integer with default {d} and 'c' an integer with default 0, and report a multiplied by 100, plus b multiplied by 10, plus c, all taken from the normalized document", "_s = {'a': {'type': 'integer', 'coerce': int}, 'b': {'type': 'integer', 'default': " + str(d) + "}, 'c': {'type': 'integer', 'default': 0}}\n_n = cerberus.Validator(_s).normalized(" + repr(doc) + ")", "_n['a'] * 100 + _n['b'] * 10 + _n['c']"


def docstring_numpy(rng):
    params = rng.sample(["alpha", "beta", "gamma", "delta", "eps"], rng.randint(1, 4))
    summary = " ".join(rng.sample(WORDS, rng.randint(2, 5))).capitalize() + "."
    lines = [summary, "", "Parameters", "----------"]
    for p in params:
        lines += [f"{p} : float", f"    The {p} value."]
    if rng.random() < 0.5:
        lines += ["", "Returns", "-------", "float", "    The result."]
    doc = "\n".join(lines)
    return "docstring_parser", f"parse the NumPy-style docstring {doc!r} with the package and report the number of documented parameters multiplied by 100, plus the number of words in its short description multiplied by 10, plus 1 if it documents a return value", f"_d = docstring_parser.parse({doc!r})", "len(_d.params) * 100 + len(_d.short_description.split()) * 10 + int(_d.returns is not None)"


def itsdangerous_serial(rng):
    obj = {"user": rng.choice(WORDS), "id": rng.randint(1, 999), "roles": rng.sample(WORDS, 2)}
    key = rng.choice(WORDS) + "-key"
    return "itsdangerous", f"serialize and sign the object {obj} with the package's URL-safe serializer (not timestamped) using the secret key \"{key}\" and default settings, then load it back, and report the length of the signed string multiplied by 1000, plus the loaded id", f"_t = itsdangerous.URLSafeSerializer({key!r}).dumps({obj!r})\n_o = itsdangerous.URLSafeSerializer({key!r}).loads(_t)", "len(_t) * 1000 + _o['id']"


def uritemplate_names(rng):
    template = rng.choice(["https://x.org/{org}/{repo}/issues{?state,labels*,page}", "https://x.org{/ver}/items/{id}{?fields}{&sort,dir}", "{+base}/files{/path*}{?ref}", "https://x.org/u/{user}{?a,b,c}"])
    variables = {k: v for k, v in {"org": rng.choice(WORDS), "repo": rng.choice(WORDS), "state": "open", "page": rng.randint(1, 5), "id": rng.randint(1, 99), "user": rng.choice(WORDS), "a": 1, "base": "https://h.net"}.items() if rng.random() < 0.8}
    return "uritemplate", f"for the URI template \"{template}\", get the names of its variables with the package's template object, then expand it with {variables}, and report the number of distinct variable names multiplied by 1000, plus the length of the expansion", f"_t = uritemplate.URITemplate({template!r})", f"len(set(_t.variable_names)) * 1000 + len(_t.expand({variables!r}))"


def hyperlink_click(rng):
    base = f"https://{rng.choice(WORDS)}.example.com/{rng.choice(WORDS)}/{rng.choice(WORDS)}/page.html?x=1"
    rel = rng.choice(["../up.html", "./side.html?y=2", "/root/abs", "../../a/b?c=d#f", "sub/dir/"])
    return "hyperlink", f"with the package's URL objects, resolve the relative reference \"{rel}\" against the base URL \"{base}\" (as a browser would when the link is clicked), and report the number of characters of the result multiplied by 10, plus the number of entries in the path of the result as the package's URL object holds it (a trailing slash leaves an empty last entry)", f"_u = hyperlink.URL.from_text({base!r}).click({rel!r})", "len(_u.to_text()) * 10 + len(_u.path)"


def geodesic_direct(rng):
    lat, lon, azi, km = round(rng.uniform(-50, 50), 2), round(rng.uniform(-150, 150), 2), rng.randint(0, 359), rng.randint(100, 5000)
    return "geographiclib", f"starting at ({lat}, {lon}) (latitude, longitude in degrees) on the WGS84 ellipsoid, travel {km} km along the geodesic with initial azimuth {azi} degrees using the package, and report the latitude of the end point multiplied by 100 and rounded to the nearest integer", f"import geographiclib.geodesic\n_g = geographiclib.geodesic.Geodesic.WGS84.Direct({lat}, {lon}, {azi}, {km} * 1000)", "round(_g['lat2'] * 100)"


def word2number_decimal(rng):
    phrases = rng.sample(["two point five", "three hundred and one point two five", "zero point seven five", "forty two point five", "one thousand point five", "nine point one"], 3)
    return "word2number", f"convert each of the English number phrases {phrases} (some with a decimal part) to a number with the package, and report their sum multiplied by 100, rounded to the nearest integer", "from word2number import w2n", f"round(sum(w2n.word_to_num(p) for p in {phrases!r}) * 100)"


def spell_unknown(rng):
    words = rng.sample(["hello", "wrld", "meadow", "qzxv", "lantren", "orchid", "bananna", "rivr", "thimble", "zephyr"], 6)
    w = rng.choice(["wrld", "rivr", "lantren", "bananna"])
    return "spellchecker", f"with the package's English spell checker, find which of the words {words} are unknown to its dictionary, and report the number of unknown words multiplied by 100, plus the number of candidate corrections it proposes for \"{w}\"", "_c = spellchecker.SpellChecker()", f"len(_c.unknown({words!r})) * 100 + len(_c.candidates({w!r}) or [])"


def jsonmerge_version(rng):
    prices = [rng.randint(1, 99) for _ in range(rng.randint(2, 4))]
    return "jsonmerge", f"starting from nothing, merge the documents {[{'price': p} for p in prices]} one after another with the package's merger, using the schema {{'properties': {{'price': {{'mergeStrategy': 'version'}}}}}} so that every price is kept as a version, and report the number of versions of price multiplied by 1000, plus the value of the last version", "_m = jsonmerge.Merger({'properties': {'price': {'mergeStrategy': 'version'}}})\n_r = None\nfor _d in " + repr([{"price": p} for p in prices]) + ":\n    _r = _m.merge(_r, _d)", "len(_r['price']) * 1000 + _r['price'][-1]['value']"


def grapheme_slice(rng):
    parts = rng.sample(["é", "\U0001F44D\U0001F3FD", "\U0001F1F9\U0001F1F7", "a", "ñ", "ñ", "\U0001F469‍\U0001F4BB"], 6)
    text = "".join(parts)
    a, b = rng.randint(0, 2), rng.randint(3, 5)
    return "grapheme", f"take the user-perceived characters (grapheme clusters) {a} to {b} (end excluded) of the text {text!r} with the package, and report the number of Python code points of that slice multiplied by 10, plus the number of grapheme clusters of the whole text", "", f"len(grapheme.slice({text!r}, {a}, {b})) * 10 + grapheme.length({text!r})"


def asteval_errors(rng):
    exprs = rng.sample(["2 ** 10", "1 / 0", "len('quartz')", "undefined_name + 1", "sum(range(10))", "int('x')", "max(3, 7) * 2", "[1, 2][5]"], 5)
    return "asteval", f"evaluate each of the expressions {exprs} separately with the package's safe interpreter (a fresh interpreter for each), and report the number of expressions that raise an error multiplied by 1000, plus the sum of the results of those that succeed", "def _run(e):\n    i = asteval.Interpreter()\n    r = i(e)\n    return None if i.error else r\n_r = [_run(e) for e in " + repr(exprs) + "]", "sum(r is None for r in _r) * 1000 + sum(r for r in _r if r is not None)"


TEMPLATES = [
    dmp_distance, dmp_patch, voluptuous_count, cron_words, pathspec_match, construct_parse, semver_select, cerberus_errors,
    docstring_counts, itsdangerous_sign, uritemplate_expand, hyperlink_edit, geodesic_km, word2number_sum, spell_fix,
    jsonmerge_append, grapheme_count, asteval_program,
    dmp_match, voluptuous_coerce, cron_12h, pathspec_plain, construct_build, semver_sort, cerberus_normalize,
    docstring_numpy, itsdangerous_serial, uritemplate_names, hyperlink_click, geodesic_direct, word2number_decimal,
    spell_unknown, jsonmerge_version, grapheme_slice, asteval_errors,
]


def make_task(seed: int) -> dict:
    template = TEMPLATES[seed % len(TEMPLATES)]
    rng = random.Random(seed * 7919 + 61)
    package, goal, setup, expression = template(rng)
    lines = [f"import {package}"] + ([setup] if setup else []) + [f"answer = {expression}"]
    return {
        "id": f"y{seed}", "seed": seed, "suite": "real-test2", "library": package, "kinds": [f"real:{package}"], "steps": 1,
        "task": f"Using the library, {goal}. Submit the resulting integer.", "solution": "\n".join(lines),
        "source": "", "image": IMAGE, "api_reference": "", "template": template.__name__,
    }
