"""The final test on real third-party packages (realtest_requirements.txt).

Written on 7 December, after training was planned and before any model was run on it. None of its packages is in
realpkg.py (the development set), realtrain.py, realtrain2.py or realtrain3.py, and no row of any training set
comes from it. It is run once per model for the report; nothing is tuned on its results.
"""

from __future__ import annotations

import random

WORDS = ["harbor", "lantern", "meadow", "quartz", "saffron", "thimble", "walnut", "zephyr", "orchid", "pebble", "ribbon", "cobalt"]
IMAGE = "replscout-realtest:1"


def _ints(rng, low, high, a=1, b=60):
    return [rng.randint(a, b) for _ in range(rng.randint(low, high))]


def jsonpath_sum(rng):
    data = {"store": {"book": [{"title": rng.choice(WORDS), "price": rng.randint(1, 60), "tags": rng.sample(WORDS, rng.randint(1, 3))} for _ in range(rng.randint(3, 5))]}}
    k = rng.randint(10, 40)
    return "jsonpath_ng", f"in the data {data}, use a JSONPath expression to find the price of every book, and report the sum of the prices above {k} multiplied by 10, plus the number of prices found", f"import jsonpath_ng\n_p = [m.value for m in jsonpath_ng.parse('$.store.book[*].price').find({data})]", f"sum(p for p in _p if p > {k}) * 10 + len(_p)"


def jsonpath_update(rng):
    data = {"items": [{"qty": rng.randint(1, 20)} for _ in range(rng.randint(3, 5))]}
    v = rng.randint(50, 99)
    return "jsonpath_ng", f"in the data {data}, use a JSONPath expression to set the qty of every item to {v} (updating the data in place through the expression) and report the sum of all qty values afterwards multiplied by 10, plus the number of items", f"import jsonpath_ng\n_d = {data}\njsonpath_ng.parse('$.items[*].qty').update(_d, {v})", "sum(i['qty'] for i in _d['items']) * 10 + len(_d['items'])"


def dictdiffer_count(rng):
    a = {"name": rng.choice(WORDS), "size": {"w": rng.randint(1, 9), "h": rng.randint(1, 9)}, "tags": rng.sample(WORDS, 3), "v": 1}
    b = {"name": rng.choice([a["name"], rng.choice(WORDS)]), "size": {"w": a["size"]["w"] + rng.randint(0, 1), "h": a["size"]["h"] + 1}, "tags": a["tags"][: rng.randint(1, 3)]}
    for key in rng.sample(["extra", "more", "v"], rng.randint(0, 2)):
        b[key] = rng.randint(1, 9)
    return "dictdiffer", f"compute the list of differences between the dictionaries {a} and {b} and report the number of 'change' entries multiplied by 100, plus the number of 'add' entries multiplied by 10, plus the number of 'remove' entries", "_d = list(dictdiffer.diff(" + repr(a) + ", " + repr(b) + "))", "sum(1 for e in _d if e[0] == 'change') * 100 + sum(1 for e in _d if e[0] == 'add') * 10 + sum(1 for e in _d if e[0] == 'remove')"


def dictdiffer_patch(rng):
    a = {"x": rng.randint(1, 50), "y": {"z": rng.randint(1, 50)}, "w": rng.sample(WORDS, 2)}
    b = {"x": a["x"] + 3, "y": {"z": a["y"]["z"], "q": 7}, "w": a["w"]}
    return "dictdiffer", f"compute the differences that turn {a} into {b}, apply them to a fresh copy of the first dictionary with the package's patch function, and report x of the result multiplied by 100, plus q inside y", "_r = dictdiffer.patch(dictdiffer.diff(" + repr(a) + ", " + repr(b) + "), " + repr(a) + ")", "_r['x'] * 100 + _r['y']['q']"


def jsondiff_symbols(rng):
    a = {"a": rng.randint(1, 9), "b": rng.sample(WORDS, 3), "c": {"d": rng.randint(1, 9)}}
    b = {"a": a["a"], "b": a["b"] + [rng.choice(WORDS)], "c": {"d": a["c"]["d"] + 1}, "e": rng.randint(1, 99)}
    if rng.random() < 0.5:
        b["a"] = a["a"] + 1
    if rng.random() < 0.5:
        del b["c"]
    return "jsondiff", f"compute the difference between {a} and {b} with the package's compact syntax, and report the number of top-level keys of the difference multiplied by 10, plus the value it records for the new key 'e'", "_d = jsondiff.diff(" + repr(a) + ", " + repr(b) + ")", "len(_d) * 10 + _d['e']"


def nameparser_parts(rng):
    names = ["Dr. Juan Q. Xavier de la Vega III", "Mrs. Mary-Anne O'Brien", "Hon. John A. Kenneth Doe, Jr.", "Prof. Ada K. Lovelace", "Mr. Pieter Jan van der Berg", "Ms. Li Wei Chen", "Sir Arthur Conan Doyle"]
    n = rng.choice(names)
    return "nameparser", f"parse the person name \"{n}\" with the package and report the number of characters of its family name multiplied by 100, plus the number of characters of its given name, multiplied by 10, plus the number of characters of its title (0 if none), modulo 10", f"_n = nameparser.parse({n!r})", "len(_n.family or '') * 100 + len(_n.given or '') * 10 + len(_n.title or '') % 10"


def humps_convert(rng):
    data = {"_".join(rng.sample(WORDS, rng.randint(1, 3))) + "_id": rng.randint(1, 9) for _ in range(rng.randint(1, 3))}
    data["nested_value"] = {"_".join(["inner"] + rng.sample(WORDS, rng.randint(1, 2))): 1}
    return "humps", f"convert all the keys of {data}, nested ones included, to camelCase with the package and report the total number of uppercase letters in all the keys of the result", "_c = humps.camelize(" + repr(data) + ")\ndef _keys(d):\n    for k, v in d.items():\n        yield k\n        if isinstance(v, dict):\n            yield from _keys(v)", "sum(ch.isupper() for k in _keys(_c) for ch in k)"


def ulid_parts(rng):
    ts = rng.randint(1_600_000_000_000, 1_800_000_000_000)
    rnd = bytes(rng.randint(0, 255) for _ in range(10))
    return "ulid", f"build a ULID from the millisecond timestamp {ts} and the 10 random bytes given by the hex string \"{rnd.hex()}\", and report the sum of the character codes (ord) of its 26-character text form", f"_u = ulid.ULID.from_bytes(({ts}).to_bytes(6, 'big') + bytes.fromhex({rnd.hex()!r}))", "sum(ord(c) for c in str(_u))"


def uncertainties_prop(rng):
    a, da, b, db = rng.randint(10, 99), rng.randint(1, 9), rng.randint(10, 99), rng.randint(1, 9)
    return "uncertainties", f"with the package, multiply the quantities {a} ± {da} and {b} ± {db} (independent errors, linear propagation) and report the nominal value of the product plus its standard deviation rounded to the nearest integer", f"_p = uncertainties.ufloat({a}, {da}) * uncertainties.ufloat({b}, {db})", "round(_p.nominal_value) + round(_p.std_dev)"


def sortedcollections_value(rng):
    data = {w: rng.randint(1, 99) for w in rng.sample(WORDS, 6)}
    k = rng.randint(1, 4)
    return "sortedcollections", f"keep {data} in a dictionary sorted by value (not by key) and report the length of the key at position {k} in value order multiplied by 1000, plus the value at that position", f"_d = sortedcollections.ValueSortedDict({data})\n_k = _d.keys()[{k}]", "len(_k) * 1000 + _d[_k]"


def workalendar_days(rng):
    cal = rng.choice([("France", "workalendar.europe"), ("Germany", "workalendar.europe"), ("Turkey", "workalendar.europe"), ("Japan", "workalendar.asia")])
    m, d = rng.randint(1, 11), rng.randint(1, 28)
    n = rng.randint(5, 30)
    return "workalendar", f"with the {cal[0]} calendar of the package, add {n} working days to 2025-{m:02d}-{d:02d} and report the resulting day of the year, plus 1000 times the number of holidays the calendar has in 2025", f"import datetime\nimport {cal[1]}\n_c = {cal[1]}.{cal[0]}()\n_r = _c.add_working_days(datetime.date(2025, {m}, {d}), {n})", "_r.timetuple().tm_yday + 1000 * len(_c.holidays(2025))"


def zxcvbn_score(rng):
    pw = rng.choice(["password123", "correcthorsebatterystaple", "Tr0ub4dor&3", "qwerty", "zephyr-orchid-77!", "11111111", "Hasan1990", "lantern_quartz_pebble"])
    return "zxcvbn", f"estimate the strength of the password \"{pw}\" with the package and report its score (0 to 4) multiplied by 1000, plus the number of matched sequence parts it found, multiplied by 10, plus the integer part of log10 of the estimated guesses, modulo 10", f"_r = zxcvbn.zxcvbn({pw!r})", "_r['score'] * 1000 + len(_r['sequence']) * 10 + int(_r['guesses_log10']) % 10"


def pendulum_diff(rng):
    m1, d1, m2, d2 = rng.randint(1, 6), rng.randint(1, 28), rng.randint(7, 12), rng.randint(1, 28)
    tz1, tz2 = rng.sample(["Europe/Istanbul", "America/New_York", "Asia/Tokyo", "Europe/London"], 2)
    return "pendulum", f"with the package, take 2025-{m1:02d}-{d1:02d} 08:30 in {tz1} and 2025-{m2:02d}-{d2:02d} 20:15 in {tz2}, and report the whole months between them multiplied by 10000, plus the remaining whole days after those months, multiplied by 100, plus the whole hours of the difference modulo 100", f"_a = pendulum.datetime(2025, {m1}, {d1}, 8, 30, tz={tz1!r})\n_b = pendulum.datetime(2025, {m2}, {d2}, 20, 15, tz={tz2!r})\n_i = _b - _a", "_i.in_months() * 10000 + _i.remaining_days * 100 + _i.in_hours() % 100"


def colour_range(rng):
    a, b = rng.choice(["red", "blue", "green", "orange", "purple"]), rng.choice(["white", "black", "yellow", "cyan"])
    n = rng.randint(3, 7)
    return "colour", f"make a gradient of {n} colours from {a} to {b} with the package's colour objects (interpolating in its default colour space) and report the sum of the red, green and blue components of the middle colour (index {n // 2}), each scaled to 0..255 and rounded, plus 1000 times the number of colours", f"_g = list(colour.Color({a!r}).range_to(colour.Color({b!r}), {n}))", f"sum(round(x * 255) for x in _g[{n // 2}].rgb) + 1000 * len(_g)"


def crcmod_check(rng):
    text = " ".join(rng.sample(WORDS, 3))
    return "crcmod", f"compute the CRC-16 of the text \"{text}\" (UTF-8 bytes) with the predefined 'xmodem' CRC of the package, and report it", f"import crcmod.predefined\n_f = crcmod.predefined.mkPredefinedCrcFun('xmodem')", f"_f({text!r}.encode())"


def crockford_encode(rng):
    n = rng.randint(10**5, 10**12)
    return "base32_crockford", f"encode the integer {n} in Crockford's Base32 with a check symbol, decode it back, and report the length of the encoded text multiplied by 10**13, plus the decoded number", f"_e = base32_crockford.encode({n}, checksum=True)\n_d = base32_crockford.decode(_e, checksum=True)", "len(_e) * 10**13 + _d"


def functional_seq(rng):
    xs = _ints(rng, 8, 12)
    k = rng.randint(2, 5)
    return "functional", f"with the package's chainable sequence API, take {xs}, keep the values divisible by {k}, square them, group them by their last digit, and report the number of groups multiplied by 10000, plus the sum of the squares", f"_g = functional.seq({xs}).filter(lambda x: x % {k} == 0).map(lambda x: x * x)\n_v = _g.to_list()\n_n = _g.group_by(lambda x: x % 10).len()", "_n * 10000 + sum(_v)"


def addict_nested(rng):
    a, b, c = rng.randint(1, 50), rng.randint(1, 50), rng.randint(1, 50)
    return "addict", f"with the package's attribute-access dictionary, set config.server.port = {a}, config.server.limits.cpu = {b} and config.client.retries = {c} on an empty one (intermediate levels are created automatically), convert it to a plain dict, and report the number of top-level keys multiplied by 1000, plus port + cpu + retries", f"_c = addict.Dict()\n_c.server.port = {a}\n_c.server.limits.cpu = {b}\n_c.client.retries = {c}\n_p = _c.to_dict()", "len(_p) * 1000 + _p['server']['port'] + _p['server']['limits']['cpu'] + _p['client']['retries']"


TEMPLATES = [
    jsonpath_sum, jsonpath_update, dictdiffer_count, dictdiffer_patch, jsondiff_symbols, nameparser_parts, humps_convert,
    ulid_parts, uncertainties_prop, sortedcollections_value, workalendar_days, zxcvbn_score, pendulum_diff, colour_range,
    crcmod_check, crockford_encode, functional_seq, addict_nested,
]


def make_task(seed: int) -> dict:
    template = TEMPLATES[seed % len(TEMPLATES)]
    rng = random.Random(seed * 6151 + 43)
    package, goal, setup, expression = template(rng)
    lines = [f"import {package}"] + ([setup] if setup else []) + [f"answer = {expression}"]
    return {
        "id": f"z{seed}", "seed": seed, "suite": "real-test", "library": package, "kinds": [f"real:{package}"], "steps": 1,
        "task": f"Using the library, {goal}. Submit the resulting integer.", "solution": "\n".join(lines),
        "source": "", "image": IMAGE, "api_reference": "", "template": template.__name__,
    }
