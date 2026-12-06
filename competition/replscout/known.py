"""Tasks on standard-library modules the model already knows: the cases where inspecting first is wasted effort.

An instance has the same shape as libgen's, with `source` empty since nothing has to be installed.
"""

from __future__ import annotations

import random

WORDS = ["harbor", "lantern", "meadow", "quartz", "saffron", "thimble", "walnut", "zephyr", "orchid", "pebble", "ribbon", "cobalt"]


def _ints(rng: random.Random, low: int, high: int, a: int = 1, b: int = 60) -> list[int]:
    return [rng.randint(a, b) for _ in range(rng.randint(low, high))]


def t_median_low(rng):
    xs = _ints(rng, 6, 9)
    return "statistics", f"find the low median of {xs}", f"statistics.median_low({xs})"


def t_mode(rng):
    xs = _ints(rng, 8, 12, 1, 6)
    return "statistics", f"count how many distinct values of {xs} are tied for most frequent", f"len(statistics.multimode({xs}))"


def t_combinations(rng):
    xs, k = _ints(rng, 6, 8, 1, 30), rng.randint(3, 7)
    return "itertools", f"count the 3-element combinations of {xs} whose sum is divisible by {k}", f"sum(1 for c in itertools.combinations({xs}, 3) if sum(c) % {k} == 0)"


def t_accumulate(rng):
    xs = _ints(rng, 5, 8)
    return "itertools", f"add up the running totals of {xs} (the sum of all of its prefix sums)", f"sum(itertools.accumulate({xs}))"


def t_comb(rng):
    n, k, m = rng.randint(20, 40), rng.randint(3, 9), rng.choice([997, 1009, 7919])
    return "math", f"compute the number of ways to choose {k} items from {n}, modulo {m}", f"math.comb({n}, {k}) % {m}"


def t_lcm(rng):
    a, b, c = (rng.randint(4, 40) for _ in range(3))
    return "math", f"compute the least common multiple of {a}, {b} and {c}", f"math.lcm({a}, {b}, {c})"


def t_isqrt(rng):
    n = rng.randint(10**6, 10**8)
    return "math", f"compute the integer square root of {n}", f"math.isqrt({n})"


def t_counter(rng):
    xs = _ints(rng, 10, 14, 1, 5)
    return "collections", f"count how many times the most common value occurs in {xs}", f"collections.Counter({xs}).most_common(1)[0][1]"


def t_deque(rng):
    xs, k = _ints(rng, 6, 9), rng.randint(1, 5)
    return "collections", f"rotate {xs} to the right by {k} positions and give its first element", f"(lambda d: (d.rotate({k}), d[0])[1])(collections.deque({xs}))"


def t_fraction(rng):
    a, b, c = (rng.randint(2, 15) for _ in range(3))
    return "fractions", f"add the fractions 1/{a}, 1/{b} and 1/{c} exactly and give the numerator of the reduced sum", f"(fractions.Fraction(1, {a}) + fractions.Fraction(1, {b}) + fractions.Fraction(1, {c})).numerator"


def t_days(rng):
    y1, m1, d1 = rng.randint(1990, 2010), rng.randint(1, 12), rng.randint(1, 28)
    y2, m2, d2 = rng.randint(2011, 2024), rng.randint(1, 12), rng.randint(1, 28)
    return "datetime", f"count the days from {y1}-{m1:02d}-{d1:02d} to {y2}-{m2:02d}-{d2:02d}", f"(datetime.date({y2}, {m2}, {d2}) - datetime.date({y1}, {m1}, {d1})).days"


def t_weekday(rng):
    y, m, d = rng.randint(1950, 2030), rng.randint(1, 12), rng.randint(1, 28)
    return "datetime", f"give the ISO weekday number (Monday is 1) of {y}-{m:02d}-{d:02d}", f"datetime.date({y}, {m}, {d}).isoweekday()"


def t_crc(rng):
    word = rng.choice(WORDS) + str(rng.randint(10, 99))
    return "zlib", f'compute the CRC-32 of the ASCII text "{word}", modulo 100000', f'zlib.crc32(b"{word}") % 100000'


def t_sha(rng):
    word = rng.choice(WORDS) + str(rng.randint(10, 99))
    return "hashlib", f'take the first 6 hexadecimal digits of the SHA-256 digest of the ASCII text "{word}" and give them as a base-10 integer', f'int(hashlib.sha256(b"{word}").hexdigest()[:6], 16)'


def t_bisect(rng):
    xs, x = sorted(_ints(rng, 7, 10)), rng.randint(1, 60)
    return "bisect", f"give the leftmost index at which {x} can be inserted into the sorted list {xs} keeping it sorted", f"bisect.bisect_left({xs}, {x})"


def t_heap(rng):
    xs = _ints(rng, 7, 10)
    return "heapq", f"add up the three largest values of {xs}", f"sum(heapq.nlargest(3, {xs}))"


def t_wrap(rng):
    text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 14)))
    width = rng.randint(14, 24)
    return "textwrap", f'count the lines that wrapping the text "{text}" to a width of {width} produces', f'len(textwrap.wrap("{text}", {width}))'


def t_month(rng):
    y, m = rng.randint(1900, 2100), rng.randint(1, 12)
    return "calendar", f"give the number of days in month {m} of the year {y}", f"calendar.monthrange({y}, {m})[1]"


def t_xor(rng):
    xs = _ints(rng, 5, 8, 1, 255)
    return "functools", f"fold {xs} with bitwise XOR", f"functools.reduce(lambda a, b: a ^ b, {xs})"


def t_vowels(rng):
    text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 6)))
    return "re", f'count the vowels (a, e, i, o, u) in "{text}"', f'len(re.findall("[aeiou]", "{text}"))'


def t_b64(rng):
    word = rng.choice(WORDS) * rng.randint(1, 3) + str(rng.randint(1, 999))
    return "base64", f'give the length of the standard Base64 encoding of the ASCII text "{word}"', f'len(base64.b64encode(b"{word}"))'


TEMPLATES = [
    t_median_low, t_mode, t_combinations, t_accumulate, t_comb, t_lcm, t_isqrt, t_counter, t_deque, t_fraction,
    t_days, t_weekday, t_crc, t_sha, t_bisect, t_heap, t_wrap, t_month, t_xor, t_vowels, t_b64,
]


def make_instance(seed: int) -> dict:
    rng = random.Random(seed * 15485863 + 3)
    template = rng.choice(TEMPLATES)
    module, goal, expression = template(rng)
    scope: dict = {}
    exec(f"import {module}", scope)
    answer = eval(expression, scope)
    return {
        "id": f"k{seed}", "seed": seed, "library": module, "source": "",
        "task": f"Using the library, {goal}. Submit the resulting integer.",
        "answer": int(answer), "solution": f"import {module}\nanswer = {expression}", "api_reference": "",
        "kinds": ["known:" + template.__name__[2:]], "steps": 1, "relevant": [], "probes": [],
        "helpful_errors": True, "public_names": 0,
    }
