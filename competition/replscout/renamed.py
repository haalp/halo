"""Real standard-library APIs under names nobody has seen.

Each instance wraps a handful of functions of one standard-library module, and a few from others, in a
new module with random names. The documentation is the real one with the names replaced, so the task
tests reading real-world docstrings, while nothing can be recalled from the names. These tasks can be
solved without the library, so each wrapper counts its calls and the eval reads the counts. Modules are split:
the `train` half may appear in training data, the `eval` half never does.
"""

from __future__ import annotations

import importlib
import inspect
import pydoc
import random
import re

import known
from libgen import Names
from libgen2 import IMPORT_LOCK, import_library

EXPOSED = {
    "statistics": ["mean", "fmean", "median", "median_low", "median_high", "mode", "multimode", "pstdev", "stdev", "variance", "quantiles", "harmonic_mean"],
    "math": ["comb", "perm", "lcm", "gcd", "isqrt", "factorial", "prod", "ceil", "floor", "dist", "fsum"],
    "collections": ["Counter", "deque", "defaultdict", "OrderedDict", "namedtuple", "ChainMap"],
    "datetime": ["date", "timedelta", "datetime", "time"],
    "zlib": ["crc32", "adler32", "compress", "decompress"],
    "bisect": ["bisect_left", "bisect_right", "insort_left", "insort_right"],
    "textwrap": ["wrap", "fill", "shorten", "dedent", "indent"],
    "functools": ["reduce", "partial", "lru_cache", "cmp_to_key"],
    "base64": ["b64encode", "b64decode", "b32encode", "b16encode", "urlsafe_b64encode", "a85encode"],
    "itertools": ["combinations", "permutations", "accumulate", "product", "chain", "groupby", "pairwise", "combinations_with_replacement", "islice"],
    "fractions": ["Fraction"],
    "hashlib": ["sha256", "md5", "sha1", "sha512", "blake2b", "sha3_256"],
    "heapq": ["nlargest", "nsmallest", "heappush", "heappop", "heapify", "merge"],
    "calendar": ["monthrange", "isleap", "weekday", "leapdays", "monthcalendar"],
    "re": ["findall", "search", "match", "sub", "split", "fullmatch"],
}
SPLITS = {
    "train": ["statistics", "math", "collections", "datetime", "zlib", "bisect", "textwrap", "functools", "base64"],
    # hashlib is left out: its docstrings name the algorithm only by the function's own name, which is replaced.
    "eval": ["itertools", "fractions", "heapq", "calendar", "re"],
}
EXTRAS = [
    ("operator", "itemgetter"), ("operator", "attrgetter"), ("string", "capwords"), ("shlex", "split"),
    ("shlex", "quote"), ("colorsys", "rgb_to_hsv"), ("difflib", "get_close_matches"), ("fnmatch", "fnmatch"),
    ("posixpath", "normpath"), ("keyword", "iskeyword"), ("unicodedata", "name"), ("binascii", "hexlify"),
]
TEMPLATE_MODULE = {template: template(random.Random(0))[0] for template in known.TEMPLATES}

HEADER = '''import importlib as _importlib
import inspect as _inspect


_calls = {}


def _wrap(module, name, public, doc):
    target = getattr(_importlib.import_module(module), name)

    def call(*args, **kwargs):
        _calls[public] = _calls.get(public, 0) + 1
        return target(*args, **kwargs)

    call.__name__ = call.__qualname__ = public
    call.__doc__ = doc
    try:
        call.__signature__ = _inspect.signature(target)
    except (TypeError, ValueError):
        pass
    return call

'''


def make_instance(seed: int, split: str = "eval") -> dict:
    rng = random.Random(seed * 32452843 + (5 if split == "train" else 9))
    templates = [t for t in known.TEMPLATES if TEMPLATE_MODULE[t] in SPLITS[split]]
    template = rng.choice(templates)
    module, goal, expression = template(rng)
    names = Names(rng)
    lib = names.word(2, 3)
    wrapped = [(module, name) for name in EXPOSED[module]] + rng.sample(EXTRAS, rng.randint(3, 5))
    rng.shuffle(wrapped)
    public = {pair: (names.cls() if pair[1][0].isupper() else names.word()) for pair in wrapped}
    renames = {name: public[(mod, name)] for mod, name in wrapped}
    modules = sorted({mod for mod, _ in wrapped}, key=len, reverse=True)
    # A distinctive name is replaced wherever it stands; a name that is also an English word (split, match,
    # mean) only where it is called, so the prose around it stays readable.
    distinctive = [name for name in renames if "_" in name or not name.islower() or any(ch.isdigit() for ch in name)]
    plain = [name for name in renames if name not in distinctive]
    patterns = []
    if distinctive:
        patterns.append(r"\b(?P<d>" + "|".join(sorted(map(re.escape, distinctive), key=len, reverse=True)) + r")\b")
    if plain:
        patterns.append(r"\b(?P<p>" + "|".join(sorted(map(re.escape, plain), key=len, reverse=True)) + r")(?=\()")
    patterns.append(r"\b(?P<m>" + "|".join(map(re.escape, modules)) + r")\.(?=\w)")
    combined = re.compile("|".join(patterns))

    def rewrite(text: str) -> str:
        def swap(match: re.Match) -> str:
            if match.group("m"):
                return lib + "."
            return renames[match.group("d") if "d" in match.groupdict() and match.group("d") else match.group("p")]

        return combined.sub(swap, text)

    lines, summaries = [], {}
    for mod, name in wrapped:
        doc = rewrite(inspect.getdoc(getattr(importlib.import_module(mod), name)) or "")
        new = public[(mod, name)]
        summaries[new] = (doc.strip().splitlines() or [""])[0]
        lines.append(f"{new} = _wrap({mod!r}, {name!r}, {new!r}, {doc!r})")
    exported = sorted(public.values())
    source = f'"""{lib}: assorted helpers for numbers, texts, sequences and dates."""\n\n{HEADER}\n' + "\n".join(lines) + f"\n\n__all__ = {exported!r}\n"
    used = [attr for attr in dict.fromkeys(re.findall(rf"\b{module}\.(\w+)", expression))]
    solution = re.sub(rf"\b{module}\.(\w+)", lambda m: f"L.{public[(module, m.group(1))]}", expression)
    files = {f"{lib}.py": source}
    with IMPORT_LOCK:
        loaded, cleanup = import_library(lib, files)
        try:
            answer = eval(solution, {"L": loaded})
            reference = pydoc.render_doc(loaded, renderer=pydoc.plaintext)
        finally:
            cleanup()
    relevant = [public[(module, attr)] for attr in used]
    return {
        "id": f"r{seed}", "seed": seed, "suite": f"renamed-{split}", "library": lib, "source": "", "files": files,
        "task": f"Using the library, {goal}. Submit the resulting integer.", "answer": int(answer),
        "solution": f"import {lib} as L\nr1 = {solution}\nanswer = r1", "api_reference": reference,
        "kinds": [f"renamed:{module}"], "steps": 1, "relevant": [relevant],
        "summaries": {name: summaries[name] for name in relevant}, "probes": [""], "submodules": [], "undocumented": [],
        "helpful_errors": True, "public_names": len(exported),
        # The answer can be had without the library, so the eval also checks that these were really called.
        "must_call": relevant,
        # What a model recalling the real API would write: the names the standard library uses.
        "hallucinations": {public[(module, attr)]: attr for attr in used},
    }


if __name__ == "__main__":
    import sys

    instance = make_instance(int(sys.argv[1]) if len(sys.argv) > 1 else 1, sys.argv[2] if len(sys.argv) > 2 else "eval")
    print(instance["files"][instance["library"] + ".py"][:3000])
    print(instance["task"], "\n", instance["solution"], "->", instance["answer"])
