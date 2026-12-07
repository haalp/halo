"""Print the report's table from the output directories of eval_final.sh: one column per directory.

    python report.py base=runs/base tuned=runs/v10 [hint=runs/base-hint ...]

Each cell: mean success over the three seed ranges, with the lowest and highest range in brackets;
`renamed` uses the strict metric (the renamed functions must really be called)."""

import json
import statistics
import sys
from pathlib import Path

SUITES = [("real-test", "Real PyPI packages, never trained on"), ("final", "Generated libraries, 4 unseen kinds"),
          ("heldout", "Generated libraries, 3 unseen kinds"), ("renamed", "stdlib under random names (strict)")]


def cell(directory: Path, suite: str) -> str:
    rates, steps = [], 0
    for path in sorted(directory.glob(f"{suite}-*.jsonl")):
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not records:
            continue
        key = "strict_success" if suite == "renamed" else "success"
        rates.append(100 * sum(bool(r.get(key)) for r in records) / len(records))
        steps += sum(r["end"] == "step_limit" for r in records)
    if not rates:
        return "–"
    return f"{statistics.mean(rates):.1f} [{min(rates):.0f}–{max(rates):.0f}]"


def main() -> None:
    columns = [arg.split("=", 1) for arg in sys.argv[1:]]
    print("| Suite | " + " | ".join(name for name, _ in columns) + " |")
    print("|---|" + "---|" * len(columns))
    for suite, label in SUITES:
        print(f"| {label} | " + " | ".join(cell(Path(path), suite) for _, path in columns) + " |")


if __name__ == "__main__":
    main()
