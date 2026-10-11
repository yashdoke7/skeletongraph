"""Compare a recomputed paper-results snapshot with the shipped reference.

The sole permitted difference in the anonymous artifact is the unreported
`release.rows.all_tool_chars` value: anonymized tool names are shorter. No
reported paper value is exempted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


IGNORED = {"release.rows.all_tool_chars"}


def _walk(a, b, path=""):
    if path in IGNORED:
        return []
    if type(a) is not type(b):
        return [(path, a, b)]
    if isinstance(a, dict):
        out = []
        for key in sorted(a.keys() | b.keys()):
            child = f"{path}.{key}" if path else key
            if key not in a or key not in b:
                out.append((child, a.get(key, "<missing>"), b.get(key, "<missing>")))
            else:
                out.extend(_walk(a[key], b[key], child))
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [(path + ".length", len(a), len(b))]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(_walk(x, y, f"{path}[{i}]"))
        return out
    return [] if a == b else [(path, a, b)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("actual", type=Path, help="new JSON from paper_analysis")
    ap.add_argument("--expected", type=Path,
                    default=Path("eval/results_summary.json"))
    args = ap.parse_args()
    expected = json.loads(args.expected.read_text(encoding="utf-8"))
    actual = json.loads(args.actual.read_text(encoding="utf-8"))
    diffs = _walk(expected, actual)
    if diffs:
        print(f"FAILED: {len(diffs)} unexpected difference(s)")
        for path, old, new in diffs[:20]:
            print(f"  {path}: expected={old!r} actual={new!r}")
        raise SystemExit(1)
    print("paper results: all reported values reproduce exactly")
    print("ignored: release.rows.all_tool_chars (unreported anonymized-string length)")


if __name__ == "__main__":
    main()
