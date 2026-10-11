"""Build a new SWE-rebench sample for a future experiment.

This is a provenance/convenience utility, not the paper-reproduction entry
point. The upstream dataset can change as monthly splits are added. To reproduce
the paper, use the committed frozen JSONL and `prepare_frozen_repos.py`.

Why this exists
---------------
SWE-rebench (Nebius) provides:
  - a wider repository population than SWE-bench Verified
  - monthly splits, allowing tasks to be selected by creation date
  - prebuilt Docker images (namespace `swerebench`) -> real pass@1 verification
  - SWE-bench-compatible schema -> our make_dataset.py already understands it

Usage
-----
    # historical defaults used to construct the frozen sample, 100 tasks
    python -m eval.scripts.make_rebench

    # explicit control
    python -m eval.scripts.make_rebench --n 150 --splits 2026_02,2026_03 --seed 7
    python -m eval.scripts.make_rebench --list-splits     # what's available now

Then run EITHER harness against the produced jsonl (no other changes needed):

    $DS = "eval/datasets/swe_rebench_100.jsonl"

    # Claude Code
    python -m eval.agent.run_claude_code --arm native    --model sonnet --dataset $DS --limit 100
    python -m eval.agent.run_claude_code --arm sg-fusion --model sonnet --dataset $DS --limit 100

    # NIM react-loop
    python -m eval.agent.run_stage --stage v --only-arms fusion bm25 grep none hybrid --dataset $DS --limit 100

Verify (WSL + Docker — note the namespace, images are NOT under `swebench/`):

    python -m eval.agent.verify --all --run-tag <tag> \
        --dataset nebius/SWE-rebench-leaderboard \
        --namespace swerebench --hf-split 2026_03

Aggregate/compare/stats are unchanged — they read run JSONs, not the dataset.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DATASET = "nebius/SWE-rebench-leaderboard"
# Historical split/date defaults used when the frozen sample was constructed.
# Dates reduce direct training-set overlap only when the evaluated model's data
# boundary is independently known; they are not by themselves proof of absence
# of all benchmark familiarity or provider-side data access.
DEFAULT_SPLITS = "2026_02,2026_03"
DEFAULT_SINCE = "2026-02-01"


def list_splits() -> None:
    try:
        from datasets import get_dataset_split_names
    except ImportError:
        sys.exit("ERROR: pip install datasets")
    names = get_dataset_split_names(DATASET)
    print(f"{DATASET} splits ({len(names)}):")
    from datasets import load_dataset
    for nm in names:
        try:
            n = len(load_dataset(DATASET, split=nm))
        except Exception:
            n = "?"
        print(f"  {nm:12} {n:>5} instances")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--splits", default=DEFAULT_SPLITS,
                    help=f"comma-separated monthly splits (default: {DEFAULT_SPLITS})")
    ap.add_argument("--since", default=DEFAULT_SINCE,
                    help="drop instances created before this date (belt-and-braces "
                         "on top of --splits; set '' to disable)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path,
                    default=Path("eval/datasets/swe_rebench_100.jsonl"))
    ap.add_argument("--list-splits", action="store_true",
                    help="print available monthly splits + sizes, then exit")
    args = ap.parse_args()

    if args.list_splits:
        list_splits()
        return

    cmd = [
        sys.executable, "eval/make_dataset.py",
        "--split", DATASET,
        "--hf-split", args.splits,
        "--n", str(args.n),
        "--seed", str(args.seed),
        "--out", str(args.out),
    ]
    if args.since:
        cmd += ["--since", args.since]

    print("Building a new SWE-rebench sample (not the frozen paper panel)")
    print(f"  dataset : {DATASET}")
    print(f"  splits  : {args.splits}   (since >= {args.since or 'n/a'})")
    print(f"  n       : {args.n}")
    print(f"  out     : {args.out}\n")
    print("  " + " ".join(cmd) + "\n")
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        sys.exit(rc)

    print(f"\nNext — run either harness against {args.out}:")
    print(f'  python -m eval.agent.run_claude_code --arm native    --model sonnet --dataset {args.out} --limit {args.n}')
    print(f'  python -m eval.agent.run_claude_code --arm sg-fusion --model sonnet --dataset {args.out} --limit {args.n}')
    print(f'  python -m eval.agent.run_stage --stage v --only-arms fusion bm25 grep none hybrid --dataset {args.out} --limit {args.n}')
    print("\nVerify (WSL+Docker) — namespace matters, images are not under swebench/:")
    print(f'  python -m eval.agent.verify --all --run-tag <tag> \\\n'
          f'      --dataset {DATASET} --namespace swerebench --hf-split {args.splits}')
    print("  (pass ALL the splits you built with, comma-separated — sampled "
          "tasks can span more months than --splits alone if --since widened "
          "the pool; verify.py merges every listed split so no instance is "
          "reported missing)")


if __name__ == "__main__":
    main()
