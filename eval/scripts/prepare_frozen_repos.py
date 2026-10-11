"""Materialize the paper's frozen task sets at their exact base commits.

This is the safe entry point for replication. It never resamples an upstream
dataset. It writes local copies of every selected JSONL with relocated
``repo_path`` fields, then restores the repositories named in the canonical
original-issue file. Prose/code-stripped variants share task IDs and checkouts.

Examples (run from the repository/artifact root):

    # Exact paper panels: 100 Verified tasks and the first 50 SWE-rebench tasks.
    python -m eval.scripts.prepare_frozen_repos --suite paper --root /data/structret

    # Materialize all 100 frozen SWE-rebench tasks rather than the paper's 50.
    python -m eval.scripts.prepare_frozen_repos --suite rebench --root /data/structret

    # Validate existing checkouts without cloning or changing anything.
    python -m eval.scripts.prepare_frozen_repos --suite paper --root /data/structret --check
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval" / "datasets"

GROUPS = {
    "verified": {
        "files": (
            "swebench_100.jsonl",
            "graphify_100.jsonl",
            "swebench_100_prose_stripped.jsonl",
        ),
        "canonical": "swebench_100.jsonl",
        "paper_limit": 100,
    },
    "rebench": {
        "files": (
            "swe_rebench_100.jsonl",
            "swe_rebench_100_prose.jsonl",
        ),
        "canonical": "swe_rebench_100.jsonl",
        "paper_limit": 50,
    },
}


def _run(args: list[str], *, require_success: bool = True) -> int:
    print("+ " + " ".join(args))
    result = subprocess.run(args, cwd=ROOT)
    if require_success and result.returncode:
        raise SystemExit(result.returncode)
    return result.returncode


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=("paper", "verified", "rebench", "all"),
                    default="paper",
                    help="paper = Verified 100 + first 50 Rebench; all = all 100 in both")
    ap.add_argument("--root", required=True, type=Path,
                    help="local data root; repositories are created under <root>/repos")
    ap.add_argument("--check", action="store_true",
                    help="validate checkout existence and exact HEADs; clone nothing")
    args = ap.parse_args()

    selected = ("verified", "rebench") if args.suite in ("paper", "all") else (args.suite,)
    failed_checks = 0
    for name in selected:
        spec = GROUPS[name]
        print(f"\n[{name}] relocating frozen task files")
        for filename in spec["files"]:
            src = DATA / filename
            if not src.is_file():
                raise SystemExit(f"missing frozen task file: {src}")
            _run([
                sys.executable, "-m", "eval.scripts.relocate_tasks",
                "--dataset", str(src), "--root", str(args.root),
            ])

        canonical = DATA / str(spec["canonical"])
        local = canonical.with_name(canonical.stem + ".local.jsonl")
        limit = int(spec["paper_limit"]) if args.suite == "paper" else 0
        command = [
            sys.executable, "-m", "eval.scripts.restore_repos",
            "--dataset", str(local),
        ]
        if limit:
            command += ["--limit", str(limit)]
        if args.check:
            command.append("--check")
        print(f"[{name}] {'checking' if args.check else 'restoring'} "
              f"{'first ' + str(limit) if limit else 'all 100'} frozen repositories")
        rc = _run(command, require_success=not args.check)
        failed_checks += int(rc != 0)

    if failed_checks:
        print(f"\nCheckout validation failed for {failed_checks} suite(s).")
        raise SystemExit(1)
    print("\nDone. Use the generated *.local.jsonl files for every rerun; "
          "the original frozen files remain unchanged.")


if __name__ == "__main__":
    main()
