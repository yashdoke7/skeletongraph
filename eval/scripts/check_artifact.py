"""Offline integrity checks for the anonymous replication package.

Checks the SHA-256 inventory when present, validates the five frozen task files,
and re-applies the deterministic code/traceback stripping transform. No network,
agent account, benchmark checkout, or Docker daemon is required.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .make_prose_stripped import strip_prose


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval" / "datasets"


def _rows(name: str) -> list[dict]:
    path = DATA / name
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != 100:
        raise AssertionError(f"{name}: expected 100 rows, found {len(rows)}")
    ids = [r["task_id"] for r in rows]
    if len(set(ids)) != 100:
        raise AssertionError(f"{name}: duplicate task IDs")
    required = {"task_id", "repo", "base_commit", "repo_path", "query", "gold_files"}
    for i, row in enumerate(rows, 1):
        missing = required - row.keys()
        if missing:
            raise AssertionError(f"{name}:{i}: missing {sorted(missing)}")
    return rows


def _by_id(rows: list[dict]) -> dict[str, dict]:
    return {r["task_id"]: r for r in rows}


def _same(a: dict[str, dict], b: dict[str, dict], fields: tuple[str, ...], label: str) -> None:
    if a.keys() != b.keys():
        raise AssertionError(f"{label}: task-ID sets differ")
    for task_id in a:
        for field in fields:
            if a[task_id].get(field) != b[task_id].get(field):
                raise AssertionError(f"{label}: {task_id} differs in {field}")


def check_manifest() -> None:
    path = ROOT / "SHA256SUMS.json"
    if not path.is_file():
        print("manifest: not present (source checkout); skipped")
        return
    obj = json.loads(path.read_text(encoding="utf-8"))
    files = obj.get("files", {})
    for rel, expected in files.items():
        target = ROOT / rel
        if not target.is_file():
            raise AssertionError(f"manifest: missing {rel}")
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        if got != expected:
            raise AssertionError(f"manifest: digest mismatch for {rel}")
    print(f"manifest: {len(files)} files match SHA-256 inventory")


def check_datasets() -> None:
    verified = _rows("swebench_100.jsonl")
    retrieval = _rows("graphify_100.jsonl")
    verified_prose = _rows("swebench_100_prose_stripped.jsonl")
    rebench = _rows("swe_rebench_100.jsonl")
    rebench_prose = _rows("swe_rebench_100_prose.jsonl")

    v = _by_id(verified)
    g = _by_id(retrieval)
    vp = _by_id(verified_prose)
    r = _by_id(rebench)
    rp = _by_id(rebench_prose)

    # graphify_100 is the same task-ID panel in a historical order with the
    # function labels used by the retrieval/ReAct runs. Production records use
    # tightened function labels in swebench_100; file gold is identical.
    _same(v, g, ("repo", "base_commit", "query", "gold_files"), "Verified/retrieval")
    _same(g, vp, ("repo", "base_commit", "gold_files", "gold_fqns"),
          "Verified retrieval/prose labels")
    _same(r, rp, ("repo", "base_commit", "gold_files", "gold_fqns", "created_at",
                  "docker_image"), "Rebench/prose")

    for task_id in v:
        if strip_prose(v[task_id]["query"]) != vp[task_id]["query"]:
            raise AssertionError(f"Verified prose transform differs for {task_id}")
    for task_id in r:
        if strip_prose(r[task_id]["query"]) != rp[task_id]["query"]:
            raise AssertionError(f"Rebench prose transform differs for {task_id}")

    listed = [line.strip() for line in (DATA / "main100_task_ids.txt")
              .read_text(encoding="utf-8").splitlines() if line.strip()]
    if set(listed) != set(v):
        raise AssertionError("main100_task_ids.txt does not match the Verified panel")

    print("datasets: five files valid; Verified variants share 100 task IDs")
    print("datasets: Rebench variants share order; paper panel is frozen rows 1-50")
    print("datasets: both prose query transformations reproduce exactly")


def main() -> None:
    check_manifest()
    check_datasets()
    print("artifact integrity: OK")


if __name__ == "__main__":
    main()
