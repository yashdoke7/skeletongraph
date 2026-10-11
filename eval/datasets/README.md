# Frozen task sets

These JSONL files—not a fresh download or resample—define the paper's panels.
Every row records the task ID, upstream repository, exact base commit, issue text,
local checkout path, and reference-patch file/function labels. The original
`repo_path` values are retained as provenance and will not work on another
machine; create `*.local.jsonl` copies before rerunning anything.

| file | rows | role in the paper |
|---|---:|---|
| `swebench_100.jsonl` | 100 | production-agent SWE-bench Verified panel; tightened function labels |
| `graphify_100.jsonl` | 100 | the same task-ID set, in historical order, with the labels used by retrieval-only and ReAct runs |
| `swebench_100_prose_stripped.jsonl` | 100 | same Verified tasks and deterministic code/traceback-stripped queries; used only for the stated localization diagnostic |
| `swe_rebench_100.jsonl` | 100 | frozen SWE-rebench sample; the paper uses rows 1–50 |
| `swe_rebench_100_prose.jsonl` | 100 | same SWE-rebench order with deterministic code/traceback stripping; the paper uses rows 1–50 |
| `main100_task_ids.txt` | 100 | order-independent membership cross-check for the Verified panel |

`swebench_100.jsonl` and `graphify_100.jsonl` contain the same task IDs but are
not byte-identical and are not in the same order. Their repository, base-commit,
issue, and gold-file fields agree by task ID. The production file contains later
tightened function labels; the retrieval/ReAct analyses use the historical labels
in `graphify_100.jsonl`. Analyses pair by task ID, never by row number.

## Validate without network access

From the artifact root:

```bash
python -m eval.scripts.check_artifact
```

This checks the package manifest, row counts and task-ID relations, shared task
metadata, and regeneration of both stripped-query variants. The Rebench stripped
file regenerates byte-for-byte. The Verified stripped file reproduces the exact
queries and evaluation labels; the newer production file additionally carries
`created_at` and `language` metadata that were not present when the stripped file
was frozen and were never agent inputs.

## Materialize the exact repositories

Do not run `make_dataset.py` or `make_rebench.py` to reproduce the paper: upstream
datasets can change and those commands create a new sample. Use the frozen files:

```bash
# Exact paper panels: Verified 100 and Rebench rows 1–50, including local copies
# for the original and stripped variants.
python -m eval.scripts.prepare_frozen_repos --suite paper --root /data/structret

# Optional: materialize all 100 frozen Rebench rows.
python -m eval.scripts.prepare_frozen_repos --suite rebench --root /data/structret

# Read-only validation of existing checkouts and their exact Git HEADs.
python -m eval.scripts.prepare_frozen_repos --suite paper --root /data/structret --check
```

The command writes gitignored `*.local.jsonl` files and clones each repository at
the `base_commit` recorded in the frozen row. Original and stripped variants share
the same checkout. Existing directories at a different commit or with tracked
changes are reported and never reset or overwritten.

For manual operation, `relocate_tasks.py` changes only `repo_path`, and
`restore_repos.py` materializes exactly the rows in that relocated file.

## Deterministic query stripping

The transformation removes fenced code blocks, Python traceback blocks, and
stray traceback frames. It deliberately retains file or symbol names written in
ordinary prose. No language model is involved.

```bash
python -m eval.scripts.make_prose_stripped \
  --in eval/datasets/swebench_100.jsonl \
  --out /tmp/verified-prose.jsonl
python -m eval.scripts.make_prose_stripped \
  --in eval/datasets/swe_rebench_100.jsonl \
  --out /tmp/rebench-prose.jsonl
```

The frozen Rebench text contains two strings resembling traceback markers that
the conservative transform leaves in place; `make_prose_stripped.py` reports
this rather than silently claiming complete removal.

## Origin and licensing

- **SWE-bench Verified** — Jimenez et al., *SWE-bench: Can Language Models
  Resolve Real-World GitHub Issues?* (ICLR 2024), MIT-licensed benchmark.
  <https://github.com/SWE-bench/SWE-bench>
- **SWE-rebench** — Badertdinov et al., *SWE-rebench: An Automated Pipeline for
  Task Collection and Decontaminated Evaluation of Software Engineering Agents*
  (2025), CC BY 4.0 dataset.
  <https://huggingface.co/datasets/nebius/SWE-rebench>

Issue text and source repositories retain their upstream licenses. Repository
contents are not redistributed in this package; the restore script checks them
out from their upstream Git repositories at recorded commits.
