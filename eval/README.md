# Evaluation and reproduction guide

This directory contains the complete evaluation path used in *Found, but Not
Fixed*: frozen tasks, repository reconstruction, retrieval-only evaluation, the
controlled ReAct loop, production-agent drivers, execution verification, raw
records/transcripts, and paper analysis. Start with the offline reproduction;
rerunning live agents is slower, nondeterministic, and requires external accounts.

## Three distinct workflows

| workflow | task set | execution | purpose |
|---|---|---|---|
| **1. Reproduce the published analysis** | shipped frozen inputs and shipped run records | Section A only; no agents, Docker, or network | recompute the reported statistics and figures from the original evidence |
| **2. Rerun the experiment** | the same frozen task IDs and base commits | Sections B–E | execute retrieval, Claude/Codex or the controlled loop, verification, aggregation, statistics, and plots again under a newly recorded environment |
| **3. Extend the experiment** | a new, larger seeded task set | Section F, then C–E | test whether the findings persist beyond the released 100-task panels |

These are not interchangeable. Workflow 1 reproduces the paper from preserved
evidence. Workflow 2 is a fresh stochastic replication on the same tasks.
Workflow 3 changes the sample size and is therefore a new experiment. Every live
rerun or extension must use a fresh run tag and record its current agent/model
versions; it must never overwrite the released records.

Exact historical replay of a remotely served proprietary agent is not possible:
provider-side model state and account features are not archived. The records,
transcripts, prompts, tool policy, dates, and observed CLI versions are supplied
so the original experiment remains auditable.

## Layout and authoritative scripts

| path | purpose |
|---|---|
| `datasets/` | five frozen JSONL panels and their provenance |
| `scripts/check_artifact.py` | offline manifest and dataset-integrity audit |
| `scripts/prepare_frozen_repos.py` | one-command exact checkout preparation |
| `scripts/relocate_tasks.py`, `scripts/restore_repos.py` | manual checkout preparation |
| `retrieval_eval.py`, `backends/` | retrieval-only evaluation and backend adapters |
| `agent/react.py`, `agent/profiles.py`, `agent/tools.py` | controlled loop, exact prompts and tool surfaces |
| `agent/run_stage.py` | controlled-loop stage runner |
| `agent/run_claude_code.py` | Claude Code built-in/plain/shipped drivers |
| `agent/run_codex.py` | Codex CLI built-in/plain/shipped drivers |
| `agent/verify.py`, `scripts/verify_rebench.py` | SWE-bench/SWE-rebench execution verification |
| `scripts/paper_analysis.py` | paper tables and quantitative results from records/transcripts |
| `scripts/compare_results.py` | exact comparison with the shipped results snapshot |
| `scripts/funnel_strict.py` | content-exposure and function-edit funnel checks |
| `scripts/make_submission_figures.py` | submission figures from the results snapshot |
| `scripts/corpus_audit.py` | independent corpus census and paired audit |
| `docs/ARM_FLOWS.md` | final arm definitions and executable sources of truth |

Other scripts are supporting diagnostics retained because the released corpus or
paper analysis references them. They are not required for the shortest
reproduction path above.

## Versions and dependencies

- Artifact release: `1.1`.
- Retriever source base: Git tag `v0.2.0`, plus the analysis/reproduction files
  listed under `working_tree_overrides` in `SHA256SUMS.json`.
- Python: `3.11` for the study (`>=3.10` is accepted by the package).
- Controlled-loop model: `nvidia/nemotron-3-super-120b-a12b`.
- Claude model recorded by the transcripts: `claude-sonnet-5`.
- Claude Code windows: `2.1.206–2.1.211`, `2.1.211–2.1.214`, `2.1.274`, and
  `2.1.278`; mixed replacement runs are documented in the paper and records.
- Codex CLI: `0.155.0`, model `gpt-5.6-terra`, medium reasoning effort.

Install from the artifact root:

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[all]"
```

`pyproject.toml` records direct dependency bounds. A complete historical
transitive `pip freeze` was not captured, so the package does not claim
bit-for-bit reconstruction of third-party Python environments. Do not substitute
a present-day freeze and label it historical.

Additional external requirements:

- Git and network access for repository restoration.
- Docker plus Linux/WSL for execution verification.
- An OpenAI-compatible endpoint for the controlled loop, configured with
  `SG_EVAL_API_BASE`, `SG_EVAL_MODEL`, and `SG_EVAL_API_KEY`.
- Signed-in Claude Code and Codex CLIs for production-agent reruns.

## A. Recompute the paper offline

These commands use the shipped run records, transcripts, result files, and cached
base-commit gold files. They do not invoke an agent, Docker, or the network.

```bash
python -m eval.scripts.check_artifact
python -m pytest -q tests eval/agent/test_verify.py
python -m eval.scripts.paper_analysis --json tmp/recomputed_results.json
python -m eval.scripts.compare_results tmp/recomputed_results.json
python -m eval.scripts.funnel_strict --json tmp/funnel_strict.json
SG_NUMBERS=tmp/recomputed_results.json SG_FIG_OUT=tmp/paper_figures \
  SG_FIG_FORMATS=pdf,png SG_LABEL=StructRet \
  python -m eval.scripts.make_submission_figures
python -m eval.scripts.corpus_audit
```

In PowerShell, set the four figure variables with `$env:NAME="value"` before
running the figure command. `compare_results.py` permits only the documented,
unreported difference in total tool-output character count caused by shorter
anonymous identifiers.

## B. Restore the exact task repositories for a fresh rerun

The frozen files are the experimental samples. Do **not** rebuild or resample them
from Hugging Face. From the artifact root:

```bash
# Paper panels: all 100 Verified tasks and rows 1–50 of both Rebench variants.
python -m eval.scripts.prepare_frozen_repos --suite paper --root /data/structret

# Optional: prepare all 100 frozen Rebench tasks.
python -m eval.scripts.prepare_frozen_repos --suite rebench --root /data/structret

# Later, check every existing checkout's recorded Git HEAD without changing it.
python -m eval.scripts.prepare_frozen_repos --suite paper --root /data/structret --check
```

This produces `*.local.jsonl` files beside the frozen inputs. Always pass those
local files to reruns. The original and code-stripped variants share repositories.
See `datasets/README.md` for the exact relationship among the five task files.

Optionally pre-pull Verified verification images:

```bash
python -m eval.agent.prefetch --tasks eval/datasets/swebench_100.local.jsonl --workers 8
```

## C1. Rerun retrieval only

The reported file-level comparison uses the historical-order
`graphify_100.local.jsonl` and identical cutoffs:

```bash
for b in grep bm25 sg-rerank bm25-dense bm25-dense-sg; do
  python eval/retrieval_eval.py \
    --dataset eval/datasets/graphify_100.local.jsonl \
    --backend "$b" --granularity file --k 5 10 20 \
    --out "eval/results/paper_verified_${b}_file.json"
done
```

Dense backends download their declared embedding models if those models are not
already cached. Record the installed package/model revisions for a new replication.

## C2. Rerun the focused controlled loop

Stage `v` defines the final focused study. The no-search arm retains list/read
navigation and is not closed-book.

```bash
export SG_EVAL_RUN_TAG=replication_nemotron_v4
export SG_EVAL_API_BASE=https://YOUR_OPENAI_COMPATIBLE_ENDPOINT/v1
export SG_EVAL_API_KEY=YOUR_KEY
export SG_EVAL_MODEL=nvidia/nemotron-3-super-120b-a12b
python -m eval.agent.run_stage --stage v \
  --dataset eval/datasets/graphify_100.local.jsonl \
  --only-arms fusion,bm25,graphify,grep,aider,none --workers 4
```

Use a new run tag; never write a replication over the released records.

## C3. Rerun Claude Code

```bash
export SG_EVAL_RUN_TAG=replication_claude
python -m eval.agent.run_claude_code \
  --dataset eval/datasets/swebench_100.local.jsonl --arm native
python -m eval.agent.run_claude_code \
  --dataset eval/datasets/swebench_100.local.jsonl --arm sg-fusion-plain
python -m eval.agent.run_claude_code \
  --dataset eval/datasets/swebench_100.local.jsonl --arm sg-fusion
```

`native` uses built-in tools, `sg-fusion-plain` uses the same MCP retriever with
minimal routing and neutral descriptions, and `sg-fusion` uses the released
retrieval-plus-policy integration. `--range A-B`, `--shard k/N`, and `--tasks`
split work without changing task membership. The driver denies web search/fetch,
records shell/network leak flags, and records `claude --version` in new records.

For the paper's Rebench panel, pass
`eval/datasets/swe_rebench_100.local.jsonl --limit 50`; repeat with
`swe_rebench_100_prose.local.jsonl --limit 50` under a distinct run tag.

## C4. Rerun Codex CLI

```bash
export SG_EVAL_RUN_TAG=replication_codex
python -m eval.agent.run_codex --dataset eval/datasets/swebench_100.local.jsonl --arm codex-native
python -m eval.agent.run_codex --dataset eval/datasets/swebench_100.local.jsonl --arm codex-sg-plain
python -m eval.agent.run_codex --dataset eval/datasets/swebench_100.local.jsonl --arm codex-sg-fusion
```

The driver uses a clean configuration directory, disables web search, applies an
unreachable proxy to shell commands, and records `codex --version` in new records.

## D. Execute benchmark verification

Run from Linux/WSL with Docker. `SG_EVAL_RUN_TAG` selects the directory read by
the verifier; keep it identical to `--run-tag`.

```bash
# SWE-bench Verified
export SG_EVAL_RUN_TAG=replication_claude
python -m eval.agent.verify --all --run-tag replication_claude \
  --dataset princeton-nlp/SWE-bench_Verified --hf-split test

# SWE-rebench wrapper (sets the required namespace and dataset split)
python -m eval.scripts.verify_rebench --tag replication_rebench
```

Verification writes `resolved` into each run record. It clears stale per-task
verdict caches unless `--reuse-verdicts` is explicitly requested. Missing/null
verdicts remain unadjudicated and are never converted to failures.

## E. Aggregate and graph the fresh rerun

The exact-paper commands in Section A are deliberately frozen to the released
tags. For a new Claude, Codex, or controlled-loop tag, use the generic path
below (substitute its run tag, arms, and source task file):

```bash
python -m eval.agent.aggregate \
  --run-dir eval/results/agent/replication_claude \
  --tasks eval/datasets/swebench_100.local.jsonl \
  --gold-fqns eval/datasets/swebench_100.local.jsonl

python -m eval.scripts.compare_arms --tag replication_claude \
  --arms native,sg-fusion-plain,sg-fusion \
  --dataset eval/datasets/swebench_100.local.jsonl

python -m eval.scripts.stats --tag replication_claude \
  --arms native,sg-fusion-plain \
  --dataset eval/datasets/swebench_100.local.jsonl

# Generic per-arm dashboard figures under the run directory.
python -m eval.agent.plots --run-dir eval/results/agent/replication_claude

# Paired cost/tail figures under eval/figures/; works for partial or full tags.
python -m eval.scripts.make_pair_figures --tag replication_claude
```

`aggregate` writes `SUMMARY.md` and `summary.json`. Statistical comparisons
intersect arms on task ID; incomplete or extra tasks are not silently treated as
paired. Paper figures are regenerated by Section A, whereas these commands are
the supported route for extensions and replications. In this document, “graph”
can also mean StructRet's structural repository index: the agent drivers build
or warm that index as needed; it is not a precomputed benchmark label.

## F. Extend beyond the released 100 tasks

The committed JSONL files are the immutable reproduction inputs. To create a
new experiment rather than reproduce the paper, build a new seeded sample:

```bash
# Any compatible Hugging Face SWE-bench-style dataset.
python eval/make_dataset.py --split princeton-nlp/SWE-bench_Verified \
  --hf-split test --n 200 --seed 42 --out eval/datasets/verified_200.jsonl

# Or a date-filtered SWE-rebench sample (inspect current monthly splits first).
python -m eval.scripts.make_rebench --list-splits
python -m eval.scripts.make_rebench --n 200 \
  --splits 2026_02,2026_03 --since 2026-02-01 --seed 42 \
  --out eval/datasets/rebench_200.jsonl

# Optional matching synthetic prose-only condition.
python -m eval.scripts.make_prose_stripped \
  --in eval/datasets/rebench_200.jsonl \
  --out eval/datasets/rebench_200_prose.jsonl
```

Pass the resulting JSONL to the same Claude, Codex, controlled-loop, verifier,
aggregate, statistics, and plotting commands in Sections C–E. `make_dataset.py` creates
and checks out task worktrees itself. The frozen-repository wrapper in Section B
is for the named released samples; it should not be used to pretend a newly
sampled, potentially changed upstream dataset is an exact paper reproduction.
Record the dataset revision, sample seed, task IDs, base commits, agent version,
model identifier, dependency/model revisions, dates, and a fresh run tag.

## Released run tags

| tag | setting | observed version | paper use |
|---|---|---|---|
| `nemotron_v2` | earlier broad ReAct sweep | model endpoint recorded by configuration | sweep/replication |
| `nemotron_v4` | focused ReAct study | `nemotron-3-super-120b-a12b` | reported six-arm study plus retained diagnostics |
| `claude_v7` | Verified, July | Claude Code 2.1.206–2.1.211 | exploratory shipped comparison and small integration pilots |
| `claude_rebench_v1` | Rebench rows 1–50 | 2.1.211–2.1.214 | original issues |
| `claude_rebench_prose_v1` | Rebench rows 1–50 | 2.1.214 | stripped issues |
| `claude_v7_rep2` | Verified, September | 2.1.274; plain arm 2.1.278 | exploratory shipped and lean plain arms |
| `claude_v8` | Verified lean built-in and 11-task pilot | 2.1.278 | lean built-in; pilot excluded from paired statistics |
| `claude_v7_rep2_retry25` | outcome-selected diagnostic rerun | recorded per run | diagnostic only, never pooled |
| `claude_v7_prose` | Verified stripped issues | recorded per run | under-adjudicated localization diagnostic only |
| `codex_v1` | three Codex arms | Codex CLI 0.155.0 | built-in/plain/shipped comparison |

Quarantined runs that reached outside the checkout are retained under their tag's
`_quarantine_contaminated_*` directory and excluded by the paper analysis.

## Interpretation and accounting cautions

- Pair by task ID, not row position or unpaired aggregate rates.
- Treat each run's recorded harness version as authoritative.
- Claude/Codex `total_input_tokens` and ReAct `billed_input` have different
  semantics; do not combine them as if they were one metric.
- Provider prices changed during the study; token effects are primary.
- Confirm that an offered tool was actually invoked. A registered MCP server can
  still receive zero calls.
- One run per arm is noisy. The paper reports paired intervals/tests and its
  approximately ten-point outcome resolution rather than equivalence.
