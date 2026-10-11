# Final experimental arm definitions

This document describes the arms represented in the frozen records. The exact
prompts, schemas, hooks, and environment construction remain executable source;
this is the short map reviewers should read first.

## Retrieval-only evaluation

No agent is involved. Each backend receives the same issue text and is evaluated
against the frozen file labels with identical cutoffs. The reported backends are
lexical grep, BM25, SG reranking, BM25+dense, and SG fusion. `retrieval_eval.py`
defines the command-line interface and `eval/backends/` contains the adapters.

## Controlled ReAct loop

All arms share the task, model, stopping budget, workspace isolation, edit and
submit operations, and execution verification. Retrieval systems retain their
intended retrieval-facing interface rather than being forced into one payload:

| arm family | localization/interface exposed to the model |
|---|---|
| `none` | no search backend; `list_files` and `read_file` remain available |
| `grep`, `bm25`, other ranker baselines | `search_code`, followed by file reads |
| SG family, including reported `fusion` | `search_code` plus `read_symbol` and graph `expand` |
| `graphify` | graph search and symbol explanation |
| `aider` | PageRank repository map injected into the prompt; no search tool |
| `cbmem` diagnostics | graph search, call tracing, snippets, and architecture overview |

`agent/profiles.py` is the source of truth for schemas and system prompts;
`agent/tools.py` dispatches them; `agent/react.py` implements the loop. The
focused `nemotron_v4` results report six completed arms (`fusion`, `bm25`,
`graphify`, `grep`, `aider`, `none`). Partial diagnostic arms are retained in the
corpus but are not silently pooled. `nemotron_v2` is the earlier broad sweep.

## Production-agent integrations

Claude Code and Codex CLI use their normal agent loops. The retriever is delivered
over the same MCP server in two configurations:

| component | built-in | plain | shipped |
|---|:---:|:---:|:---:|
| MCP retriever and task-prompt routing | — | yes | yes |
| Same retrieval ranking and tools | — | yes | yes |
| Neutral tool descriptions | — | yes | — |
| Claude first-use gate (defer Grep/Glob until one retriever call) | — | yes | yes |
| Released project rules, session guidance, and supported hooks | — | — | yes |
| Guidance against redundant broad rereads/post-edit inspection | — | — | yes |

The first-use gate is routing, not a claim that merely registering an MCP server
changes behavior. It allows native search after the first retriever call and does
not remove shell access. The common task prompt says the test environment is
unavailable in every arm. The shipped policy does not prohibit tests.

Interpret the contrasts as follows:

- built-in vs plain: minimally routed retrieval;
- built-in vs shipped: the released retrieval-plus-policy package;
- plain vs shipped: the incremental policy, when observed under the same agent
  environment (available for Codex in this corpus).

For Claude, shipped arms occur in the exploratory windows and the full plain arm
in the later lean window, so their cross-window difference is configuration-level
volatility, not a causal estimate of policy or release. Codex includes built-in,
plain, and shipped under one CLI release and is the controlled integration
comparison.

## Executable sources of truth

- `src/skeletongraph/server/mcp.py`: MCP tools and result payloads.
- `src/skeletongraph/install/claude_code.py`: released project rules.
- `src/skeletongraph/hooks/claude_code.py`: routing and deduplication hooks.
- `eval/agent/run_claude_code.py`: exact Claude arm construction and prompts.
- `eval/agent/run_codex.py`: exact Codex arm construction and prompts.
- `eval/agent/profiles.py`: controlled-loop per-arm interfaces.
- `eval/agent/react.py`: controlled loop and trajectory capture.

In the anonymous artifact these paths and identifiers are consistently renamed
from `skeletongraph`/`sg_*` to `structret`/`sr_*`.
