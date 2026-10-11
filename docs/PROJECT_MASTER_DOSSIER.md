# SkeletonGraph — Project Description

SkeletonGraph is an open-source code-intelligence and retrieval system for AI coding agents. It
indexes software repositories at function level, ranks the code relevant to an engineering task,
and supplies precise, edit-ready context through the Model Context Protocol (MCP) or a command-line
interface. The project was independently conceived, built, evaluated, packaged, and documented by
Yash Doke. It combines information retrieval, program analysis, AI-agent infrastructure,
developer tooling, empirical software-engineering research, and reproducible evaluation.

## Product and technical system

SkeletonGraph parses repositories with tree-sitter and supports Python, JavaScript/TypeScript,
Java, Go, Rust, C++, C#, Ruby, and PHP. It extracts functions, classes, signatures, docstrings,
source ranges, imports, and cross-file relationships, then builds a repository-wide symbol and
dependency graph. PageRank provides a structural-centrality signal, while BM25 and optional
code-specific embeddings provide lexical and semantic signals. The research configuration combines
BM25, dense retrieval, and structural ranking through reciprocal rank fusion.

Instead of returning entire files, SkeletonGraph returns ranked functions with exact file and line
provenance. It uses token-budgeted context assembly, graph expansion to callers and callees, and
compact summaries for lower-ranked results. Session-level deduplication prevents previously
returned code from being repeatedly injected, and multiple functions can be expanded in one tool
call to reduce agent turns.

The project includes a client-independent JSON-RPC MCP server and integrates with MCP-capable tools
such as Claude Code, Codex, Cursor, GitHub Copilot, Cline, Windsurf, Zed, and Continue. Its tools
support repository overview, task-oriented search, exact symbol lookup, source expansion,
constraint management, session history, and decision logging.

The `sg` CLI supports project initialization, full and incremental indexing, file watching,
prewarming, retrieval, diagnostics, context preparation, model routing, and optional execution
through Anthropic, OpenAI, Google, or local/Ollama models. The system uses local, rebuildable index
artifacts rather than a hosted database. Content hashing avoids reprocessing unchanged functions,
background prewarming protects the MCP handshake from slow model loading, and lexical/structural
fallback keeps retrieval usable when the dense path is unavailable.

SkeletonGraph is implemented as a modular Python package with roughly 21,900 source lines across
78 Python files in the recorded snapshot. It is packaged with Hatchling, distributed through PyPI,
listed in the MCP Registry, released under the MIT License, and versioned semantically. The test
suite covers parsing, graph construction, retrieval, storage, routing, CLI execution, and the
end-to-end pipeline; 138 tests passed in the final recorded repository check.

## Research and evaluation

SkeletonGraph also serves as the instrument for a large empirical study asking whether better code
localization improves the final performance of software-repair agents. The evaluation separates
three levels:

- retrieval-only experiments measure ranking quality without an agent;
- a controlled ReAct-style loop measures retrieval under a fixed model and action space;
- production-agent experiments test the same retriever inside Claude Code and Codex CLI.

The study uses SWE-bench Verified and SWE-rebench, including deterministic variants with code and
tracebacks removed from issue text. It evaluates 150 unique benchmark issues across multiple agent
harnesses, three model families, two benchmarks, several Claude Code measurement windows, Codex
CLI, and 15 retrieval backends or configurations.

The final corpus contains 3,629 agent-run records, including 3,433 runs with executed benchmark
verdicts: 1,213 production-agent runs and 2,220 controlled-loop runs. A further 500 agent-free
task–backend evaluations measure retrieval quality. Every agent comparison is paired by task, and
every patch outcome is determined by applying the patch and running benchmark tests in Docker
rather than accepting the agent's self-reported result.

The evaluation pipeline records searches, reads, edits, tool calls, turns, token usage, cost,
timing, and final test outcomes from structured records and raw Claude/Codex transcripts. It uses
paired McNemar tests, bootstrap confidence intervals, Holm correction, sensitivity analysis, and
explicit contamination controls. Repository state—including unreachable Git objects—is scrubbed
between runs, network access is controlled in later experiments, and affected runs are quarantined
or analyzed separately.

## Main results

SkeletonGraph substantially improved standalone localization. On a fixed 100-task SWE-bench
Verified panel, it increased file-level MRR from **0.482 for BM25 to 0.658** and recall@10 from
**0.719 to 0.856**. Inside production agents, its first search returned a reference-fix file on
**80–92% of tasks**, compared with **61–90% for native search**. In the largest rank-1 contrast,
Codex improved from **32% to 71%** on tasks where the retriever was invoked.

However, the production agents already read reference-fix code on **96–100%** of tasks and edited
a reference file on **88–97%**, with or without SkeletonGraph. Consequently, no roughly 100-task
production panel detected a solve-rate improvement; one Claude window showed a non-recurring
10-point decrease, and effects below approximately ten points remain unresolved. The controlled
ReAct loop, whose baseline had more localization headroom, increased solves from **35 to 42**, but
the difference was not statistically significant.

The principal downstream effect was on work and cost. In exploratory, high-work settings,
SkeletonGraph reduced input-token traffic by approximately **18–48%** by replacing search and
reading. In leaner environments it became overhead: **+5.7%** for the Codex plain integration
(interval spanning zero), **+39.6%** for the Codex shipped integration, and **+58.5%** in the lean
Claude configuration. A controlled Codex comparison showed that integration guidance can change
cost even when the underlying retriever is identical.

These results identify two conditions for end-to-end value: retrieval can improve outcomes where
the native agent still fails to reach relevant code, and it can reduce cost where it replaces
enough exploration to repay its own integration overhead. They also show that a tool must be
evaluated inside a complete, versioned agent environment because agent releases, available tools,
and integration policies can change its measured value.

## Reproducibility and project output

The repository includes frozen task sets, exact repository commits, retrieval backends, Claude and
Codex drivers, a controlled ReAct harness, transcript parsers, Docker verification, paired-analysis
scripts, artifact checks, and figure generation. Its documented workflows separately support:

1. recomputing the reported analysis from frozen evidence;
2. restoring and rerunning the exact benchmark panels;
3. extending the experiment to additional tasks.

Raw run records and transcripts are preserved in the associated research artifact, with checksums
and version provenance. The project therefore delivers both a usable developer product and a
reproducible research platform for studying code retrieval, tool integration, and coding-agent
behavior.
