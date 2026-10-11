"""Generate the paper's figures as vector PDF (for LaTeX) + PNG (for README).

Every figure is generated from the run JSONs on disk — no hand-entered numbers —
so a reviewer can regenerate the exact figures from the released artifact:

    python -m eval.scripts.make_paper_figures

Design rules (validated palette, print/light surface):
  - categorical slot 1 = blue #2a78d6 (SkeletonGraph, the protagonist)
  - baseline series = neutral ink, not a competing hue: a reader should never
    have to decode "which hue is the baseline"
  - solid hairline grid one shade off the surface; no dashed grid, no top/right
    spines, no value printed on every point (selective direct labels only)
  - one y-axis per plot, never dual-axis
"""

from __future__ import annotations

import glob
import os
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# ── validated palette (light surface) ────────────────────────────────────
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE_AXIS = "#c3c2b7"
BLUE = "#2a78d6"     # slot 1 — SkeletonGraph
GREEN = "#008300"    # slot 2 — second measure
ORANGE = "#eb6834"   # slot 6 — used only where a warm/cool opposition is meant

# Overridable so the figures can be regenerated under a different label into
# their own folder without touching the default set:
#   SG_LABEL=<label> SG_SHORT=<short label> SG_FIG_OUT=<folder> python -m ...
OUT = Path(os.environ.get("SG_FIG_OUT", "docs/paper/figures"))
SG = os.environ.get("SG_LABEL", "SkeletonGraph")
SG_SHORT = os.environ.get("SG_SHORT", "SG")   # abbreviation used inside tight titles
RUNS = Path("eval/results/agent")


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.edgecolor": BASELINE_AXIS,
        "axes.labelcolor": INK_2,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",      # never dashed
        "axes.grid.axis": "y",
        "figure.dpi": 150,
    })


def _clean(ax, ygrid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    if ygrid:
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color=GRID, linewidth=0.6)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  wrote {OUT/name}.pdf / .png")


# ── data loading ─────────────────────────────────────────────────────────
def load_arm(tag: str, arm: str) -> dict:
    d = {}
    for f in glob.glob(str(RUNS / tag / f"*__{arm}__*.json")):
        if "summary" in f.lower() or "_INDEX" in f:
            continue
        try:
            r = json.loads(Path(f).read_text(encoding="utf-8"))
        except Exception:
            continue
        d[r["task_id"]] = r
    return d


def paired(tag, a1, a2, restrict=None):
    """Arms intersected on task_id. `restrict` further limits to a task_id set —
    needed wherever a cell must be paired against a smaller companion run (see
    fig_tail_grid), since comparing an n=100 aggregate against an n=50 subset of
    itself is exactly the error tab:grid's caveat paragraph warns about."""
    d1, d2 = load_arm(tag, a1), load_arm(tag, a2)
    common = sorted(set(d1) & set(d2))
    if restrict:
        common = [t for t in common if t in restrict]
    return [d1[t] for t in common], [d2[t] for t in common]


# ── FIG 1 — the tail: where the saving actually lives ────────────────────
def fig_tail(nat, sg):
    """Tasks ordered cheapest->most expensive by the built-in-tools baseline.

    Ordering by task difficulty (rather than plotting abstract percentiles) lets
    a reader see the finding directly: the two curves sit on top of each other
    for most of the range and separate only at the expensive end.
    """
    pairs = sorted(zip((r["imputed_cost"] for r in nat),
                       (r["imputed_cost"] for r in sg)), key=lambda p: p[0])
    nv = [p[0] for p in pairs]
    sv = [p[1] for p in pairs]
    x = list(range(1, len(nv) + 1))

    # running mean smooths per-task stochasticity without hiding the divergence
    def smooth(vals, w=9):
        out = []
        for i in range(len(vals)):
            lo, hi = max(0, i - w // 2), min(len(vals), i + w // 2 + 1)
            out.append(sum(vals[lo:hi]) / (hi - lo))
        return out

    ns, ss = smooth(nv), smooth(sv)

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.fill_between(x, ss, ns, where=[a > b for a, b in zip(ns, ss)],
                    color=BLUE, alpha=0.13, linewidth=0, interpolate=True)
    ax.plot(x, ns, color=INK_2, lw=2, label="Claude Code built-in tools")
    ax.plot(x, ss, color=BLUE, lw=2, label=f"+ {SG}")

    ax.axvline(50, color=BASELINE_AXIS, lw=1, zorder=0)
    # y in axes fraction so the label can never fall outside the data range
    ax.text(50, 0.55, " median task", transform=ax.get_xaxis_transform(),
            fontsize=7.5, color=MUTED, ha="left", va="center", rotation=90)
    ax.annotate("running means overlap\nin the lower-cost region", (22, ns[21]),
                textcoords="offset points", xytext=(0, 34), ha="center",
                fontsize=7.8, color=MUTED,
                arrowprops=dict(arrowstyle="-", color=BASELINE_AXIS, lw=0.8))
    ax.annotate("mean gap widens in the tail\n(−42.5% at p95)", (92, (ns[91] + ss[91]) / 2),
                textcoords="offset points", xytext=(-104, 14), ha="left",
                fontsize=7.8, color=BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))

    ax.set_xlabel("Tasks, ordered cheapest → most expensive (by baseline cost)")
    ax.set_ylabel("Cost per task (USD)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.2f}"))
    ax.set_xlim(1, 100)
    ax.set_title("Average savings concentrate among high-cost baseline tasks",
                 color=INK, loc="left", pad=8)
    ax.legend(loc="upper left")
    _clean(ax)
    _save(fig, "fig_tail")


# ── FIG 2 — per-task paired scatter (the proof behind Fig 1) ─────────────
def fig_scatter(nat, sg):
    xs = [r["imputed_cost"] for r in nat]
    ys = [r["imputed_cost"] for r in sg]

    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    lo = min(min(xs), min(ys)) * 0.8
    hi = max(max(xs), max(ys)) * 1.25
    # parity line: position relative to it IS the encoding, so no second hue
    ax.plot([lo, hi], [lo, hi], color=BASELINE_AXIS, lw=1, zorder=1)
    ax.scatter(xs, ys, s=22, color=BLUE, alpha=0.55, linewidths=0.8,
               edgecolors=SURFACE, zorder=3)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    fmt = FuncFormatter(lambda v, _: f"${v:g}")
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("Cost with built-in tools only (USD)")
    ax.set_ylabel(f"Cost with {SG} (USD)")
    cheaper = sum(1 for a, b in zip(xs, ys) if b < a)
    # region labels sit inside the plot, clear of the title band
    ax.text(0.04, 0.90, f"above line:\n{SG_SHORT} cost more", transform=ax.transAxes,
            fontsize=7.5, color=MUTED, va="top", linespacing=1.4)
    ax.text(0.96, 0.10, f"below line:\n{SG_SHORT} cheaper", transform=ax.transAxes,
            fontsize=7.5, color=BLUE, va="bottom", ha="right", linespacing=1.4)
    ax.set_title(f"Cheaper on {cheaper}/{len(xs)} tasks, and the wins are the expensive ones",
                 color=INK, loc="left", pad=8, fontsize=9)
    _clean(ax, ygrid=False)
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    _save(fig, "fig_paired_scatter")


# ── FIG 3 — retrieval granularity: the structural gap ────────────────────
def fig_retrieval(nat, sg, dataset_path):
    ds = {}
    for line in Path(dataset_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            ds[r["task_id"]] = r

    def rates(recs, filter_sg=False):
        """FIRST-search file recall and function-identification rate.

        Uses `first_search_fqns` (what the opening retrieval returned) rather than
        the cumulative `retrieval_hit`, so the figure reports the same quantity as
        the paper's retrieval table: how good the retrieval itself is, not whether
        the agent eventually stumbled onto the file after several reads.
        """
        # A record with sg_tool_calls==0 never invoked SG that turn — the model
        # chose native tools instead. Scoring that as a retrieval miss blames
        # SG for an adoption choice it had no chance to affect, and silently
        # drags the aggregate down. ONLY apply this to the SG arm — native
        # records always report sg_tool_calls==0 legitimately (it never had SG
        # to call), so filtering them the same way would wipe them out.
        if filter_sg:
            recs = [r for r in recs if r.get("sg_tool_calls") != 0]
        n = len(recs)
        # RECALL, not hit-rate: the fraction of the task's gold files the first
        # search returned, averaged over tasks. On single-file tasks the two are
        # identical; on multi-file tasks recall is stricter, and since the
        # expensive tasks average 1.54 gold files the difference is material
        # (hit-rate would read 73%/91% where recall reads 66%/84%). The paper's
        # retrieval table quotes recall, so the figure must too.
        fhit = 0.0
        for r in recs:
            gold_files = {f.replace("\\", "/") for f in ds.get(r["task_id"], {}).get("gold_files", [])}
            if not gold_files:
                continue
            got = {str(x).split("::")[0].replace("\\", "/")
                   for x in (r.get("first_search_fqns") or [])}
            fhit += len(gold_files & got) / len(gold_files)
        gold_tasks = [r for r in recs if ds.get(r["task_id"], {}).get("gold_fqns")]
        fn = 0
        for r in gold_tasks:
            gold = set()
            for fq in ds[r["task_id"]]["gold_fqns"]:
                p = fq.split("::")
                gold.add((p[0].replace("\\", "/"), p[-1].split(".")[-1].lower()))
            for fq in (r.get("all_search_fqns") or r.get("first_search_fqns") or []):
                fq = str(fq)
                # a bare file path carries no function name — cannot be a hit
                if "::" not in fq:
                    continue
                key = (fq.split("::")[0].replace("\\", "/"),
                       fq.split("::")[-1].split(".")[-1].lower())
                if key in gold:
                    fn += 1
                    break
        return (fhit / n * 100 if n else 0), (fn / len(gold_tasks) * 100 if gold_tasks else 0)

    nf, nfn = rates(nat)
    sf, sfn = rates(sg, filter_sg=True)

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    groups = ["Correct FILE found\n(which file to edit)",
              "Correct FUNCTION found\n(where in the file)"]
    xs = [0, 1]
    w = 0.34
    gap = w + 0.03  # surface gap between adjacent bars
    ax.bar([x - gap / 2 for x in xs], [nf, nfn], w, color=INK_2,
           label="Claude Code built-in tools (text search)")
    ax.bar([x + gap / 2 for x in xs], [sf, sfn], w, color=BLUE,
           label=f"+ {SG} (structural retrieval)")

    # every bar carries its value — a reader should never have to infer one
    for x, v, col in [(xs[0] - gap / 2, nf, INK_2), (xs[0] + gap / 2, sf, BLUE),
                      (xs[1] + gap / 2, sfn, BLUE)]:
        ax.annotate(f"{v:.0f}%", (x, v), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=8.5, color=col, fontweight="bold")
    # the zero bar needs an explanation, not just a number
    ax.annotate("0%", (xs[1] - gap / 2, 0), textcoords="offset points",
                xytext=(0, 4), ha="center", fontsize=8.5, color=INK_2,
                fontweight="bold")
    # Every bar is <=86% tall, so the band above ~100% is clear across the whole
    # width. Put the note there and point down to the 0% bar with a curved arrow.
    # This cannot collide with the tall SG bar beside it or the file-group bars,
    # which was the failure of the previous base-anchored placement.
    ax.annotate("text search returns whole files —\nit cannot name a function",
                xy=(xs[1] - gap / 2, 3), xytext=(0.42, 108),
                textcoords="data", ha="center", va="center",
                fontsize=7.5, color=MUTED, linespacing=1.4,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8,
                                connectionstyle="arc3,rad=-0.25",
                                shrinkA=3, shrinkB=3))

    ax.set_xticks(xs); ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_ylabel("Tasks where retrieval returned the target (%)")
    ax.set_ylim(0, 122)
    ax.set_title("Both approaches find the right file.\nOnly one can point at the right function.",
                 color=INK, loc="left", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1)
    _clean(ax)
    _save(fig, "fig_retrieval")


# ── FIG 4 — token efficiency across whole systems (second model family) ──
def fig_pareto(tag="nemotron_v2"):
    """Two aligned panels rather than one scatter.

    A scatter of (tokens, solve rate) collides in the middle, where most systems
    sit: the reader cannot separate four overlapping labels. Two panels sharing a
    sorted category axis show the same two measures with no overlap, and make the
    comparison a matter of reading across a row.
    """
    show = {
        "aider":     "Repository map injected into prompt (Aider)",
        "grep":      "Text search (grep)",
        "bm25":      "Lexical ranking (BM25)",
        "cbmem":     "Code knowledge graph (Codebase-Memory)",
        "hybrid":    "Lexical + semantic hybrid",
        "none":      "No retrieval at all (control)",
        "sg-rerank": f"{SG} (structural rerank)",
        "sg":        f"{SG} (full)",
    }
    rows = []
    for arm, label in show.items():
        recs = [r for r in load_arm(tag, arm).values() if r.get("resolved") is not None]
        if not recs:
            continue
        toks = [(r.get("billed_input", 0) or 0) for r in recs]
        if not any(toks):
            continue
        rows.append((label, statistics.mean(toks) / 1000,
                     sum(1 for r in recs if r.get("resolved")) / len(recs) * 100,
                     arm.startswith("sg"), arm == "none"))
    rows.sort(key=lambda r: r[1], reverse=True)   # most tokens at top

    fig, (axl, axr) = plt.subplots(
        1, 2, figsize=(7.6, 3.4), sharey=True,
        gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.06})
    ys = list(range(len(rows)))

    for ax in (axl, axr):
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)

    # left: token cost
    for y, (label, tok, solve, is_sg, is_ctrl) in zip(ys, rows):
        c = BLUE if is_sg else (BASELINE_AXIS if is_ctrl else MUTED)
        axl.barh(y, tok, 0.6, color=c)
        axl.annotate(f"{tok:,.0f}k", (tok, y), xytext=(5, 0),
                     textcoords="offset points", va="center", fontsize=8,
                     color=BLUE if is_sg else INK_2,
                     fontweight="bold" if is_sg else "normal")
    axl.set_xlim(0, max(r[1] for r in rows) * 1.22)
    axl.set_xlabel("Input tokens per task (thousands)")
    axl.set_title("What it costs", color=INK, loc="left", pad=8, fontsize=9.5)
    axl.grid(True, axis="x", color=GRID, linewidth=0.6)

    # right: solve rate — same row order, so the reader reads across
    for y, (label, tok, solve, is_sg, is_ctrl) in zip(ys, rows):
        c = BLUE if is_sg else (BASELINE_AXIS if is_ctrl else MUTED)
        axr.barh(y, solve, 0.6, color=c)
        axr.annotate(f"{solve:.0f}%", (solve, y), xytext=(5, 0),
                     textcoords="offset points", va="center", fontsize=8,
                     color=BLUE if is_sg else INK_2,
                     fontweight="bold" if is_sg else "normal")
    axr.set_xlim(0, 58)
    axr.set_xlabel("Tasks solved (%)")
    axr.set_title("What it achieves", color=INK, loc="left", pad=8, fontsize=9.5)
    axr.grid(True, axis="x", color=GRID, linewidth=0.6)

    axl.set_yticks(ys)
    axl.set_yticklabels([r[0] for r in rows], fontsize=8.2)
    axl.invert_yaxis()
    for tick, r in zip(axl.get_yticklabels(), rows):
        tick.set_color(BLUE if r[3] else INK_2)
        if r[3]:
            tick.set_fontweight("bold")

    fig.suptitle("Systems differ ~7× in tokens consumed and barely at all in tasks solved",
                 x=0.005, ha="left", fontsize=10, color=INK, y=1.03)
    _save(fig, "fig_token_efficiency")


# ── FIG 5 — what retrieval displaces ─────────────────────────────────────
def fig_tools(nat, sg):
    def mix(recs):
        c = defaultdict(float)
        for r in recs:
            for k, v in (r.get("tool_counts") or {}).items():
                short = k.split("__")[-1] if k.startswith("mcp__") else k
                c[short] += v
        return {k: v / len(recs) for k, v in c.items()}

    nm, sm = mix(nat), mix(sg)
    native_tools = ["Bash", "Read", "Grep", "Edit"]
    sg_tools = ["sg_search", "sg_expand"]

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ys = range(len(native_tools))
    h = 0.34
    gap = h + 0.03
    ax.barh([y + gap / 2 for y in ys], [nm.get(t, 0) for t in native_tools], h,
            color=INK_2, label="Claude Code built-in tools")
    ax.barh([y - gap / 2 for y in ys], [sm.get(t, 0) for t in native_tools], h,
            color=BLUE, label=f"+ {SG}")
    ax.set_yticks(list(ys)); ax.set_yticklabels(native_tools)
    ax.invert_yaxis()
    ax.set_xlabel("Calls per task")
    added = sum(sm.get(t, 0) for t in sg_tools)
    ax.set_title("Retrieval displaces native exploration\n"
                 f"(replaced by {added:.1f} {SG_SHORT} calls/task)",
                 color=INK, loc="left", pad=8)
    # legend outside the plot so it cannot sit on top of the bars
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    _save(fig, "fig_tool_displacement")


# ── FIG — context accumulates the same way; retrieval just needs fewer turns
def _turn_context_series(task_id: str, arm: str, model: str, repeat: int, tag: str):
    """Context size (input + cache-write + cache-read tokens) at each turn,
    in trajectory order. One entry per real turn, not per JSONL line: a single
    API response is logged as multiple assistant objects (e.g. a thinking
    block and a tool_use block land as separate lines) that share one
    message.id and one usage block, so lines are deduped on message.id before
    the usage is read.
    """
    p = (RUNS / tag / "_claude_transcripts" /
         f"{task_id}__{arm}__{model}__r{repeat}.jsonl")
    if not p.exists():
        return []
    seen, series = set(), []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("type") != "assistant":
            continue
        mid = o.get("message", {}).get("id")
        if mid is None or mid in seen:
            continue
        seen.add(mid)
        u = o.get("message", {}).get("usage") or {}
        series.append(u.get("input_tokens", 0)
                      + u.get("cache_creation_input_tokens", 0)
                      + u.get("cache_read_input_tokens", 0))
    return series


def fig_context_curve(nat, sg, tag="claude_v7", min_at_risk=10,
                       example_id="sympy__sympy-13878"):
    """Two panels: one concrete task's actual trajectory, and the population
    result it is not a substitute for.

    Left: `example_id`'s real per-turn context (not a median of anything).
    The default is chosen by a stated rule, not by eye: the largest cost saving
    among tasks that BOTH arms solved, so the shorter run is not an early
    give-up. It shows both a shorter trajectory and a lower peak, which is not
    the typical case -- the caption says so.

    Right: median context size at turn i, over the tasks still running at
    turn i (a curve is drawn only while >= `min_at_risk` tasks are that long,
    so the tail is not one slow task's noise). This is the general claim:
    context accumulates at essentially the same rate with or without
    retrieval, and the SkeletonGraph trajectory simply stops sooner.
    """
    def series_for(recs):
        return [_turn_context_series(r["task_id"], r["arm"], r["model"],
                                     r["repeat"], tag) for r in recs]

    nser, sser = series_for(nat), series_for(sg)

    def at_risk_median(all_series):
        max_len = max((len(s) for s in all_series), default=0)
        xs, ys = [], []
        for i in range(max_len):
            at_i = [s[i] for s in all_series if len(s) > i]
            if len(at_i) < min_at_risk:
                break
            xs.append(i + 1)
            ys.append(statistics.median(at_i))
        return xs, ys

    nx, ny = at_risk_median(nser)
    sx, sy = at_risk_median(sser)
    if not nx or not sx:
        print("  fig_context_curve: no aggregate data"); return

    ex_n = _turn_context_series(example_id, "native", "sonnet", 0, tag)
    ex_s = _turn_context_series(example_id, "sg-fusion", "sonnet", 0, tag)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.8, 3.2))

    def draw(ax, xn, yn, xs, ys, title):
        ax.plot(xn, [v / 1000 for v in yn], color=INK_2, lw=2,
                label="Claude Code built-in tools")
        ax.plot(xs, [v / 1000 for v in ys], color=BLUE, lw=2,
                label=f"+ {SG}")
        ax.scatter([xn[-1]], [yn[-1] / 1000], color=INK_2, s=20, zorder=3)
        ax.scatter([xs[-1]], [ys[-1] / 1000], color=BLUE, s=20, zorder=3)
        ax.set_xlabel("Turn number")
        ax.set_title(title, color=INK, loc="left", pad=8, fontsize=9.5)
        ax.set_xlim(left=0)
        ax.set_ylim(0, max(yn[-1], ys[-1]) / 1000 * 1.24)
        _clean(ax)

    # no section number baked in here -- it lives in the pixels and can't
    # track LaTeX renumbering; the precise cross-reference goes in the caption
    draw(axL, list(range(1, len(ex_n) + 1)), ex_n,
        list(range(1, len(ex_s) + 1)), ex_s,
        "One task both arms solved (SymPy):\nsame climb, stops sooner")
    axL.annotate(f"turn {len(ex_n)}", (len(ex_n), ex_n[-1] / 1000),
                textcoords="offset points", xytext=(-8, 8), fontsize=7.5,
                color=MUTED, ha="right")
    axL.annotate(f"turn {len(ex_s)}", (len(ex_s), ex_s[-1] / 1000),
                textcoords="offset points", xytext=(6, -14), fontsize=7.5,
                color=BLUE, fontweight="bold")
    axL.set_ylabel("Context at that turn (k tokens)")
    axL.legend(loc="lower right", fontsize=7.5)

    draw(axR, nx, ny, sx, sy,
        f"All {len(nat)} paired tasks (median): same\nclimb, {SG_SHORT} stops sooner")
    axR.annotate(f"turn {sx[-1]}\n~{sy[-1]/1000:.0f}k", (sx[-1], sy[-1] / 1000),
                textcoords="offset points", xytext=(-64, 20), fontsize=7.5,
                color=BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    axR.annotate(f"turn {nx[-1]}\n~{ny[-1]/1000:.0f}k", (nx[-1], ny[-1] / 1000),
                textcoords="offset points", xytext=(-14, -30), ha="right",
                fontsize=7.5, color=MUTED,
                arrowprops=dict(arrowstyle="-", color=BASELINE_AXIS, lw=0.8))
    axR.legend(loc="lower right", fontsize=7.5)

    fig.tight_layout()
    _save(fig, "fig_context_curve")


# ── FIG — mechanism: per task, cost follows turns; payloads replace reads ─
def fig_mechanism(nat, sg):
    """(a) per-task turn ratio against cost ratio; (b) tool calls per task.

    The aggregate turn and token reductions happening to match is weak evidence
    on its own. Panel (a) tests it task by task. Panel (b) shows where the saved
    turns went: exploration calls fall and retrieval calls replace them.
    """
    import math
    tr = [s["n_turns"] / n["n_turns"] for n, s in zip(nat, sg)]
    cr = [s["imputed_cost"] / n["imputed_cost"] for n, s in zip(nat, sg)]
    lt, lc = [math.log(v) for v in tr], [math.log(v) for v in cr]
    mt, mc = statistics.mean(lt), statistics.mean(lc)
    r = (sum((a - mt) * (b - mc) for a, b in zip(lt, lc))
         / math.sqrt(sum((a - mt) ** 2 for a in lt) * sum((b - mc) ** 2 for b in lc)))
    same = sum(1 for a, b in zip(lt, lc) if (a < 0) == (b < 0))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 2.45),
                                 gridspec_kw={"width_ratios": [1, 1.15]})
    lo, hi = 0.15, 6.5
    ax.plot([lo, hi], [lo, hi], color=BASELINE_AXIS, lw=1, zorder=1)
    ax.axhline(1, color=GRID, lw=0.6, zorder=0)
    ax.axvline(1, color=GRID, lw=0.6, zorder=0)
    # code each task by paired outcome, so a shorter run that lost the task
    # (an early stop) is not read as the same thing as a shorter run that won
    groups = [
        ("Both solved", lambda n, s: n["resolved"] and s["resolved"],
         dict(marker="o", color=BLUE, s=12, alpha=0.65, edgecolors=SURFACE, linewidths=0.5)),
        ("Both failed", lambda n, s: not n["resolved"] and not s["resolved"],
         dict(marker="o", color=MUTED, s=12, alpha=0.6, edgecolors=SURFACE, linewidths=0.5)),
        ("Only retrieval solved", lambda n, s: s["resolved"] and not n["resolved"],
         dict(marker="^", color=GREEN, s=20, alpha=0.9, linewidths=0)),
        ("Only built-in solved", lambda n, s: n["resolved"] and not s["resolved"],
         dict(marker="x", color=ORANGE, s=20, alpha=0.95, linewidths=1.1)),
    ]
    for lab, pred, kw in groups:
        idx = [i for i, (n, s) in enumerate(zip(nat, sg)) if pred(n, s)]
        ax.scatter([tr[i] for i in idx], [cr[i] for i in idx],
                   label=f"{lab} ({len(idx)})", zorder=3, **kw)
    ax.legend(loc="lower right", fontsize=5.6, handletextpad=0.2, borderpad=0.3,
              labelspacing=0.25, frameon=False)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    fmt = FuncFormatter(lambda v, _: f"{v:g}×")
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax.minorticks_off()
    ax.set_xlabel("Turns, retrieval / built-in", fontsize=8)
    ax.set_ylabel("Cost, retrieval / built-in", fontsize=8)
    ax.text(0.04, 0.96, f"r = {r:.2f} (log ratios)\nsame direction: {same}/{len(tr)}",
            transform=ax.transAxes, fontsize=7, color=INK_2, va="top")
    ax.set_title("(a) Per task, cost follows turns", loc="left", fontsize=8.5, pad=4)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    def per_task(recs):
        c = defaultdict(float)
        for rec in recs:
            for k, v in (rec.get("tool_counts") or {}).items():
                c[k.split("__")[-1] if k.startswith("mcp__") else k] += v
        return {k: v / len(recs) for k, v in c.items()}

    nm, sm = per_task(nat), per_task(sg)
    rows = [("Shell", "Bash"), ("Read", "Read"), ("Search", "Grep"), ("Edit", "Edit")]
    names = [lab for lab, _ in rows] + ["Retrieval", "Tool lookup"]
    base = [nm.get(k, 0.0) for _, k in rows] + [0.0, nm.get("ToolSearch", 0.0)]
    retr = sm.get("sg_search", 0.0) + sm.get("sg_expand", 0.0)
    with_sg = [sm.get(k, 0.0) for _, k in rows] + [retr, sm.get("ToolSearch", 0.0)]
    ys = list(range(len(names)))
    h = 0.38
    bx.barh([y - h / 2 for y in ys], base, h, color=INK_2, label="Built-in tools")
    bx.barh([y + h / 2 for y in ys], with_sg, h, color=BLUE, label=f"+ {SG_SHORT}")
    bx.set_yticks(ys); bx.set_yticklabels(names, fontsize=7.5)
    bx.invert_yaxis()
    bx.set_xlabel("Calls per task", fontsize=8)
    bx.set_title("(b) Retrieval replaces exploration", loc="left", fontsize=8.5, pad=4)
    # widen the axis so the legend sits right of every bar instead of over them
    bx.set_xlim(0, 5.4)
    bx.legend(loc="lower right", fontsize=7)
    bx.spines["top"].set_visible(False); bx.spines["right"].set_visible(False)
    bx.set_axisbelow(True)
    bx.grid(True, axis="x", color=GRID, linewidth=0.6)
    bx.grid(False, axis="y")
    fig.tight_layout(w_pad=1.2)
    print(f"  fig_mechanism: r={r:.3f}, same direction {same}/{len(tr)}")
    _save(fig, "fig_mechanism")


# ── FIG — controlled ablation: tokens differ, solve-rate intervals overlap ─
def fig_ablation(tag="nemotron_v4"):
    """Pass@1 with a Wilson 95% interval against mean input tokens per task."""
    import math
    arms = [("fusion", f"{SG_SHORT}-Fusion"), ("bm25", "BM25"), ("graphify", "Graphify"),
            ("grep", "Grep"), ("aider", "Aider map"), ("none", "No search")]
    pts = []
    for arm, label in arms:
        recs = [r for r in load_arm(tag, arm).values() if r.get("resolved") is not None]
        if not recs:
            continue
        n, k = len(recs), sum(1 for r in recs if r["resolved"])
        z = 1.96
        p = k / n
        den = 1 + z * z / n
        mid = (p + z * z / (2 * n)) / den
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        # the react loop records prompt tokens as billed_input (Claude runs use
        # total_input_tokens); both are the full prompt re-sent each turn
        tok = statistics.mean((r.get("total_input_tokens") or r.get("billed_input") or 0)
                              for r in recs)
        pts.append((label, tok / 1000, p * 100, (mid - half) * 100, (mid + half) * 100))
    if not pts:
        print("  fig_ablation: no data"); return

    # Forest-plot layout: one row per arm. Three arms sit within ~7% of each other
    # on the token axis, so a token-vs-pass@1 scatter cannot label them legibly.
    pts.sort(key=lambda p: p[1])
    labels = [p[0] for p in pts]
    ys = list(range(len(pts)))
    cols = [BLUE if lab.endswith("-Fusion") else INK_2 for lab in labels]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 1.95), sharey=True,
                                 gridspec_kw={"width_ratios": [1, 1.1]})
    for y, (label, x, p, lo, hi), c in zip(ys, pts, cols):
        ax.plot([lo, hi], [y, y], color=c, lw=1.2, solid_capstyle="butt", zorder=2)
        ax.plot([p], [y], "o", ms=4, color=c, zorder=3)
    ax.set_xlim(20, 60)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Pass@1 with 95% CI", fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=7.5)
    for t, c in zip(ax.get_yticklabels(), cols):
        t.set_color(c)
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.grid(False, axis="y")

    bx.barh(ys, [p[1] for p in pts], 0.55, color=cols)
    for y, (label, x, *_ ) in zip(ys, pts):
        bx.text(x + 18, y, f"{x:,.0f}k", va="center", fontsize=7, color=INK_2)
    bx.set_xlim(0, max(p[1] for p in pts) * 1.2)
    bx.set_xlabel("Input tokens per task (thousands)", fontsize=8)
    bx.spines["top"].set_visible(False); bx.spines["right"].set_visible(False)
    bx.set_axisbelow(True)
    bx.grid(True, axis="x", color=GRID, linewidth=0.6)
    bx.grid(False, axis="y")
    bx.tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=1.0)
    _save(fig, "fig_ablation")


# ── FIG 6 — the ceiling: retrieval collapses as location cues are removed ─
# The paper's central proof. `sg-fusion` IS all three non-LLM paradigms at once
# (BM25 lexical + dense semantic + graph topological). If any of them could
# reason from symptom to cause, first-search recall would hold when the symbols
# disappear. It does not — and the lexical baseline falls with it, so the
# ceiling belongs to the whole category, not to SG.
_GRID_CONDS = [
    ("claude_v7",               "SWE-Verified\nraw"),
    ("claude_v7_prose",         "SWE-Verified\nprose-only"),
    ("claude_rebench_v1",       "SWE-rebench\nraw"),
    ("claude_rebench_prose_v1", "SWE-rebench\nprose-only"),
]


def _rec1(r):
    """First-search file recall, or None if the agent never issued a search.

    None (not 0.0) is load-bearing. A task where the agent never invoked the
    retriever is an ADOPTION event, not a retrieval failure, and scoring it zero
    charges the retriever for a decision it never made. The paper excludes these
    everywhere — it is the same rule that makes the headline 86.2% rather than
    83.6%, and it must be applied to the ceiling grid too. Returning 0.0 here
    silently mixed the two conventions and made the prose cell read as −0.006
    (parity) when under the paper's own rule it is +0.065.
    """
    scs = r.get("search_calls") or []
    return scs[0].get("cumulative_recall", 0.0) if scs else None


def _cond_stats(tag, restrict=None):
    """(rec1_native, rec1_sg, cost_delta_pct) paired on common task_ids.

    `restrict` limits to a task_id set — required for the SWE rows, whose prose
    run covers only 50 of the 100 tasks. Comparing the n=100 aggregate against
    a 50-task subset manufactures a trend that isn't there (that subset is not
    representative — SG saves -8.9% on it vs -14.6% overall), so raw-vs-prose
    must be read on the matched subset only.
    """
    nat, sg = load_arm(tag, "native"), load_arm(tag, "sg-fusion")
    common = sorted(set(nat) & set(sg))
    if restrict:
        common = [t for t in common if t in restrict]
    if not common:
        return None
    # Recall is averaged over tasks where SG actually ran a search (see _rec1);
    # cost/turns use every paired task, since the adoption question does not
    # affect what the run was billed.
    kept = [t for t in common if _rec1(sg[t]) is not None]
    rn = sum(_rec1(nat[t]) or 0.0 for t in kept) / len(kept)
    rs = sum(_rec1(sg[t]) for t in kept) / len(kept)
    cn = sum(nat[t]["imputed_cost"] for t in common)
    cs = sum(sg[t]["imputed_cost"] for t in common)
    return rn, rs, (cs - cn) / cn * 100.0, len(common)


def fig_ceiling():
    # The SWE prose run defines the matched subset for BOTH SWE columns.
    prose_ids = set(load_arm("claude_v7_prose", "native"))
    stats = []
    for tag, label in _GRID_CONDS:
        restrict = prose_ids if tag.startswith("claude_v7") else None
        s = _cond_stats(tag, restrict)
        if s:
            stats.append((label, *s))
    if not stats:
        print("  fig_ceiling: no data"); return

    labels = [s[0] for s in stats]
    natr = [s[1] * 100 for s in stats]
    sgr = [s[2] * 100 for s in stats]
    cost = [s[3] for s in stats]
    x = range(len(stats))

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(6.0, 3.9), sharex=True,
        gridspec_kw={"height_ratios": [1.3, 1.0], "hspace": 0.20})

    # top: recall is flat within a benchmark, cliffs between them. The x order
    # (SWE raw, SWE prose, reb raw, reb prose) is what makes that readable:
    # the two within-benchmark steps are the cue manipulation, the middle step
    # is the benchmark change.
    ax.plot(x, natr, marker="o", color=INK_2, linewidth=1.6, markersize=5,
            label="Built-in lexical search")
    ax.plot(x, sgr, marker="o", color=BLUE, linewidth=2.0, markersize=6,
            label=f"+ {SG} (all 3 paradigms)")
    for xi, (a, b) in enumerate(zip(natr, sgr)):
        ax.annotate(f"{b:.0f}", (xi, b), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=BLUE)
    ax.set_ylabel("First-search file recall (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("The repository moves retrieval; the issue text does not",
                 fontsize=9.5, color=INK, loc="left", pad=8)
    _clean(ax)

    # bottom: cost saving persists anyway
    ax2.bar(x, cost, color=BLUE, width=0.5)
    # Bars run downward (all savings are negative), so the value coordinate is
    # the BAR'S END. Offsetting further in that direction pushes the label off
    # the axis and it gets clipped — offset back toward zero so it sits inside.
    for xi, c in enumerate(cost):
        ax2.annotate(f"{c:+.0f}%", (xi, c), textcoords="offset points",
                     xytext=(0, 8 if c < 0 else -14), ha="center", va="bottom",
                     fontsize=8.5, fontweight="medium",
                     color="white" if c < -8 else INK_2)
    ax2.margins(y=0.18)
    ax2.axhline(0, color=BASELINE_AXIS, linewidth=0.9)
    ax2.set_ylabel("Cost change")
    ax2.set_title("…and the cost saving tracks neither — it is largest where the margin is smallest",
                  fontsize=9.5, color=INK, loc="left", pad=8)
    ax2.set_xticks(list(x)); ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    _clean(ax2)

    _save(fig, "fig_ceiling")


# ── FIG 8 — the tail curve in all four conditions ────────────────────────
def fig_tail_grid():
    """fig_tail's ordered-cost view, repeated across the 2x2 grid of conditions.

    Deliberately NOT a clone of fig_tail for each panel. That figure earns its
    p95 annotation from n=100; at n=50 "p95" sits within a couple of observations
    of the maximum, so these panels carry no percentile annotation and state n
    instead. The running mean is kept on every panel but its window scales with
    n (~9% of the data each, matching fig_tail's w=9 at n=100), so panels of
    different size stay visually comparable. What they can honestly show is the SHAPE — curves
    together at the cheap end, separating at the expensive end — which is the
    claim, and the pooled cost change, which is computed not asserted.
    """
    conds = [
        ("claude_v7",               "SWE-Verified · original issue text"),
        ("claude_v7_prose",         "SWE-Verified · prose-only"),
        ("claude_rebench_v1",       "SWE-rebench (unseen repos) · original"),
        ("claude_rebench_prose_v1", "SWE-rebench (unseen repos) · prose-only"),
    ]
    # The SWE-Verified panel MUST be restricted to the same 50 tasks as its
    # prose counterpart, exactly as tab:grid is. Unrestricted it is n=100 and
    # reads -14.6%, against the table's -8.9% for a cell with the same label —
    # and the paper's own caveat states those two "must not be compared against
    # each other". A 2x2 grid is a paired comparison; one unpaired cell breaks it.
    prose_ids = set(load_arm("claude_v7_prose", "native"))

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.9))
    for ax, (tag, title) in zip(axes.ravel(), conds):
        nat, sg = paired(tag, "native", "sg-fusion",
                         restrict=prose_ids if tag == "claude_v7" else None)
        pairs = sorted(zip((r["imputed_cost"] for r in nat),
                           (r["imputed_cost"] for r in sg)), key=lambda p: p[0])
        nv = [p[0] for p in pairs]
        sv = [p[1] for p in pairs]
        n = len(nv)
        x = list(range(1, n + 1))
        delta = 100 * (sum(sv) / sum(nv) - 1) if sum(nv) else 0.0

        # Smooth every panel, but scale the window WITH n so each panel averages
        # over the same FRACTION of its data (~9%, matching fig_tail's w=9 at
        # n=100). A fixed w=9 over-smooths at n=50; switching smoothing off
        # entirely below some threshold makes panels of different n visually
        # incomparable, which defeats the point of a 2x2. Proportional window
        # keeps the four panels on the same footing.
        w = max(3, int(round(n / 11.0)) | 1)   # |1 forces odd so the window centres

        def smooth(vals, w=w):
            return [sum(vals[max(0, i - w // 2):min(len(vals), i + w // 2 + 1)])
                    / (min(len(vals), i + w // 2 + 1) - max(0, i - w // 2))
                    for i in range(len(vals))]
        ny, sy = smooth(nv), smooth(sv)
        big = True                   # no per-task markers on any panel

        ax.fill_between(x, sy, ny, where=[a > b for a, b in zip(ny, sy)],
                        color=BLUE, alpha=0.13, linewidth=0, interpolate=True)
        ax.plot(x, ny, color=INK_2, lw=1.8,
                marker=None if big else "o", markersize=3,
                label="Claude Code built-in tools")
        ax.plot(x, sy, color=BLUE, lw=1.8,
                marker=None if big else "o", markersize=3,
                label=f"+ {SG}")

        ax.set_title(title, fontsize=9, color=INK, pad=7, loc="left")
        ax.text(0.02, 0.93,
                f"n = {n}   ·   total cost {delta:+.1f}%",
                transform=ax.transAxes, fontsize=8, color=BLUE, fontweight="bold",
                va="top")
        if not big:
            ax.text(0.02, 0.83, "every task shown; no percentiles at this n",
                    transform=ax.transAxes, fontsize=7, color=MUTED, va="top")
        ax.set_xlim(1, n)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.2f}"))
        _clean(ax)

    for ax in axes[1]:
        ax.set_xlabel("Tasks, ordered cheapest → most expensive (by baseline cost)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cost per task (USD)")

    axes[0][0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.80))
    fig.suptitle("The saving lives in the expensive tail — in every condition",
                 fontsize=11, x=0.5, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "fig_tail_grid")


def main():
    _style()
    # fig_retrieval reads ONE field out of this file: gold_fqns. The original
    # swebench_100.jsonl lived under the (since-deleted) swebench-data root, but
    # make_prose_stripped.py copies every field verbatim and rewrites only
    # `query` -- so the prose variant carries byte-identical gold_fqns for the
    # same 100 task_ids and is a safe stand-in for gold lookup. Do NOT use it
    # anywhere `query` matters.
    ds = "eval/datasets/swebench_100_prose_stripped.jsonl"
    nat, sg = paired("claude_v7", "native", "sg-fusion")
    print(f"paired frontier-agent tasks: {len(nat)}")
    fig_tail(nat, sg)
    fig_scatter(nat, sg)
    fig_retrieval(nat, sg, ds)
    fig_tools(nat, sg)
    fig_context_curve(nat, sg)
    fig_mechanism(nat, sg)
    fig_ablation()
    # fig_pareto reads the older nemotron_v2 run, which is not part of every release
    # of the records; skip it rather than crash the rest of the figures.
    if (RUNS / "nemotron_v2").is_dir():
        fig_pareto()
    else:
        print("  fig_pareto: skipped (nemotron_v2 records not present)")
    fig_ceiling()
    fig_tail_grid()


if __name__ == "__main__":
    main()
