"""Compare runs with the test environment exposed against the no-test runs on the same tasks.

    python -m eval.scripts.test_env_pilot [--tag claude_tests_v1] [--json out.json]

For each condition (no-test: the 2.1.278 built-in and plain records; test environment:
the same two arms under --tag), on the tasks both arms of the condition completed:
funnel stages, whether gold code was read before the agent first ran code, how often
it ran code at all, solve rate, input tokens and turns. Paired solve contrasts use
exact McNemar.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from eval.scripts import funnel_strict as fs
from eval.scripts.paper_analysis import (EXEC, ROOT, STAGE_NAMES, behaviour, boot_ratio,
                                         funnel_stages, load, mcnemar, pct, tokens)

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "eval" / "datasets" / "pilot30_verified.txt"
NO_TEST = (("claude_v8", "native"), ("claude_v7_rep2", "sg-fusion-plain"))


def first_exec_turn(tag: str, d: dict):
    t = ROOT / tag / "_claude_transcripts" / (d["run_id"] + ".jsonl")
    turn = 0
    for line in open(t, encoding="utf-8"):
        try:
            o = json.loads(line)
        except Exception:
            continue
        c = (o.get("message") or {}).get("content")
        if o.get("type") != "assistant" or not isinstance(c, list):
            continue
        used = False
        for b in c:
            if isinstance(b, dict) and b.get("type") == "tool_use":
                used = True
                if b.get("name") == "Bash" and EXEC.search((b.get("input") or {}).get("command", "")):
                    return turn
        turn += used
    return None


def arm_summary(tag: str, recs: dict, tasks: list) -> dict:
    stages = [funnel_stages(tag, recs[t], "claude") for t in tasks]
    read_first, ran = 0, 0
    for t in tasks:
        x = first_exec_turn(tag, recs[t])
        c = fs.claude_content_turn(tag, recs[t])
        ran += x is not None
        read_first += c is not None and (x is None or c <= x)
    beh = [behaviour(ROOT / tag / "_claude_transcripts" / (recs[t]["run_id"] + ".jsonl"))
           for t in tasks]
    n = len(tasks)
    cost = [recs[t].get("imputed_cost") or 0.0 for t in tasks]
    tok = [tokens(recs[t]) for t in tasks]
    gold_turn = [fs.claude_content_turn(tag, recs[t]) for t in tasks]
    reached = [x for x in gold_turn if x is not None]
    solved = sum(bool(recs[t]["resolved"]) for t in tasks)
    return {
        "cost": {"mean": round(st.mean(cost), 3), "median": round(st.median(cost), 3),
                 "p90": round(pct(cost, 0.9), 3), "max": round(max(cost), 3),
                 "total": round(sum(cost), 2),
                 "per_solve": round(sum(cost) / solved, 3) if solved else None},
        "tokens": {"median": round(st.median(tok)), "p90": round(pct(tok, 0.9)),
                   "max": round(max(tok))},
        "output_tokens_mean": round(st.mean(recs[t].get("billed_output") or 0 for t in tasks)),
        "peak_context_mean": round(st.mean(recs[t].get("peak_context_tokens") or 0 for t in tasks)),
        "wall_s": {"median": round(st.median(recs[t].get("wall_s") or 0 for t in tasks), 1),
                   "p90": round(pct([recs[t].get("wall_s") or 0 for t in tasks], 0.9), 1)},
        "calls_to_gold_code": {"median": st.median(reached) if reached else None,
                               "within_3": sum(x < 3 for x in reached)},
        "tool_calls_mean": round(st.mean(recs[t].get("n_tool_calls") or 0 for t in tasks), 1),
        "funnel": {name: round(100 * sum(bool(s[i]) for s in stages) / n, 1)
                   for i, name in enumerate(STAGE_NAMES)},
        "gold_code_before_first_code_run": round(100 * read_first / n, 1),
        "ran_code": ran,
        "ran_code_after_edit": sum(b["ran_code_after_edit"] for b in beh),
        "solved": sum(bool(recs[t]["resolved"]) for t in tasks),
        "tokens_mean": round(st.mean(tokens(recs[t]) for t in tasks)),
        "turns_mean": round(st.mean(b["turns"] for b in beh), 1),
    }


def condition(pairs, tasks: list) -> dict:
    (ta, aa), (tb, ab) = pairs
    A, B = load(ta)[aa], load(tb)[ab]
    c = [t for t in tasks if t in A and t in B
         and A[t].get("resolved") is not None and B[t].get("resolved") is not None]
    g = sum(1 for t in c if B[t]["resolved"] and not A[t]["resolved"])
    l = sum(1 for t in c if A[t]["resolved"] and not B[t]["resolved"])
    def paired(key):
        pairs = [(key(A[t]), key(B[t])) for t in c]
        a, b = st.mean(x for x, _ in pairs), st.mean(y for _, y in pairs)
        lo, hi = boot_ratio(pairs)
        return {"change_pct": round((b - a) / a * 100, 1) if a else None,
                "ci95": [round(lo, 1), round(hi, 1)]}
    return {"n": len(c), "built_in": arm_summary(ta, A, c), "retriever": arm_summary(tb, B, c),
            "retriever_vs_built_in": {"gained": g, "lost": l, "p": round(mcnemar(g, l), 3),
                                      "cost": paired(lambda d: d.get("imputed_cost") or 0.0),
                                      "tokens": paired(tokens),
                                      "wall_s": paired(lambda d: d.get("wall_s") or 0.0)},
            "tasks": c}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="claude_tests_v1")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    tasks = [t for t in TASKS.read_text().split() if t]
    report = {"no_test": condition(NO_TEST, tasks),
              "test_env": condition(((args.tag, "native"), (args.tag, "sg-fusion-plain")), tasks)}
    # Same arm, with and without the test environment, on tasks both conditions completed.
    for arm_i, label in ((0, "built_in"), (1, "retriever")):
        (ta, aa), (tb, ab) = NO_TEST[arm_i], ((args.tag, "native"), (args.tag, "sg-fusion-plain"))[arm_i]
        A, B = load(ta)[aa], load(tb)[ab]
        c = [t for t in tasks if A.get(t, {}).get("resolved") is not None
             and B.get(t, {}).get("resolved") is not None]
        g = sum(1 for t in c if B[t]["resolved"] and not A[t]["resolved"])
        l = sum(1 for t in c if A[t]["resolved"] and not B[t]["resolved"])
        row = {"n": len(c), "gained": g, "lost": l, "p": round(mcnemar(g, l), 3)}
        for name, key in (("cost", lambda d: d.get("imputed_cost") or 0.0), ("tokens", tokens)):
            pairs = [(key(A[t]), key(B[t])) for t in c]
            a, b = st.mean(x for x, _ in pairs), st.mean(y for _, y in pairs)
            lo, hi = boot_ratio(pairs)
            row[name] = {"no_test_mean": round(a, 3), "test_env_mean": round(b, 3),
                         "change_pct": round((b - a) / a * 100, 1) if a else None,
                         "ci95": [round(lo, 1), round(hi, 1)]}
        report[f"{label}_test_env_vs_no_test"] = row
    for k in ("no_test", "test_env"):
        r = report[k]
        print(f"\n{k}  (n={r['n']})")
        for arm in ("built_in", "retriever"):
            s = r[arm]
            print(f"  {arm:<10} solved {s['solved']:>2}  gold code before first run "
                  f"{s['gold_code_before_first_code_run']:>5}%  ran code {s['ran_code']:>2} "
                  f"(after edit {s['ran_code_after_edit']:>2})  tokens {s['tokens_mean']:>9,}  "
                  f"turns {s['turns_mean']}")
            print("             funnel " + "  ".join(f"{v:>5}" for v in s["funnel"].values()))
            print(f"             cost {s['cost']}  wall {s['wall_s']}  "
                  f"to-gold {s['calls_to_gold_code']}  peak ctx {s['peak_context_mean']:,}")
        print(f"  retriever vs built-in: {r['retriever_vs_built_in']}")
    for label in ("built_in", "retriever"):
        print(f"{label} with vs without test env: {report[f'{label}_test_env_vs_no_test']}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
