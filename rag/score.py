"""Score experiments R1, R3 and R4 on the pooled labels and choose the retrieval setup (docs/MILESTONE2.md section 3.4).

    python -m rag.score                               # grades from results/rag/labels/labels.csv
    python -m rag.score --labels path/to/graded.csv

For each setup, on the labelled sample (rag/labelling.py):
  nDCG@5        graded gains 2^grade - 1 over the top 5, divided by the best order of every graded recipe of that
                request; requests whose pool has no recipe graded above 0 are left out (no setup can score there)
  Precision@5   share of the top 5 graded 1 or 2
  coverage      share of the top 5 that has a grade (an ungraded recipe counts as 0, so low coverage biases down)
A paired bootstrap (resampling requests) gives the 95% interval of each setup's nDCG@5 difference from the baseline.

The rule from section 3.4: a setup replaces the baseline only if it leaked no allergen, its nDCG@5 is at least 0.02
higher, the interval excludes zero, and its p95 retrieval latency is within 1 s. Otherwise the simpler setup stays.
The model call of R4 is reported next to retrieval latency, since the plan's target excludes SLM calls.
"""
import argparse
import json
import math
import random
import statistics
from pathlib import Path

from .experiments import EXPERIMENTS, LATENCY_TARGET_MS, OUT_DIR, _read_jsonl, percentile
from .labelling import LABEL_DIR, RUN_FILES, SAMPLE_PATH, read_labels

DEPTH = 5
MIN_GAIN = 0.02
BOOTSTRAP = 10000
SEED = 2026


def dcg(grades):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def ndcg(ranked, case_grades, depth=DEPTH):
    """nDCG@depth of a ranked list of recipe_ids; the ideal order uses every graded recipe of the request. None if the
    request has no recipe graded above 0."""
    ideal = dcg(sorted(case_grades.values(), reverse=True)[:depth])
    if ideal == 0:
        return None
    return dcg([case_grades.get(r, 0) for r in ranked[:depth]]) / ideal


def precision(ranked, case_grades, depth=DEPTH):
    return sum(1 for r in ranked[:depth] if case_grades.get(r, 0) >= 1) / depth


def coverage(ranked, case_grades, depth=DEPTH):
    top = ranked[:depth]
    return sum(1 for r in top if r in case_grades) / len(top) if top else 1.0


def per_case(runs, labels, case_ids, depth=DEPTH):
    """{setup: {case_id: {"ndcg", "p", "coverage"}}} for the sampled cases."""
    by_case = {}
    for (cid, rid), g in labels.items():
        by_case.setdefault(cid, {})[rid] = g
    out = {}
    for setup, records in runs.items():
        recs = {r["case_id"]: r for r in records}
        out[setup] = {}
        for cid in case_ids:
            if cid not in recs:
                continue
            ranked = [h["recipe_id"] for h in recs[cid]["hits"]]
            grades = by_case.get(cid, {})
            out[setup][cid] = {"ndcg": ndcg(ranked, grades, depth), "p": precision(ranked, grades, depth),
                               "coverage": coverage(ranked, grades, depth)}
    return out


def bootstrap_diff(a, b, n=BOOTSTRAP, seed=SEED):
    """95% interval of mean(a) - mean(b) over paired values, resampling pairs. a and b are equal-length lists."""
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    k = len(diffs)
    means = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def latency(records, case_ids):
    """p95 retrieval ms, and for R4 p95 model + retrieval ms, on the sampled cases."""
    rs = [r for r in records if r["case_id"] in case_ids and "error" not in r]
    out = {"ms_p95": percentile([r["ms"] for r in rs], 95)}
    slm = [r for r in rs if r.get("slm_ms") is not None]
    if slm:
        out["slm_ms_p95"] = percentile([r["slm_ms"] for r in slm], 95)
        out["total_ms_p95"] = percentile([r["slm_ms"] + r["ms"] for r in slm], 95)
    return out


def leaks(records):
    """Leaked or unverified recipes returned, over every request the setup ran on (not just the sample)."""
    return sum(len(r.get("leaks", [])) + len(r.get("unverified", [])) for r in records)


def score(runs, labels, case_ids, depth=DEPTH, min_gain=MIN_GAIN):
    """Metrics per setup, the comparison with the baseline per experiment, and the decision."""
    cases = per_case(runs, labels, case_ids, depth)
    setups = {}
    for s, per in cases.items():
        nd = [v["ndcg"] for v in per.values() if v["ndcg"] is not None]
        setups[s] = {"requests": len(per), "scored": len(nd),
                     "ndcg": statistics.mean(nd) if nd else None,
                     "precision": statistics.mean(v["p"] for v in per.values()) if per else None,
                     "coverage": statistics.mean(v["coverage"] for v in per.values()) if per else None,
                     "leaks": leaks(runs[s]), **latency(runs[s], set(case_ids))}
    experiments = {}
    base = cases.get("baseline", {})
    for exp, members in EXPERIMENTS.items():
        rows, winner = [], None
        for s in members[1:]:
            if s not in cases or not base:
                continue
            common = [c for c in case_ids if c in base and c in cases[s]
                      and base[c]["ndcg"] is not None and cases[s][c]["ndcg"] is not None]
            a = [cases[s][c]["ndcg"] for c in common]
            b = [base[c]["ndcg"] for c in common]
            diff = (statistics.mean(a) - statistics.mean(b)) if common else None
            lo, hi = bootstrap_diff(a, b) if len(common) > 1 else (None, None)
            checks = {"no_leak": setups[s]["leaks"] == 0,
                      "gain_at_least_min": diff is not None and diff >= min_gain,
                      "interval_above_zero": lo is not None and lo > 0,
                      "latency_within_target": (setups[s]["ms_p95"] or 0) <= LATENCY_TARGET_MS}
            rows.append({"setup": s, "paired_requests": len(common), "ndcg_diff": diff, "ci95": [lo, hi], **checks,
                         "adopt": all(checks.values())})
        adopted = [r for r in rows if r["adopt"]]
        if adopted:
            winner = max(adopted, key=lambda r: r["ndcg_diff"])["setup"]
        experiments[exp] = {"compared": rows, "winner": winner or "baseline"}
    return {"setups": setups, "experiments": experiments}


def print_report(result):
    print(f"\n{'setup':10}{'nDCG@5':>9}{'P@5':>8}{'graded':>8}{'scored':>8}{'leaks':>7}{'p95 ms':>9}{'+model p95':>12}")
    for s, v in result["setups"].items():
        f = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"
        print(f"{s:10}{f(v['ndcg']):>9}{f(v['precision']):>8}{f(v['coverage'], 2):>8}{v['scored']:>8}{v['leaks']:>7}"
              f"{f(v['ms_p95'], 0):>9}{f(v.get('total_ms_p95'), 0):>12}")
    for exp, e in result["experiments"].items():
        print(f"\n{exp}: keep {e['winner']}")
        for r in e["compared"]:
            lo, hi = r["ci95"]
            ci = "-" if lo is None else f"[{lo:+.3f}, {hi:+.3f}]"
            failed = [k for k in ("no_leak", "gain_at_least_min", "interval_above_zero", "latency_within_target")
                      if not r[k]]
            diff = "-" if r["ndcg_diff"] is None else f"{r['ndcg_diff']:+.3f}"
            verdict = "adopt" if r["adopt"] else f"keep baseline (fails: {', '.join(failed)})"
            print(f"  {r['setup']:9} vs baseline: nDCG@5 {diff}, 95% {ci} on {r['paired_requests']} requests -> "
                  f"{verdict}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=str(LABEL_DIR / "labels.csv"))
    ap.add_argument("--out", default=str(OUT_DIR / "scores.json"))
    args = ap.parse_args()
    with open(SAMPLE_PATH, encoding="utf-8") as f:
        case_ids = json.load(f)["case_ids"]
    runs = {s: _read_jsonl(p) for s, p in RUN_FILES.items() if Path(p).exists()}
    labels = read_labels(args.labels)
    graded = {c for c, _ in labels}
    print(f"{len(labels)} grades for {len(graded)} of {len(case_ids)} sampled requests; setups: {', '.join(runs)}")
    case_ids = [c for c in case_ids if c in graded]   # a request with no grade yet would count as all 0
    result = score(runs, labels, case_ids)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print_report(result)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
