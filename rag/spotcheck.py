"""Human spot check of the AI-made retrieval labels (results/rag/labels/labels.csv).

    python -m rag.spotcheck build      # -> results/rag/labels/spot_check.csv, to grade by hand
    python -m rag.spotcheck compare    # after grading -> agreement with the AI grades, results/rag/spot_check.json

The grades in labels.csv were made by Claude agents, not by a person. Before the choice of retrieval setup rests on
them, a person grades a small part of the same rows without seeing the AI grades, and the two are compared.

The part graded: 20 of the 150 labelled requests (5 per case type, fixed seed), and for each, every recipe that the
setups deciding R3 and R4 (baseline, bm25, hybrid, hyde) put in their top 5: about 13 per request, 260 rows. Grading
whole requests lets the comparison recompute nDCG@5 per setup on the human grades, so it shows both how often the
grades agree and whether the winners (bm25 and hyde over the baseline) still win on human grades.

The file has the columns of to_label.csv; the AI grade is not in it. Grade with the same rubric
(rag/docs/retrieval-labels.md) and save it under the same name.
"""
import argparse
import csv
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from .experiments import OUT_DIR, _read_jsonl, load_cases
from .labelling import COLUMNS, GRADES, LABEL_DIR, RUN_FILES, read_labels, read_rows, write_csv
from .score import DEPTH, bootstrap_diff, per_case

SPOT_PATH = LABEL_DIR / "spot_check.csv"
AI_PATH = LABEL_DIR / "labels.csv"
OUT_PATH = OUT_DIR / "spot_check.json"
SEED = 2027                       # not the sample's seed, so the spot check isn't the first requests of the file
PER_TYPE = 5
SETUPS = ("baseline", "bm25", "hybrid", "hyde")


def choose_requests(case_ids, types, per_type=PER_TYPE, seed=SEED):
    """`per_type` case ids of each type, at random with a fixed seed; in turns by type, so stopping early is fair."""
    rng = random.Random(seed)
    by_type = {}
    for cid in sorted(case_ids):
        by_type.setdefault(types[cid], []).append(cid)
    picked = [rng.sample(by_type[t], min(per_type, len(by_type[t]))) for t in sorted(by_type)]
    return [cid for turn in zip(*picked) for cid in turn]


def spot_rows(label_rows, pool, case_ids, setups=SETUPS, depth=DEPTH, seed=SEED):
    """The rows of to_label.csv to grade again: per chosen request, the recipes in the top `depth` of any of
    `setups`, shuffled, with the grade and note emptied. `pool` is {case_id: {recipe_id: {setup: rank}}}."""
    rng = random.Random(seed)
    by_case = {}
    for r in label_rows:
        by_case.setdefault(r["case_id"], {})[r["recipe_id"]] = r
    out = []
    for cid in case_ids:
        rids = sorted(rid for rid, ranks in pool[cid].items()
                      if any(s in ranks and ranks[s] <= depth for s in setups))
        rng.shuffle(rids)
        for rid in rids:
            row = {k: by_case[cid][rid].get(k, "") for k in COLUMNS}
            row.update(item=len(out) + 1, grade="", note="")
            out.append(row)
    return out


def kappa(pairs, weights="none"):
    """Cohen's kappa of (human, ai) grade pairs; weights "quadratic" counts a 0-vs-2 disagreement four times a
    0-vs-1. None when it is undefined (one grade only on both sides)."""
    n = len(pairs)
    if not n:
        return None
    k = len(GRADES)
    w = (lambda i, j: (i - j) ** 2 / (k - 1) ** 2) if weights == "quadratic" else (lambda i, j: float(i != j))
    obs = Counter(pairs)
    h, a = Counter(p[0] for p in pairs), Counter(p[1] for p in pairs)
    observed = sum(w(i, j) * obs[(i, j)] for i in GRADES for j in GRADES) / n
    expected = sum(w(i, j) * h[i] * a[j] for i in GRADES for j in GRADES) / n ** 2
    return None if expected == 0 else 1 - observed / expected


def agreement(human, ai):
    """Agreement on the rows both graded. human and ai are {(case_id, recipe_id): grade}."""
    keys = sorted(set(human) & set(ai))
    pairs = [(human[k], ai[k]) for k in keys]
    n = len(pairs)
    if not n:
        return {"rows": 0}
    return {"rows": n,
            "exact": sum(h == a for h, a in pairs) / n,
            "within_one": sum(abs(h - a) <= 1 for h, a in pairs) / n,
            "kappa": kappa(pairs), "kappa_quadratic": kappa(pairs, "quadratic"),
            "mean_human": statistics.mean(h for h, _ in pairs), "mean_ai": statistics.mean(a for _, a in pairs),
            "ai_higher": sum(a > h for h, a in pairs), "ai_lower": sum(a < h for h, a in pairs),
            "confusion": {f"human {i}": {f"ai {j}": Counter(pairs)[(i, j)] for j in GRADES} for i in GRADES}}


def setups_on(runs, grades, case_ids):
    """nDCG@5 and Precision@5 per setup on these requests, and each setup's nDCG@5 difference from the baseline with
    its paired bootstrap 95% interval."""
    cases = per_case(runs, grades, case_ids)
    base = cases.get("baseline", {})
    out = {}
    for s, per in cases.items():
        scored = [c for c in case_ids if c in per and per[c]["ndcg"] is not None]
        row = {"ndcg": statistics.mean(per[c]["ndcg"] for c in scored) if scored else None,
               "precision": statistics.mean(per[c]["p"] for c in case_ids if c in per) if per else None}
        if s != "baseline" and base:
            common = [c for c in scored if c in base and base[c]["ndcg"] is not None]
            a, b = [per[c]["ndcg"] for c in common], [base[c]["ndcg"] for c in common]
            row["ndcg_diff"] = statistics.mean(x - y for x, y in zip(a, b)) if common else None
            row["ci95"] = list(bootstrap_diff(a, b)) if len(common) > 1 else [None, None]
        out[s] = row
    return out


def compare_files(spot_path=SPOT_PATH, ai_path=AI_PATH, run_files=RUN_FILES, setups=SETUPS):
    spot = [(r["case_id"].strip(), r["recipe_id"].strip()) for r in read_rows(spot_path)]
    human, ai = read_labels(spot_path), read_labels(ai_path)
    runs = {s: _read_jsonl(run_files[s]) for s in setups}
    return summarize(spot, human, ai, runs)


def summarize(spot, human, ai, runs):
    """spot: the (case_id, recipe_id) rows of the spot-check file, in order; human and ai: grades by row."""
    order = list(dict.fromkeys(c for c, _ in spot))
    complete = [c for c in order if all((c, r) in human for cc, r in spot if cc == c)]
    keys = [k for k in spot if k[0] in complete]
    human_c = {k: human[k] for k in keys}
    ai_c = {k: ai[k] for k in keys if k in ai}
    return {"requests": len(order), "complete_requests": len(complete),
            "rows": len(spot), "graded_rows": sum(k in human for k in spot),
            "agreement": agreement({k: human[k] for k in spot if k in human}, ai),
            "setups_human": setups_on(runs, human_c, complete),
            "setups_ai_same_rows": setups_on(runs, ai_c, complete)}


def print_report(res):
    a = res["agreement"]
    print(f"{res['graded_rows']} of {res['rows']} rows graded; {res['complete_requests']} of {res['requests']} "
          f"requests complete")
    if not a.get("rows"):
        print("no row graded yet")
        return
    f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
    print(f"\nagreement with the AI grades on {a['rows']} rows: exact {a['exact']:.0%}, within one grade "
          f"{a['within_one']:.0%}, kappa {f(a['kappa'])}, weighted kappa {f(a['kappa_quadratic'])}")
    print(f"mean grade: human {a['mean_human']:.2f}, AI {a['mean_ai']:.2f} (AI higher on {a['ai_higher']} rows, "
          f"lower on {a['ai_lower']})")
    print("            " + "".join(f"{'AI ' + str(j):>7}" for j in GRADES))
    for i in GRADES:
        print(f"  human {i}   " + "".join(f"{a['confusion'][f'human {i}'][f'ai {j}']:>7}" for j in GRADES))
    print(f"\non the {res['complete_requests']} complete requests, same rows:")
    print(f"{'setup':10}{'nDCG human':>12}{'nDCG AI':>10}{'diff human':>12}{'95% human':>20}{'diff AI':>10}")
    for s, h in res["setups_human"].items():
        ai = res["setups_ai_same_rows"][s]
        ci = h.get("ci95", [None, None])
        cis = "-" if ci[0] is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
        dh = "-" if h.get("ndcg_diff") is None else f"{h['ndcg_diff']:+.3f}"
        da = "-" if ai.get("ndcg_diff") is None else f"{ai['ndcg_diff']:+.3f}"
        print(f"{s:10}{f(h['ndcg'], 3):>12}{f(ai['ndcg'], 3):>10}{dh:>12}{cis:>20}{da:>10}")


def build(out=SPOT_PATH, force=False):
    out = Path(out)
    if out.exists() and not force and read_labels(out):
        raise SystemExit(f"{out} already has grades; use --force to overwrite it")
    with open(LABEL_DIR / "to_label.csv", encoding="utf-8-sig", newline="") as f:
        label_rows = list(csv.DictReader(f))
    pool = {p["case_id"]: p["recipes"] for p in _read_jsonl(LABEL_DIR / "pool_top5.jsonl")}
    types = {c["case_id"]: c["type"] for c in load_cases(["golden_v2"])}
    case_ids = choose_requests([c for c in pool], types)
    rows = spot_rows(label_rows, pool, case_ids)
    write_csv(rows, out)
    per_type = ", ".join(f"{t} {n}" for t, n in sorted(Counter(types[c] for c in case_ids).items()))
    print(f"{len(rows)} rows for {len(case_ids)} requests ({per_type});"
          f" the top {DEPTH} of {', '.join(SETUPS)} -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("build", "compare"))
    ap.add_argument("--file", default=str(SPOT_PATH))
    ap.add_argument("--force", action="store_true", help="build: overwrite a spot-check file that has grades")
    args = ap.parse_args()
    if args.step == "build":
        build(args.file, args.force)
    else:
        res = compare_files(args.file)
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print_report(res)
        print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
