"""Pooled relevance labels for experiments R1, R3 and R4 (docs/MILESTONE2.md section 3.4).
Grading guide: rag/docs/retrieval-labels.md.

    python -m rag.labelling sample     # draw the labelling sample from golden set v2 -> results/rag/sample.json
    python -m rag.labelling file       # after the runs: the recipes to grade -> results/rag/labels/to_label.csv

The sample is 150 golden set v2 requests drawn per case type with a fixed seed, cravings over-represented because they
are where query rewriting (R4) should matter most. The refusal types (impossible, conflicting_mood) are left out: their
right answer is no recipe, so "a relevant recipe" has no clear meaning for them.

The file holds, for each sampled request, every recipe that any setup put in its top 5, once, in a shuffled order and
without the setup or rank, so the grader can't favour a setup. Each row gets a grade:
    2  relevant: a good answer to the request      1  partly relevant      0  not relevant
The grader fills in `grade` and returns the file as results/rag/labels/labels.csv; rag/score.py reads it.
"""
import argparse
import csv
import io
import json
import random
from pathlib import Path

from .common import get_client, point_id, settings
from .experiments import EXPERIMENTS, OUT_DIR, _read_jsonl, load_cases

SAMPLE_PATH = OUT_DIR / "sample.json"
LABEL_DIR = OUT_DIR / "labels"
SEED = 2026
STRATA = {"craving": 50, "allergen_trap": 35, "allergen_clean": 35, "dislike_trap": 30}
POOL_DEPTH = 5   # nDCG@5 and Precision@5 only need each setup's top 5
# Where each setup's run is: R1 and R3 ran on every request, R4 on the sample only.
RUN_FILES = {s: OUT_DIR / "runs" / f"{s}.jsonl" for s in ("baseline", "sections", "fixed256", "bm25", "hybrid")}
RUN_FILES.update({s: OUT_DIR / "r4" / "runs" / f"{s}.jsonl" for s in ("rewrite", "hyde")})
COLUMNS = ("item", "case_id", "request", "recipe_id", "title", "ingredients", "directions", "grade", "note")
GRADES = (0, 1, 2)


def draw_sample(cases=None, strata=STRATA, seed=SEED):
    """{seed, strata, case_ids}: per case type, `n` golden set v2 cases drawn at random with a fixed seed."""
    cases = cases if cases is not None else load_cases(["golden_v2"])
    rng = random.Random(seed)
    ids = []
    for kind, n in strata.items():
        pool = sorted(c["case_id"] for c in cases if c["type"] == kind)
        if n > len(pool):
            raise ValueError(f"only {len(pool)} {kind} cases, asked for {n}")
        ids += rng.sample(pool, n)
    return {"seed": seed, "strata": strata, "case_ids": sorted(ids)}


def request_text(case):
    """The request as the grader reads it."""
    req, prof = case["request"], case["profile"]
    parts = []
    if req.get("craving"):
        parts.append(f"Craving: {req['craving'].strip()}")
    parts.append(f"Available ingredients: {', '.join(req.get('ingredients') or []) or '(none)'}")
    if req.get("tags"):
        parts.append(f"Wanted: {', '.join(t.replace('_', ' ') for t in req['tags'])}")
    if prof["allergens"]:
        parts.append(f"Allergies: {', '.join(prof['allergens'])}")
    if prof["dislikes"]:
        parts.append(f"Dislikes: {', '.join(prof['dislikes'])}")
    return " | ".join(parts)


def pool_top(runs, case_ids, depth=POOL_DEPTH):
    """{case_id: {recipe_id: {setup: rank}}}: every recipe in some setup's top `depth`, for the sampled cases."""
    wanted, pool = set(case_ids), {}
    for setup, records in runs.items():
        for r in records:
            if r["case_id"] not in wanted:
                continue
            for h in r["hits"][:depth]:
                pool.setdefault(r["case_id"], {}).setdefault(h["recipe_id"], {})[setup] = h["rank"]
    return pool


def label_rows(cases, pool, recipes, seed=SEED):
    """The rows to grade: per request, its pooled recipes in a shuffled order. Requests take turns by type (craving,
    allergen trap, ...), so grading the file from the top, and stopping early, still covers every type."""
    rng, rows = random.Random(seed), []
    by_id = {c["case_id"]: c for c in cases}
    by_type = {}
    for cid in sorted(pool):
        by_type.setdefault(by_id[cid].get("type", ""), []).append(cid)
    queues = [by_type[t] for t in sorted(by_type)]
    order = []
    while any(queues):
        order += [q.pop(0) for q in queues if q]
    for cid in order:
        rids = sorted(pool[cid])
        rng.shuffle(rids)
        for rid in rids:
            r = recipes[rid]
            rows.append({"item": len(rows) + 1, "case_id": cid, "request": request_text(by_id[cid]), "recipe_id": rid,
                         "title": r["title"], "ingredients": "; ".join(r["ingredients"]),
                         "directions": " ".join(r["steps"]), "grade": "", "note": ""})
    return rows


def write_csv(rows, path):
    """UTF-8 with a byte-order mark, so Excel shows fractions and accents correctly."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def read_rows(path):
    """The rows of a label file as dicts. The delimiter (',', ';' as Excel saves in some locales, or tab) is read from
    the header line only: the recipe text in the rows has semicolons and commas of its own, which mislead a sniffer."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        text = f.read()
    header = text.split("\n", 1)[0]
    return list(csv.DictReader(io.StringIO(text, newline=""), delimiter=max(",;\t", key=header.count)))


def read_labels(path):
    """{(case_id, recipe_id): grade} from a graded file; raises on a grade that isn't 0, 1 or 2. Rows left empty are
    skipped (rag/score.py reports how much of each setup's top 5 is graded)."""
    out = {}
    for row in read_rows(path):
        g = (row.get("grade") or "").strip()
        if not g:
            continue
        if g not in {str(x) for x in GRADES}:
            raise ValueError(f"item {row.get('item')}: grade must be 0, 1 or 2, got {g!r}")
        out[(row["case_id"].strip(), row["recipe_id"].strip())] = int(g)
    return out


def _fetch_recipes(client, ids):
    main = settings()["collection"]
    out = {}
    ids = sorted(ids)
    for start in range(0, len(ids), 500):
        for p in client.retrieve(main, [point_id(i) for i in ids[start: start + 500]],
                                 with_payload=["recipe_id", "title", "ingredients", "steps"]):
            out[p.payload["recipe_id"]] = p.payload
    return out


def build_file(sample_path=SAMPLE_PATH, out_dir=LABEL_DIR, run_files=RUN_FILES, client=None):
    with open(sample_path, encoding="utf-8") as f:
        sample = json.load(f)
    missing = [s for s, p in run_files.items() if not Path(p).exists()]
    if missing:
        raise SystemExit(f"no run yet for: {', '.join(missing)} (see python -m rag.experiments --help)")
    runs = {s: _read_jsonl(p) for s, p in run_files.items()}
    lost = {s: len(set(sample["case_ids"]) - {r["case_id"] for r in recs}) for s, recs in runs.items()}
    if any(lost.values()):
        raise SystemExit(f"some sampled requests have no run: {lost}")
    pool = pool_top(runs, sample["case_ids"])
    recipes = _fetch_recipes(client or get_client(), {rid for c in pool.values() for rid in c})
    rows = label_rows(load_cases(["golden_v2"]), pool, recipes)
    out_dir = Path(out_dir)
    write_csv(rows, out_dir / "to_label.csv")
    with open(out_dir / "pool_top5.jsonl", "w", encoding="utf-8") as f:   # the key: which setup ranked what
        for cid in sorted(pool):
            f.write(json.dumps({"case_id": cid, "recipes": pool[cid]}) + "\n")
    print(f"{len(rows)} recipes to grade for {len(pool)} requests ({len(rows) / max(len(pool), 1):.1f} per request), "
          f"from the top {POOL_DEPTH} of {', '.join(runs)}")
    print(f"wrote {out_dir / 'to_label.csv'} and {out_dir / 'pool_top5.jsonl'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("sample", "file"))
    args = ap.parse_args()
    if args.step == "sample":
        sample = draw_sample()
        SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(SAMPLE_PATH, "w", encoding="utf-8") as f:
            json.dump(sample, f, indent=1)
        print(f"{len(sample['case_ids'])} requests ({', '.join(f'{k} {v}' for k, v in STRATA.items())}), "
              f"seed {SEED} -> {SAMPLE_PATH}")
        print(f"experiments: {EXPERIMENTS}")
    else:
        build_file()


if __name__ == "__main__":
    main()
