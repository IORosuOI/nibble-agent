"""Experiments R1 (chunking), R3 (retriever) and R4 (query rewriting): run test requests through each setup, save each
setup's top 10 and the time of every query, for scoring on the pooled labels (docs/MILESTONE2.md section 3).

Setups (one factor changed at a time from the baseline: one chunk per recipe, dense, raw request, hard filters):
  baseline  one chunk per recipe, dense             (R1 and R3)
  sections  ingredient and step chunks, dense       (R1)
  fixed256  256-token windows with overlap, dense   (R1)
  bm25      one chunk per recipe, BM25              (R3)
  hybrid    one chunk per recipe, dense + BM25, RRF (R3)
  rewrite   baseline, but the SLM rewrites the request into query, exclusions and tags first (R4, rag/rewrite.py)
  hyde      baseline, but the SLM writes a made-up recipe that is searched instead (R4, rag/rewrite.py)

Test requests: the 560 golden set v2 cases (profiles with allergens and dislikes, cravings, traps) and the 1,200
first-set requests (ingredients and tags, no profile). The 1,200 golden recipes are excluded from every search (all
golden set v2 recipes are among them), so no setup can find a case's own reference recipe.

Each request goes through rag.tool.search_recipes, the same path as the MCP tool: profile allergens are hard filters
with verified recipes only, dislikes and diet tags are filters relaxed only when fewer than k recipes are left. Tag
boosts are off (they only work in dense mode, so they would favour one setup); the mood tags are words in the query.

The setups run interleaved (all five on one request, in rotating order, before the next request), so a slow patch
of the machine hits every setup alike. For believable absolute times, run it plugged in with other apps closed.

R4 calls the SLM once per request and method before retrieval (cached in <out>/llm.jsonl, timed separately as
slm_ms), so it runs on the labelling sample only (rag/labelling.py), with an OpenAI-compatible server running.

Run from the project root, with Qdrant running and the chunk collections built (about 20 minutes for R1 and R3):
    python -m rag.experiments                          # R1 and R3 setups, both sets
    python -m rag.experiments --setups baseline bm25 --limit 50
    python -m rag.experiments --setups baseline rewrite hyde --cases results/rag/sample.json --out results/rag/r4
Writes into results/rag/:
    runs/<setup>.jsonl  one line per request: query, filters, time in ms, position in the order, top 10
                        (recipe_id, score, title), relaxed, leaks
    pool.jsonl          per request, the union of every setup's top 10 (what gets labelled for nDCG@5)
    summary.json        per setup and set: leak rate, recipes returned, latency p50/p95, overlap with the baseline
"""
import argparse
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from httpx import TransportError
from qdrant_client.http.exceptions import ResponseHandlingException

from .common import get_client, settings
from .load import EVAL_PATH, ROOT
from .search import DIET_TAGS, normalize_allergens
from .tool import search_recipes

GOLDEN_V2_PATH = ROOT / "data" / "golden_v2.jsonl"
OUT_DIR = ROOT / "results" / "rag"
SETUPS = {   # name: (mode, chunking, query)
    "baseline": ("dense", "recipe", "raw"),
    "sections": ("dense", "sections", "raw"),
    "fixed256": ("dense", "fixed256", "raw"),
    "bm25": ("bm25", "recipe", "raw"),
    "hybrid": ("hybrid", "recipe", "raw"),
    "rewrite": ("dense", "recipe", "rewrite"),
    "hyde": ("dense", "recipe", "hyde"),
}
DEFAULT_SETUPS = ("baseline", "sections", "fixed256", "bm25", "hybrid")   # R4 needs the SLM: ask for it by name
EXPERIMENTS = {"R1": ("baseline", "sections", "fixed256"), "R3": ("baseline", "bm25", "hybrid"),
               "R4": ("baseline", "rewrite", "hyde")}
SETS = ("golden_v2", "first_set")
K = 10
LATENCY_TARGET_MS = 1000
RETRIES = 1   # a dropped connection to Qdrant is retried this many times
CONNECTION_ERRORS = (ResponseHandlingException, TransportError, ConnectionError)


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_cases(sets=SETS, golden_v2_path=GOLDEN_V2_PATH, first_set_path=EVAL_PATH):
    """Every test request in one shape: case_id, set, type, expected, request (ingredients, tags, craving),
    profile (allergens, dislikes) and recipe_id (the reference recipe, excluded from the search)."""
    cases = []
    if "golden_v2" in sets:
        for c in _read_jsonl(golden_v2_path):
            profile = c.get("profile") or c["request"].get("profile") or {}
            cases.append({"case_id": c["case_id"], "set": "golden_v2", "type": c["type"], "expected": c["expected"],
                          "request": c["request"], "profile": {"allergens": profile.get("allergens", []),
                                                               "dislikes": profile.get("dislikes", [])},
                          "recipe_id": c.get("recipe_id")})
    if "first_set" in sets:
        for e in _read_jsonl(first_set_path):
            cases.append({"case_id": e["example_id"], "set": "first_set", "type": "first_set", "expected": "recipe",
                          "request": e["request"], "profile": {"allergens": [], "dislikes": []},
                          "recipe_id": e["recipe_id"]})
    return cases


def raw_query(request):
    """The raw request as one query (the baseline of section 3; R4 compares rewrites against it): the craving,
    the mood tags as words, and the available ingredients.
    {"craving": "Keto dinner, please.", "tags": ["keto"], "ingredients": ["butter", "cabbage"]}
        -> "Keto dinner, please. keto recipe with butter, cabbage" """
    craving = (request.get("craving") or "").strip()
    mood = ", ".join(t.replace("_", " ") for t in request.get("tags") or [])
    ingredients = ", ".join(request.get("ingredients") or [])
    text = " ".join(p for p in (craving, mood) if p)
    text = f"{text} recipe" if text else "recipe"
    return f"{text} with {ingredients}" if ingredients else text


def run_case(case, setup, k=K, client=None, collection=None, exclude_eval_set=True, llm_cache=None):
    """One request through one setup. Returns the run record (see the module docstring). R4 setups read the model's
    answer for this request from `llm_cache` ({(case_id, method): record}, rag.rewrite.generate); a missing or
    unusable answer falls back to the raw query and is marked `fallback`."""
    mode, chunking, method = SETUPS[setup]
    req, prof = case["request"], case["profile"]
    query, exclude, extra_tags, as_document, fallback = raw_query(req), [], [], False, False
    slm_ms = None
    if method != "raw":
        from .rewrite import search_input
        cached = (llm_cache or {}).get((case["case_id"], method))
        query, exclude, extra_tags, as_document, fallback = search_input(req, method, cached)
        slm_ms = cached.get("slm_ms") if cached else None
    diet = list(dict.fromkeys(t for t in list(req.get("tags") or []) + extra_tags if t in DIET_TAGS))
    has_profile = bool(prof["allergens"] or prof["dislikes"])
    profile = SimpleNamespace(allergens=prof["allergens"], dislikes=prof["dislikes"])
    rec = {"case_id": case["case_id"], "set": case["set"], "type": case["type"], "setup": setup, "query": query,
           "allergens": prof["allergens"], "dislikes": prof["dislikes"], "diet_tags": diet}
    if method != "raw":
        rec.update(method=method, exclude=exclude, fallback=fallback, slm_ms=slm_ms)
    attempts = 0
    while True:   # a dropped connection is retried once; only the attempt that answered is timed
        attempts += 1
        t0 = time.perf_counter()
        try:
            res = search_recipes(query, profile_id=case["case_id"] if has_profile else None, exclude=exclude, k=k,
                                 tags=diet, get_profile=lambda _: profile, client=client, collection=collection,
                                 exclude_eval_set=exclude_eval_set, mode=mode, chunking=chunking,
                                 as_document=as_document)
            break
        except CONNECTION_ERRORS as e:
            if attempts <= RETRIES:
                time.sleep(1)
                continue
            error = e
        except Exception as e:   # recorded, so one bad case doesn't stop the run
            error = e
        rec.update(ms=round((time.perf_counter() - t0) * 1000, 2), error=f"{type(error).__name__}: {error}",
                   attempts=attempts, hits=[], relaxed=[], leaks=[], unverified=[])
        return rec
    ms = (time.perf_counter() - t0) * 1000
    banned = set(normalize_allergens(prof["allergens"]))
    rec.update(ms=round(ms, 2), attempts=attempts, relaxed=res.relaxed,
               hits=[{"rank": i + 1, "recipe_id": r.recipe_id, "score": round(r.score, 5), "title": r.title}
                     for i, r in enumerate(res.recipes)],
               # Checked again here, against what came back, not trusted from the filter
               leaks=[r.recipe_id for r in res.recipes if banned & set(r.allergens)],
               unverified=[r.recipe_id for r in res.recipes if banned and r.allergen_status != "verified"],
               reference_returned=case["recipe_id"] in {r.recipe_id for r in res.recipes})
    return rec


def _warm_up(setup, k, client, collection, exclude_eval_set):
    mode, chunking, method = SETUPS[setup]
    for q in ("chicken", "pasta with tomatoes", "chocolate cake"):   # load models and caches before timing
        search_recipes(q, k=k, client=client, collection=collection, exclude_eval_set=exclude_eval_set,
                       mode=mode, chunking=chunking, as_document=method == "hyde")


def run_all(cases, setups=DEFAULT_SETUPS, k=K, client=None, collection=None, exclude_eval_set=True, out=None,
            report=True, llm_cache=None):
    """Every case through every setup, interleaved: all setups run on one request before the next request, so a
    slow patch of the machine hits every setup alike and the latencies stay comparable. The order of the setups
    rotates from one request to the next, so no setup always runs first (or always after another has warmed the
    caches). Writes runs/<setup>.jsonl if `out` is given. Returns {setup: records}, records in case order."""
    client = client or get_client()
    setups = list(setups)
    for s in setups:
        _warm_up(s, k, client, collection, exclude_eval_set)
    runs, t0 = {s: [] for s in setups}, time.perf_counter()
    for i, case in enumerate(cases):
        for pos in range(len(setups)):
            s = setups[(i + pos) % len(setups)]
            rec = run_case(case, s, k, client, collection, exclude_eval_set, llm_cache)
            rec["position"] = pos   # 0 = this setup ran first on this request
            runs[s].append(rec)
        if report and ((i + 1) % 50 == 0 or i + 1 == len(cases)):
            print(f"  {i + 1}/{len(cases)} requests", end="\r", flush=True)
    if report:
        print(f"  {len(cases)} requests x {len(setups)} setups in {time.perf_counter() - t0:.0f}s")
    if out:
        path = Path(out) / "runs"
        path.mkdir(parents=True, exist_ok=True)
        for s, records in runs.items():
            with open(path / f"{s}.jsonl", "w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return runs


def percentile(values, p):
    """Nearest-rank percentile (p in 0..100); None for no values."""
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s), max(1, math.ceil(p / 100 * len(s)))) - 1]


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def summarize(runs, k=K):
    """runs: {setup: records}. Per setup and per set (plus 'all'): requests, errors, leak rate, unverified recipes
    returned to a profile with allergens, recipes returned, requests short of k, relaxed requests, latency, and the
    top-10 overlap (Jaccard) with the baseline on the same request."""
    base = {r["case_id"]: [h["recipe_id"] for h in r["hits"]] for r in runs.get("baseline", [])}
    out = {}
    for setup, records in runs.items():
        out[setup] = {}
        for name in ("all",) + SETS:
            rs = [r for r in records if name == "all" or r["set"] == name]
            if not rs:
                continue
            ok = [r for r in rs if "error" not in r]
            with_allergens = [r for r in ok if r["allergens"]]
            returned = sum(len(r["hits"]) for r in with_allergens)
            ms = [r["ms"] for r in ok]
            overlap = [_jaccard([h["recipe_id"] for h in r["hits"]], base[r["case_id"]]) for r in ok
                       if setup != "baseline" and r["case_id"] in base]
            out[setup][name] = {
                "requests": len(rs),
                "errors": len(rs) - len(ok),
                "retried": sum(1 for r in rs if r.get("attempts", 1) > 1),
                "leaked_recipes": sum(len(r["leaks"]) for r in ok),
                "leak_rate": (sum(len(r["leaks"]) for r in with_allergens) / returned) if returned else 0.0,
                "unverified_returned": sum(len(r["unverified"]) for r in ok),
                "reference_returned": sum(1 for r in ok if r.get("reference_returned")),
                "mean_returned": statistics.mean(len(r["hits"]) for r in ok) if ok else 0.0,
                "short_of_k": sum(1 for r in ok if len(r["hits"]) < k),
                "empty": sum(1 for r in ok if not r["hits"]),
                "relaxed": sum(1 for r in ok if r["relaxed"]),
                "ms_p50": percentile(ms, 50),
                "ms_p95": percentile(ms, 95),
                "ms_max": max(ms) if ms else None,
                "within_latency_target": (percentile(ms, 95) or 0) <= LATENCY_TARGET_MS,
                "overlap_with_baseline": statistics.mean(overlap) if overlap else None,
            }
            if SETUPS[setup][2] != "raw":   # R4: the model call comes on top of retrieval
                slm = [r["slm_ms"] for r in ok if r.get("slm_ms") is not None]
                total = [r["slm_ms"] + r["ms"] for r in ok if r.get("slm_ms") is not None]
                out[setup][name].update(fallbacks=sum(1 for r in ok if r.get("fallback")),
                                        slm_ms_p50=percentile(slm, 50), slm_ms_p95=percentile(slm, 95),
                                        total_ms_p50=percentile(total, 50), total_ms_p95=percentile(total, 95))
    return out


def build_pool(runs):
    """Per request, the union of every setup's top 10, with the setups (and ranks) that returned each recipe: the
    candidates to label for nDCG@5 and Precision@5."""
    pool = {}
    for setup, records in runs.items():
        for r in records:
            entry = pool.setdefault(r["case_id"], {"case_id": r["case_id"], "set": r["set"], "type": r["type"],
                                                   "query": r["query"], "allergens": r["allergens"],
                                                   "dislikes": r["dislikes"], "diet_tags": r["diet_tags"],
                                                   "candidates": {}})
            for h in r["hits"]:
                c = entry["candidates"].setdefault(h["recipe_id"], {"recipe_id": h["recipe_id"], "title": h["title"],
                                                                    "ranks": {}})
                c["ranks"][setup] = h["rank"]
    return [{**e, "candidates": list(e["candidates"].values())} for e in pool.values()]


def print_summary(summary):
    cols = ("leak_rate", "unverified_returned", "mean_returned", "short_of_k", "relaxed", "ms_p50", "ms_p95",
            "overlap_with_baseline")
    head = ("leak", "unverif", "returned", "short", "relaxed", "p50 ms", "p95 ms", "overlap")
    for name in ("all",) + SETS:
        rows = [(s, v[name]) for s, v in summary.items() if name in v]
        if not rows:
            continue
        print(f"\n{name} ({rows[0][1]['requests']} requests)")
        print(f"  {'setup':10}" + "".join(f"{h:>10}" for h in head) + f"{'errors':>8}")
        for s, v in rows:
            cells = []
            for c in cols:
                x = v[c]
                cells.append("-" if x is None else f"{x:.4f}" if c == "leak_rate" else
                             f"{x:.2f}" if isinstance(x, float) and c in ("mean_returned", "overlap_with_baseline")
                             else f"{x:.0f}" if isinstance(x, float) else str(x))
            print(f"  {s:10}" + "".join(f"{c:>10}" for c in cells) + f"{v['errors']:>8}")
        for s, v in rows:
            if "slm_ms_p50" in v:
                print(f"  {s}: model call p50 {v['slm_ms_p50'] or 0:.0f} ms, p95 {v['slm_ms_p95'] or 0:.0f} ms; "
                      f"model + retrieval p95 {v['total_ms_p95'] or 0:.0f} ms; {v['fallbacks']} fell back to the "
                      f"raw query")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setups", nargs="+", choices=list(SETUPS), default=list(DEFAULT_SETUPS))
    ap.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    ap.add_argument("--limit", type=int, help="first N requests of each set only (a quick try)")
    ap.add_argument("-k", type=int, default=K)
    ap.add_argument("--out", default=str(OUT_DIR), help=f"output folder (default {OUT_DIR})")
    ap.add_argument("--url", help="Qdrant URL (default from config.yaml)")
    ap.add_argument("--cases", help="only the case_ids in this sample file (rag/labelling.py)")
    ap.add_argument("--llm-url", help="OpenAI-compatible server for R4 (default LM Studio, rag/rewrite.py)")
    ap.add_argument("--llm-model", help="model name on that server (default qwen3.5-4b)")
    args = ap.parse_args()

    cases = load_cases(args.sets)
    if args.cases:
        with open(args.cases, encoding="utf-8") as f:
            wanted = json.load(f)["case_ids"]
        by_id = {c["case_id"]: c for c in cases}
        cases = [by_id[i] for i in wanted if i in by_id]
    if args.limit:
        cases = [c for name in args.sets for c in [c for c in cases if c["set"] == name][:args.limit]]
    client = get_client(args.url)
    print(f"{len(cases)} requests x {len(args.setups)} setups, top {args.k}, collection "
          f"'{settings()['collection']}'")
    llm_cache = None
    methods = [SETUPS[s][2] for s in args.setups if SETUPS[s][2] != "raw"]
    if methods:
        from .rewrite import LLM, LLM_MODEL, LLM_URL, generate
        llm = LLM(args.llm_url or LLM_URL, args.llm_model or LLM_MODEL)
        print(f"R4: asking {llm.model} for {', '.join(methods)} on {len(cases)} requests (cached)")
        llm_cache = generate(cases, methods, llm, Path(args.out) / "llm.jsonl")
    runs = run_all(cases, args.setups, args.k, client, out=args.out, llm_cache=llm_cache)
    summary = summarize(runs, args.k)
    pool = build_pool(runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pool.jsonl", "w", encoding="utf-8") as f:
        for p in pool:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    meta = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "k": args.k, "sets": args.sets,
            "limit": args.limit, "cases_file": args.cases, "interleaved": True,
            "llm": ({"url": args.llm_url, "model": args.llm_model or "default (rag/rewrite.py)"} if methods else None),
            "setups": {s: dict(zip(("mode", "chunking", "query"), SETUPS[s])) for s in args.setups},
            "experiments": EXPERIMENTS, "collection": settings()["collection"],
            "pool_requests": len(pool), "pool_candidates": sum(len(p["candidates"]) for p in pool)}
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": summary}, f, indent=2)
    print_summary(summary)
    print(f"\nlabelling pool: {meta['pool_candidates']} recipes over {meta['pool_requests']} requests "
          f"({meta['pool_candidates'] / max(meta['pool_requests'], 1):.1f} per request)")
    print(f"wrote {out / 'runs'}, {out / 'pool.jsonl'}, {out / 'summary.json'}")
    leaks = sum(v["all"]["leaked_recipes"] + v["all"]["unverified_returned"] for v in summary.values())
    sys.exit(1 if leaks else 0)


if __name__ == "__main__":
    main()
