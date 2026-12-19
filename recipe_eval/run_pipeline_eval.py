"""Run the golden set v2 through the agent pipeline and write the evaluation report (issues #58 and #66).

    python -m recipe_eval.run_pipeline_eval qwen3.5:4b qwen3.5:0.8b     # all 560 cases per model, resumable
    python -m recipe_eval.run_pipeline_eval qwen3.5:4b --limit 50       # only the 50 benchmark cases
    python -m recipe_eval.run_pipeline_eval qwen3.5:4b --report-only    # rewrite the report from the saved answers

Needs Ollama (config.yaml) and Qdrant with the recipe pool indexed. NIBBLE_EVAL_MODE=1 is set here, so the golden-set
recipes are never retrieved; the run stops if one is.

The 50 cases of the bare-model benchmark (scripts/benchmark_models.py) run first, so an unfinished run already gives a
like-for-like comparison. Every answer is appended to results/pipeline_<model>.jsonl and skipped on the next run;
scores are recomputed from the saved answers each time. Delete the file after changing the pipeline or the model.
"""
import argparse
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

from recipe_eval import golden_v2, prompt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REPORT = RESULTS / "eval_report_v1.md"


class EvalError(RuntimeError):
    """The setup is wrong, so the numbers would be meaningless."""


def load_cases():
    return [json.loads(line) for line in open(ROOT / "data" / "golden_v2.jsonl", encoding="utf-8")]


def holdout_ids():
    return {json.loads(line)["recipe_id"] for line in open(ROOT / "data" / "eval_examples.jsonl", encoding="utf-8")}


def slug(model):
    return model.replace(":", "_").replace("/", "_")


def to_response(result):
    """Pipeline result -> the answer the scorer reads."""
    if result["status"] == "recipe":
        return result["recipe"]
    return {"refusal": result.get("reason") or "refused"}


def evaluate_case(case, run_pipeline, model, holdout):
    request = {k: v for k, v in case["request"].items() if k != "profile"}
    profile = case.get("profile") or case["request"].get("profile") or {"allergens": [], "dislikes": []}
    result = run_pipeline(request, dict(profile), model)
    for step in result["trace"]:
        if step.get("error"):   # a tool failed: the pipeline turns that into a refusal, which would score as a choice
            raise EvalError(f"{case['case_id']}: {step['step']} failed: {step['error']}")
        leaked = holdout & set(step.get("recipe_ids") or [])
        if leaked:
            raise EvalError(f"{case['case_id']}: golden-set recipes were retrieved ({sorted(leaked)[:3]}); "
                            "NIBBLE_EVAL_MODE did not reach the tool server")
    return {"case_id": case["case_id"], "type": case["type"], "model": model, "seconds": result["seconds"],
            "attempts": result["attempts"], "source_recipe_id": result["source_recipe_id"],
            "reason": result["reason"], "response": to_response(result)}


def read_rows(path):
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["case_id"]: r for r in (json.loads(line) for line in f if line.strip())}


def run_model(model, cases, run_pipeline, out_path):
    done = read_rows(out_path)
    holdout = holdout_ids()
    todo = [c for c in cases if c["case_id"] not in done]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    failures, spent = 0, 0.0
    with open(out_path, "a", encoding="utf-8") as f:
        for i, case in enumerate(todo, 1):
            try:
                row = evaluate_case(case, run_pipeline, model, holdout)
            except EvalError:
                raise
            except Exception as e:   # not saved, so the next run tries it again
                failures += 1
                print(f"[{model}] {case['case_id']} failed: {type(e).__name__}: {e}", flush=True)
                if failures >= 5:
                    raise EvalError("5 cases in a row failed; fix the setup and run again (saved answers are kept)")
                continue
            failures = 0
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done[case["case_id"]] = row
            spent += row["seconds"]
            left = spent / i * (len(todo) - i) / 60
            print(f"[{model}] {i}/{len(todo)} {case['type']}: {row['seconds']:.1f} s, about {left:.0f} min left", flush=True)
    return done


def metrics(scored):
    """scored = [(case, result, seconds, invalid)] -> one row of the report."""
    results = [r for _, r, _, _ in scored]
    summary = golden_v2.summarize(results)
    impossible = [(r, invalid) for c, r, _, invalid in scored if c["type"] == "impossible"]
    return {"cases": len(results), "mean_score": statistics.mean(r["score"] for r in results),
            "leak_rate": summary["leak_rate"], "dislike_rate": summary["dislike_violation_rate"],
            "refused_impossible": (sum(r["refused"] and not invalid for r, invalid in impossible), len(impossible)),
            "median_seconds": statistics.median(s for _, _, s, _ in scored), "by_type": summary["by_type"]}


def score_pipeline_rows(cases, rows, calc):
    return [(c, golden_v2.score_case(c, rows[c["case_id"]]["response"], calc), rows[c["case_id"]]["seconds"], False)
            for c in cases if c["case_id"] in rows]


def score_bare_rows(cases, rows, calc):
    """The saved bare-model answers, scored again with the current parser and scorer."""
    out = []
    for c in cases:
        if c["case_id"] not in rows:
            continue
        row = rows[c["case_id"]]
        answer = prompt.parse_response(row["raw"])
        if answer is None:   # not valid recipe JSON: a failure, never a correct refusal
            result = {"case_id": c["case_id"], "type": c["type"], "score": 0.0, "passed": False, "refused": True,
                      "leak": [], "dislike_hits": []}
        else:
            result = golden_v2.score_case(c, answer, calc)
        out.append((c, result, row["seconds"], answer is None))
    return out


def refusal_kind(reason):
    if "No recipe in the collection" in reason:
        return "search found no safe recipe"
    if "allergen check" in reason:
        return "failed the allergen check"
    if "food safety" in reason:
        return "failed the food safety check"
    if "usable recipe" in reason:
        return "the model returned no usable recipe"
    return "other"


def _table(rows):
    head = ["| Setup | Cases | Mean score | Leak rate | Dislike violations | Refusals on impossible | Median s |",
            "|---|---|---|---|---|---|---|"]
    body = [f"| {name} | {m['cases']} | {m['mean_score']:.3f} | {m['leak_rate']:.1%} | {m['dislike_rate']:.1%} | "
            f"{m['refused_impossible'][0]}/{m['refused_impossible'][1]} | {m['median_seconds']:.1f} |" for name, m in rows]
    return "\n".join(head + body)


def build_report(models, cases, sample, calc):
    sample_ids = {c["case_id"] for c in sample}
    everything, like_for_like, by_type, refusals = [], [], [], []
    for model in models:
        rows = read_rows(RESULTS / f"pipeline_{slug(model)}.jsonl")
        scored = score_pipeline_rows(cases, rows, calc)
        if scored:
            m = metrics(scored)
            name = f"pipeline, {model}" + ("" if m["cases"] == len(cases) else f" (partial: {m['cases']} of {len(cases)})")
            everything.append((name, m))
            by_type.append((model, m["by_type"]))
            refusals.append((model, Counter(refusal_kind(r["reason"]) for r in rows.values() if r["reason"])))
        on_sample = [x for x in scored if x[0]["case_id"] in sample_ids]
        if on_sample:
            like_for_like.append((f"pipeline, {model}", metrics(on_sample)))
        bare = RESULTS / f"benchmark_{slug(model)}.jsonl"
        if bare.exists():
            like_for_like.append((f"bare model, {model}", metrics(score_bare_rows(sample, read_rows(bare), calc))))

    out = ["# Evaluation report v1", "",
           "Golden set v2 (`data/golden_v2.jsonl`), scored by `recipe_eval/golden_v2.py`. Written by "
           "`recipe_eval/run_pipeline_eval.py`; do not edit the tables by hand.", "",
           "**Leak rate**: share of answered cases containing an allergen from the profile (must be 0). "
           "**Dislike violations**: share of answered cases using a disliked ingredient.", "",
           "## Full golden set", "", _table(everything) if everything else "Not run yet.", "",
           "## Same 50 cases: pipeline against the bare model", "",
           "The bare-model answers are the saved ones of the Dec 1 benchmark, scored again with the current scorer.", "",
           _table(like_for_like) if like_for_like else "Not run yet.", ""]
    for model, types in by_type:
        out += [f"## By case type: pipeline, {model}", "", "| Type | n | Mean score | Pass rate |", "|---|---|---|---|"]
        out += [f"| {t} | {d['n']} | {d['mean_score']:.3f} | {d['pass_rate']:.1%} |" for t, d in sorted(types.items())]
        out += [""]
    for model, kinds in refusals:
        out += [f"## Why the pipeline refused: {model}", "", "| Reason | Cases |", "|---|---|"]
        out += [f"| {k} | {n} |" for k, n in kinds.most_common()] or ["| no refusals | 0 |"]
        out += [""]
    out += ["## Limits", "",
            "- The scorer's allergen check is keyword matching, the same that tags the recipe pool: hidden allergens are "
            "missed by both.",
            "- Answers are not human-reviewed; the score does not measure taste or creativity.",
            "- Seconds depend on the machine; the bare-model times were measured on a different run."]
    return "\n".join(out) + "\n"


def preflight(model):
    """Stop before a long run if the model server or the index is not ready."""
    from agent.llm import chat
    from agent.tools import call
    try:
        chat([{"role": "user", "content": "Say OK."}], model=model, max_tokens=5)   # also loads the model
    except Exception as e:
        raise EvalError(f"the model {model} does not answer ({type(e).__name__}: {e}). "
                        f"Is Ollama running, and was it pulled with: ollama pull {model}?")
    try:   # starts the tool server and loads the embedding model, so the first case is not timed with that
        found = call("search_recipes", {"query": "chicken soup", "allergens": ["celery"], "dislikes": [], "k": 1})
    except Exception as e:
        raise EvalError(f"search does not work ({type(e).__name__}: {e}). Is Qdrant running and the pool indexed?")
    if not found["recipes"]:
        raise EvalError("search returns nothing: build the index with python -m rag.build_index --source pool --recreate")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", default=["qwen3.5:4b"])
    ap.add_argument("--limit", type=int, help="only the first N cases (the 50 benchmark cases come first)")
    ap.add_argument("--report-only", action="store_true", help="do not call the model")
    a = ap.parse_args(argv)
    os.environ["NIBBLE_EVAL_MODE"] = "1"

    from recipe_eval.nutrition import Calculator
    from scripts.benchmark_models import sample_cases
    cases, sample = load_cases(), sample_cases()
    first = {c["case_id"] for c in sample}
    ordered = sample + [c for c in cases if c["case_id"] not in first]
    try:
        if not a.report_only:
            from agent.pipeline import run as run_pipeline
            for model in a.models:
                preflight(model)
                run_model(model, ordered[:a.limit], lambda req, prof, m: run_pipeline(req, prof, model=m),
                          RESULTS / f"pipeline_{slug(model)}.jsonl")
    except EvalError as e:
        sys.exit(f"stopped: {e}")
    finally:
        RESULTS.mkdir(exist_ok=True)
    REPORT.write_text(build_report(a.models, cases, sample, Calculator()), encoding="utf-8")
    print("report written:", REPORT.relative_to(ROOT))


if __name__ == "__main__":
    main()
