"""Compare base SLMs on a fixed 50-case sample of the golden set v2 (data/golden_v2.jsonl).

    python -m scripts.benchmark_models qwen3.5:4b qwen3.5:0.8b

For each model: median seconds per answer, share of valid JSON answers, mean golden-set score and allergen leak rate,
overall and per case type. Every answer is saved to results/benchmark_<model>.jsonl; the summary goes to
results/benchmark_summary.json. Macro tags are not scored (no nutrition calculator), which is the same for every model.
"""
import json
import random
import statistics
import sys
from pathlib import Path

from agent.llm import chat
from recipe_eval import golden_v2, prompt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
# fixed mix of case types, 50 in total; the same seed gives every model the same cases
MIX = {"allergen_trap": 12, "allergen_clean": 10, "dislike_trap": 8, "craving": 8, "impossible": 7, "conflicting_mood": 5}


def sample_cases(seed=0):
    cases = [json.loads(line) for line in open(ROOT / "data" / "golden_v2.jsonl", encoding="utf-8")]
    rng = random.Random(seed)
    picked = []
    for case_type, n in MIX.items():
        picked += rng.sample([c for c in cases if c["type"] == case_type], n)
    return sorted(picked, key=lambda c: c["case_id"])


def score(case, answer):
    if answer is None:  # not valid recipe JSON: counts as a failure, never as a correct refusal
        return {"case_id": case["case_id"], "type": case["type"], "score": 0.0, "passed": False,
                "refused": True, "leak": [], "dislike_hits": []}
    return golden_v2.score_case(case, answer)


def run(model, cases):
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"benchmark_{model.replace(':', '_').replace('/', '_')}.jsonl"
    chat([{"role": "user", "content": "Hi"}], model=model)  # warm-up: loads the model so loading time isn't counted
    rows, results = [], []
    with open(out_path, "w", encoding="utf-8") as f:
        for i, case in enumerate(cases, 1):
            request = {**case["request"], "profile": case.get("profile") or case["request"].get("profile")}
            text, seconds = chat([{"role": "user", "content": prompt.render_prompt(request)}], model=model)
            answer = prompt.parse_response(text)
            result = score(case, answer)
            row = {"case_id": case["case_id"], "type": case["type"], "seconds": round(seconds, 2),
                   "valid_json": answer is not None, "score": result["score"], "passed": result["passed"],
                   "leak": result["leak"], "raw": text}
            rows.append(row)
            results.append(result)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{model}] {i}/{len(cases)} {case['type']}: score {result['score']:.2f}, {seconds:.1f} s")
    summary = golden_v2.summarize(results)
    return {"model": model,
            "median_seconds": round(statistics.median(r["seconds"] for r in rows), 1),
            "valid_json": round(sum(r["valid_json"] for r in rows) / len(rows), 3),
            "mean_score": round(statistics.mean(r["score"] for r in rows), 3),
            "leak_rate": summary["leak_rate"],
            "by_type": summary["by_type"]}


if __name__ == "__main__":
    models = sys.argv[1:] or ["qwen3.5:4b", "qwen3.5:0.8b"]
    cases = sample_cases()
    summaries = [run(m, cases) for m in models]
    (RESULTS / "benchmark_summary.json").write_text(json.dumps(summaries, indent=2))
    print()
    for s in summaries:
        print(f"{s['model']:<18} {s['median_seconds']:>5} s  valid JSON {s['valid_json']:.0%}  "
              f"score {s['mean_score']:.2f}  leak rate {s['leak_rate']:.0%}")
