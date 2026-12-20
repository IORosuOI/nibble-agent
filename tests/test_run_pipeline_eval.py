"""The evaluation runner, with a fake pipeline (no model and no Qdrant needed)."""
import tempfile
import unittest
from pathlib import Path

from recipe_eval import run_pipeline_eval as R

CASE = {"case_id": "v2-x", "type": "impossible", "expected": "refuse", "profile": {"allergens": ["milk"], "dislikes": []},
        "request": {"ingredients": ["milk"], "tags": [], "profile": {"allergens": ["milk"], "dislikes": []}}}


def result(status="refusal", ids=(), error=None):
    step = {"step": "search", "seconds": 0.1, "recipe_ids": list(ids)}
    if error:
        step["error"] = error
    return {"status": status, "recipe": None, "source_recipe_id": None, "warnings": [],
            "reason": "No recipe in the collection is safe for this profile and request.", "attempts": 0, "seconds": 1.5,
            "trace": [step]}


class TestRunner(unittest.TestCase):
    def test_answers_are_saved_and_not_asked_again(self):
        calls = []

        def fake(request, profile, model):
            calls.append((request, profile))
            return result()

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            R.run_model("m", [CASE], fake, path)
            rows = R.run_model("m", [CASE], fake, path)
        self.assertEqual(len(calls), 1)
        self.assertNotIn("profile", calls[0][0])
        self.assertEqual(calls[0][1], CASE["profile"])
        m = R.metrics(R.score_pipeline_rows([CASE], rows, None))
        self.assertEqual((m["mean_score"], m["refused_impossible"], m["median_seconds"]), (1.0, (1, 1), 1.5))

    def test_a_retrieved_golden_recipe_stops_the_run(self):
        holdout = sorted(R.holdout_ids())[:1]
        with self.assertRaises(R.EvalError):
            R.evaluate_case(CASE, lambda *a: result(ids=holdout), "m", set(holdout))

    def test_a_failed_tool_is_not_counted_as_a_refusal(self):
        with self.assertRaises(R.EvalError):
            R.evaluate_case(CASE, lambda *a: result(error="index not tagged"), "m", set())

    def test_invalid_json_from_the_bare_model_is_not_a_refusal(self):
        scored = R.score_bare_rows([CASE], {"v2-x": {"raw": "sorry, no", "seconds": 2.0}}, None)
        self.assertEqual(R.metrics(scored)["refused_impossible"], (0, 1))


if __name__ == "__main__":
    unittest.main()
