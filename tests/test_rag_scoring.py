"""Tests for experiment R4's parsing, the labelling sample and file, and the scorer (no Qdrant, no model needed).

Run from the project root:
    python -m unittest tests.test_rag_scoring -v
"""
import os
import tempfile
import unittest

from rag.labelling import STRATA, draw_sample, label_rows, pool_top, read_labels, read_rows, write_csv
from rag.rewrite import parse_hyde, parse_rewrite, request_text
from rag.score import bootstrap_diff, ndcg, precision, score
from rag.spotcheck import agreement, choose_requests, kappa, spot_rows, summarize


def run(case_hits):
    """A fake run: {case_id: [recipe_ids]} -> records."""
    return [{"case_id": c, "hits": [{"recipe_id": r, "rank": i + 1} for i, r in enumerate(rs)], "leaks": [],
             "unverified": [], "ms": 50.0} for c, rs in case_hits.items()]


class RewriteParsingTest(unittest.TestCase):
    def test_fenced_json_is_parsed(self):
        text = '```json\n{"query": "spicy chicken", "exclude": ["mushrooms"], "tags": ["spicy", "Low Carb"]}\n```'
        self.assertEqual(parse_rewrite(text), {"query": "spicy chicken", "exclude": ["mushrooms"],
                                               "tags": ["spicy", "low_carb"]})

    def test_unknown_tags_are_dropped_and_bad_answers_rejected(self):
        self.assertEqual(parse_rewrite('{"query": "soup", "tags": ["cozy"]}')["tags"], [])
        for bad in ("", "no json here", '{"query": ""}', '{"query": "x", "exclude": "milk"}', "{not json}"):
            self.assertIsNone(parse_rewrite(bad), bad)

    def test_hyde_text_is_cleaned(self):
        self.assertEqual(parse_hyde("<title>Rice Bowl</title>\nIngredients: rice, egg\nDirections: Cook."),
                         "Rice Bowl\nIngredients: rice, egg\nDirections: Cook.")
        self.assertIsNone(parse_hyde("OK"))

    def test_request_text_has_what_the_raw_query_has(self):
        text = request_text({"craving": "Keto dinner.", "tags": ["low_carb"], "ingredients": ["butter", "kale"]})
        self.assertEqual(text, "Craving: Keto dinner.\nWanted: low carb\nAvailable ingredients: butter, kale")


class LabellingTest(unittest.TestCase):
    def test_sample_is_stratified_and_reproducible(self):
        a, b = draw_sample(), draw_sample()
        self.assertEqual(a, b)
        self.assertEqual(len(a["case_ids"]), sum(STRATA.values()))
        self.assertEqual(len(set(a["case_ids"])), len(a["case_ids"]))
        self.assertNotEqual(a["case_ids"], draw_sample(seed=1)["case_ids"])

    def test_pool_is_the_union_of_every_top_5(self):
        runs = {"baseline": run({"c1": ["a", "b", "c", "d", "e", "f"]}), "bm25": run({"c1": ["f", "a", "g"]})}
        pool = pool_top(runs, ["c1"])
        self.assertEqual(set(pool["c1"]), {"a", "b", "c", "d", "e", "f", "g"})   # f is 6th for baseline, 1st for bm25
        self.assertEqual(pool["c1"]["a"], {"baseline": 1, "bm25": 2})

    def test_file_hides_setups_and_round_trips(self):
        case = {"case_id": "c1", "request": {"ingredients": ["rice"], "tags": [], "craving": "Light"},
                "profile": {"allergens": ["milk"], "dislikes": []}}
        recipes = {r: {"title": f"T{r}", "ingredients": ["1 cup rice"], "steps": ["Cook."]} for r in "abc"}
        rows = label_rows([case], {"c1": {r: {"baseline": 1} for r in "abc"}}, recipes)
        self.assertEqual(sorted(r["recipe_id"] for r in rows), ["a", "b", "c"])
        self.assertNotIn("setup", rows[0])
        self.assertIn("Allergies: milk", rows[0]["request"])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.csv")
            for i, r in enumerate(rows):
                r["grade"] = str(i % 3) if i < 2 else ""   # one left ungraded
            write_csv(rows, path)
            got = read_labels(path)
            self.assertEqual(len(got), 2)
            with open(path, "w", encoding="utf-8-sig") as f:   # Excel with a ';' locale
                f.write("item;case_id;recipe_id;grade\n1;c1;a;2\n2;c1;b;0\n")
            self.assertEqual(read_labels(path), {("c1", "a"): 2, ("c1", "b"): 0})
            with open(path, "w", encoding="utf-8-sig") as f:
                f.write("item,case_id,recipe_id,grade\n1,c1,a,3\n")
            with self.assertRaises(ValueError):
                read_labels(path)

    def test_recipe_text_does_not_confuse_the_delimiter(self):
        # A sniffer reading the first rows turned off doubled quotes, so an inch mark (9\") broke the row.
        rows = [{"item": i + 1, "case_id": "c1", "request": "Craving: x | Available ingredients: a, b",
                 "recipe_id": f"r{i}", "title": "Gin; tonic", "ingredients": "1 lime; 2 oz gin, chilled; ice",
                 "directions": 'Use a 9" glass; rub the rim, gently. Pour in gin; then tonic.',
                 "grade": str(i % 3), "note": ""} for i in range(40)]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.csv")
            write_csv(rows, path)
            self.assertEqual(len(read_rows(path)), 40)
            self.assertEqual(read_labels(path), {("c1", f"r{i}"): i % 3 for i in range(40)})


class ScoreTest(unittest.TestCase):
    def test_ndcg_and_precision(self):
        grades = {"a": 2, "b": 1, "c": 0}
        self.assertAlmostEqual(ndcg(["a", "b", "c"], grades), 1.0)
        self.assertLess(ndcg(["c", "b", "a"], grades), 1.0)
        self.assertEqual(ndcg(["x"], {"x": 0}), None)              # nothing relevant in the pool
        self.assertEqual(ndcg(["x", "y"], grades), 0.0)            # ungraded counts as 0
        self.assertEqual(precision(["a", "b", "c", "x", "y"], grades), 0.4)

    def test_bootstrap_interval(self):
        self.assertEqual(bootstrap_diff([0.5] * 20, [0.5] * 20), (0.0, 0.0))
        lo, hi = bootstrap_diff([0.9] * 20, [0.5] * 20)
        self.assertGreater(lo, 0)

    def test_decision_rule(self):
        cases = [f"c{i}" for i in range(40)]
        labels = {}
        for c in cases:
            labels.update({(c, "good"): 2, (c, "ok"): 1, (c, "bad"): 0})
        runs = {"baseline": run({c: ["bad", "ok", "good"] for c in cases}),
                "bm25": run({c: ["good", "ok", "bad"] for c in cases}),      # clearly better
                "hybrid": run({c: ["bad", "ok", "good"] for c in cases}),    # the same
                "sections": run({c: ["good", "ok", "bad"] for c in cases})}  # better, but leaked once
        runs["sections"][0]["leaks"] = ["r1"]
        res = score(runs, labels, cases)
        r3 = {r["setup"]: r for r in res["experiments"]["R3"]["compared"]}
        self.assertTrue(r3["bm25"]["adopt"])
        self.assertFalse(r3["hybrid"]["adopt"])
        self.assertEqual(res["experiments"]["R3"]["winner"], "bm25")
        r1 = {r["setup"]: r for r in res["experiments"]["R1"]["compared"]}
        self.assertFalse(r1["sections"]["adopt"])
        self.assertFalse(r1["sections"]["no_leak"])
        self.assertEqual(res["experiments"]["R1"]["winner"], "baseline")
        self.assertEqual(res["setups"]["baseline"]["coverage"], 1.0)


class SpotCheckTest(unittest.TestCase):
    def test_kappa(self):
        self.assertAlmostEqual(kappa([(0, 0), (1, 1), (2, 2), (1, 1)]), 1.0)
        # 2x2 example: observed agreement 0.7, chance 0.5 -> 0.4
        pairs = [(1, 1)] * 35 + [(0, 0)] * 35 + [(1, 0)] * 15 + [(0, 1)] * 15
        self.assertAlmostEqual(kappa(pairs), 0.4)
        self.assertIsNone(kappa([(2, 2)] * 5))
        self.assertLess(kappa([(0, 2), (2, 0), (1, 1), (0, 0)], "quadratic"), kappa([(0, 1), (1, 0), (1, 1), (0, 0)],
                                                                                      "quadratic"))

    def test_requests_are_balanced_and_take_turns(self):
        types = {f"c{i}": "ab"[i % 2] for i in range(20)}
        ids = choose_requests(types, types, per_type=3)
        self.assertEqual(ids, choose_requests(types, types, per_type=3))
        self.assertEqual([types[c] for c in ids], list("ababab"))

    def test_rows_are_the_top_5_of_the_checked_setups_without_grades(self):
        pool = {"c1": {"a": {"baseline": 1}, "b": {"hyde": 5}, "c": {"sections": 1}, "d": {"bm25": 6}}}
        label = [{"case_id": "c1", "recipe_id": r, "title": r, "grade": "2", "note": "AI"} for r in "abcd"]
        rows = spot_rows(label, pool, ["c1"])
        self.assertEqual(sorted(r["recipe_id"] for r in rows), ["a", "b"])   # c: not checked; d: rank 6
        self.assertTrue(all(r["grade"] == "" and r["note"] == "" for r in rows))

    def test_agreement_and_only_complete_requests_scored(self):
        a = agreement({("c", "x"): 2, ("c", "y"): 0}, {("c", "x"): 2, ("c", "y"): 1})
        self.assertEqual((a["rows"], a["exact"], a["within_one"], a["ai_higher"]), (2, 0.5, 1.0, 1))
        spot = [("c1", "good"), ("c1", "bad"), ("c2", "good"), ("c2", "bad")]
        human = {("c1", "good"): 2, ("c1", "bad"): 0, ("c2", "good"): 2}   # c2 half graded
        ai = {k: 2 for k in spot}
        runs = {"baseline": run({"c1": ["bad", "good"], "c2": ["bad", "good"]}),
                "hyde": run({"c1": ["good", "bad"], "c2": ["good", "bad"]})}
        res = summarize(spot, human, ai, runs)
        self.assertEqual(res["complete_requests"], 1)
        self.assertGreater(res["setups_human"]["hyde"]["ndcg_diff"], 0)
        self.assertEqual(res["setups_ai_same_rows"]["hyde"]["ndcg_diff"], 0)


if __name__ == "__main__":
    unittest.main()
