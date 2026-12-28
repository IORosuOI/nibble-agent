"""Tests for the search_recipes tool, on a throwaway in-memory Qdrant built from 150 golden recipes (no Docker).

Run from the project root:
    python -m unittest discover -s tests -t . -v
The first run downloads the embedding model (about 70 MB) if it isn't cached yet.
"""
import asyncio
import contextlib
import functools
import io
import tempfile
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

from qdrant_client import models

from rag.build_index import add_bm25, create_collection, index_recipes, refresh_fields
from rag.chunking import (CHUNKINGS, WINDOW, _tokenizer, build_chunks, check_chunks, collection_name, fixed_chunks,
                          section_chunks, sync_chunk_payloads)
from rag.common import SPARSE, get_client, point_id
from rag.experiments import (DEFAULT_SETUPS, build_pool, load_cases, percentile, raw_query, run_all, run_case,
                             summarize)
from rag.load import ALLERGEN_NAMES, chunk_text, load_eval
from rag.search import (MODES, UnfilterableAllergen, UnknownAllergen, UnknownTag, allergen_key, index_bm25_count,
                        mentions, search, word_forms)
from rag.load import recipe_words
from rag.tool import search_recipes

COLLECTION = "test_recipes"
PROFILES = {
    "demo": SimpleNamespace(allergens=["peanuts", "dairy"], dislikes=["mushrooms"], likes=["spicy"]),
    "celery": SimpleNamespace(allergens=["celery"], dislikes=[], likes=[]),
    "typo": SimpleNamespace(allergens=["peanutz"], dislikes=[], likes=[]),
    "none": SimpleNamespace(allergens=[], dislikes=[], likes=[]),
}


@contextlib.contextmanager
def untagged(allergen):
    """Act as if data/allergen_map.json didn't list `allergen` (an EU allergen the data isn't tagged with)."""
    left = tuple(a for a in ALLERGEN_NAMES if a != allergen)
    with mock.patch("rag.search.ALLERGENS", left), mock.patch("rag.tool.ALLERGENS", left):
        yield


def get_profile(profile_id):
    if profile_id not in PROFILES:
        raise KeyError(f"No profile with id {profile_id!r}")
    return PROFILES[profile_id]


class SearchRecipesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore")   # local Qdrant warns that payload indexes have no effect
        cls.client = get_client(":memory:")
        with contextlib.redirect_stdout(io.StringIO()):
            cls.recipes = load_eval()[:150]
            create_collection(cls.client, COLLECTION)
            index_recipes(cls.client, COLLECTION, cls.recipes, report=False)
            for chunking in ("sections", "fixed256"):
                build_chunks(cls.client, chunking, main=COLLECTION, report=False)

    def run_tool(self, query, **kw):
        kw.setdefault("exclude_eval_set", False)   # every recipe here is a golden one
        return search_recipes(query, client=self.client, collection=COLLECTION, get_profile=get_profile, **kw)

    def test_profile_allergens_never_come_back(self):
        for query in ("creamy cheese pasta", "peanut butter cookies", "butter cake", "pancakes"):
            res = self.run_tool(query, profile_id="demo", k=10)
            self.assertTrue(res.recipes)
            for r in res.recipes:
                self.assertFalse({"milk", "peanut"} & set(r.allergens), f"{r.recipe_id} {r.allergens}")

    def test_allergens_and_dislikes_passed_to_the_mcp_tool_are_filters(self):
        """Without a saved profile: the server's `allergens` and `dislikes` filter like a profile's."""
        from mcp_server import server
        on_test_index = functools.partial(search_recipes, client=self.client, collection=COLLECTION,
                                          exclude_eval_set=False)

        def call(**kw):
            with mock.patch.object(server, "_search_recipes", on_test_index):
                args = {"query": "creamy mushroom pasta", "k": 10, **kw}
                res = asyncio.run(server.mcp.call_tool("search_recipes", args))
            return res.structured_content["recipes"]

        def has_mushrooms(r):
            return mentions(recipe_words(r["ingredients"], r["steps"]), "mushrooms")

        plain = call()   # nothing excluded: the filters below have something to remove
        self.assertTrue(any("milk" in r["allergens"] for r in plain))
        self.assertTrue(any(has_mushrooms(r) for r in plain))

        no_milk = call(allergens=["dairy"])
        self.assertTrue(no_milk)
        for r in no_milk:
            self.assertNotIn("milk", r["allergens"], r["title"])
            self.assertEqual(r["allergen_status"], "verified", r["title"])

        no_mushrooms = call(dislikes=["mushrooms"])
        self.assertTrue(no_mushrooms)
        self.assertFalse([r["title"] for r in no_mushrooms if has_mushrooms(r)])

    def test_exclude_allergen_word_is_a_hard_filter(self):
        res = self.run_tool("omelette", exclude=["eggs"], k=10)
        self.assertTrue(all("egg" not in r.allergens for r in res.recipes))

    def test_dislikes_are_avoided(self):
        res = self.run_tool("mushroom risotto", profile_id="demo", k=5)
        self.assertEqual(res.relaxed, [])
        self.assertEqual(len(res.recipes), 5)
        for r in res.recipes:
            self.assertFalse(mentions(recipe_words(r.ingredients, r.steps), "mushrooms"), r.title)

    def test_untagged_allergen_in_exclude_is_a_dislike(self):
        with untagged("celery"):
            res = self.run_tool("chicken soup", exclude=["Celery"], k=5)
        self.assertEqual(len(res.recipes), 5)
        for r in res.recipes:
            self.assertFalse(mentions(recipe_words(r.ingredients, r.steps), "celery"), r.title)

    def test_new_eu_allergens_are_hard_filters(self):
        for word, allergen, query in (("Celery", "celery", "chicken soup"), ("mustard", "mustard", "potato salad"),
                                      ("crustacean", "crustaceans", "shrimp"), ("mollusks", "molluscs", "clams"),
                                      ("sulfites", "sulphites", "beef stew with wine"), ("seafood", "shellfish", "shrimp")):
            res = self.run_tool(query, exclude=[word], k=10)
            self.assertTrue(res.recipes, word)
            self.assertEqual(res.relaxed, [])   # an allergen is never a relaxable dislike
            for r in res.recipes:
                self.assertNotIn(allergen, r.allergens, f"{word}: {r.recipe_id} {r.allergens}")

    def test_crustaceans_and_molluscs_are_separate(self):
        self.assertEqual(allergen_key("crustacean"), "crustaceans")
        self.assertEqual(allergen_key("Mollusc"), "molluscs")
        self.assertEqual(allergen_key("seafood"), "shellfish")

    def test_multi_word_dislike_needs_every_word(self):
        words = recipe_words(["1 green bell pepper", "2 onions"], ["Chop the pepper."])
        self.assertTrue(mentions(words, "green peppers"))
        self.assertTrue(mentions(words, "Onion"))
        self.assertFalse(mentions(words, "red peppers"))
        res = self.run_tool("stuffed peppers", exclude=["green peppers"], k=5)
        for r in res.recipes:
            self.assertFalse(mentions(recipe_words(r.ingredients, r.steps), "green peppers"), r.title)

    def test_dislikes_relaxed_when_too_few_left(self):
        # "and" is in 149 of these 150 recipes, so only one is left without it
        res = self.run_tool("dinner", exclude=["and"], k=10)
        self.assertEqual(len(res.recipes), 10)
        self.assertEqual(res.relaxed, ["and"])
        self.assertEqual(len({r.recipe_id for r in res.recipes}), 10)   # no recipe twice

    def test_shown_ids_never_come_back(self):
        first = self.run_tool("chicken", k=5)
        shown = [r.recipe_id for r in first.recipes]
        again = self.run_tool("chicken", shown_ids=shown, k=5)
        self.assertEqual(len(again.recipes), 5)
        self.assertFalse(set(shown) & {r.recipe_id for r in again.recipes})

    def test_eval_mode_leaves_out_golden_recipes(self):
        res = self.run_tool("chicken", exclude_eval_set=True)
        self.assertEqual(res.recipes, [])   # every recipe in this index is a golden one

    def test_unfilterable_allergen_raises(self):
        # every EU allergen is in allergen_map.json today, so pretend celery isn't
        with untagged("celery"), self.assertRaises(UnfilterableAllergen):
            self.run_tool("soup", profile_id="celery")

    def test_unknown_allergen_raises(self):
        with self.assertRaises(UnknownAllergen):
            self.run_tool("soup", profile_id="typo")

    def test_unknown_profile_raises(self):
        with self.assertRaises(KeyError):
            self.run_tool("soup", profile_id="nobody")

    def test_bad_k_and_query_raise(self):
        for k in (0, 11):
            with self.assertRaises(ValueError):
                self.run_tool("soup", k=k)
        with self.assertRaises(ValueError):
            self.run_tool("   ")

    def test_index_behind_allergen_map_refuses_then_refresh_fixes_it(self):
        pid = point_id(self.recipes[0]["recipe_id"])
        stale = [a for a in ALLERGEN_NAMES if a != "milk"]
        self.client.set_payload(COLLECTION, {"allergens_checked": stale, "allergens": [], "tags": ["stale"]},
                                points=[pid], wait=True)
        with self.assertRaises(UnfilterableAllergen):
            self.run_tool("cake", exclude=["milk"])
        self.client.set_payload(COLLECTION, {"allergens_checked": list(ALLERGEN_NAMES)}, points=[pid], wait=True)
        self.client.delete_payload(COLLECTION, keys=["allergen_status"], points=[pid], wait=True)
        with self.assertRaises(UnfilterableAllergen):   # an index from before allergen_status existed
            self.run_tool("cake", exclude=["milk"])
        with contextlib.redirect_stdout(io.StringIO()):
            refresh_fields(self.client, COLLECTION)
        p = self.client.retrieve(COLLECTION, [pid], with_payload=True)[0].payload
        self.assertEqual(sorted(p["allergens_checked"]), sorted(ALLERGEN_NAMES))
        self.assertEqual(p["allergens"], self.recipes[0]["allergens"])
        self.assertEqual(p["tags"], self.recipes[0]["tags"])
        self.assertEqual(p["allergen_status"], self.recipes[0]["allergen_status"])
        self.run_tool("cake", exclude=["milk"])   # no longer refuses

    def test_allergens_only_return_verified_recipes(self):
        res = self.run_tool("chicken dinner", profile_id="demo", k=10)
        self.assertEqual(len(res.recipes), 10)
        self.assertTrue(all(r.allergen_status == "verified" for r in res.recipes))
        # an unverified recipe comes back by its own title, but not once any allergen is excluded, even one it lacks
        r = next(r for r in self.recipes if r["allergen_status"] == "unverified")
        other = next(a for a in ALLERGEN_NAMES if a not in r["allergens"])
        self.assertIn(r["recipe_id"], [x.recipe_id for x in self.run_tool(r["title"], k=3).recipes])
        self.assertNotIn(r["recipe_id"], [x.recipe_id for x in self.run_tool(r["title"], exclude=[other], k=3).recipes])

    def test_verified_filter_is_exact(self):
        unverified = {r["recipe_id"] for r in self.recipes if r["allergen_status"] != "verified"}
        self.assertTrue(unverified)
        res = self.run_tool("dinner", exclude=["sesame"], k=10)
        self.assertFalse(unverified & {r.recipe_id for r in res.recipes})

    def test_diet_tags_filter(self):
        for tag in ("vegan", "Gluten free", "dairy-free", "vegetarian"):
            res = self.run_tool("dinner", tags=[tag], k=5)
            self.assertEqual(len(res.recipes), 5, tag)
            self.assertEqual(res.relaxed, [])
            key = tag.lower().replace("-", " ").replace(" ", "_")
            self.assertTrue(all(key in r.tags for r in res.recipes), tag)

    def test_diet_tag_relaxed_when_too_few_left(self):
        # with "and" excluded, at most one recipe is left, so the rest must be filled without the dislike and the tag
        res = self.run_tool("dinner", tags=["vegan"], exclude=["and"], k=10)
        self.assertEqual(len(res.recipes), 10)
        self.assertIn("vegan", res.relaxed)

    def test_boost_tags_rank_matching_recipes_higher(self):
        plain = self.run_tool("chicken", k=10)
        boosted = self.run_tool("chicken", tags=["spicy"], k=10)
        n = lambda res: sum("spicy" in r.tags for r in res.recipes)
        self.assertGreater(n(boosted), n(plain))
        self.assertEqual(boosted.relaxed, [])
        self.assertEqual([r.score for r in boosted.recipes], sorted((r.score for r in boosted.recipes), reverse=True))

    def test_unknown_tag_raises(self):
        with self.assertRaises(UnknownTag):
            self.run_tool("soup", tags=["crunchy"])

    def search(self, query, **kw):
        return search(query, client=self.client, collection=COLLECTION, **kw)

    def test_every_mode_finds_a_recipe_by_its_title(self):
        for r in self.recipes[:20]:
            for mode in MODES:
                ids = [h["recipe_id"] for h in self.search(r["title"], k=5, mode=mode)]
                self.assertIn(r["recipe_id"], ids, f"{mode}: {r['title']}")

    def test_every_mode_applies_the_hard_filters(self):
        for mode in MODES:
            found = 0
            for query in ("creamy cheese pasta", "butter cake", "peanut butter cookies", "salad"):
                # BM25 only returns recipes sharing a word with the query, so it may return fewer than k (or none)
                hits = self.search(query, k=10, mode=mode, exclude_allergens=["dairy", "peanuts"],
                                   dislikes=["mushrooms"], tags=["vegetarian"])
                found += len(hits)
                for h in hits:
                    self.assertFalse({"milk", "peanut"} & set(h["allergens"]), f"{mode}: {h['recipe_id']}")
                    self.assertEqual(h["allergen_status"], "verified")
                    self.assertIn("vegetarian", h["tags"])
                    self.assertFalse(mentions(h["words"], "mushrooms"))
            self.assertGreater(found, 0, mode)

    def test_hybrid_returns_k_different_recipes(self):
        hits = self.search("chicken rice spinach", k=10, mode="hybrid")
        self.assertEqual(len({h["recipe_id"] for h in hits}), 10)
        self.assertEqual([h["score"] for h in hits], sorted((h["score"] for h in hits), reverse=True))

    def test_bm25_matches_title_and_ingredient_words(self):
        hits = self.search("chicken", k=10, mode="bm25")
        self.assertEqual(len(hits), 10)
        for h in hits:
            text = (h["title"] + " " + " ".join(h["ingredient_names"])).lower()
            self.assertIn("chicken", text, h["title"])

    def test_bm25_query_without_keywords_returns_nothing(self):
        self.assertEqual(self.search("what is the", k=5, mode="bm25"), [])
        self.assertEqual(len(self.search("what is the", k=5, mode="hybrid")), 5)   # falls back to dense

    def test_bad_mode_and_boosts_outside_dense_raise(self):
        with self.assertRaises(ValueError):
            self.search("soup", mode="sparse")
        with self.assertRaises(ValueError):
            self.search("soup", mode="hybrid", tags=["spicy"])

    def test_add_bm25_fills_missing_vectors(self):
        pid = point_id(self.recipes[1]["recipe_id"])
        self.client.delete_vectors(COLLECTION, vectors=[SPARSE], points=[pid], wait=True)
        self.assertEqual(index_bm25_count(self.client, COLLECTION), len(self.recipes) - 1)
        with contextlib.redirect_stdout(io.StringIO()):
            add_bm25(self.client, COLLECTION)
        self.assertEqual(index_bm25_count(self.client, COLLECTION), len(self.recipes))

    def test_every_chunking_finds_a_recipe_by_its_title(self):
        for chunking in CHUNKINGS:
            found = sum(r["recipe_id"] in [h["recipe_id"] for h in self.search(r["title"], k=5, chunking=chunking)]
                        for r in self.recipes[:20])
            self.assertGreaterEqual(found, 18, chunking)   # a title alone is a weak query for a mid-recipe window

    def test_chunked_search_returns_k_whole_recipes(self):
        for chunking in ("sections", "fixed256"):
            hits = self.search("chicken rice spinach", k=10, chunking=chunking)
            self.assertEqual(len({h["recipe_id"] for h in hits}), 10, chunking)
            for h in hits:
                self.assertIn("ingredients", h)       # the full recipe, read from the main collection
                self.assertIsNotNone(h["matched_chunk"])
            self.assertEqual([h["score"] for h in hits], sorted((h["score"] for h in hits), reverse=True))

    def test_chunked_search_applies_the_hard_filters(self):
        shown = [h["recipe_id"] for h in self.search("pasta", k=3, chunking="sections")]
        for chunking in ("sections", "fixed256"):
            for query in ("creamy cheese pasta", "butter cake", "pasta"):
                hits = self.search(query, k=10, chunking=chunking, exclude_allergens=["dairy", "peanuts"],
                                   dislikes=["mushrooms"], tags=["vegetarian"], exclude_recipe_ids=shown)
                self.assertTrue(hits, f"{chunking}: {query}")
                for h in hits:
                    self.assertFalse({"milk", "peanut"} & set(h["allergens"]), f"{chunking}: {h['recipe_id']}")
                    self.assertEqual(h["allergen_status"], "verified")
                    self.assertIn("vegetarian", h["tags"])
                    self.assertFalse(mentions(h["words"], "mushrooms"))
                    self.assertNotIn(h["recipe_id"], shown)

    def test_chunk_texts(self):
        r = self.recipes[0]
        self.assertEqual(len(section_chunks(r)), 2)
        self.assertTrue(all(c.startswith(r["title"]) for c in section_chunks(r)))
        long = max(self.recipes, key=lambda x: len(chunk_text(x)))
        tok = _tokenizer()
        windows = fixed_chunks(long, tok)
        self.assertGreater(len(windows), 1)
        lengths = [len(tok.encode(w, add_special_tokens=False).ids) for w in windows]
        self.assertTrue(all(n <= WINDOW + 5 for n in lengths), lengths)   # decode/encode may shift a few tokens
        self.assertEqual(fixed_chunks({"title": "Tea", "ingredient_names": ["tea"], "steps": ["Brew."]}, tok)[0][:3],
                         "tea")

    def test_refresh_sync_keeps_chunks_in_step(self):
        rid = self.recipes[2]["recipe_id"]
        name = collection_name("sections", COLLECTION)
        self.client.set_payload(COLLECTION, {"allergen_status": "unverified"}, points=[point_id(rid)], wait=True)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(check_chunks(self.client, COLLECTION))   # chunks still say "verified"
            sync_chunk_payloads(self.client, COLLECTION)
            self.assertTrue(check_chunks(self.client, COLLECTION))
        chunk = self.client.retrieve(name, [point_id(f"{rid}#0")], with_payload=True)[0]
        self.assertEqual(chunk.payload["allergen_status"], "unverified")
        with contextlib.redirect_stdout(io.StringIO()):   # put it back for the other tests
            refresh_fields(self.client, COLLECTION)
            sync_chunk_payloads(self.client, COLLECTION)

    def test_bad_chunking_and_modes_raise(self):
        with self.assertRaises(ValueError):
            self.search("soup", chunking="paragraphs")
        with self.assertRaises(ValueError):
            self.search("soup", chunking="sections", mode="hybrid")

    def test_experiment_raw_query(self):
        self.assertEqual(raw_query({"craving": "Keto dinner, please.", "tags": ["keto", "low_carb"],
                                    "ingredients": ["butter", "savoy cabbage"]}),
                         "Keto dinner, please. keto, low carb recipe with butter, savoy cabbage")
        self.assertEqual(raw_query({"craving": None, "tags": [], "ingredients": ["eggs"]}), "recipe with eggs")

    def test_experiment_loads_every_case(self):
        cases = load_cases()
        self.assertEqual(sum(c["set"] == "golden_v2" for c in cases), 560)
        self.assertEqual(sum(c["set"] == "first_set" for c in cases), 1200)
        self.assertEqual(len({c["case_id"] for c in cases}), len(cases))
        self.assertTrue(any(c["profile"]["allergens"] for c in cases))

    def test_experiment_runs_every_setup_without_leaks(self):
        cases = load_cases()
        picked = ([c for c in cases if c["profile"]["allergens"]][:6] + [c for c in cases if c["profile"]["dislikes"]][:3]
                  + [c for c in cases if c["set"] == "first_set"][:3])
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
            runs = run_all(picked, client=self.client, collection=COLLECTION, exclude_eval_set=False, out=out)
            for s in DEFAULT_SETUPS:
                with open(f"{out}/runs/{s}.jsonl", encoding="utf-8") as f:
                    self.assertEqual(sum(1 for _ in f), len(picked))
        for s, records in runs.items():   # records in case order; every setup takes every position in turn
            self.assertEqual([r["case_id"] for r in records], [c["case_id"] for c in picked])
            self.assertEqual({r["position"] for r in records}, set(range(len(DEFAULT_SETUPS))))
        for i in range(len(picked)):      # each request: every setup once, at a different position
            self.assertEqual(sorted(runs[s][i]["position"] for s in DEFAULT_SETUPS),
                             list(range(len(DEFAULT_SETUPS))))
        summary = summarize(runs)
        for s, records in runs.items():
            self.assertEqual(summary[s]["all"]["errors"], 0, [r.get("error") for r in records])
            self.assertEqual(summary[s]["all"]["leaked_recipes"], 0)
            self.assertEqual(summary[s]["all"]["unverified_returned"], 0)
            self.assertGreater(summary[s]["all"]["mean_returned"], 0)
            for r in records:
                self.assertLessEqual(len(r["hits"]), 10)
                self.assertGreaterEqual(r["ms"], 0)
        self.assertIsNone(summary["baseline"]["all"]["overlap_with_baseline"])
        pool = build_pool(runs)
        self.assertEqual(len(pool), len(picked))
        for p in pool:   # every setup's hits are in the pool, once each
            ids = [c["recipe_id"] for c in p["candidates"]]
            self.assertEqual(len(ids), len(set(ids)))
            for s, records in runs.items():
                hits = next(r["hits"] for r in records if r["case_id"] == p["case_id"])
                self.assertTrue({h["recipe_id"] for h in hits} <= set(ids))

    def test_experiment_retries_a_dropped_connection_once(self):
        from qdrant_client.http.exceptions import ResponseHandlingException
        import rag.experiments as E
        case = load_cases(["first_set"])[0]
        real, calls = E.search_recipes, []

        def flaky(*a, fail=1, **kw):
            calls.append(1)
            if len(calls) <= fail:
                raise ResponseHandlingException(ConnectionResetError("forcibly closed"))
            return real(*a, **kw)

        with mock.patch("time.sleep"):
            with mock.patch.object(E, "search_recipes", flaky):
                rec = run_case(case, "baseline", client=self.client, collection=COLLECTION, exclude_eval_set=False)
            self.assertNotIn("error", rec)
            self.assertEqual(rec["attempts"], 2)
            calls.clear()
            with mock.patch.object(E, "search_recipes", lambda *a, **kw: flaky(*a, fail=5, **kw)):
                rec = run_case(case, "baseline", client=self.client, collection=COLLECTION, exclude_eval_set=False)
            self.assertIn("ResponseHandlingException", rec["error"])
            self.assertEqual(rec["attempts"], 2)

    def test_experiment_r4_uses_the_model_answer_and_falls_back(self):
        case = load_cases(["first_set"])[0]
        cid = case["case_id"]
        cache = {(cid, "rewrite"): {"text": '```json\n{"query": "chicken dinner", "exclude": ["eggs"], '
                                            '"tags": ["vegetarian", "cozy"]}\n```', "slm_ms": 5000.0},
                 (cid, "hyde"): {"text": "Chicken Rice Bowl\nIngredients: chicken, rice, garlic\nDirections: Cook "
                                         "the rice. Fry the chicken. Serve together.", "slm_ms": 12000.0}}
        kw = dict(client=self.client, collection=COLLECTION, exclude_eval_set=False)
        rw = run_case(case, "rewrite", llm_cache=cache, **kw)
        self.assertEqual((rw["query"], rw["exclude"], rw["fallback"], rw["slm_ms"]),
                         ("chicken dinner", ["eggs"], False, 5000.0))
        self.assertIn("vegetarian", rw["diet_tags"])
        self.assertTrue(rw["hits"])
        got = self.client.retrieve(COLLECTION, [point_id(h["recipe_id"]) for h in rw["hits"]], with_payload=True)
        self.assertTrue(all("egg" not in p.payload["allergens"] for p in got))   # "eggs" became an allergen filter
        hy = run_case(case, "hyde", llm_cache=cache, **kw)
        self.assertTrue(hy["query"].startswith("Chicken Rice Bowl") and hy["hits"] and not hy["fallback"])
        for setup in ("rewrite", "hyde"):   # no model answer: the raw query, marked as a fallback
            rec = run_case(case, setup, llm_cache={}, **kw)
            self.assertEqual((rec["query"], rec["fallback"]), (raw_query(case["request"]), True))
        summary = summarize({"baseline": [run_case(case, "baseline", **kw)], "rewrite": [rw]})
        self.assertEqual(summary["rewrite"]["all"]["slm_ms_p50"], 5000.0)
        self.assertNotIn("slm_ms_p50", summary["baseline"]["all"])

    def test_experiment_percentile(self):
        self.assertEqual(percentile(list(range(1, 101)), 95), 95)
        self.assertEqual(percentile([5], 95), 5)
        self.assertIsNone(percentile([], 95))

    def test_word_forms(self):
        self.assertTrue(word_forms("Mushrooms") >= {"mushrooms", "mushroom"})
        self.assertIn("cherries", word_forms("cherry"))
        self.assertIn("tomato", word_forms("tomatoes"))


class McpServerTest(unittest.TestCase):
    def test_search_recipes_is_registered_with_the_agreed_inputs(self):
        from mcp_server.server import mcp
        tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
        self.assertIn("search_recipes", tools)
        params = set(tools["search_recipes"].input_schema["properties"])
        self.assertEqual(params, {"query", "profile_id", "exclude", "shown_ids", "k", "tags", "allergens", "dislikes"})

    def test_errors_reach_the_caller_with_their_reason(self):
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp_server.server import mcp
        with self.assertRaises(ToolError) as ctx:
            asyncio.run(mcp.call_tool("search_recipes", {"query": "soup", "k": 50}))
        self.assertIn("k must be between 1 and 10", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
