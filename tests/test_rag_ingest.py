"""Tests for adding scraped recipes to the index (rag/ingest.py), on a throwaway in-memory Qdrant (no Docker).

Run from the project root:
    python -m unittest tests.test_rag_ingest -v
"""
import contextlib
import io
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

from qdrant_client import models

from rag.build_index import create_collection, index_recipes, refresh_fields
from rag.chunking import build_chunks, check_chunks
from rag.common import get_client, point_id
from rag.ingest import ingest, url_key
from rag.load import load_eval, load_scraped
from rag.search import check_allergen_filter_exhaustive, check_bm25, search
from rag.tool import search_recipes

COLLECTION = "test_ingest"


def row(n, title, ingredients, steps=("Mix.", "Bake for 20 minutes."), **kw):
    """A line of scripts/scrape_recipes.py's output. Its own allergen fields are wrong on purpose."""
    return {"recipe_id": f"web_{n:016d}", "recipe_title": title, "category": "Dinner", "subcategory": "Dinner",
            "ingredients": list(ingredients), "directions": list(steps), "single_step": False, "source": "web",
            "nutrition_basis": "none", "servings": 4.0, "kcal": None, "protein_g": None, "carb_g": None, "fat_g": None,
            "servings_estimated": False, "url": f"https://example.test/recipe-{n}", "allergens": [],
            "steps_only": [], "allergen_status": "verified", **kw}


ZORBLE = row(1, "Zorble Dragonfruit Tart", ["2 dragonfruits", "1 cup milk", "2 eggs", "1 cup flour"])


class IngestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Embed the 20 golden recipes once; every test gets a fresh index with copies of them."""
        warnings.simplefilter("ignore")   # local Qdrant warns that payload indexes have no effect
        base = get_client(":memory:")
        with contextlib.redirect_stdout(io.StringIO()):
            cls.golden = load_eval()[:20]
            create_collection(base, COLLECTION)
            index_recipes(base, COLLECTION, cls.golden, report=False)
        points, _ = base.scroll(COLLECTION, limit=100, with_vectors=True, with_payload=True)
        cls.points = [models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points]

    def setUp(self):
        warnings.simplefilter("ignore")
        self.client = get_client(":memory:")
        with contextlib.redirect_stdout(io.StringIO()):
            create_collection(self.client, COLLECTION)
        self.client.upsert(COLLECTION, points=self.points)

    def quiet(self, fn, *args, **kw):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = fn(*args, **kw)
        self.out = out.getvalue()
        return result

    def ingest(self, *rows, **kw):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "scraped.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
            return self.quiet(ingest, path, client=self.client, collection=COLLECTION, **kw)

    def count(self):
        return self.client.count(COLLECTION, exact=True).count

    def stored(self, r):
        return self.client.retrieve(COLLECTION, [point_id(r["recipe_id"])], with_payload=True)[0].payload

    def test_new_recipe_is_found_in_every_mode_with_its_link(self):
        self.assertEqual(self.ingest(ZORBLE), {"new": 1, "updated": 0, "skipped": 0, "invalid": 0})
        self.assertEqual(self.count(), 21)
        for mode in ("dense", "bm25", "hybrid"):
            hit = search("Zorble dragonfruit tart", k=1, mode=mode, client=self.client, collection=COLLECTION)[0]
            self.assertEqual((hit["recipe_id"], hit["url"]), (ZORBLE["recipe_id"], ZORBLE["url"]))

    def test_allergens_come_from_the_text_and_status_is_unverified(self):
        self.ingest(ZORBLE)
        p = self.stored(ZORBLE)
        self.assertLessEqual({"milk", "egg", "gluten"}, set(p["allergens"]))
        self.assertEqual(p["allergen_status"], "unverified")

    def test_never_reaches_a_user_with_allergies(self):
        self.ingest(ZORBLE)
        for allergens, expected in (([], True), (["peanut"], False), (["milk"], False)):   # it has no peanut
            profile = SimpleNamespace(allergens=allergens, dislikes=[], likes=[])
            res = search_recipes("Zorble dragonfruit tart", profile_id="x", get_profile=lambda _: profile, k=10,
                                 client=self.client, collection=COLLECTION, exclude_eval_set=False)
            self.assertEqual(ZORBLE["recipe_id"] in [r.recipe_id for r in res.recipes], expected, allergens)

    def test_same_page_again_replaces_the_old_version(self):
        self.ingest(ZORBLE)
        changed = {**ZORBLE, "ingredients": ["2 dragonfruits", "1 cup oat drink"]}
        self.assertEqual(self.ingest(changed)["updated"], 1)
        self.assertEqual(self.count(), 21)
        self.assertNotIn("egg", self.stored(ZORBLE)["allergens"])

    def test_copy_of_a_test_recipe_is_left_out(self):
        g = self.golden[0]
        copy = row(2, g["title"].upper(), list(reversed(g["ingredients"])), g["steps"])
        self.assertEqual(self.ingest(copy), {"new": 0, "updated": 0, "skipped": 1, "invalid": 0})
        self.assertIn(g["recipe_id"], self.out)
        self.assertEqual(self.count(), 20)

    def test_same_page_under_another_address_is_left_out(self):
        other = row(3, "Something Else", ["1 onion"], url="http://www.example.test/recipe-1/?utm_source=x#top")
        self.assertEqual(self.ingest(ZORBLE, other)["skipped"], 1)
        self.assertNotEqual(url_key("https://a.test/?id=1"), url_key("https://a.test/?id=2"))

    def test_incomplete_rows_are_left_out_and_dry_run_writes_nothing(self):
        bad = [row(4, "", ["1 onion"]), row(5, "No food", []), row(6, "No steps", ["1 onion"], steps=[]),
               {**row(7, "Pool id", ["1 onion"]), "recipe_id": "r00001"}]
        self.assertEqual(self.ingest(ZORBLE, *bad, dry_run=True), {"new": 1, "updated": 0, "skipped": 0, "invalid": 4})
        self.assertEqual(self.count(), 20)

    def test_misread_calories_earn_no_tags(self):
        label = {"nutrition_basis": "label, schema.org", "protein_g": 40.0, "carb_g": 100.0, "fat_g": 70.0}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.jsonl"
            path.write_text("\n".join(json.dumps(row(n, f"T{n}", ["1 onion"], **label, kcal=kcal))
                                      for n, kcal in ((8, 1.2), (9, 1200.0))), encoding="utf8")
            (wrong, right), _ = self.quiet(load_scraped, path)
        self.assertEqual((wrong["nutrition_basis"], wrong["nutrition_per_serving"]), ("none", None))   # "1,200" -> 1.2
        self.assertNotIn("low_calorie", wrong["tags"])
        self.assertEqual(right["nutrition_per_serving"]["kcal"], 1200.0)

    def test_refresh_keeps_the_link_and_every_check_passes(self):
        self.quiet(build_chunks, self.client, "sections", main=COLLECTION, report=False)
        self.ingest(ZORBLE)
        self.quiet(refresh_fields, self.client, COLLECTION)
        self.assertEqual(self.stored(ZORBLE)["url"], ZORBLE["url"])
        self.assertEqual(self.stored(ZORBLE)["allergen_status"], "unverified")
        self.assertTrue(self.quiet(check_chunks, self.client, COLLECTION), self.out)
        self.assertTrue(self.quiet(check_bm25, self.client, COLLECTION)[0])
        self.assertTrue(self.quiet(check_allergen_filter_exhaustive, self.client, COLLECTION))


if __name__ == "__main__":
    unittest.main()
