import json
import tempfile
import unittest
from pathlib import Path

from rag.load import load_pool
from scripts.scrape_recipes import ScrapeError, find_recipe_jsonld, recipe_from_jsonld


RECIPE_HTML = """
<html><head>
<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@graph": [
    {"@type": "WebSite", "name": "Example"},
    {
      "@type": ["Recipe"],
      "name": "Lemon &amp; Spinach Rice",
      "description": "A quick <strong>one-pot</strong> meal.",
      "recipeCategory": "Dinner",
      "recipeCuisine": "Mediterranean",
      "recipeYield": "4 servings",
      "recipeIngredient": [
        "1 tablespoon olive oil",
        "2 cups cooked rice",
        "4 ounces spinach",
        "1/2 cup soy sauce"
      ],
      "recipeInstructions": [
        {"@type": "HowToStep", "text": "Heat the <b>oil</b>."},
        {"@type": "HowToSection", "itemListElement": [
          {"@type": "HowToStep", "text": "Stir in rice, spinach, and soy sauce."},
          {"@type": "HowToStep", "text": "Cook until hot."}
        ]}
      ],
      "nutrition": {
        "calories": "320 kcal",
        "proteinContent": "8 g",
        "carbohydrateContent": "55 g",
        "fatContent": "7 g",
        "fiberContent": "500 mg",
        "sodiumContent": "1.2 g"
      }
    }
  ]
}
</script></head></html>
"""


class TestScrapeRecipes(unittest.TestCase):
    def test_jsonld_recipe_is_converted_to_pool_schema(self) -> None:
        url = "https://example.test/lemon-rice"
        row = recipe_from_jsonld(find_recipe_jsonld(RECIPE_HTML), url)

        self.assertEqual(
            set(row),
            {
                "recipe_id", "recipe_title", "category", "subcategory", "description",
                "ingredients", "directions", "single_step", "source", "nutrition_basis",
                "servings", "kcal", "protein_g", "carb_g", "fat_g", "fiber_g", "sodium_mg",
                "has_nutrition", "calc_kcal_total", "calc_protein_total",
                "calc_carb_total", "calc_fat_total", "calc_coverage", "servings_estimated",
                "ingredients_norm", "content_key", "url", "allergens", "steps_only",
                "allergen_status", "allergen_notes",
            },
        )
        self.assertEqual(row["recipe_title"], "Lemon & Spinach Rice")
        self.assertEqual(row["servings"], 4.0)
        self.assertEqual(row["directions"], [
            "Heat the oil.",
            "Stir in rice, spinach, and soy sauce.",
            "Cook until hot.",
        ])
        self.assertEqual(row["nutrition_basis"], "label, schema.org")
        self.assertEqual((row["fiber_g"], row["sodium_mg"]), (0.5, 1200.0))
        self.assertIn("soy", row["allergens"])
        self.assertIn("wheat", row["allergens"])
        self.assertEqual(row["allergen_status"], "unverified")
        self.assertTrue(row["allergen_notes"])
        json.dumps(row)

    def test_output_can_be_loaded_for_indexing(self) -> None:
        row = recipe_from_jsonld(
            find_recipe_jsonld(RECIPE_HTML), "https://example.test/index-ready"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scraped.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            indexed = load_pool(path)

        self.assertEqual(len(indexed), 1)
        self.assertEqual(indexed[0]["recipe_id"], row["recipe_id"])
        self.assertEqual(indexed[0]["title"], row["recipe_title"])
        self.assertEqual(indexed[0]["ingredients"], row["ingredients"])
        self.assertEqual(indexed[0]["steps"], row["directions"])
        self.assertEqual(indexed[0]["allergen_status"], "unverified")

    def test_recipe_without_required_fields_is_rejected(self) -> None:
        with self.assertRaises(ScrapeError):
            recipe_from_jsonld({"@type": "Recipe", "name": "Incomplete"}, "https://example.test/incomplete")

    def test_missing_jsonld_is_rejected(self) -> None:
        with self.assertRaises(ScrapeError):
            find_recipe_jsonld("<html><body>No recipe here</body></html>")


if __name__ == "__main__":
    unittest.main()
