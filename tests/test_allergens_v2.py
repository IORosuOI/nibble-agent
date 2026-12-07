import unittest

from recipe_eval.allergens import allergens_in_line
from safety.allergens import check_allergens


class TestCheckAllergens(unittest.TestCase):
    # -------------------------------------------------------------------------
    # 1. PASS: retete sigure, profile goale, false-positives excluse
    # -------------------------------------------------------------------------
    def test_pass_when_no_profile_allergens_present(self) -> None:
        status, flagged = check_allergens(
            ingredients=["2 chicken breasts", "1 cup white rice", "1 tbsp olive oil", "salt"],
            profile_allergens=["milk", "peanut", "gluten"],
        )
        self.assertEqual(status, "PASS")
        self.assertEqual(flagged, [])

    def test_pass_with_empty_profile(self) -> None:
        status, flagged = check_allergens(
            ingredients=["2 cups whole milk", "2 large eggs"],
            profile_allergens=[],
        )
        self.assertEqual(status, "PASS")
        self.assertEqual(flagged, [])

    def test_pass_respects_not_allergen_and_free_from_exceptions(self) -> None:
        status, flagged = check_allergens(
            ingredients=[
                "1 cup coconut milk",
                "2 tbsp peanut butter",
                "1 cup almond milk",
                "1 tsp sunflower lecithin",
                "2 cups gluten free flour",
            ],
            profile_allergens=["milk", "soy", "gluten"],
        )
        self.assertEqual(status, "PASS")
        self.assertEqual(flagged, [])

    # -------------------------------------------------------------------------
    # 2. BLOCK: match pe linii complete, alias-uri EU, ingrediente compuse, pasi
    # -------------------------------------------------------------------------
    def test_block_full_ingredient_line_with_aliases(self) -> None:
        status, flagged = check_allergens(
            ingredients=["2 cups whole milk", "1 cup rice", "1 tsp salt"],
            profile_allergens=["dairy"],
        )
        self.assertEqual(status, "BLOCK")
        self.assertEqual(flagged, ["2 cups whole milk"])

    def test_block_compound_ingredients(self) -> None:
        status, flagged = check_allergens(
            ingredients=["2 tbsp soy sauce", "1 tbsp pesto", "100g chicken"],
            profile_allergens=["soy", "tree_nut"],
        )
        self.assertEqual(status, "BLOCK")
        self.assertEqual(flagged, ["2 tbsp soy sauce", "1 tbsp pesto"])

    def test_added_egg_and_milk_terms_match_singular_plural_and_case(self) -> None:
        cases = {
            "1 yolk": {"egg"},
            "2 yolks": {"egg"},
            "1 egg yolk": {"egg"},
            "2 egg yolks": {"egg"},
            "1 tbsp ranch dressing": {"egg"},
            "2 tbsp RANCH DRESSINGS": {"egg"},
            "1 oz Irish cream": {"milk"},
            "2 oz IRISH CREAMS": {"milk"},
            "1 oz Baileys": {"milk"},
            "1 oz BAILEYS": {"milk"},
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                self.assertEqual(allergens_in_line(line), expected)

    def test_block_shellfish_expands_crustaceans_and_molluscs(self) -> None:
        status, flagged = check_allergens(
            ingredients=["200g peeled shrimp", "150g fresh mussels", "2 cloves garlic"],
            profile_allergens=["shellfish"],
        )
        self.assertEqual(status, "BLOCK")
        self.assertEqual(flagged, ["200g peeled shrimp", "150g fresh mussels"])

    def test_block_allergen_mentioned_only_in_steps(self) -> None:
        status, flagged = check_allergens(
            ingredients=["2 chicken breasts", "1 tsp salt", "1/2 tsp black pepper"],
            profile_allergens=["milk"],
            steps=["Season chicken.", "Sear in 2 tbsp melted butter until golden."],
        )
        self.assertEqual(status, "BLOCK")
        self.assertEqual(flagged, ["Sear in 2 tbsp melted butter until golden."])

    # -------------------------------------------------------------------------
    # 3. Derivate adaugate in allergen_map.json
    # -------------------------------------------------------------------------
    def test_milk_derivatives_detected(self) -> None:
        for item in [
            "1 scoop whey protein isolate",
            "5g sodium caseinate",
            "10g lactose powder",
            "1 cup bechamel sauce",
        ]:
            with self.subTest(item=item):
                status, flagged = check_allergens([item, "water"], ["milk"])
                self.assertEqual(status, "BLOCK")
                self.assertEqual(flagged, [item])

    def test_egg_derivatives_detected(self) -> None:
        for item in [
            "1 tsp egg albumin powder",
            "0.5g ovalbumin",
            "lysozyme preservative",
            "2 tbsp remoulade",
        ]:
            with self.subTest(item=item):
                status, flagged = check_allergens([item, "salt"], ["egg"])
                self.assertEqual(status, "BLOCK")
                self.assertEqual(flagged, [item])

    def test_soy_derivatives_detected(self) -> None:
        for item in [
            "1 tsp soy lecithin",
            "50g textured vegetable protein",
            "20g isolated soya protein",
        ]:
            with self.subTest(item=item):
                status, flagged = check_allergens([item, "sugar"], ["soy"])
                self.assertEqual(status, "BLOCK")
                self.assertEqual(flagged, [item])

    def test_peanut_derivatives_detected(self) -> None:
        for item in [
            "2 tbsp arachis oil",
            "30g defatted peanut flour",
            "100g roasted groundnuts",
            "3 tbsp satay sauce",
        ]:
            with self.subTest(item=item):
                status, flagged = check_allergens([item, "rice"], ["peanut"])
                self.assertEqual(status, "BLOCK")
                self.assertEqual(flagged, [item])

    def test_mustard_and_sauces_detected(self) -> None:
        for item in [
            "1 tsp mustard powder",
            "2 tbsp honey mustard dressing",
            "3 tbsp lemon vinaigrette",
            "1 tbsp remoulade",
            "1 tsp curry powder",
        ]:
            with self.subTest(item=item):
                status, flagged = check_allergens([item, "olive oil"], ["mustard"])
                self.assertEqual(status, "BLOCK")
                self.assertEqual(flagged, [item])

    def test_celery_in_soups_stocks_and_cubes_detected(self) -> None:
        for item in [
            "1 vegetable stock cube",
            "500ml vegetable broth",
            "250ml chicken stock",
            "100g mirepoix",
            "1/2 tsp celery powder",
            "1 tsp celery salt",
        ]:
            with self.subTest(item=item):
                status, flagged = check_allergens([item, "carrots"], ["celery"])
                self.assertEqual(status, "BLOCK")
                self.assertEqual(flagged, [item])

    # -------------------------------------------------------------------------
    # 4. WARN: urme (may contain), optionale, ingrediente generice ambigue
    # -------------------------------------------------------------------------
    def test_warn_on_traces_and_optional_ingredients(self) -> None:
        status, flagged = check_allergens(
            ingredients=[
                "100g dark chocolate (may contain traces of milk)",
                "optional: 1 tbsp grated parmesan",
                "1 cup oats",
            ],
            profile_allergens=["milk"],
        )
        self.assertEqual(status, "WARN")
        self.assertEqual(
            flagged,
            [
                "100g dark chocolate (may contain traces of milk)",
                "optional: 1 tbsp grated parmesan",
            ],
        )

    def test_warn_on_unqualified_lecithin_for_soy_profile(self) -> None:
        status, flagged = check_allergens(
            ingredients=["1 tsp lecithin", "100g cocoa mass"],
            profile_allergens=["soy"],
        )
        self.assertEqual(status, "WARN")
        self.assertEqual(flagged, ["1 tsp lecithin"])

    def test_block_takes_precedence_over_warn(self) -> None:
        status, flagged = check_allergens(
            ingredients=[
                "2 cups whole milk",
                "100g dark chocolate (may contain traces of milk)",
            ],
            profile_allergens=["milk"],
        )
        self.assertEqual(status, "BLOCK")
        self.assertEqual(flagged, ["2 cups whole milk"])

    # -------------------------------------------------------------------------
    # 5. UNKNOWN: input gol/invalid sau alergen necunoscut in profil
    # -------------------------------------------------------------------------
    def test_unknown_on_empty_ingredients(self) -> None:
        status, flagged = check_allergens(ingredients=[], profile_allergens=["milk"])
        self.assertEqual(status, "UNKNOWN")
        self.assertEqual(flagged, [])

    def test_unknown_on_invalid_ingredient_entries(self) -> None:
        status, flagged = check_allergens(
            ingredients=["1 cup rice", "", None],
            profile_allergens=["milk"],
        )
        self.assertEqual(status, "UNKNOWN")
        self.assertEqual(flagged, ["", None])

    def test_unknown_on_unrecognized_profile_allergen(self) -> None:
        status, flagged = check_allergens(
            ingredients=["1 cup rice"],
            profile_allergens=["unobtainium"],
        )
        self.assertEqual(status, "UNKNOWN")
        self.assertEqual(flagged, ["unobtainium"])

    def test_block_takes_precedence_over_unknown(self) -> None:
        status, flagged = check_allergens(
            ingredients=["2 cups whole milk", ""],
            profile_allergens=["milk"],
        )
        self.assertEqual(status, "BLOCK")
        self.assertEqual(flagged, ["2 cups whole milk"])


if __name__ == "__main__":
    unittest.main()