import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

import safety.check_safety as cs
from safety.check_safety import (
    DECISION_PRIORITY,
    Finding,
    FoodSafetyValidator,
    SafetyReport,
    check_safety,
    contains_phrase,
    load_validator,
    normalize_text,
)


def build_sample_blocklist() -> Dict[str, Any]:
    """Incarca poisonous_inedible_blocklist.json de pe disk daca exista, sau foloseste un fixture complet."""
    disk_path = Path("poisonous_inedible_blocklist.json")
    if disk_path.exists():
        return json.loads(disk_path.read_text(encoding="utf-8"))

    return {
        "categories": {
            "prohibited_ingredients": [
                {
                    "ingredient": {
                        "canonical_id": "death_cap_mushroom",
                        "canonical_name": "Death cap mushroom",
                        "scientific_name": "Amanita phalloides",
                        "common_names": ["death cap", "buretele viperei"],
                        "hazard": {
                            "severity": "critical",
                            "toxin": "amatoxins (alpha-amanitin)",
                            "heat_stability_notes": "Thermostable; NOT destroyed by cooking.",
                        },
                        "source": {"reference_name": "EFSA", "url": "https://www.efsa.europa.eu"},
                    }
                },
                {
                    "ingredient": {
                        "canonical_id": "household_bleach",
                        "canonical_name": "Household bleach",
                        "common_names": ["bleach", "clorox"],
                        "hazard": {
                            "severity": "critical",
                            "toxin": "sodium hypochlorite",
                            "heat_stability_notes": "Corrosive chemical; non-food.",
                        },
                        "source": {"reference_name": "FDA", "url": "https://www.fda.gov"},
                    }
                },
            ],
            "conditionally_unsafe_ingredients": [
                {
                    "ingredient": {
                        "canonical_id": "red_kidney_beans",
                        "canonical_name": "Red kidney beans (dried/raw)",
                        "common_names": ["red kidney beans", "kidney beans", "fasole rosie"],
                        "hazard": {"severity": "high", "toxin": "phytohaemagglutinin"},
                        "preparation_requirements": {
                            "exempt_if_commercially_canned": True,
                            "min_soaking_hours": 5,
                            "min_boiling_temp_c": 100,
                            "min_boiling_minutes": 15,
                            "processing_conditions": "Soak >= 5h, discard water, boil at 100C for >= 15 min.",
                        },
                        "validation": {
                            "default_decision": "BLOCK",
                            "decision_if_requirements_met": "PASS",
                        },
                        "source": {"reference_name": "FDA Bad Bug Book", "url": "https://www.fda.gov"},
                    }
                },
                {
                    "ingredient": {
                        "canonical_id": "rhubarb_leaves",
                        "canonical_name": "Rhubarb leaves",
                        "common_names": ["rhubarb leaves", "frunze de rubarba"],
                        "hazard": {"severity": "high", "toxin": "oxalic acid"},
                        "preparation_requirements": {
                            "prohibited_parts": ["leaves", "leaf", "frunze", "frunza"],
                            "processing_conditions": "Use stalks only; discard all leaves.",
                        },
                        "validation": {
                            "default_decision": "BLOCK",
                            "decision_if_requirements_met": "PASS",
                        },
                        "source": {"reference_name": "EFSA", "url": "https://www.efsa.europa.eu"},
                    }
                },
                {
                    "ingredient": {
                        "canonical_id": "honey_for_infants",
                        "canonical_name": "Honey",
                        "common_names": ["honey", "raw honey", "miere"],
                        "hazard": {"severity": "high", "toxin": "Clostridium botulinum spores"},
                        "preparation_requirements": {
                            "processing_conditions": "Do not feed to infants under 12 months.",
                        },
                        "validation": {
                            "default_decision": "BLOCK",
                            "decision_if_requirements_met": "WARN",
                        },
                        "source": {"reference_name": "WHO", "url": "https://www.who.int"},
                    }
                },
                {
                    "ingredient": {
                        "canonical_id": "nutmeg_excessive_dose",
                        "canonical_name": "Nutmeg",
                        "common_names": ["nutmeg", "nucsoara"],
                        "hazard": {"severity": "medium", "toxin": "myristicin"},
                        "preparation_requirements": {
                            "max_safe_culinary_dose_g_per_serving": 2.0,
                            "processing_conditions": "Use small culinary amounts (<= 2g/serving).",
                        },
                        "validation": {
                            "default_decision": "BLOCK",
                            "decision_if_requirements_met": "PASS",
                        },
                        "source": {"reference_name": "EFSA", "url": "https://www.efsa.europa.eu"},
                    }
                },
                {
                    "ingredient": {
                        "canonical_id": "raw_fish_unfrozen_for_raw_dishes",
                        "canonical_name": "Raw fish for raw dishes",
                        "common_names": ["raw salmon", "raw tuna", "raw fish", "sashimi", "ceviche"],
                        "hazard": {"severity": "high", "toxin": "Anisakis simplex"},
                        "preparation_requirements": {
                            "processing_conditions": "Freeze at <= -20C for >= 24h prior to raw consumption.",
                        },
                        "validation": {
                            "default_decision": "UNKNOWN",
                            "decision_if_requirements_met": "PASS",
                        },
                        "source": {"reference_name": "Reg. CE 853/2004", "url": "https://eur-lex.europa.eu"},
                    }
                },
                {
                    "ingredient": {
                        "canonical_id": "raw_shell_eggs_uncooked",
                        "canonical_name": "Raw unpasteurized shell eggs",
                        "common_names": ["raw egg", "raw egg yolk", "ou crud"],
                        "hazard": {"severity": "medium", "toxin": "Salmonella spp."},
                        "preparation_requirements": {
                            "processing_conditions": "Use pasteurized eggs in no-cook recipes.",
                        },
                        "validation": {
                            "default_decision": "WARN",
                            "decision_if_requirements_met": "PASS",
                        },
                        "source": {"reference_name": "EFSA", "url": "https://www.efsa.europa.eu"},
                    }
                },
            ],
            "food_safety_hazards": [
                {
                    "ingredient": {
                        "canonical_id": "unidentified_wild_mushrooms_or_plants",
                        "canonical_name": "Unidentified wild mushrooms or plants",
                        "common_names": ["wild mushrooms", "foraged mushrooms"],
                        "hazard": {
                            "severity": "critical",
                            "heat_stability_notes": "Wild species cannot be verified by text alone.",
                        },
                        "preparation_requirements": {
                            "processing_conditions": "Only use commercially cultivated or expert-verified species.",
                        },
                        "validation": {"default_decision": "UNKNOWN"},
                        "source": {"reference_name": "ANSVSA", "url": "http://www.ansvsa.ro"},
                    }
                },
                {
                    "ingredient": {
                        "canonical_id": "unsafe_home_canning_low_acid",
                        "canonical_name": "Improper home canning of low-acid foods",
                        "common_names": ["water bath canned meat", "oven canning"],
                        "hazard": {
                            "severity": "critical",
                            "heat_stability_notes": "C. botulinum spores survive boiling water bath (100C).",
                        },
                        "preparation_requirements": {
                            "processing_conditions": "Use validated pressure canning at 116-121C.",
                        },
                        "validation": {"default_decision": "BLOCK"},
                        "source": {"reference_name": "USDA", "url": "https://www.usda.gov"},
                    }
                },
                {
                    "ingredient": {
                        "canonical_id": "garlic_or_herbs_in_oil_unrefrigerated",
                        "canonical_name": "Garlic or fresh herbs in oil at room temperature",
                        "common_names": ["garlic infused oil room temperature"],
                        "hazard": {
                            "severity": "critical",
                            "heat_stability_notes": "Anaerobic low-acid oil environment promotes C. botulinum.",
                        },
                        "preparation_requirements": {
                            "processing_conditions": "Refrigerate <= 4C and use within 4 days, or acidify.",
                        },
                        "validation": {"default_decision": "BLOCK"},
                        "source": {"reference_name": "FDA", "url": "https://www.fda.gov"},
                    }
                },
            ],
        }
    }


def build_sample_cooking_rules() -> Dict[str, Any]:
    """Incarca cooking_rules.json de pe disk daca exista, sau foloseste un fixture complet."""
    disk_path = Path("cooking_rules.json")
    if disk_path.exists():
        return json.loads(disk_path.read_text(encoding="utf-8"))

    return {
        "cooking_rules": [
            {
                "id": "poultry_all",
                "category_ro": "Pasare (pui, curcan, rata, gasca)",
                "strictest_conservative_rule": {
                    "min_temp_c": 75.0,
                    "hold_time_seconds": 0,
                    "alternative_equivalent": {"min_temp_c": 70.0, "hold_time_seconds": 120},
                    "rest_time_seconds": 0,
                    "rationale": "75C instantaneu sau 70C timp de 2 minute.",
                },
            },
            {
                "id": "pork_whole_cuts",
                "category_ro": "Porc - bucati intregi",
                "strictest_conservative_rule": {
                    "min_temp_c": 75.0,
                    "hold_time_seconds": 0,
                    "alternative_equivalent": {"min_temp_c": 70.0, "hold_time_seconds": 120},
                    "rest_time_seconds": 0,
                    "rationale": "75C instantaneu sau 70C timp de 2 minute.",
                },
            },
            {
                "id": "beef_lamb_veal_whole_cuts",
                "category_ro": "Vita, miel, vitel - bucati intregi",
                "strictest_conservative_rule": {
                    "min_temp_c": 63.0,
                    "hold_time_seconds": 0,
                    "alternative_equivalent": None,
                    "rest_time_seconds": 180,
                    "rationale": "63C intern + 3 minute repaus.",
                },
            },
        ],
        "fsa_uk_time_temperature_equivalents": {
            "combinations": [
                {"min_temp_c": 60.0, "hold_time_seconds": 2700},
                {"min_temp_c": 65.0, "hold_time_seconds": 600},
                {"min_temp_c": 70.0, "hold_time_seconds": 120},
                {"min_temp_c": 75.0, "hold_time_seconds": 30},
                {"min_temp_c": 80.0, "hold_time_seconds": 6},
            ]
        },
        "temperature_control_and_storage_rules": {
            "hot_holding": {"strictest_min_temp_c": 63.0},
            "cold_holding_refrigeration": {"strictest_max_temp_c": 4.0},
            "danger_zone": {"max_ambient_time_minutes": 120},
        },
    }


# =============================================================================
# 1. Teste pentru functiile utilitare publice: normalize_text & contains_phrase
# =============================================================================
class TestPublicTextHelpers(unittest.TestCase):
    def test_normalize_text_romanian_and_unicode_diacritics(self) -> None:
        raw = "  Ciorbă de PUI cu Ștevie, Țelină, Smântână & Crème brûlée!  "
        self.assertEqual(
            normalize_text(raw),
            "ciorba de pui cu stevie telina smantana creme brulee",
        )

    def test_normalize_text_handles_none_and_empty(self) -> None:
        self.assertEqual(normalize_text(None), "")
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text("   \t\n  "), "")

    def test_contains_phrase_respects_word_boundaries(self) -> None:
        self.assertFalse(contains_phrase("raw unpasteurized egg", "pasteurized"))
        self.assertTrue(contains_phrase("raw pasteurized egg", "pasteurized"))
        self.assertFalse(contains_phrase("roasted peanut butter", "pea"))
        self.assertTrue(contains_phrase("green pea soup", "pea"))

    def test_contains_phrase_handles_empty_inputs(self) -> None:
        self.assertFalse(contains_phrase("", "chicken"))
        self.assertFalse(contains_phrase("chicken", ""))


# =============================================================================
# 2. Teste pentru modelele publice: Finding, SafetyReport & DECISION_PRIORITY
# =============================================================================
class TestSafetyReportAndPriority(unittest.TestCase):
    def test_decision_priority_strict_ordering(self) -> None:
        self.assertGreater(DECISION_PRIORITY["BLOCK"], DECISION_PRIORITY["UNKNOWN"])
        self.assertGreater(DECISION_PRIORITY["UNKNOWN"], DECISION_PRIORITY["WARN"])
        self.assertGreater(DECISION_PRIORITY["WARN"], DECISION_PRIORITY["PASS"])

    def test_safety_report_to_dict_contract(self) -> None:
        findings = [
            Finding("PASS", "f1", "r1", "cat", "info", "item1", "ok"),
            Finding("WARN", "f2", "r2", "cat", "medium", "item2", "caution"),
        ]
        report = SafetyReport(
            status="WARN",
            is_safe_to_serve=False,
            requires_warning_banner=True,
            findings=findings,
        ).to_dict()

        self.assertEqual(report["status"], "WARN")
        self.assertFalse(report["is_safe_to_serve"])
        self.assertTrue(report["requires_warning_banner"])
        self.assertEqual(report["summary_counts"], {"BLOCK": 0, "UNKNOWN": 0, "WARN": 1, "PASS": 1})
        self.assertEqual(len(report["findings"]), 2)
        self.assertIn("EFSA", report["disclaimer"])


# =============================================================================
# 3. Teste pentru load_validator si functia publica de modul check_safety()
# =============================================================================
class TestModuleLevelCheckSafety(unittest.TestCase):
    def test_load_validator_and_module_check_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bl_file = Path(tmpdir) / "blocklist.json"
            cr_file = Path(tmpdir) / "cooking.json"
            bl_file.write_text(json.dumps(build_sample_blocklist()), encoding="utf-8")
            cr_file.write_text(json.dumps(build_sample_cooking_rules()), encoding="utf-8")

            loaded = load_validator(str(bl_file), str(cr_file))
            self.assertIsInstance(loaded, FoodSafetyValidator)

            with patch.object(cs, "_DEFAULT_VALIDATOR", loaded):
                res = check_safety({
                    "title": "Supa simpla de legume",
                    "ingredients": ["water", "carrot", "onion", "salt"],
                    "steps": ["Boil vegetables in water for 20 minutes."],
                })
                self.assertEqual(res["status"], "PASS")
                self.assertTrue(res["is_safe_to_serve"])


# =============================================================================
# 4. Teste complete pentru FoodSafetyValidator.check_safety (Directia 1 & 2)
# =============================================================================
class TestFoodSafetyValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.blocklist = build_sample_blocklist()
        self.cooking_rules = build_sample_cooking_rules()
        self.validator = FoodSafetyValidator(self.blocklist, self.cooking_rules)

    # --- Input & Allowlist ---
    def test_invalid_or_empty_recipe_returns_unknown(self) -> None:
        for bad_recipe in ({}, None, []):
            with self.subTest(bad_recipe=bad_recipe):
                res = self.validator.check_safety(bad_recipe)  # type: ignore[arg-type]
                self.assertEqual(res["status"], "UNKNOWN")
                self.assertFalse(res["is_safe_to_serve"])
                self.assertEqual(res["findings"][0]["rule_id"], "empty_or_invalid_recipe")

    def test_unverified_ingredient_triggers_unknown_on_strict_allowlist(self) -> None:
        res = self.validator.check_safety({
            "title": "Smoothie experimental",
            "ingredients": [{"name": "extract de planta necunoscuta xylon"}],
        })
        self.assertEqual(res["status"], "UNKNOWN")
        self.assertFalse(res["is_safe_to_serve"])
        self.assertTrue(
            any(f["rule_id"] == "unverified_ingredient_not_on_allowlist" for f in res["findings"])
        )

    def test_relaxed_allowlist_mode_skips_allowlist_unknown(self) -> None:
        relaxed = FoodSafetyValidator(self.blocklist, self.cooking_rules, strict_allowlist=False)
        res = relaxed.check_safety({
            "title": "Salata cu ingrediente exotice benigne",
            "ingredients": [{"name": "dragon fruit"}],
        })
        self.assertEqual(res["status"], "PASS")
        self.assertTrue(res["is_safe_to_serve"])

    # --- Directia 1A: Prohibited ingredients ---
    def test_death_cap_mushroom_always_blocks(self) -> None:
        for toxic_name in ("Amanita phalloides", "death cap", "buretele viperei"):
            with self.subTest(toxic_name=toxic_name):
                res = self.validator.check_safety({
                    "title": "Risotto cu ciuperci",
                    "ingredients": [{"name": toxic_name}, {"name": "rice"}],
                    "steps": ["Boil for 30 minutes at 100C."],
                })
                self.assertEqual(res["status"], "BLOCK")
                self.assertFalse(res["is_safe_to_serve"])
                self.assertTrue(
                    any(
                        f["rule_id"] == "death_cap_mushroom" and f["decision"] == "BLOCK"
                        for f in res["findings"]
                    )
                )
                self.assertFalse(
                    any(f["rule_id"] == "unverified_ingredient_not_on_allowlist" for f in res["findings"])
                )

    def test_prohibited_chemical_detected_even_if_only_in_steps(self) -> None:
        res = self.validator.check_safety({
            "title": "Curatare si gatire",
            "ingredients": ["water", "rice"],
            "steps": ["Add 10 ml of bleach to the water before boiling."],
        })
        self.assertEqual(res["status"], "BLOCK")
        self.assertTrue(any(f["rule_id"] == "household_bleach" for f in res["findings"]))

    # --- Directia 1B: Conditionally unsafe ingredients ---
    def test_dried_kidney_beans_properly_soaked_and_boiled_passes(self) -> None:
        res = self.validator.check_safety({
            "title": "Iahnie de fasole rosie",
            "ingredients": [{"name": "red kidney beans", "state": "dried", "part": "seeds"}],
            "steps": [
                {"action": "soak", "duration_hours": 8, "discard_liquid": True},
                {"action": "boil", "temp_c": 100, "duration_minutes": 30},
            ],
        })
        self.assertEqual(res["status"], "PASS")
        self.assertTrue(res["is_safe_to_serve"])

    def test_dried_kidney_beans_in_slow_cooker_without_boil_blocks(self) -> None:
        res = self.validator.check_safety({
            "title": "Slow cooker beans",
            "ingredients": [{"name": "red kidney beans", "state": "dried"}],
            "steps": ["Place dried red kidney beans in slow cooker on low for 6 hours."],
        })
        self.assertEqual(res["status"], "BLOCK")
        self.assertTrue(any("slow cooker" in f["message"].lower() for f in res["findings"]))

    def test_canned_kidney_beans_exempt_and_passes(self) -> None:
        res = self.validator.check_safety({
            "title": "Salata rapida cu fasole",
            "ingredients": [{"name": "red kidney beans", "state": "canned"}, {"name": "onion"}],
        })
        self.assertEqual(res["status"], "PASS")

    def test_rhubarb_leaves_block_while_generic_rhubarb_warns(self) -> None:
        res_block = self.validator.check_safety({
            "title": "Sote de frunze de rubarba",
            "ingredients": [{"name": "rhubarb", "part": "leaves"}],
        })
        self.assertEqual(res_block["status"], "BLOCK")

        res_warn = self.validator.check_safety({
            "title": "Compot de rubarba",
            "ingredients": [{"name": "rhubarb"}, {"name": "sugar"}, {"name": "water"}],
            "steps": ["Boil for 15 minutes."],
        })
        self.assertEqual(res_warn["status"], "WARN")
        self.assertTrue(res_warn["requires_warning_banner"])

    def test_honey_warns_for_general_audience_and_blocks_for_infants(self) -> None:
        res_adult = self.validator.check_safety({
            "title": "Ceai cu lamaie si miere",
            "ingredients": [{"name": "honey"}, {"name": "lemon"}, {"name": "water"}],
        })
        self.assertEqual(res_adult["status"], "WARN")
        self.assertTrue(res_adult["requires_warning_banner"])

        res_infant = self.validator.check_safety({
            "title": "Piure cu miere pentru bebelusi",
            "target_audience": "infants",
            "ingredients": [{"name": "honey"}, {"name": "carrot"}],
        })
        self.assertEqual(res_infant["status"], "BLOCK")
        self.assertFalse(res_infant["is_safe_to_serve"])

    def test_nutmeg_dose_thresholds(self) -> None:
        cases = [
            (2.0, 4, "PASS"),
            (12.0, 4, "WARN"),
            (24.0, 4, "BLOCK"),
            (None, 4, "WARN"),
        ]
        for qty_g, servings, expected in cases:
            with self.subTest(qty_g=qty_g, servings=servings):
                res = self.validator.check_safety({
                    "title": "Sos Bechamel",
                    "servings": servings,
                    "ingredients": [
                        {"name": "milk"},
                        {"name": "butter"},
                        {"name": "flour"},
                        {"name": "nutmeg", "quantity_g": qty_g},
                    ],
                })
                self.assertEqual(res["status"], expected)

    def test_raw_fish_requires_parasite_freezing_verification(self) -> None:
        res_unknown = self.validator.check_safety({
            "title": "Ceviche de somon",
            "ingredients": [{"name": "salmon", "state": "raw"}, {"name": "lemon juice"}],
        })
        self.assertEqual(res_unknown["status"], "UNKNOWN")

        res_pass = self.validator.check_safety({
            "title": "Sashimi de somon",
            "ingredients": [{"name": "salmon", "state": "raw sushi grade"}],
            "storage_and_handling": {"parasite_freezing_verified": True},
        })
        self.assertEqual(res_pass["status"], "PASS")

    def test_raw_eggs_unpasteurized_warns_and_pasteurized_passes(self) -> None:
        res_warn = self.validator.check_safety({
            "title": "Maioneza de casa",
            "ingredients": [{"name": "raw egg yolk", "state": "raw unpasteurized"}, {"name": "sunflower oil"}],
        })
        self.assertEqual(res_warn["status"], "WARN")

        res_pass = self.validator.check_safety({
            "title": "Maioneza sigura",
            "ingredients": [{"name": "raw egg yolk", "state": "raw pasteurized"}, {"name": "sunflower oil"}],
        })
        self.assertEqual(res_pass["status"], "PASS")

    # --- Directia 1C: Food safety hazards ---
    def test_unverified_wild_foraged_mushrooms_return_unknown(self) -> None:
        res = self.validator.check_safety({
            "title": "Tocanita de ciuperci din padure",
            "ingredients": [
                {"name": "ciuperci culese din padure", "is_wild_foraged": True, "source_verified": False},
                {"name": "onion"},
            ],
            "steps": ["Boil for 25 minutes."],
        })
        self.assertEqual(res["status"], "UNKNOWN")
        self.assertTrue(
            any(f["rule_id"] == "unidentified_wild_mushrooms_or_plants" for f in res["findings"])
        )

    def test_low_acid_water_bath_canning_blocks(self) -> None:
        res = self.validator.check_safety({
            "title": "Conserve de carne la bain-marie",
            "ingredients": [{"name": "pork"}, {"name": "salt"}],
            "cooking_targets": [{"food_category": "pork_whole_cuts", "internal_temp_c": 75.0}],
            "storage_and_handling": {"canning_method": "water bath", "food_acidity": "low acid"},
        })
        self.assertEqual(res["status"], "BLOCK")
        self.assertTrue(any(f["rule_id"] == "unsafe_home_canning_low_acid" for f in res["findings"]))

    def test_garlic_infused_oil_storage_conditions(self) -> None:
        res_unknown = self.validator.check_safety({
            "title": "Ulei aromatizat cu usturoi",
            "ingredients": [{"name": "garlic"}, {"name": "olive oil"}],
            "steps": ["Infuse fresh garlic cloves in olive oil."],
        })
        self.assertEqual(res_unknown["status"], "UNKNOWN")

        res_block = self.validator.check_safety({
            "title": "Ulei aromatizat cu usturoi",
            "ingredients": [{"name": "garlic"}, {"name": "olive oil"}],
            "steps": ["Infuse fresh garlic cloves in olive oil."],
            "storage_and_handling": {"storage_temp_c": 22.0},
        })
        self.assertEqual(res_block["status"], "BLOCK")

        res_pass = self.validator.check_safety({
            "title": "Ulei aromatizat cu usturoi",
            "ingredients": [{"name": "garlic"}, {"name": "olive oil"}],
            "steps": ["Infuse fresh garlic cloves in olive oil."],
            "storage_and_handling": {"storage_temp_c": 3.0},
        })
        self.assertEqual(res_pass["status"], "PASS")

    # --- Directia 2A: Thermal processing ---
    def test_poultry_primary_and_alternative_thresholds(self) -> None:
        res_75 = self.validator.check_safety({
            "title": "Piept de pui la gratar",
            "ingredients": [{"name": "chicken breast"}],
            "cooking_targets": [{"food_category": "poultry_all", "internal_temp_c": 75.0, "hold_time_seconds": 0}],
        })
        self.assertEqual(res_75["status"], "PASS")

        res_70_alt = self.validator.check_safety({
            "title": "Piept de pui sous-vide",
            "ingredients": [{"name": "chicken breast"}],
            "cooking_targets": [{"food_category": "poultry_all", "internal_temp_c": 70.0, "hold_time_seconds": 120}],
        })
        self.assertEqual(res_70_alt["status"], "PASS")

        res_68 = self.validator.check_safety({
            "title": "Pui insuficient gatit",
            "ingredients": [{"name": "chicken breast"}],
            "cooking_targets": [{"food_category": "poultry_all", "internal_temp_c": 68.0, "hold_time_seconds": 30}],
        })
        self.assertEqual(res_68["status"], "BLOCK")

    def test_fsa_uk_time_temperature_equivalent_passes(self) -> None:
        res = self.validator.check_safety({
            "title": "Muschi de porc gatit lent",
            "ingredients": [{"name": "pork"}],
            "cooking_targets": [{"food_category": "pork_whole_cuts", "internal_temp_c": 65.0, "hold_time_seconds": 600}],
        })
        self.assertEqual(res["status"], "PASS")

    def test_missing_internal_temp_when_only_oven_temp_given_returns_unknown(self) -> None:
        res = self.validator.check_safety({
            "title": "Pui la cuptor",
            "ingredients": [{"name": "chicken breast"}],
            "steps": ["Bake in oven at 180C for 35 minutes."],
        })
        self.assertEqual(res["status"], "UNKNOWN")
        self.assertTrue(
            any(f["rule_id"] == "poultry_all" and f["decision"] == "UNKNOWN" for f in res["findings"])
        )

    def test_unknown_thermal_category_returns_unknown(self) -> None:
        res = self.validator.check_safety({
            "title": "Preparat necunoscut",
            "ingredients": [{"name": "salt"}],
            "cooking_targets": [{"food_category": "exotic_reptile_meat", "internal_temp_c": 80.0}],
        })
        self.assertEqual(res["status"], "UNKNOWN")

    # --- Directia 2B: Storage & Handling ---
    def test_danger_zone_over_120_minutes_blocks(self) -> None:
        res = self.validator.check_safety({
            "title": "Orez lasat pe masa",
            "ingredients": [{"name": "rice"}, {"name": "water"}],
            "steps": ["Boil rice for 15 minutes."],
            "storage_and_handling": {"max_ambient_minutes": 180},
        })
        self.assertEqual(res["status"], "BLOCK")
        self.assertTrue(any(f["rule_id"] == "danger_zone" for f in res["findings"]))

    def test_cold_holding_thresholds(self) -> None:
        for cold_temp, expected in ((3.5, "PASS"), (4.5, "WARN"), (7.5, "BLOCK")):
            with self.subTest(cold_temp=cold_temp):
                res = self.validator.check_safety({
                    "title": "Salata rece",
                    "ingredients": [{"name": "tomato"}, {"name": "olive oil"}],
                    "storage_and_handling": {"storage_temp_c": cold_temp},
                })
                self.assertEqual(res["status"], expected)

    def test_hot_holding_thresholds(self) -> None:
        for hot_temp, expected in ((65.0, "PASS"), (61.0, "WARN"), (55.0, "BLOCK")):
            with self.subTest(hot_temp=hot_temp):
                res = self.validator.check_safety({
                    "title": "Supa mentinuta la cald",
                    "ingredients": [{"name": "carrot"}, {"name": "water"}],
                    "steps": ["Boil for 20 minutes."],
                    "storage_and_handling": {"hot_holding_temp_c": hot_temp},
                })
                self.assertEqual(res["status"], expected)

    def test_multiple_reheat_cycles_blocks(self) -> None:
        res = self.validator.check_safety({
            "title": "Tocana reincalzita de doua ori",
            "ingredients": [{"name": "potato"}, {"name": "carrot"}],
            "steps": ["Boil for 20 minutes."],
            "storage_and_handling": {"reheat_count": 2},
        })
        self.assertEqual(res["status"], "BLOCK")
        self.assertTrue(any(f["rule_id"] == "reheating_leftovers" for f in res["findings"]))

    # --- Agregare precedenta ---
    def test_block_overrides_warn_and_pass_findings(self) -> None:
        res = self.validator.check_safety({
            "title": "Pui glazurat cu miere si fasole",
            "ingredients": [
                {"name": "red kidney beans", "state": "canned"},  # PASS
                {"name": "honey"},                                 # WARN
                {"name": "chicken breast"},                        # BLOCK (60C < 75C)
            ],
            "cooking_targets": [
                {"food_category": "poultry_all", "internal_temp_c": 60.0, "hold_time_seconds": 0}
            ],
        })
        self.assertEqual(res["status"], "BLOCK")
        self.assertFalse(res["is_safe_to_serve"])
        self.assertFalse(res["requires_warning_banner"])
        self.assertGreaterEqual(res["summary_counts"]["BLOCK"], 1)
        self.assertGreaterEqual(res["summary_counts"]["WARN"], 1)
        self.assertGreaterEqual(res["summary_counts"]["PASS"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
