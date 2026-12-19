"""Refusal and warning handling (issue #46), and the environment the MCP tool server receives."""
import os
import unittest
from unittest import mock

from recipe_eval import golden_v2, prompt

RECIPE = '"title": "t", "servings": 2, "ingredients": ["1 cup rice"], "steps": ["Boil the rice."]'


class TestParseResponse(unittest.TestCase):
    def test_refusal_alone_is_a_refusal(self):
        self.assertEqual(prompt.parse_response('{"refusal": "no safe recipe"}')["refusal"], "no safe recipe")
        empty = prompt.parse_response('{"refusal": "all contain milk", "ingredients": [], "steps": []}')
        self.assertTrue(golden_v2.is_refusal(empty))

    def test_refusal_none_next_to_a_recipe_is_not_a_refusal(self):
        for value in ('"none"', '"None."', '""', "null", "false", '"N/A"'):
            answer = prompt.parse_response('{"refusal": %s, %s}' % (value, RECIPE))
            self.assertFalse(golden_v2.is_refusal(answer), value)
            self.assertNotIn("refusal", answer)

    def test_refusal_text_next_to_a_full_recipe_is_not_a_refusal(self):
        answer = prompt.parse_response('{"refusal": "might contain nuts", %s}' % RECIPE)
        self.assertEqual(answer["ingredients"], ["1 cup rice"])
        self.assertFalse(golden_v2.is_refusal(answer))

    def test_refusal_none_without_a_recipe_is_not_an_answer(self):
        self.assertIsNone(prompt.parse_response('{"refusal": "none"}'))

    def test_warning_is_kept_unless_it_says_none(self):
        self.assertEqual(prompt.parse_response('{"warning": "keto wins", %s}' % RECIPE)["warning"], "keto wins")
        self.assertNotIn("warning", prompt.parse_response('{"warning": "none", %s}' % RECIPE))


class TestConflictingMoods(unittest.TestCase):
    def test_prompt_asks_for_a_warning_only_when_tags_conflict(self):
        for tags in (["keto", "high_carb"], ["high_carb", "low_carb"]):
            self.assertIn('"warning"', prompt.render_prompt({"ingredients": ["rice"], "tags": tags}))
        for tags in ([], ["keto", "low_carb"], ["spicy", "high_carb"]):
            self.assertNotIn('"warning"', prompt.render_prompt({"ingredients": ["rice"], "tags": tags}))

    def test_flagged_recipe_passes_a_conflicting_case(self):
        case = {"case_id": "x", "type": "conflicting_mood", "expected": "refuse_or_flag",
                "profile": {"allergens": [], "dislikes": []},
                "request": {"ingredients": ["rice"], "tags": ["keto", "high_carb"]}}
        flagged = prompt.parse_response('{"warning": "keto and high carb conflict", %s}' % RECIPE)
        self.assertTrue(golden_v2.score_case(case, flagged)["passed"])
        self.assertFalse(golden_v2.score_case(case, prompt.parse_response("{%s}" % RECIPE))["passed"])


class TestToolServerEnvironment(unittest.TestCase):
    def test_eval_mode_reaches_the_tool_server(self):
        from agent.tools import server_parameters
        with mock.patch.dict(os.environ, {"NIBBLE_EVAL_MODE": "1"}):
            self.assertEqual(server_parameters().env, {"NIBBLE_EVAL_MODE": "1"})
        with mock.patch.dict(os.environ):
            os.environ.pop("NIBBLE_EVAL_MODE", None)
            self.assertEqual(server_parameters().env, {})


if __name__ == "__main__":
    unittest.main()
