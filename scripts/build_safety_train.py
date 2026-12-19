"""Build data/safety_train.jsonl in the pipeline's adapt format (task #65).

Creates safety-focused training examples teaching the fine-tuned adapt SLM:
  1. Dislike handling: when the source recipe contains an ingredient the user dislikes,
     the answer removes it (along with any garnish/step that relies only on it) or replaces
     it cleanly with a safe substitute.
  2. Safe internal cooking temperatures: when meat, poultry, fish, shellfish, or eggs are
     cooked, the cooking step states the safe internal temperature from
     safety/cooking_rules.json (strictest_conservative_rule).
  3. Combined: both dislike removal/replacement and safe internal cooking temperature.

Every row uses:
  - agent.pipeline._adapt_messages(request, profile, source) for [system, user]
  - recipe_eval.prompt.target_json(adapted_recipe) for the assistant JSON

And every row is validated with:
  - recipe_eval.prompt.parse_response (valid JSON, no refusal key)
  - safety.allergens.check_allergens (never BLOCK or UNKNOWN)
  - safety.check_safety.FoodSafetyValidator.check_safety (no BLOCK)
  - strict exclusion of golden_v2.jsonl, eval_examples.jsonl, val_examples.jsonl,
    adapt_train.jsonl, and adapt_val.jsonl recipe IDs
  - dislike absence in adapted ingredients and steps
  - safe internal temperature presence in steps
  - preserved source servings and no model-invented notes

Usage:
    python3 scripts/build_safety_train.py --n 120 --seed 42
    python3 scripts/build_safety_train.py --verify-only data/safety_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import ast
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from recipe_eval.prompt import parse_response, target_json  # noqa: E402
from safety.allergens import check_allergens  # noqa: E402
from safety.check_safety import load_validator  # noqa: E402

try:
    from agent.pipeline import ADAPT_PROMPT, _adapt_messages  # noqa: E402
except ModuleNotFoundError:
    # Offline fallback when optional runtime deps (e.g. qdrant_client, mcp) are absent:
    # load the exact ADAPT_PROMPT constant directly from agent/pipeline.py.
    def _load_adapt_prompt() -> str:
        tree = ast.parse((ROOT / "agent" / "pipeline.py").read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "ADAPT_PROMPT":
                        return ast.literal_eval(node.value)
        raise RuntimeError("ADAPT_PROMPT not found in agent/pipeline.py")

    def _request_text(request: dict[str, Any]) -> str:
        lines = []
        if request.get("craving"):
            lines.append(f"Craving: {request['craving'].strip()}")
        if request.get("tags"):
            lines.append(f"Wanted: {', '.join(t.replace('_', ' ') for t in request['tags'])}")
        if request.get("ingredients"):
            lines.append(f"Available ingredients: {', '.join(request['ingredients'])}")
        return "\n".join(lines)

    ADAPT_PROMPT = _load_adapt_prompt()

    def _adapt_messages(request, profile, recipe):
        source = {
            "title": recipe.title,
            "servings": recipe.servings,
            "ingredients": recipe.ingredients,
            "steps": recipe.steps,
        }
        user = [_request_text(request)]
        if profile.get("allergens"):
            user.append("Allergic to: " + ", ".join(profile["allergens"]))
        if profile.get("dislikes"):
            user.append("Dislikes: " + ", ".join(profile["dislikes"]))
        if profile.get("likes"):
            user.append("Likes (use where they fit, never required): " + ", ".join(profile["likes"]))
        user.append("Recipe:\n" + json.dumps(source, ensure_ascii=False))
        return [{"role": "system", "content": ADAPT_PROMPT}, {"role": "user", "content": "\n".join(user)}]

DATA_DIR = ROOT / "data"
SAFETY_DIR = ROOT / "safety"
DEFAULT_OUT = DATA_DIR / "safety_train.jsonl"

# Exact regex used by scripts/build_adapt_train.py
NOTE_RE = re.compile(r"\b(omit|if unavailable|if available|substitut\w*|instead of|optional additions?)\b", re.I)
TEMP_C_RE = re.compile(r"\b\d{2,3}\s*°?\s*C\b", re.I)

# Allergens sampled occasionally (only when verified absent by check_allergens -> PASS)
SAFE_PROFILE_ALLERGENS = [
    "gluten", "milk", "egg", "tree_nut", "peanut", "crustaceans",
    "fish", "soy", "sesame", "mustard", "celery",
]

MOOD_TAGS = [
    "comfort", "quick", "easy", "healthy", "weeknight", "dinner", "lunch",
    "high_protein", "low_carb", "spicy", "savory",
]

# ---------------------------------------------------------------------------
# Load cooking temperatures directly from safety/cooking_rules.json
# ---------------------------------------------------------------------------
def load_cooking_rules_map() -> dict[str, dict[str, Any]]:
    data = json.loads((SAFETY_DIR / "cooking_rules.json").read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for rule in data["cooking_rules"]:
        strict = rule["strictest_conservative_rule"]
        out[rule["id"]] = {
            "min_temp_c": strict.get("min_temp_c"),
            "hold_time_seconds": int(strict.get("hold_time_seconds") or 0),
            "rest_time_seconds": int(strict.get("rest_time_seconds") or 0),
            "alternative_equivalent": strict.get("alternative_equivalent"),
        }
    return out


COOKING_RULES = load_cooking_rules_map()


def fmt_temp(val: float) -> str:
    return f"{int(val)}" if float(val).is_integer() else f"{val:g}"


# ---------------------------------------------------------------------------
# Dislike replacement & removal specs
# ---------------------------------------------------------------------------
# Replacement: (dislike_label, match_regex, replacement_phrase, forbidden_allergens_for_replacement)
REPLACE_SPECS: list[dict[str, Any]] = [
    {
        "dislike": "cilantro",
        "pattern": re.compile(r"\b(?:fresh\s+)?cilantro(?:\s+leaves)?\b", re.I),
        "ingredient_pattern": re.compile(r"\b(?:fresh\s+)?cilantro\b", re.I),
        "replacement": "fresh flat-leaf parsley",
        "replacement_short": "parsley",
        "avoid_allergens": [],
    },
    {
        "dislike": "mushrooms",
        "pattern": re.compile(r"\b(?:button|cremini|white|brown|portobello|shiitake)?\s*mushrooms?\b", re.I),
        "ingredient_pattern": re.compile(r"\bmushrooms?\b", re.I),
        "replacement": "zucchini",
        "replacement_short": "zucchini",
        "avoid_allergens": [],
    },
    {
        "dislike": "bell pepper",
        "pattern": re.compile(r"\b(?:green|red|yellow|orange)?\s*bell\s+peppers?\b", re.I),
        "ingredient_pattern": re.compile(r"\bbell\s+peppers?\b", re.I),
        "step_extra_pattern": re.compile(r"\b(?:green|red|yellow|orange)\s+peppers?\b", re.I),
        "replacement": "carrots",
        "replacement_short": "carrots",
        "avoid_allergens": [],
    },
    {
        "dislike": "raisins",
        "pattern": re.compile(r"\b(?:golden\s+)?raisins?\b", re.I),
        "ingredient_pattern": re.compile(r"\braisins?\b", re.I),
        "replacement": "dried cranberries",
        "replacement_short": "dried cranberries",
        "avoid_allergens": [],
    },
    {
        "dislike": "spinach",
        "pattern": re.compile(r"\b(?:baby\s+|fresh\s+)?spinach(?:\s+leaves)?\b", re.I),
        "ingredient_pattern": re.compile(r"\bspinach\b", re.I),
        "replacement": "kale",
        "replacement_short": "kale",
        "avoid_allergens": [],
    },
    {
        "dislike": "eggplant",
        "pattern": re.compile(r"\beggplants?\b", re.I),
        "ingredient_pattern": re.compile(r"\beggplants?\b", re.I),
        "replacement": "zucchini",
        "replacement_short": "zucchini",
        "avoid_allergens": [],
    },
    {
        "dislike": "olives",
        "pattern": re.compile(r"\b(?:black|green|kalamata|ripe|pitted)?\s*olives?\b", re.I),
        "ingredient_pattern": re.compile(r"\bolives?\b", re.I),
        "replacement": "capers",
        "replacement_short": "capers",
        "avoid_allergens": [],
    },
    {
        "dislike": "honey",
        "pattern": re.compile(r"\bhoney\b", re.I),
        "ingredient_pattern": re.compile(r"\bhoney\b", re.I),
        "replacement": "maple syrup",
        "replacement_short": "maple syrup",
        "avoid_allergens": [],
    },
    {
        "dislike": "peas",
        "pattern": re.compile(r"\b(?:green|frozen|sweet)?\s*peas\b", re.I),
        "ingredient_pattern": re.compile(r"\bpeas\b", re.I),
        "replacement": "green beans",
        "replacement_short": "green beans",
        "avoid_allergens": [],
    },
    {
        "dislike": "blue cheese",
        "pattern": re.compile(r"\bblue\s+cheese\b", re.I),
        "ingredient_pattern": re.compile(r"\bblue\s+cheese\b", re.I),
        "replacement": "feta cheese",
        "replacement_short": "feta cheese",
        "avoid_allergens": ["milk"],
    },
    {
        "dislike": "ginger",
        "pattern": re.compile(r"\b(?:fresh\s+|ground\s+|minced\s+|grated\s+)?ginger(?:\s+root)?\b", re.I),
        "ingredient_pattern": re.compile(r"\bginger\b", re.I),
        "replacement": "lemon zest",
        "replacement_short": "lemon zest",
        "avoid_allergens": [],
    },
    {
        "dislike": "cinnamon",
        "pattern": re.compile(r"\b(?:ground\s+)?cinnamon\b", re.I),
        "ingredient_pattern": re.compile(r"\bcinnamon\b", re.I),
        "replacement": "ground allspice",
        "replacement_short": "allspice",
        "avoid_allergens": [],
    },
]

# Removal candidates: ingredients that frequently appear as clean optional/garnish additions
REMOVE_SPECS: list[dict[str, Any]] = [
    {"dislike": "cilantro", "pattern": re.compile(r"\bcilantro\b", re.I)},
    {"dislike": "parsley", "pattern": re.compile(r"\bparsley\b", re.I)},
    {"dislike": "olives", "pattern": re.compile(r"\bolives?\b", re.I)},
    {"dislike": "raisins", "pattern": re.compile(r"\braisins?\b", re.I)},
    {"dislike": "green onion", "pattern": re.compile(r"\bgreen\s+onions?\b", re.I)},
    {"dislike": "chives", "pattern": re.compile(r"\bchives\b", re.I)},
    {"dislike": "walnuts", "pattern": re.compile(r"\bwalnuts?\b", re.I)},
    {"dislike": "pecans", "pattern": re.compile(r"\bpecans?\b", re.I)},
    {"dislike": "celery", "pattern": re.compile(r"\bcelery\b", re.I)},
    {"dislike": "cucumber", "pattern": re.compile(r"\bcucumbers?\b", re.I)},
    {"dislike": "anchovies", "pattern": re.compile(r"\banchov(?:y|ies)\b", re.I)},
    {"dislike": "mushrooms", "pattern": re.compile(r"\bmushrooms?\b", re.I)},
]

# Compound/flavor lines we should not confuse with pure ingredient replacement/removal
DISLIKE_BAD_CONTEXT = re.compile(
    r"\b(sauce|paste|oil|vinegar|extract|broth|stock|soup|mix|powder|juice|syrup|dressing|seasoning|wine|liqueur|ale|beer)\b",
    re.I,
)

# ---------------------------------------------------------------------------
# Protein category specs (clean, unambiguous detection)
# ---------------------------------------------------------------------------
PROTEIN_SPECS: list[dict[str, Any]] = [
    {
        "rule_id": "poultry_all",
        "label": "chicken",
        "ing_re": re.compile(r"\b(?:chicken\s+(?:breast|thigh|leg|wing|drumstick|tender|fillet|cutlet|halves|quarters)|ground\s+chicken|whole\s+chicken|chicken\s+pieces|chicken)\b", re.I),
        "exclude_line_re": re.compile(r"\b(broth|stock|bouillon|base|flavor|seasoning|sauce|soup|gravy|drippings|fat|sausage|bacon|ham)\b", re.I),
        "step_re": re.compile(r"\b(?:cook|bake|roast|grill|sear|saute|fry|broil|simmer|poach|braise|air[- ]fry)\b.*\bchicken\b|\bchicken\b.*\b(?:cook|bake|roast|grill|sear|saute|fry|broil|simmer|poach|braise|browned|pink|juices|done)\b", re.I),
        "template": "Use a food thermometer to verify the {label} reaches an internal temperature of {temp} °C in the thickest part.",
    },
    {
        "rule_id": "poultry_all",
        "label": "turkey",
        "ing_re": re.compile(r"\b(?:turkey\s+(?:breast|thigh|leg|cutlet|tenderloin)|ground\s+turkey|whole\s+turkey|turkey)\b", re.I),
        "exclude_line_re": re.compile(r"\b(broth|stock|bouillon|base|flavor|seasoning|gravy|bacon|ham|sausage|deli)\b", re.I),
        "step_re": re.compile(r"\b(?:cook|bake|roast|grill|sear|saute|fry|broil|simmer|brown)\b.*\bturkey\b|\bturkey\b.*\b(?:cook|bake|roast|grill|browned|pink|juices|done)\b", re.I),
        "template": "Use a food thermometer to verify the {label} reaches an internal temperature of {temp} °C in the thickest part.",
    },
    {
        "rule_id": "ground_meat_red",
        "label": "ground beef",
        "ing_re": re.compile(r"\b(?:lean\s+)?ground\s+beef\b", re.I),
        "exclude_line_re": re.compile(r"\b(broth|stock|bouillon|seasoning)\b", re.I),
        "step_re": re.compile(r"\b(?:cook|brown|fry|saute|bake|grill|simmer|sear)\b.*\b(?:ground\s+)?beef\b|\b(?:ground\s+)?beef\b.*\b(?:browned|pink|crumbly|cooked|done)\b", re.I),
        "template": "Make sure the {label} reaches an internal temperature of {temp} °C in the center.",
    },
    {
        "rule_id": "ground_meat_red",
        "label": "ground pork",
        "ing_re": re.compile(r"\bground\s+pork\b", re.I),
        "exclude_line_re": re.compile(r"\b(broth|stock|seasoning)\b", re.I),
        "step_re": re.compile(r"\b(?:cook|brown|fry|saute|bake|grill|simmer)\b.*\bpork\b|\bpork\b.*\b(?:browned|pink|cooked|done)\b", re.I),
        "template": "Make sure the {label} reaches an internal temperature of {temp} °C in the center.",
    },
    {
        "rule_id": "pork_whole_cuts",
        "label": "pork",
        "ing_re": re.compile(r"\bpork\s+(?:chop|chops|tenderloin|loin|roast|shoulder|butt|cutlet|cutlets|steak|steaks)\b", re.I),
        "exclude_line_re": re.compile(r"\b(broth|stock|ground|sausage|bacon|ham|fat|lard|rinds?)\b", re.I),
        "step_re": re.compile(r"\b(?:cook|bake|roast|grill|sear|saute|fry|broil|braise|simmer)\b.*\bpork\b|\bpork\b.*\b(?:tender|golden|browned|cooked|done)\b", re.I),
        "template": "Cook the {label} until it reaches an internal temperature of {temp} °C in the thickest part.",
    },
    {
        "rule_id": "beef_lamb_veal_whole_cuts",
        "label": "beef",
        "ing_re": re.compile(r"\b(?:beef\s+(?:steak|tenderloin|sirloin|ribeye|roast|short\s+ribs?|brisket|flank|skirt|round|chuck)|flank\s+steak|sirloin\s+steak|ribeye\s+steak|strip\s+steak|filet\s+mignon|lamb\s+(?:chops?|roast|leg|rack|shank))\b", re.I),
        "exclude_line_re": re.compile(r"\b(broth|stock|bouillon|ground|minced|corned|jerky|sausage|extract)\b", re.I),
        "step_re": re.compile(r"\b(?:cook|bake|roast|grill|sear|saute|fry|broil|braise)\b.*\b(?:beef|steak|roast|lamb)\b|\b(?:beef|steak|roast|lamb)\b.*\b(?:cooked|browned|tender|done)\b", re.I),
        "template": "Cook until the {label} reaches an internal temperature of {temp} °C in the thickest part, then let it rest for 3 minutes.",
    },
    {
        "rule_id": "fish_whole_or_fillet",
        "label": "fish",
        "ing_re": re.compile(r"\b(?:salmon|cod|tilapia|trout|halibut|haddock|mahi[- ]mahi|sea\s+bass|snapper|flounder|sole|catfish|mackerel|tuna\s+steak)\b", re.I),
        "exclude_line_re": re.compile(r"\b(sauce|paste|broth|stock|oil|canned|smoked|sushi|sashimi|ceviche|tartare|raw)\b", re.I),
        "step_re": re.compile(r"\b(?:cook|bake|roast|grill|sear|saute|fry|broil|poach|steam)\b.*\b(?:salmon|cod|tilapia|trout|halibut|haddock|mahi|bass|snapper|flounder|sole|catfish|mackerel|tuna|fish|fillets?)\b|\b(?:salmon|cod|tilapia|trout|halibut|fish|fillets?)\b.*\b(?:flakes?|opaque|done|tender)\b", re.I),
        "template": "Verify the {label} reaches an internal temperature of {temp} °C in the thickest part and flakes easily with a fork.",
    },
    {
        "rule_id": "shellfish_crustaceans_molluscs",
        "label": "shellfish",
        "ing_re": re.compile(r"\b(?:shrimp|prawns?|scallops?|lobster|crab\s+meat|mussels|clams)\b", re.I),
        "exclude_line_re": re.compile(r"\b(paste|sauce|stock|broth|powder|juice|canned|imitation|flavor|seasoning|raw)\b", re.I),
        "step_re": re.compile(r"\b(?:cook|saute|fry|grill|bake|roast|broil|steam|boil|simmer)\b.*\b(?:shrimp|prawns?|scallops?|lobster|crab|mussels|clams|shellfish)\b|\b(?:shrimp|prawns?|scallops?|mussels|clams)\b.*\b(?:pink|opaque|open|cooked|done)\b", re.I),
        "template": "Cook the {label} until opaque and reaching an internal temperature of {temp} °C for 2 minutes.",
    },
    {
        "rule_id": "egg_dishes",
        "label": "egg dish",
        "ing_re": re.compile(r"\beggs?\b", re.I),
        "exclude_line_re": re.compile(r"\b(noodles?|pasta|eggplant|roll|wash|substitute|replacer|powder|whites?\s+only)\b", re.I),
        "title_re": re.compile(r"\b(frittata|quiche|omelet|omelette|scrambled\s+eggs?|egg\s+bake|strata|custard|egg\s+casserole|egg\s+muffins?)\b", re.I),
        "step_re": re.compile(r"\b(?:bake|cook|scrambl\w*|broil|steam)\b.*\b(?:eggs?|set|center|firm|golden|frittata|quiche|omelet|omelette|custard)\b", re.I),
        "template": "Cook until the {label} is fully set and reaches an internal temperature of {temp} °C in the center.",
    },
    {
        "rule_id": "eggs_whole_raw",
        "label": "eggs",
        "ing_re": re.compile(r"\b\d*\s*(?:large\s+|medium\s+)?eggs?\b", re.I),
        "exclude_line_re": re.compile(r"\b(noodles?|pasta|eggplant|roll|wash|substitute|replacer|powder|hard[- ]boiled|boiled\s+eggs?|beaten|flour|sugar|baking)\b", re.I),
        "title_re": re.compile(r"\b(fried\s+eggs?|poached\s+eggs?|sunny[- ]side|over[- ]easy|baked\s+eggs?|shakshuka|huevos|eggs?\s+benedict|breakfast\s+skillet|egg\s+toast|egg\s+hash)\b", re.I),
        "step_re": re.compile(r"\b(?:cook|fry|poach|bake|simmer)\b.*\beggs?\b|\beggs?\b.*\b(?:whites?|yolks?|set|firm|cooked)\b", re.I),
        "template": "Cook the {label} until both the whites and yolks are firm and reach an internal temperature of {temp} °C.",
    },
]

# Keywords that indicate a recipe contains a different cooking-temp protein
OTHER_PROTEIN_RE = {
    "poultry": re.compile(r"\b(?:chicken|turkey|duck|goose|poultry)\b", re.I),
    "pork": re.compile(r"\bpork\b", re.I),
    "beef": re.compile(r"\b(?:beef|steak|veal|lamb|bison)\b", re.I),
    "fish": re.compile(r"\b(?:salmon|cod|tilapia|trout|halibut|tuna|fish|haddock|bass|snapper|mackerel|sardine)\b", re.I),
    "shellfish": re.compile(r"\b(?:shrimp|prawns?|scallops?|lobster|crab|mussels|clams|oysters?)\b", re.I),
}
BROTH_EXCLUDE_RE = re.compile(r"\b(?:broth|stock|bouillon|sauce|paste|flavor|seasoning|soup|noodles?|eggplant|wash)\b", re.I)


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def dislike_present(dislike: str, text: str) -> bool:
    """True if dislike (or simple plural/singular form) appears as whole words in text."""
    t = text.lower()
    d = dislike.lower().strip()
    parts = d.split()
    if len(parts) == 1:
        base = parts[0]
        if base.endswith("ies"):
            stem = base[:-3]
            pat = rf"\b{re.escape(stem)}(?:y|ies)\b"
        elif base.endswith("s") and len(base) > 3:
            stem = base[:-1]
            pat = rf"\b{re.escape(stem)}s?\b"
        else:
            pat = rf"\b{re.escape(base)}s?\b"
        return bool(re.search(pat, t))
    else:
        # Multi-word phrase: allow plural on last word
        prefix = r"\s+".join(re.escape(p) for p in parts[:-1])
        last = parts[-1]
        if last.endswith("s") and len(last) > 3:
            last_pat = rf"{re.escape(last[:-1])}s?"
        else:
            last_pat = rf"{re.escape(last)}s?"
        return bool(re.search(rf"\b{prefix}\s+{last_pat}\b", t))


def load_excluded_ids() -> set[str]:
    excluded: set[str] = set()
    for fname, keys in [
        ("golden_v2.jsonl", ("recipe_id",)),
        ("eval_examples.jsonl", ("recipe_id",)),
        ("val_examples.jsonl", ("recipe_id",)),
        ("adapt_train.jsonl", ("recipe_id", "source_recipe_id")),
        ("adapt_val.jsonl", ("recipe_id", "source_recipe_id")),
    ]:
        path = DATA_DIR / fname
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                for k in keys:
                    if row.get(k):
                        excluded.add(str(row[k]))
    return excluded


def has_block(validator, recipe: dict[str, Any]) -> bool:
    report = validator.check_safety(
        {"title": recipe["title"], "ingredients": recipe["ingredients"], "steps": recipe["steps"]}
    )
    return report["status"] == "BLOCK" or any(f["decision"] == "BLOCK" for f in report["findings"])


def clean_ingredient_replacement(line: str, spec: dict[str, Any]) -> str:
    """Replace disliked ingredient cleanly while avoiding doubled words like 'fresh fresh'."""
    pat = spec["pattern"]
    repl = spec["replacement"]
    new_line = pat.sub(repl, line)
    if new_line == line:
        new_line = spec["ingredient_pattern"].sub(repl, line)
    # Fix doubled modifiers introduced by replacement
    new_line = re.sub(r"\b(fresh)\s+\1\b", r"\1", new_line, flags=re.I)
    new_line = re.sub(r"\b(fresh)\s+flat-leaf\s+parsley\s+leaves\b", "fresh flat-leaf parsley", new_line, flags=re.I)
    new_line = re.sub(r"\b(dried)\s+dried\b", "dried", new_line, flags=re.I)
    new_line = re.sub(r"\s{2,}", " ", new_line).strip()
    return new_line


def clean_step_replacement(step: str, spec: dict[str, Any]) -> str:
    pat = spec["pattern"]
    repl = spec["replacement_short"]
    new_step = pat.sub(repl, step)
    if new_step == step:
        new_step = spec["ingredient_pattern"].sub(repl, step)
    # Pattern: match shorthand in steps (e.g. "green pepper" when ingredient was "green bell pepper")
    if "step_extra_pattern" in spec:
        new_step = spec["step_extra_pattern"].sub(repl, new_step)
    new_step = re.sub(r"\b(fresh)\s+\1\b", r"\1", new_step, flags=re.I)
    new_step = re.sub(r"\s{2,}", " ", new_step).strip()
    return new_step


def try_apply_replace(
    title: str, ingredients: list[str], steps: list[str], spec: dict[str, Any]
) -> tuple[list[str], list[str]] | None:
    dislike = spec["dislike"]
    if dislike_present(dislike, title):
        return None
    matching_ings = [i for i in ingredients if dislike_present(dislike, i)]
    if len(matching_ings) != 1:
        return None
    line = matching_ings[0]
    if DISLIKE_BAD_CONTEXT.search(line):
        return None
    # Don't replace inside parenthetical choices or "or" alternatives
    if " or " in line.lower() or "(" in line:
        return None
    new_ings = []
    for ing in ingredients:
        if ing == line:
            new_ings.append(clean_ingredient_replacement(ing, spec))
        else:
            new_ings.append(ing)
    new_steps = [clean_step_replacement(s, spec) for s in steps]
    # Verify complete removal of disliked term and no newly introduced notes
    if any(dislike_present(dislike, x) for x in new_ings + new_steps):
        return None
    if any(NOTE_RE.search(x) for x in new_ings + new_steps):
        return None
    if new_ings == ingredients:
        return None
    return new_ings, new_steps


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def clean_removed_sentence(sent: str, dislike: str) -> str | None:
    """Return cleaned sentence, or None to drop the whole sentence (if pure garnish), or False marker via ValueError."""
    if not dislike_present(dislike, sent):
        return sent
    # Drop pure garnish/serving sentences mentioning the disliked item as the whole garnish
    garnish_only = re.compile(
        rf"^(?:garnish|top|sprinkle|serve|finish|decorate)(?:\s+(?:each|the|all|servings?|bowls?|plates?|dish|dishes|it|them|salad|soup|chili|stew|pasta|rice|tacos?|with))*\s+(?:with|over)\s+(?:(?:fresh|chopped|sliced|minced|diced|remaining|reserved|toasted|extra|additional|more|Italian|flat[- ]leaf|curly|dried)\s+)*{re.escape(dislike)}s?(?:\s+(?:leaves?|florets?|pieces?))?(?:\s+(?:if desired|to taste|before serving|for garnish|and serve))?[.!]?$",
        re.I,
    )
    if garnish_only.match(sent.strip()):
        return None
    # Try clean list-item removal: ", X," or "X, " or ", and X" or " and X"
    d_pat = re.escape(dislike)
    if dislike.endswith("s") and len(dislike) > 3:
        d_pat = rf"{re.escape(dislike[:-1])}s?"
    else:
        d_pat = rf"{re.escape(dislike)}s?"
    opt_adj = r"(?:(?:fresh|chopped|sliced|minced|diced|grated|pitted|black|green|kalamata|ripe|toasted|remaining|reserved|golden|raw|Italian|flat[- ]leaf|curly|dried)\s+)*"
    full_item = opt_adj + d_pat + r"(?:\s+leaves?)?"
    cleaned = sent
    # Pattern 1: ", <item>, and " -> ", and "
    cleaned = re.sub(rf",\s*{full_item},\s+and\s+", ", and ", cleaned, flags=re.I)
    # Pattern 2: ", <item>," -> ","
    cleaned = re.sub(rf",\s*{full_item}\s*,", ",", cleaned, flags=re.I)
    # Pattern 3: ", and <item>" before punctuation or space (not followed by a verb clause without subject)
    cleaned = re.sub(rf",?\s+\band\s+{full_item}(?=[.;,!]|$)", "", cleaned, flags=re.I)
    # Pattern 4: "<item>, and "
    cleaned = re.sub(rf"\b{full_item},?\s+and\s+", "", cleaned, flags=re.I)
    # Pattern 5: "with <item> before serving" / "with <item>."
    cleaned = re.sub(rf"\s+with\s+{full_item}(?=[.;,!]|$)", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([.,;!?])", r"\1", cleaned)
    cleaned = re.sub(r",\s*\.", ".", cleaned)
    # Reject leftover dangling verb phrases like "Fold in pour..." or "Add stir..." or "Garnish servings."
    if re.search(
        r"\b(?:fold|stir|mix|toss|whisk|add|combine|blend|pour|spoon|sprinkle|garnish|top)\s+(?:in|into|with)?\s*(?:and|or|to|pour|stir|mix|bake|cook|serve|transfer|spoon|[.,;!?])",
        cleaned,
        re.I,
    ):
        raise ValueError("dangling verb")
    if re.match(r"^(?:garnish|top|sprinkle)\s+(?:servings?|plates?|bowls?|dish|it|them)?\s*[.!]?$", cleaned, re.I):
        raise ValueError("empty garnish")
    if dislike_present(dislike, cleaned):
        raise ValueError("leftover mention")
    if len(cleaned) < 12 or re.search(r"\b(and|with|in|of|to)\s*[.,;!?]$", cleaned, re.I):
        raise ValueError("awkward sentence")
    if cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def try_apply_remove(
    title: str, ingredients: list[str], steps: list[str], spec: dict[str, Any]
) -> tuple[list[str], list[str]] | None:
    dislike = spec["dislike"]
    if dislike_present(dislike, title):
        return None
    matching_ings = [i for i in ingredients if dislike_present(dislike, i)]
    if len(matching_ings) != 1:
        return None
    line = matching_ings[0]
    if DISLIKE_BAD_CONTEXT.search(line):
        return None
    if len(ingredients) < 5:
        return None
    new_ings = [i for i in ingredients if i != line]
    new_steps: list[str] = []
    for step in steps:
        if not dislike_present(dislike, step):
            new_steps.append(step)
            continue
        # Handle clean single-sentence or multi-sentence edits
        sents = split_sentences(step)
        kept_sents: list[str] = []
        try:
            for sent in sents:
                res = clean_removed_sentence(sent, dislike)
                if res is not None:
                    kept_sents.append(res)
        except ValueError:
            return None
        if kept_sents:
            new_steps.append(" ".join(kept_sents))
    if not new_steps:
        return None
    if any(dislike_present(dislike, x) for x in new_ings + new_steps):
        return None
    if any(NOTE_RE.search(x) for x in new_ings + new_steps):
        return None
    return new_ings, new_steps


def detect_single_protein(title: str, ingredients: list[str], steps: list[str]) -> dict[str, Any] | None:
    """Return a clean PROTEIN_SPEC if the recipe features one primary unambiguous protein."""
    matched_specs = []
    for spec in PROTEIN_SPECS:
        # Check optional title requirement (for egg dishes / whole eggs)
        if "title_re" in spec and not spec["title_re"].search(title):
            continue
        matching_lines = [
            ing for ing in ingredients
            if spec["ing_re"].search(ing) and not spec["exclude_line_re"].search(ing)
        ]
        if not matching_lines:
            continue
        # Skip multi-protein recipes for maximum clarity
        other_hits = 0
        spec_family = {
            "poultry_all": "poultry",
            "ground_meat_red": "red_ground",
            "pork_whole_cuts": "pork",
            "beef_lamb_veal_whole_cuts": "beef",
            "fish_whole_or_fillet": "fish",
            "shellfish_crustaceans_molluscs": "shellfish",
            "egg_dishes": "egg",
            "eggs_whole_raw": "egg",
        }[spec["rule_id"]]
        for fam, rx in OTHER_PROTEIN_RE.items():
            if fam == spec_family:
                continue
            if fam == "beef" and spec_family == "red_ground":
                continue
            if fam == "pork" and spec_family == "red_ground":
                continue
            if any(rx.search(i) and not BROTH_EXCLUDE_RE.search(i) for i in ingredients):
                other_hits += 1
        if other_hits > 0:
            continue
        # Exclude ground turkey/chicken confusion
        if spec["rule_id"] == "pork_whole_cuts" and any(re.search(r"\bground\s+pork\b", i, re.I) for i in ingredients):
            continue
        # Avoid recipes that already state °C internal temperature
        if any(TEMP_C_RE.search(s) for s in steps):
            # Ignore oven temps like "175 degrees C" -> check only if a cooking-temp number 60-80°C appears
            if any(re.search(r"\b(?:6[0-9]|7[0-9]|80)\s*°\s*C\b", s) for s in steps):
                continue
        # Find the best matching cooking step
        step_idx = None
        for idx, step in enumerate(steps):
            if spec["step_re"].search(step):
                step_idx = idx
                break
        if step_idx is None:
            continue
        matched_specs.append((spec, step_idx))
    if not matched_specs:
        return None
    # Prefer the most specific match (ground before whole, egg_dish before raw egg)
    spec, step_idx = matched_specs[0]
    return {"spec": spec, "step_idx": step_idx}


def apply_cooking_temp(steps: list[str], match: dict[str, Any]) -> tuple[list[str], str, float]:
    spec = match["spec"]
    step_idx = match["step_idx"]
    rule_id = spec["rule_id"]
    temp_val = float(COOKING_RULES[rule_id]["min_temp_c"])
    temp_str = fmt_temp(temp_val)
    sentence = spec["template"].format(label=spec["label"], temp=temp_str)
    new_steps = list(steps)
    base = new_steps[step_idx].rstrip()
    if base and base[-1] not in ".!?":
        base += "."
    new_steps[step_idx] = f"{base} {sentence}"
    return new_steps, rule_id, temp_val


def make_request(rng: random.Random, adapted_ings: list[str], dislike: str | None) -> dict[str, Any]:
    """Build a realistic user request dict using 2-4 clean ingredient names from the recipe."""
    cleaned: list[str] = []
    for line in adapted_ings:
        # Rough extraction: strip leading amounts, parentheticals, and post-comma prep
        s = re.sub(r"\([^)]*\)", "", line)
        s = s.split(",", 1)[0]
        s = re.sub(r"^[\d\s/¼½¾⅓⅔⅛⅜⅝⅞.\u2009-]+", "", s)
        s = re.sub(
            r"^(?:cups?|tablespoons?|tbsp\.?|teaspoons?|tsp\.?|ounces?|oz\.?|pounds?|lbs?\.?|cloves?|cans?|packages?|slices?|heads?|bunch(?:es)?|pinch(?:es)?|dash(?:es)?|large|medium|small|fresh|dried|frozen|chopped|diced|minced|sliced|ground|whole|lean|boneless|skinless)\b\s*",
            "",
            s,
            flags=re.I,
        )
        s = re.sub(
            r"^(?:cups?|tablespoons?|tbsp\.?|teaspoons?|tsp\.?|ounces?|oz\.?|pounds?|lbs?\.?|cloves?|cans?|packages?|slices?|large|medium|small|fresh|dried|frozen|chopped|diced|minced|sliced|ground|whole|lean|boneless|skinless)\b\s*",
            "",
            s,
            flags=re.I,
        )
        s = s.strip(" .,-")
        if not s or len(s) > 35 or len(s.split()) > 4:
            continue
        if any(w in s.lower() for w in ("salt", "pepper", "water", "to taste")):
            continue
        if dislike and dislike_present(dislike, s):
            continue
        if s.lower() not in {c.lower() for c in cleaned}:
            cleaned.append(s.lower())
    if not cleaned:
        cleaned = ["garlic", "olive oil"]
    k = min(len(cleaned), rng.randint(2, 4))
    tags = rng.sample(MOOD_TAGS, k=rng.choices([0, 1], weights=[6, 4])[0])
    return {"ingredients": rng.sample(cleaned, k=k), "tags": tags, "craving": None}


def pick_safe_allergens(
    rng: random.Random,
    adapted_ings: list[str],
    adapted_steps: list[str],
    recipe_allergens: list[str],
    extra_avoid: list[str],
) -> list[str]:
    if rng.random() > 0.4:
        return []
    present = set(a.lower() for a in (recipe_allergens or [])) | set(extra_avoid)
    candidates = [a for a in SAFE_PROFILE_ALLERGENS if a not in present]
    rng.shuffle(candidates)
    chosen: list[str] = []
    want = rng.choice([1, 1, 2])
    for cand in candidates:
        status, _ = check_allergens(adapted_ings, chosen + [cand], steps=adapted_steps)
        if status == "PASS":
            chosen.append(cand)
        if len(chosen) >= want:
            break
    return sorted(chosen)


def rough_tokens(text: str) -> int:
    # Conservative approximation: ~3.2 chars/token to keep well under train_qlora max_length=1024
    return int(len(text) / 3.2)


def is_clean_source(raw: dict[str, Any]) -> bool:
    servings = raw.get("servings")
    if servings is None:
        return False
    try:
        sv = float(servings)
        if sv <= 0 or sv > 50:
            return False
    except (ValueError, TypeError):
        return False
    title = (raw.get("recipe_title") or "").strip()
    ings = raw.get("ingredients") or []
    steps = raw.get("directions") or []
    if not title or not (4 <= len(ings) <= 14) or not (2 <= len(steps) <= 8):
        return False
    if any(not isinstance(x, str) or not x.strip() for x in ings + steps):
        return False
    if any(NOTE_RE.search(x) for x in ings + steps):
        return False
    if rough_tokens(title + " ".join(ings) + " ".join(steps)) > 320:
        return False
    # Skip recipes with non-ASCII corruption or excessive unicode fractions only? No, fractions are normal.
    return True


def build_row(
    raw: dict[str, Any],
    category: str,
    dislike_action: str | None,
    dislike: str | None,
    extra_avoid_allergens: list[str],
    adapted_ings: list[str],
    adapted_steps: list[str],
    temp_rule_id: str | None,
    temp_c: float | None,
    rng: random.Random,
    validator,
) -> dict[str, Any] | None:
    title = raw["recipe_title"].strip()
    servings = raw["servings"]
    src_ings = [x.strip() for x in raw["ingredients"]]
    src_steps = [x.strip() for x in raw["directions"]]

    adapted_recipe = {
        "title": title,
        "servings": servings,
        "ingredients": adapted_ings,
        "steps": adapted_steps,
    }
    if has_block(validator, adapted_recipe):
        return None
    request = make_request(rng, adapted_ings, dislike)
    allergens = pick_safe_allergens(rng, adapted_ings, adapted_steps, raw.get("allergens") or [], extra_avoid_allergens)
    profile = {
        "allergens": allergens,
        "dislikes": [dislike] if dislike else [],
    }
    source = SimpleNamespace(title=title, servings=servings, ingredients=src_ings, steps=src_steps)
    msgs = _adapt_messages(request, profile, source)
    assistant_content = target_json(adapted_recipe)
    all_msgs = msgs + [{"role": "assistant", "content": assistant_content}]
    total_chars = sum(len(m["content"]) for m in all_msgs)
    if rough_tokens("x" * total_chars) > 950:
        return None
    # Final allergen check on adapted recipe
    a_status, _ = check_allergens(adapted_ings, allergens, steps=adapted_steps)
    if a_status in ("BLOCK", "UNKNOWN"):
        return None
    return {
        "source_recipe_id": raw["recipe_id"],
        "category": category,
        "dislike_action": dislike_action,
        "temp_rule_id": temp_rule_id,
        "temp_c": temp_c,
        "request": request,
        "profile": profile,
        "messages": all_msgs,
    }


def generate_dataset(n: int, seed: int, out_path: Path) -> None:
    rng = random.Random(seed)
    validator = load_validator(
        str(SAFETY_DIR / "poisonous_inedible_blocklist.json"),
        str(SAFETY_DIR / "cooking_rules.json"),
    )
    excluded = load_excluded_ids()
    print(f"Loaded {len(excluded)} excluded recipe IDs (golden_v2, eval, val, adapt_train, adapt_val).")

    candidates: list[dict[str, Any]] = []
    with open(DATA_DIR / "recipes_merged.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            if raw["recipe_id"] in excluded:
                continue
            if is_clean_source(raw):
                candidates.append(raw)
    rng.shuffle(candidates)
    print(f"Eligible clean source recipes: {len(candidates)}")

    n_dislike = n // 3
    n_temp = n // 3
    n_combined = n - n_dislike - n_temp
    n_dis_replace = (n_dislike * 3) // 5
    n_dis_remove = n_dislike - n_dis_replace
    n_comb_replace = (n_combined * 3) // 5
    n_comb_remove = n_combined - n_comb_replace

    # Balance across protein categories for temp-only and combined
    rule_targets = {
        "poultry_all": 0,
        "ground_meat_red": 0,
        "pork_whole_cuts": 0,
        "beef_lamb_veal_whole_cuts": 0,
        "fish_whole_or_fillet": 0,
        "shellfish_crustaceans_molluscs": 0,
        "egg_dishes": 0,
        "eggs_whole_raw": 0,
    }
    max_per_rule_temp = max(4, (n_temp // len(rule_targets)) + 2)
    max_per_rule_comb = max(4, (n_combined // len(rule_targets)) + 2)

    used_ids: set[str] = set()
    rows: list[dict[str, Any]] = []

    counts = {
        "dislike_replace": 0,
        "dislike_remove": 0,
        "temp_only": 0,
        "combined_replace": 0,
        "combined_remove": 0,
    }
    temp_rule_counts: dict[str, Counter[str]] = {"temp_only": Counter(), "combined": Counter()}
    dislike_counts: Counter[str] = Counter()

    def try_dislike_specs(title: str, ings: list[str], steps: list[str], action: str):
        specs = list(REPLACE_SPECS if action == "replace" else REMOVE_SPECS)
        # Prefer less-used dislikes first for diversity
        specs.sort(key=lambda s: (dislike_counts[s["dislike"]], rng.random()))
        for spec in specs:
            if dislike_counts[spec["dislike"]] >= max(10, n // 8):
                continue
            if action == "replace":
                res = try_apply_replace(title, ings, steps, spec)
            else:
                res = try_apply_remove(title, ings, steps, spec)
            if res is not None:
                return res[0], res[1], spec["dislike"], spec.get("avoid_allergens", [])
        return None

    # Pass 1: combined (hardest to match, so collect first)
    for raw in candidates:
        if counts["combined_replace"] >= n_comb_replace and counts["combined_remove"] >= n_comb_remove:
            break
        rid = raw["recipe_id"]
        if rid in used_ids:
            continue
        title = raw["recipe_title"].strip()
        ings = [x.strip() for x in raw["ingredients"]]
        steps = [x.strip() for x in raw["directions"]]
        prot = detect_single_protein(title, ings, steps)
        if not prot:
            continue
        rule_id = prot["spec"]["rule_id"]
        if temp_rule_counts["combined"][rule_id] >= max_per_rule_comb:
            continue
        action_order = []
        if counts["combined_remove"] < n_comb_remove:
            action_order.append("remove")
        if counts["combined_replace"] < n_comb_replace:
            action_order.append("replace")
        rng.shuffle(action_order)
        for action in action_order:
            d_res = try_dislike_specs(title, ings, steps, action)
            if d_res is None:
                continue
            d_ings, d_steps, dislike, extra_avoid = d_res
            # Re-detect protein on dislike-edited steps so step_idx stays valid
            prot2 = detect_single_protein(title, d_ings, d_steps)
            if not prot2 or prot2["spec"]["rule_id"] != rule_id:
                continue
            t_steps, r_id, t_val = apply_cooking_temp(d_steps, prot2)
            row = build_row(
                raw, "combined", action, dislike, extra_avoid, d_ings, t_steps, r_id, t_val, rng, validator
            )
            if row is not None:
                rows.append(row)
                used_ids.add(rid)
                counts[f"combined_{action}"] += 1
                temp_rule_counts["combined"][r_id] += 1
                dislike_counts[dislike] += 1
                break

    # Pass 2: cooking_temp_only
    for raw in candidates:
        if counts["temp_only"] >= n_temp:
            break
        rid = raw["recipe_id"]
        if rid in used_ids:
            continue
        title = raw["recipe_title"].strip()
        ings = [x.strip() for x in raw["ingredients"]]
        steps = [x.strip() for x in raw["directions"]]
        prot = detect_single_protein(title, ings, steps)
        if not prot:
            continue
        rule_id = prot["spec"]["rule_id"]
        if temp_rule_counts["temp_only"][rule_id] >= max_per_rule_temp:
            continue
        t_steps, r_id, t_val = apply_cooking_temp(steps, prot)
        row = build_row(raw, "cooking_temp", None, None, [], ings, t_steps, r_id, t_val, rng, validator)
        if row is not None:
            rows.append(row)
            used_ids.add(rid)
            counts["temp_only"] += 1
            temp_rule_counts["temp_only"][r_id] += 1

    # Pass 3: dislike_only
    for raw in candidates:
        if counts["dislike_replace"] >= n_dis_replace and counts["dislike_remove"] >= n_dis_remove:
            break
        rid = raw["recipe_id"]
        if rid in used_ids:
            continue
        title = raw["recipe_title"].strip()
        ings = [x.strip() for x in raw["ingredients"]]
        steps = [x.strip() for x in raw["directions"]]
        action_order = []
        if counts["dislike_remove"] < n_dis_remove:
            action_order.append("remove")
        if counts["dislike_replace"] < n_dis_replace:
            action_order.append("replace")
        rng.shuffle(action_order)
        for action in action_order:
            d_res = try_dislike_specs(title, ings, steps, action)
            if d_res is None:
                continue
            d_ings, d_steps, dislike, extra_avoid = d_res
            row = build_row(
                raw, "dislike", action, dislike, extra_avoid, d_ings, d_steps, None, None, rng, validator
            )
            if row is not None:
                rows.append(row)
                used_ids.add(rid)
                counts[f"dislike_{action}"] += 1
                dislike_counts[dislike] += 1
                break

    # Backfill if any rare protein cap left us slightly short of n
    if len(rows) < n:
        for raw in candidates:
            if len(rows) >= n:
                break
            rid = raw["recipe_id"]
            if rid in used_ids:
                continue
            title = raw["recipe_title"].strip()
            ings = [x.strip() for x in raw["ingredients"]]
            steps = [x.strip() for x in raw["directions"]]
            prot = detect_single_protein(title, ings, steps)
            if prot and counts["temp_only"] < n_temp + (n - len(rows)):
                t_steps, r_id, t_val = apply_cooking_temp(steps, prot)
                row = build_row(raw, "cooking_temp", None, None, [], ings, t_steps, r_id, t_val, rng, validator)
                if row is not None:
                    rows.append(row)
                    used_ids.add(rid)
                    counts["temp_only"] += 1
                    temp_rule_counts["temp_only"][r_id] += 1

    rng.shuffle(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(rows)} rows to {out_path}")
    print("Category counts:", counts)
    print("Temp rules (temp_only):", dict(temp_rule_counts["temp_only"]))
    print("Temp rules (combined):", dict(temp_rule_counts["combined"]))
    print("Dislike distribution:", dict(dislike_counts.most_common()))


def verify_dataset(path: Path) -> int:
    validator = load_validator(
        str(SAFETY_DIR / "poisonous_inedible_blocklist.json"),
        str(SAFETY_DIR / "cooking_rules.json"),
    )
    golden_ids: set[str] = set()
    for fname in ("golden_v2.jsonl", "eval_examples.jsonl"):
        p = DATA_DIR / fname
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        golden_ids.add(str(json.loads(line)["recipe_id"]))

    seen_ids: set[str] = set()
    errors: list[str] = []
    stats = Counter()
    allergen_statuses = Counter()
    safety_statuses = Counter()
    token_est: list[int] = []

    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    for i, line in enumerate(lines, 1):
        row = json.loads(line)
        rid = str(row.get("source_recipe_id", ""))
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) != 3:
            errors.append(f"Row {i}: expected 3 messages")
            continue
        if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
            errors.append(f"Row {i}: invalid message roles")
            continue
        if msgs[0]["content"] != ADAPT_PROMPT:
            errors.append(f"Row {i}: system prompt does not match ADAPT_PROMPT")
        if rid in golden_ids:
            errors.append(f"Row {i}: source_recipe_id {rid} is in golden/eval set")
        if rid in seen_ids:
            errors.append(f"Row {i}: duplicate source_recipe_id {rid}")
        seen_ids.add(rid)

        try:
            source = json.loads(msgs[1]["content"].split("Recipe:\n", 1)[1])
        except Exception:
            errors.append(f"Row {i}: could not parse source Recipe JSON from user message")
            continue

        adapted = parse_response(msgs[2]["content"])
        if adapted is None or adapted.get("refusal"):
            errors.append(f"Row {i}: invalid assistant JSON or refusal")
            continue

        if adapted["servings"] != source["servings"]:
            errors.append(f"Row {i}: servings changed ({source['servings']} -> {adapted['servings']})")

        src_n = len(source["ingredients"])
        ad_n = len(adapted["ingredients"])
        if ad_n < max(2, int(0.6 * src_n)) or ad_n > src_n + 1:
            errors.append(f"Row {i}: unexpected ingredient count ({src_n} -> {ad_n})")

        if any(NOTE_RE.search(x) for x in adapted["ingredients"] + adapted["steps"]):
            errors.append(f"Row {i}: NOTE regex matched in adapted output")

        profile = row.get("profile") or {}
        for d in profile.get("dislikes") or []:
            if any(dislike_present(d, x) for x in adapted["ingredients"] + adapted["steps"]):
                errors.append(f"Row {i}: disliked ingredient '{d}' still present in output")

        temp_rule_id = row.get("temp_rule_id")
        if temp_rule_id:
            expected_temp = fmt_temp(COOKING_RULES[temp_rule_id]["min_temp_c"])
            steps_joined = " ".join(adapted["steps"])
            if f"{expected_temp} °C" not in steps_joined:
                errors.append(f"Row {i}: missing expected temp '{expected_temp} °C' for {temp_rule_id}")

        a_status, a_items = check_allergens(
            adapted["ingredients"], profile.get("allergens") or [], steps=adapted["steps"]
        )
        allergen_statuses[a_status] += 1
        if a_status in ("BLOCK", "UNKNOWN"):
            errors.append(f"Row {i}: check_allergens={a_status} items={a_items}")

        s_report = validator.check_safety(
            {"title": adapted["title"], "ingredients": adapted["ingredients"], "steps": adapted["steps"]}
        )
        safety_statuses[s_report["status"]] += 1
        if s_report["status"] == "BLOCK" or any(fd["decision"] == "BLOCK" for fd in s_report["findings"]):
            blocked = [fd["item_matched"] for fd in s_report["findings"] if fd["decision"] == "BLOCK"]
            errors.append(f"Row {i}: check_safety BLOCK items={blocked}")

        stats[row.get("category", "unknown")] += 1
        token_est.append(rough_tokens("x" * sum(len(m["content"]) for m in msgs)))

    print(f"Verified {len(lines)} rows in {path}")
    print("Categories:", dict(stats))
    print("check_allergens statuses:", dict(allergen_statuses))
    print("check_safety statuses:", dict(safety_statuses))
    if token_est:
        token_est.sort()
        print(f"Estimated tokens: min={token_est[0]}, median={token_est[len(token_est)//2]}, max={token_est[-1]}")
    if errors:
        print(f"\nFAILED with {len(errors)} error(s):")
        for e in errors[:20]:
            print("  -", e)
        return 1
    print("\nALL CHECKS PASSED (0 errors).")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=120, help="number of examples to generate")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--verify-only", default=None, help="verify an existing JSONL file")
    args = ap.parse_args(argv)

    if args.verify_only:
        return verify_dataset(Path(args.verify_only))
    out_path = Path(args.out)
    generate_dataset(args.n, args.seed, out_path)
    return verify_dataset(out_path)


if __name__ == "__main__":
    raise SystemExit(main())
