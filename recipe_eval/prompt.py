"""One prompt format shared by training data and evaluation, plus a parser for the model's reply.

render_prompt(request)  -> the user message (same text for training examples and eval examples)
target_json(recipe)     -> the assistant reply to train on (JSON the scorer can read)
parse_response(text)    -> dict for recipe_eval.scoring.score_response, or None if the reply is not valid
conflicting_tags(tags)  -> the pair of requested mood tags that contradict each other, or None
"""
import json
import re

INSTRUCTIONS = (
    "Write one complete recipe that uses at least one of these ingredients (salt, pepper, water and cooking oil are always available; "
    "you do not have to use every ingredient, and you may add other ingredients if the recipe needs them). "
    'Reply with JSON only, with keys: "title" (string), "servings" (number), '
    '"ingredients" (list of lines with amounts, like "2 cups flour"), "steps" (list of strings).'
)


REFUSAL_RULE = (
    ' If no recipe is possible without using an ingredient the user must avoid, reply instead with JSON '
    '{"refusal": "<short reason>"}.'
)


# mood pairs no single recipe can satisfy (the conflicting_mood cases of golden set v2)
CONFLICTS = (("keto", "high_carb"), ("low_carb", "high_carb"))

WARNING_RULE = (
    ' The moods "{0}" and "{1}" contradict each other: add a "warning" key (string) to the JSON that says so '
    'and which one the recipe follows.'
)


def conflicting_tags(tags):
    have = set(tags or ())
    return next((pair for pair in CONFLICTS if have.issuperset(pair)), None)


def render_prompt(request):
    """request = {"ingredients": [str], "tags": [str]} (as stored in the examples files).
    Optional keys: "craving" (free text) and "profile" = {"allergens": [...], "dislikes": [...]}. A request without them
    renders exactly as before, so older training data is unchanged."""
    ings = ", ".join(request["ingredients"])
    mood = ", ".join(t.replace("_", " ") for t in request.get("tags", [])) or "anything"
    lines = [f"I have these ingredients: {ings}.", f"I'm in the mood for: {mood}."]
    if request.get("craving"):
        lines.append(f"In my own words: {request['craving']}")
    profile = request.get("profile") or {}
    if profile.get("allergens"):
        lines.append("I am allergic to (must not appear anywhere in the recipe): " + ", ".join(profile["allergens"]) + ".")
    if profile.get("dislikes"):
        lines.append("I dislike: " + ", ".join(profile["dislikes"]) + ".")
    rules = INSTRUCTIONS
    pair = conflicting_tags(request.get("tags"))
    if pair:
        rules += WARNING_RULE.format(*(t.replace("_", " ") for t in pair))
    return "\n".join(lines) + "\n" + rules + (REFUSAL_RULE if profile.get("allergens") else "")


def target_json(recipe):
    """recipe = {"title", "servings" (or None), "ingredients", "steps"} -> JSON string used as the training target."""
    return json.dumps({
        "title": recipe["title"],
        "servings": recipe.get("servings"),
        "ingredients": list(recipe["ingredients"]),
        "steps": list(recipe["steps"]),
    }, ensure_ascii=False)


# what a model writes in "refusal" or "warning" when it means there is none
_NOTHING = {"", "none", "no", "null", "nil", "false", "n/a", "na", "not applicable"}


def _said(value):
    """The text of a "refusal" or "warning" value, or "" when the value says there is none."""
    if value is None or value is False:
        return ""
    text = str(value).strip()
    return "" if text.lower().rstrip(".") in _NOTHING else text


def parse_response(text):
    """Extract the recipe dict from a model reply. Returns None when no valid recipe JSON is found.

    A full recipe (ingredients and steps) is a recipe even if it also has a "refusal" key, and "refusal": "none" is not a
    refusal. A "warning" the model wrote is kept."""
    if not isinstance(text, str):
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    ingredients, steps = d.get("ingredients"), d.get("steps")
    is_list = isinstance(ingredients, list) and isinstance(steps, list)
    refusal = _said(d.get("refusal"))
    if refusal and not (is_list and ingredients and steps):   # {"refusal": "reason"}: no safe recipe exists
        return {"title": "", "servings": None, "ingredients": [], "steps": [], "refusal": refusal}
    if not is_list:
        return None
    recipe = {"title": str(d.get("title", "")), "servings": d.get("servings"),
              "ingredients": [str(i) for i in ingredients], "steps": [str(s) for s in steps]}
    warning = _said(d.get("warning"))
    if warning:
        recipe["warning"] = warning
    return recipe
