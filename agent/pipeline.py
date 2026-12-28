"""Nibble's fixed pipeline (docs/MILESTONE2.md section 0): the model rewrites and adapts; code searches and checks.

    from agent.pipeline import run
    result = run({"ingredients": ["chicken", "rice"], "tags": ["spicy"], "craving": None},
                 {"allergens": ["milk"], "dislikes": ["mushrooms"]})      # or a saved profile's id, e.g. "demo"

Steps: get_profile (for a profile id) -> query rewrite (SLM) -> search_recipes (Qdrant, hard allergen filter)
-> adapt the best recipe (SLM, JSON) -> check_allergens and check_safety -> on a failed check, the next retrieved
recipe, at most MAX_ATTEMPTS times -> otherwise a refusal with the reason.

Tools are called through the MCP server (agent/tools.py -> mcp_server/server.py); the model is called through Ollama.

run() returns:
    {"status": "recipe" | "refusal",
     "recipe": {"title", "servings", "ingredients", "steps"} or None,
     "source_recipe_id": the retrieved recipe it was adapted from, or None,
     "warnings": [{"source", "rule", "item", "message"}],   message is shown to the user
     "reason": why there is no recipe, or None,
     "attempts": number of recipes tried,
     "seconds": total time,
     "trace": [{"step", "seconds", ...}]}           every step, for debugging and for training data

During evaluation set NIBBLE_EVAL_MODE=1 so the golden-set recipes are never retrieved.
"""
import json
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from agent.llm import chat
from agent.servings import scale_ingredient
from agent.tools import ToolError, call
from rag.rewrite import messages as rewrite_messages, parse_rewrite, request_text
from recipe_eval.prompt import parse_response

MAX_ATTEMPTS = 2
K = 5
ADAPT_TRIES = 2   # model calls per recipe when the answer is not usable JSON
# JSON mode makes Ollama emit syntactically valid JSON; the low temperature keeps the adaptation close to the source.
ADAPT_OPTIONS = {"temperature": 0.3, "response_format": {"type": "json_object"}, "max_tokens": 1500}
SAFETY_DIR = Path(__file__).resolve().parent.parent / "safety"


def _cooking_temps():
    """rule id -> (short English name, minimum core temperature in °C) from safety/cooking_rules.json."""
    rules = json.loads((SAFETY_DIR / "cooking_rules.json").read_text(encoding="utf-8"))["cooking_rules"]
    return {r["id"]: (r["category_en"].split(" (")[0].split(" - ")[0].lower(),
                      r["strictest_conservative_rule"].get("min_temp_c")) for r in rules}


COOKING_TEMPS = _cooking_temps()


ADAPT_PROMPT = """You adapt a real recipe to a user's request. Answer with one JSON object and nothing else:
{"title": "...", "servings": number, "ingredients": ["2 cups flour", ...], "steps": ["...", ...]}
- Start from the recipe below; keep its method and amounts unless the request needs a change.
- Use the user's available ingredients where they fit; you may keep other ingredients the recipe needs.
- Never add an ingredient the user is allergic to or dislikes.
- Every ingredient a step uses must be in "ingredients"; remove steps and garnishes you have no ingredient for.
- Each list item is one plain ingredient or one step: no notes, options or substitutions in brackets.
- Keep the recipe's amounts and its "servings" number; the app scales them to the user's servings afterwards.
- For meat, poultry, fish and eggs, say in the steps when they are done, with the safe internal temperature
  (e.g. "until the chicken reaches 75 °C inside").
- Never include a "refusal" key; the recipe is already known to be safe to adapt."""


def _adapt_messages(request, profile, recipe):
    source = {"title": recipe.title, "servings": recipe.servings, "ingredients": recipe.ingredients,
              "steps": recipe.steps}
    user = [request_text(request)]
    if profile.get("allergens"):
        user.append("Allergic to: " + ", ".join(profile["allergens"]))
    if profile.get("dislikes"):
        user.append("Dislikes: " + ", ".join(profile["dislikes"]))
    if profile.get("likes"):
        user.append("Likes (use where they fit, never required): " + ", ".join(profile["likes"]))
    user.append("Recipe:\n" + json.dumps(source, ensure_ascii=False))
    return [{"role": "system", "content": ADAPT_PROMPT}, {"role": "user", "content": "\n".join(user)}]


def _scale(recipe, source, want):
    """Scale the amounts from the source recipe's servings to the requested ones, in place."""
    try:
        has = Fraction(str(source.servings)).limit_denominator(8) if source.servings else None
    except (ValueError, ZeroDivisionError):
        has = None
    if not want or not has or has <= 0 or has == want:
        return
    recipe["ingredients"] = [scale_ingredient(i, Fraction(want) / has) for i in recipe["ingredients"]]
    recipe["servings"] = want


def _checks(recipe, profile):
    """(ok, warnings, reason). Allergens: BLOCK or UNKNOWN rejects (section 6: unknown counts as unsafe).
    Food safety: BLOCK rejects; cooking-temperature findings become warnings with an English message. Unlisted
    ingredients (allowlist_guardrail) are not shown: almost every recipe has some until check_safety improves (#48)."""
    warnings = []
    found = call("check_allergens", {"ingredients": recipe["ingredients"],
                                     "profile_allergens": profile.get("allergens") or [], "steps": recipe["steps"]})
    status, items = found["status"], found["items"]
    if status in ("BLOCK", "UNKNOWN") and profile.get("allergens"):
        return False, warnings, f"allergen check {status}: {', '.join(map(str, items)) or 'unreadable ingredients'}"
    if status == "WARN":
        warnings += [{"source": "allergens", "rule": "may_contain", "item": str(i),
                      "message": f"May contain traces of {i}."} for i in items]
    report = call("check_safety", {"recipe": {"title": recipe["title"], "ingredients": recipe["ingredients"],
                                              "steps": recipe["steps"]}})
    if report["status"] == "BLOCK":
        blocked = [f["item_matched"] for f in report["findings"] if f["decision"] == "BLOCK"]
        return False, warnings, f"food safety check BLOCK: {', '.join(blocked)}"
    for f in report["findings"]:
        if f["decision"] in ("WARN", "UNKNOWN") and f["category"] == "thermal_processing" and f["rule_id"] in COOKING_TEMPS:
            name, temp = COOKING_TEMPS[f["rule_id"]]
            if temp:
                warnings.append({"source": "safety", "rule": f["rule_id"], "item": name,
                                 "message": f"Cook the {name} to at least {temp:g} °C in the thickest part."})
    return True, warnings, None


def run(request, profile, model=None, shown_ids=()):
    start, trace = time.perf_counter(), []

    def refuse(reason, attempts=0):
        return {"status": "refusal", "recipe": None, "source_recipe_id": None, "warnings": [], "reason": reason,
                "attempts": attempts, "seconds": round(time.perf_counter() - start, 2), "trace": trace}

    # 1. The profile: a saved one by id, or the allergens and dislikes passed in.
    if isinstance(profile, str):
        t = time.perf_counter()
        try:
            profile = call("get_profile", {"profile_id": profile})
        except ToolError as e:
            trace.append({"step": "get_profile", "seconds": round(time.perf_counter() - t, 2), "error": str(e)})
            return refuse("I can't find this profile, so I can't check your allergens.")
        trace.append({"step": "get_profile", "seconds": round(time.perf_counter() - t, 2), "profile_id": profile["id"]})

    # 2. Query rewrite; if the model's answer is unusable, search with the request as written.
    text, secs = chat(rewrite_messages(request, "rewrite"), model=model)
    rewrite = parse_rewrite(text) or {"query": request_text(request).replace("\n", ". "), "exclude": [], "tags": []}
    trace.append({"step": "rewrite", "seconds": round(secs, 2), "output": rewrite, "raw": text})

    # 3. Retrieval with the hard filters.
    t = time.perf_counter()
    try:
        found = call("search_recipes", {"query": rewrite["query"], "exclude": rewrite["exclude"],
                                        "shown_ids": list(shown_ids), "k": K, "tags": rewrite["tags"],
                                        "allergens": list(profile.get("allergens") or []),
                                        "dislikes": list(profile.get("dislikes") or [])})
    except ToolError as e:   # unknown or unfilterable allergen, unknown tag: never guess
        trace.append({"step": "search", "seconds": round(time.perf_counter() - t, 2), "error": str(e)})
        return refuse(f"I can't check this request safely: {str(e).split(': ', 1)[-1]}")
    recipes, relaxed = [SimpleNamespace(**r) for r in found["recipes"]], found.get("relaxed") or []
    trace.append({"step": "search", "seconds": round(time.perf_counter() - t, 2),
                  "recipe_ids": [r.recipe_id for r in recipes], "relaxed": relaxed})
    if not recipes:
        return refuse("No recipe in the collection is safe for this profile and request.")

    # 4-5. Adapt the best recipe, check it; on a failed check, try the next one.
    reasons = []
    for attempt, source in enumerate(recipes[:MAX_ATTEMPTS], 1):
        msgs = _adapt_messages(request, profile, source)
        recipe, raws, secs = None, [], 0.0
        for _ in range(ADAPT_TRIES):   # a fresh call, not "reply again": the model reads that as a complaint
            text, more = chat(msgs, model=model, **ADAPT_OPTIONS)
            secs += more
            raws.append(text)
            recipe = parse_response(text)
            if recipe is not None and not recipe.get("refusal"):
                break
        step = {"step": "adapt", "attempt": attempt, "source_recipe_id": source.recipe_id,
                "seconds": round(secs, 2), "tries": len(raws), "raw": raws[-1], "raws": raws,
                "messages": msgs}   # the exact prompt, so passing answers can become training examples
        trace.append(step)
        if recipe is None or recipe.get("refusal"):
            reasons.append("the model did not return a usable recipe")
            continue
        _scale(recipe, source, request.get("servings"))
        t = time.perf_counter()
        ok, warnings, reason = _checks(recipe, profile)
        trace.append({"step": "checks", "attempt": attempt, "seconds": round(time.perf_counter() - t, 3),
                      "ok": ok, "reason": reason, "warnings": warnings})
        if ok:
            warnings += [{"source": "search", "rule": "relaxed", "item": r,
                          "message": f"No recipe matched every preference; this one ignores: {r}."} for r in relaxed]
            return {"status": "recipe", "recipe": recipe, "source_recipe_id": source.recipe_id, "warnings": warnings,
                    "reason": None, "attempts": attempt, "seconds": round(time.perf_counter() - start, 2),
                    "trace": trace}
        reasons.append(reason)
    return refuse("No safe recipe after checking: " + "; ".join(reasons), attempts=min(MAX_ATTEMPTS, len(recipes)))


if __name__ == "__main__":
    import sys
    result = run({"ingredients": ["chicken breast", "rice", "garlic"], "tags": ["spicy"], "craving": None},
                 {"allergens": ["milk"], "dislikes": ["mushrooms"]}, model=sys.argv[1] if len(sys.argv) > 1 else None)
    print(json.dumps({k: v for k, v in result.items() if k != "trace"}, indent=2, ensure_ascii=False))
    print("steps:", [(s["step"], s["seconds"]) for s in result["trace"]])
