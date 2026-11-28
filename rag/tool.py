"""The search_recipes tool: top-k real recipes for a query, safe for the user's allergens.

The MCP server (mcp_server/server.py) exposes this as the `search_recipes` tool; the logic lives here.

    from rag.tool import search_recipes
    result = search_recipes("slow cooker spicy chicken", profile_id="demo", k=3)
    result.recipes[0].title, result.relaxed

Rules (agreed schema: docs/MILESTONE2.md section 4):
  - Profile allergens, and words in `exclude` that are tagged allergens ("dairy" -> milk), are hard filters and are
    never relaxed. The tagged allergens are whatever data/allergen_map.json lists (today all 14 EU families plus
    shellfish and wheat). A profile allergen that can't be filtered (the map doesn't tag it, or the index hasn't been
    refreshed for it yet) raises UnfilterableAllergen instead of returning recipes that might contain it.
  - Profile dislikes, and every other word in `exclude`, remove recipes whose ingredient lines or steps mention them.
    Only if that leaves fewer than k recipes are the remaining slots filled without them; the dislikes those extra
    recipes contain are listed in `relaxed`, so the agent knows to swap them out.
  - Recipes in `shown_ids` never come back. During evaluation (environment variable NIBBLE_EVAL_MODE=1 on the
    server) the 1,200 golden-set recipes never come back either.
"""
import os

from pydantic import BaseModel

from .common import get_client, settings
from .search import (ALLERGENS, UnfilterableAllergen, allergen_key, index_allergen_coverage, mentions,
                     normalize_allergens, search)

MAX_K = 10
EVAL_MODE_ENV = "NIBBLE_EVAL_MODE"


class Recipe(BaseModel):
    recipe_id: str                              # "r13345", stable across re-indexing
    title: str
    score: float                                # cosine similarity to the query, higher is closer
    ingredients: list[str]                      # lines with amounts
    steps: list[str]
    servings: float | None = None
    nutrition_basis: str                        # "label ...", "computed, no servings", "none"
    nutrition_per_serving: dict | None = None   # kcal, protein_g, carb_g, fat_g
    nutrition_totals: dict | None = None        # same keys, whole recipe
    tags: list[str] = []                        # mood tags (high_protein, spicy, ...)
    allergens: list[str] = []                   # dataset names: milk, egg, peanut, ...
    source: str                                 # "kaggle" or "xiaoxl"
    category: str | None = None
    url: str | None = None                      # the pool has no source links yet


class SearchResult(BaseModel):
    recipes: list[Recipe]                       # best first; fewer than k only if the hard filters leave fewer
    relaxed: list[str] = []                     # dislikes contained in recipes added because too few were left
    not_filtered: list[str] = []                # always empty: unfilterable allergens raise instead (option A)


def eval_mode():
    """True when the server runs for evaluation (NIBBLE_EVAL_MODE=1): the golden-set recipes are then left out."""
    return os.environ.get(EVAL_MODE_ENV, "").strip().lower() in ("1", "true", "yes")


def _recipe(hit):
    return Recipe(**{k: hit.get(k) for k in Recipe.model_fields if k != "url"})


def _dedupe(words):
    return list(dict.fromkeys(w.strip().lower() for w in words if w and w.strip()))


def search_recipes(query, profile_id=None, exclude=(), shown_ids=(), k=5, *,
                   client=None, collection=None, get_profile=None, exclude_eval_set=None):
    """Top-k recipes for `query`, filtered by the profile and `exclude`. See the module docstring for the rules.

    Raises KeyError for an unknown profile_id, ValueError for an empty query or k outside 1..10, UnknownAllergen for
    a profile allergen that isn't an allergen at all, and UnfilterableAllergen for one the index can't filter yet."""
    if not query or not query.strip():
        raise ValueError("query is empty")
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}, got {k}")

    allergen_words, dislikes = [], []
    if profile_id:
        if get_profile is None:
            from backend.profiles import load_profile as get_profile
        profile = get_profile(profile_id)
        allergen_words += profile.allergens
        dislikes += profile.dislikes
    # A craving's "no dairy" is an allergen filter; "no mushrooms" (not an allergen) is a dislike.
    for w in exclude:
        (allergen_words if allergen_key(w) in ALLERGENS else dislikes).append(w)
    allergens = normalize_allergens(allergen_words)   # raises rather than drop an allergen
    dislikes = _dedupe(dislikes)

    client = client or get_client()
    collection = collection or settings()["collection"]
    if allergens:
        # The allergen map can know an allergen before the index was re-tagged for it: refuse until it is.
        coverage, total = index_allergen_coverage(client, collection)
        behind = [a for a in allergens if coverage.get(a, 0) < total]
        if behind:
            raise UnfilterableAllergen(
                f"the index isn't tagged for {', '.join(behind)} yet; run: python -m rag.build_index --refresh")

    hard = dict(exclude_allergens=allergens, client=client, collection=collection,
                exclude_eval_set=eval_mode() if exclude_eval_set is None else exclude_eval_set)
    hits = search(query, k, exclude_recipe_ids=list(shown_ids), dislikes=dislikes, **hard)
    relaxed = []
    if len(hits) < k and dislikes:
        seen = list(shown_ids) + [h["recipe_id"] for h in hits]
        extra = search(query, k - len(hits), exclude_recipe_ids=seen, **hard)
        relaxed = [d for d in dislikes if any(mentions(h.get("words", []), d) for h in extra)]
        hits += extra
    return SearchResult(recipes=[_recipe(h) for h in hits], relaxed=relaxed)
