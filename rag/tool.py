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
    When there are allergens, only recipes whose allergen_status is "verified" come back (section 3.3).
  - Profile dislikes, and every other word in `exclude`, remove recipes whose ingredient lines or steps mention them.
    Diet tags in `tags` (vegetarian, vegan, dairy_free, gluten_free) keep only recipes that have them. Only if that
    leaves fewer than k recipes are the remaining slots filled without them; the dislikes those extra recipes contain
    and the diet tags they lack are listed in `relaxed`, so the agent knows to swap or warn.
  - The other `tags` (high_protein, high_carb, low_carb, keto, low_calorie, spicy) lift recipes that have them up the
    ranking without removing any. An unknown tag raises UnknownTag.
  - Recipes in `shown_ids` never come back. During evaluation (environment variable NIBBLE_EVAL_MODE=1 on the
    server) the 1,200 golden-set recipes never come back either.
"""
import os

from pydantic import BaseModel

from .common import get_client, settings
from .search import (ALLERGENS, UnfilterableAllergen, allergen_key, index_allergen_coverage, index_status_count,
                     mentions, normalize_allergens, normalize_tags, search)

MAX_K = 10
EVAL_MODE_ENV = "NIBBLE_EVAL_MODE"


class Recipe(BaseModel):
    recipe_id: str                              # "r13345", stable across re-indexing
    title: str
    score: float                                # cosine similarity to the query (plus tag boosts), higher is closer
    ingredients: list[str]                      # lines with amounts
    steps: list[str]
    servings: float | None = None
    nutrition_basis: str                        # "label ...", "computed, no servings", "none"
    nutrition_per_serving: dict | None = None   # kcal, protein_g, carb_g, fat_g
    nutrition_totals: dict | None = None        # same keys, whole recipe
    tags: list[str] = []                        # rule-based tags (high_protein, vegan, spicy, ...)
    allergens: list[str] = []                   # dataset names: milk, egg, peanut, ...
    allergen_status: str = "unverified"         # "verified": the ingredient list could be vouched for
    source: str                                 # "kaggle" or "xiaoxl"
    category: str | None = None
    url: str | None = None                      # allrecipes.com link for xiaoxl recipes; Kaggle recipes have none


class SearchResult(BaseModel):
    recipes: list[Recipe]                       # best first; fewer than k only if the hard filters leave fewer
    relaxed: list[str] = []                     # dislikes and diet tags not met by recipes added because too few were left
    not_filtered: list[str] = []                # always empty: unfilterable allergens raise instead (option A)


def eval_mode():
    """True when the server runs for evaluation (NIBBLE_EVAL_MODE=1): the golden-set recipes are then left out."""
    return os.environ.get(EVAL_MODE_ENV, "").strip().lower() in ("1", "true", "yes")


def _recipe(hit):
    return Recipe(**{k: hit[k] for k in Recipe.model_fields if hit.get(k) is not None})


def _dedupe(words):
    return list(dict.fromkeys(w.strip().lower() for w in words if w and w.strip()))


def search_recipes(query, profile_id=None, exclude=(), shown_ids=(), k=5, tags=(), *,
                   client=None, collection=None, get_profile=None, exclude_eval_set=None, mode="dense",
                   chunking="recipe", as_document=False):
    """Top-k recipes for `query`, filtered by the profile, `exclude` and `tags`. See the module docstring for the rules.

    `mode` and `chunking` pick the retriever and chunk collection (experiments R1 and R3), and `as_document` embeds the
    query as a recipe (HyDE, experiment R4; see rag/experiments.py); the MCP server always uses the defaults. Boost tags
    need the defaults (see rag.search.search).

    Raises KeyError for an unknown profile_id, ValueError for an empty query or k outside 1..10, UnknownTag for an
    unknown tag, UnknownAllergen for a profile allergen that isn't an allergen at all, and UnfilterableAllergen for one
    the index can't filter yet."""
    if not query or not query.strip():
        raise ValueError("query is empty")
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}, got {k}")
    diet, boost = normalize_tags(tags)   # raises on an unknown tag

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
        # Without allergen_status every recipe would fail the verified-only filter and the search would come back
        # empty, which looks like "no safe recipe exists".
        if index_status_count(client, collection) < total:
            raise UnfilterableAllergen(
                "the index has no allergen_status for some recipes yet; run: python -m rag.build_index --refresh")

    hard = dict(exclude_allergens=allergens, client=client, collection=collection, mode=mode, chunking=chunking,
                as_document=as_document,
                exclude_eval_set=eval_mode() if exclude_eval_set is None else exclude_eval_set)
    hits = search(query, k, exclude_recipe_ids=list(shown_ids), dislikes=dislikes, tags=diet + boost, **hard)
    relaxed = []
    if len(hits) < k and (dislikes or diet):
        seen = list(shown_ids) + [h["recipe_id"] for h in hits]
        extra = search(query, k - len(hits), exclude_recipe_ids=seen, tags=boost, **hard)
        relaxed = ([d for d in dislikes if any(mentions(h.get("words", []), d) for h in extra)]
                   + [t for t in diet if any(t not in h.get("tags", []) for h in extra)])
        hits += extra
    return SearchResult(recipes=[_recipe(h) for h in hits], relaxed=relaxed)
