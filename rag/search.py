"""Search the recipe index: dense similarity search with hard filters (allergens, recipes already shown, test set).

From code (this is what the MCP search_recipes tool will call):
    from rag.search import search
    hits = search("spicy chicken dinner", exclude_allergens=["milk"], k=5)

From the command line (project root, Qdrant running):
    python -m rag.search "spicy chicken dinner" --no milk peanut -k 5
    python -m rag.search --check        # allergen filter test over every recipe in the index, then sample queries
"""
import argparse
import re
import sys

from qdrant_client import models

from .common import DENSE, get_client, get_model, point_id, settings
from .load import ALLERGEN_NAMES

# bge-small-en-v1.5 recommends this prefix for short queries against longer passages (recipes get no prefix).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# The allergens the data can be tagged with: read from data/allergen_map.json, so a new allergen added there needs
# no code change here.
ALLERGENS = ALLERGEN_NAMES
# The 14 EU allergen families (Regulation 1169/2011, Annex II) in our naming, plus "shellfish" (crustaceans or
# molluscs) and "wheat" (part of gluten), which the map also tags. allergen_map.json covers all of them today; one
# it ever drops (or an index not yet refreshed for it) can't be filtered, and search refuses it.
EU_ALLERGENS = ("gluten", "crustaceans", "egg", "fish", "peanut", "soy", "milk", "tree_nut", "celery", "mustard",
                "sesame", "sulphites", "lupin", "molluscs", "shellfish", "wheat")
ALIASES = {
    "dairy": "milk", "lactose": "milk", "eggs": "egg", "seafood": "shellfish", "crustacean": "crustaceans",
    "mollusc": "molluscs", "mollusk": "molluscs", "mollusks": "molluscs", "nut": "tree_nut", "nuts": "tree_nut",
    "tree nut": "tree_nut", "tree nuts": "tree_nut", "peanuts": "peanut", "soya": "soy", "soybean": "soy",
    "soybeans": "soy", "sesame seeds": "sesame", "cereals containing gluten": "gluten", "sulphite": "sulphites",
    "sulfite": "sulphites", "sulfites": "sulphites", "sulphur dioxide": "sulphites", "sulfur dioxide": "sulphites",
    "lupine": "lupin", "lupins": "lupin", "celeriac": "celery",
}


class UnknownAllergen(ValueError):
    """A word that is not an allergen at all (probably a typo, or a dislike)."""


class UnfilterableAllergen(ValueError):
    """A real EU allergen that the data or the index isn't tagged with yet, so it can't be filtered out.
    Search refuses rather than return recipes that might contain it."""


def allergen_key(name):
    """'Dairy' -> 'milk', 'tree nuts' -> 'tree_nut'; anything else -> its lowercased, underscored form."""
    key = name.strip().lower().replace("-", " ")
    return ALIASES.get(key, key.replace(" ", "_"))


def is_allergen_word(name):
    """True if a word names an allergen (tagged in the data or not); False means it's an ordinary ingredient."""
    return allergen_key(name) in ALLERGENS or allergen_key(name) in EU_ALLERGENS


def normalize_allergens(names):
    """User words -> the dataset's allergen names ('Dairy' -> 'milk'). Nothing is ever silently dropped, because a
    dropped allergen would let it through: an EU allergen the data isn't tagged with raises UnfilterableAllergen,
    any other unknown word raises UnknownAllergen."""
    out, unfilterable = [], []
    for n in names:
        key = allergen_key(n)
        if key in ALLERGENS:
            out.append(key)
        elif key in EU_ALLERGENS:
            unfilterable.append(key)
        else:
            raise UnknownAllergen(f"unknown allergen {n!r}; known: {', '.join(ALLERGENS)}")
    if unfilterable:
        raise UnfilterableAllergen(
            f"can't filter {', '.join(sorted(set(unfilterable)))} yet: data/allergen_map.json has no keywords for "
            f"it, so recipes aren't tagged with it. Tagged allergens: {', '.join(ALLERGENS)}")
    return sorted(set(out))


def word_forms(word):
    """'mushrooms' -> {'mushrooms', 'mushroom', ...}; 'cherry' -> {'cherry', 'cherries', ...}: the singular and
    plural forms a recipe might use. Used instead of a stemmer so every Qdrant mode matches the same recipes."""
    w = word.strip().lower()
    if not w:
        return set()
    forms = {w, w + "s", w + "es"}
    if w.endswith("ies"):
        forms.add(w[:-3] + "y")
    if w.endswith("y"):
        forms.add(w[:-1] + "ies")
    if w.endswith("es"):
        forms.add(w[:-2])
    if w.endswith("s"):
        forms.add(w[:-1])
    return {f for f in forms if f}


def dislike_words(dislike):
    """'Green peppers' -> [{'green', 'greens', ...}, {'peppers', 'pepper', ...}]: one set of forms per word."""
    return [word_forms(w) for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", dislike.lower())]


def mentions(words, dislike):
    """Does a recipe with these words (its `words` payload) mention a dislike? All of a phrase's words must appear."""
    parts = dislike_words(dislike)
    return bool(parts) and all(forms & set(words) for forms in parts)


def dislike_conditions(dislikes):
    """must_not conditions: recipes whose ingredient lines or steps contain a dislike (every word of it, in any
    singular/plural form). Over-removes a little ("mushroom" also removes "cream of mushroom soup"), which is the
    safe direction for a dislike."""
    conds = []
    for d in dislikes:
        parts = [models.FieldCondition(key="words", match=models.MatchAny(any=sorted(forms)))
                 for forms in dislike_words(d)]
        if len(parts) == 1:
            conds.append(parts[0])
        elif parts:
            conds.append(models.Filter(must=parts))
    return conds


def build_filter(exclude_allergens=(), exclude_recipe_ids=(), exclude_eval_set=False, dislikes=()):
    """Filters applied inside the vector search. Allergens, shown recipes and the test set are hard and never
    relaxed; dislikes are relaxed by the caller when too few recipes are left (see rag.tool)."""
    must, must_not = [], []
    allergens = normalize_allergens(exclude_allergens)
    if allergens:
        must_not.append(models.FieldCondition(key="allergens", match=models.MatchAny(any=allergens)))
        must.append(models.FieldCondition(key="allergens_known", match=models.MatchValue(value=True)))
        # Each recipe must have been checked for every excluded allergen, so a recipe tagged before an allergen was
        # added to allergen_map.json can't pass as safe.
        must += [models.FieldCondition(key="allergens_checked", match=models.MatchValue(value=a)) for a in allergens]
    if exclude_recipe_ids:
        must_not.append(models.HasIdCondition(has_id=[point_id(i) for i in exclude_recipe_ids]))
    if exclude_eval_set:
        must_not.append(models.FieldCondition(key="eval_holdout", match=models.MatchValue(value=True)))
    must_not += dislike_conditions(dislikes)
    if not (must or must_not):
        return None
    return models.Filter(must=must or None, must_not=must_not or None)


def search(query, k=5, exclude_allergens=(), exclude_recipe_ids=(), exclude_eval_set=False, dislikes=(),
           client=None, collection=None):
    """Top-k recipes for a free-text query. Returns dicts: score plus the stored recipe payload."""
    client = client or get_client()
    collection = collection or settings()["collection"]
    vector = next(iter(get_model().embed([QUERY_PREFIX + query]))).tolist()
    res = client.query_points(
        collection_name=collection, query=vector, using=DENSE, limit=k, with_payload=True,
        query_filter=build_filter(exclude_allergens, exclude_recipe_ids, exclude_eval_set, dislikes))
    return [{"score": p.score, **p.payload} for p in res.points]


def index_allergen_coverage(client=None, collection=None):
    """{allergen: number of recipes checked for it} and the recipe count, read from the index itself."""
    client = client or get_client()
    collection = collection or settings()["collection"]
    total = client.count(collection, exact=True).count
    hits = client.facet(collection, key="allergens_checked", limit=100, exact=True).hits
    return {h.value: h.count for h in hits}, total


# Queries that naturally pull up recipes with each allergen, so the filter has something to remove.
CHECK_QUERIES = {
    "milk": ["creamy cheese pasta", "butter cake"],
    "egg": ["fluffy omelette", "chocolate chip cookies"],
    "fish": ["baked salmon fillet", "tuna salad"],
    "shellfish": ["garlic shrimp pasta", "steamed mussels"],
    "crustaceans": ["crab cakes", "shrimp scampi"],
    "molluscs": ["fried calamari", "clam chowder"],
    "tree_nut": ["walnut brownies", "almond biscotti"],
    "peanut": ["peanut butter cookies", "thai peanut noodles"],
    "soy": ["stir fry with soy sauce", "tofu curry"],
    "sesame": ["sesame noodles", "hummus with tahini"],
    "wheat": ["homemade bread", "spaghetti bolognese"],
    "gluten": ["beer battered fish", "flour tortillas"],
    "celery": ["chicken noodle soup", "waldorf salad"],
    "mustard": ["honey mustard chicken", "potato salad"],
    "lupin": ["lupini bean snack", "gluten free bread"],
    "sulphites": ["beef in red wine", "chicken marsala"],
}


def check_allergen_filter(k=20, client=None, collection=None):
    """For each allergen, search without and with the filter. 'leaks' must be 0 everywhere. Returns True if it passes."""
    print(f"{'allergen':<11} {'query':<26} {'unfiltered hits with it':>24} {'filtered leaks':>15}")
    ok = True
    for allergen, queries in CHECK_QUERIES.items():
        for q in queries:
            plain = search(q, k=k, client=client, collection=collection)
            safe = search(q, k=k, exclude_allergens=[allergen], client=client, collection=collection)
            with_it = sum(allergen in h["allergens"] for h in plain)
            leaks = sum(allergen in h["allergens"] for h in safe)
            ok &= leaks == 0
            print(f"{allergen:<11} {q:<26} {with_it:>21}/{len(plain):<2} {leaks:>15}{'' if leaks == 0 else '  <-- LEAK'}")
    print("PASS: no excluded allergen came back" if ok else "FAIL: an excluded allergen came back")
    return ok


# Typical multi-allergen profiles, checked on top of every single allergen.
CHECK_COMBOS = (("milk", "egg"), ("milk", "egg", "peanut", "tree_nut"), ("gluten", "milk"), ("fish", "shellfish", "sesame", "soy"),
                ("crustaceans", "molluscs"), ("celery", "mustard", "sulphites"))


def _scroll_ids(client, collection, flt=None):
    """IDs of every point that passes a filter (the whole collection, not just a top k)."""
    ids, offset = set(), None
    while True:
        points, offset = client.scroll(collection, scroll_filter=flt, limit=2000, offset=offset,
                                       with_payload=False, with_vectors=False)
        ids.update(str(p.id) for p in points)
        if offset is None:
            return ids


def check_allergen_filter_exhaustive(client=None, collection=None, combos=CHECK_COMBOS):
    """Proof over the whole index, not a sample of top-k results. Two checks:
      1. Every point's stored allergens equal the allergens recomputed from its own stored ingredients and steps
         (and its stored tags equal the tags the current rules give).
      2. For each allergen (and each combo), the set of points that pass the filter is exactly the set of
         recipes whose recomputed allergens do not include it: no leaks, and nothing safe wrongly removed.
    Returns True if both pass."""
    from recipe_eval import allergens as A
    from .load import recipe_tags
    client = client or get_client()
    collection = collection or settings()["collection"]

    truth, rid, wrong, stale_tags, offset = {}, {}, [], [], None
    while True:
        points, offset = client.scroll(collection, limit=1000, offset=offset, with_vectors=False,
                                       with_payload=["recipe_id", "ingredients", "steps", "allergens", "allergens_known",
                                                     "allergens_checked", "tags", "nutrition_basis",
                                                     "nutrition_per_serving", "nutrition_totals"])
        for p in points:
            pid, q = str(p.id), p.payload
            computed = A.recipe_allergens(q["ingredients"], q["steps"])["allergens"]
            truth[pid], rid[pid] = set(computed), q["recipe_id"]
            if (sorted(q["allergens"]) != computed or not q.get("allergens_known")
                    or sorted(q.get("allergens_checked") or []) != sorted(ALLERGENS)):
                wrong.append(q["recipe_id"])
            if q.get("tags") != recipe_tags(q["ingredients"], q["steps"], q["nutrition_basis"],
                                            q.get("nutrition_per_serving"), q.get("nutrition_totals")):
                stale_tags.append(q["recipe_id"])
        if offset is None:
            break
    n = len(truth)
    print(f"1. stored allergens vs recomputed from each recipe's own text, checked for all {len(ALLERGENS)}: "
          f"{n - len(wrong)}/{n} agree"
          + (f"  <-- WRONG: {', '.join(wrong[:5])}" if wrong else ""))
    print(f"   stored tags vs the current tag rules: {n - len(stale_tags)}/{n} agree"
          + (f"  <-- STALE (run --refresh): {', '.join(stale_tags[:5])}" if stale_tags else ""))

    print(f"2. {'excluded':<36} {'pass filter':>12} {'expected':>9} {'leaks':>6} {'wrongly removed':>16}")
    ok = not wrong and not stale_tags
    for group in [(a,) for a in ALLERGENS] + list(combos):
        got = _scroll_ids(client, collection, build_filter(exclude_allergens=group))
        expected = {pid for pid, al in truth.items() if not al & set(group)}
        leaks, removed = got - expected, expected - got
        ok &= not leaks and not removed
        flag = "" if not (leaks or removed) else f"  <-- e.g. {', '.join(rid[p] for p in list(leaks or removed)[:3])}"
        print(f"   {', '.join(group):<36} {len(got):>12} {len(expected):>9} {len(leaks):>6} {len(removed):>16}{flag}")
    print(f"PASS: the filter is exact on all {n} recipes" if ok else "FAIL: see the rows marked above")
    return ok


def _print_hits(hits):
    for i, h in enumerate(hits, 1):
        print(f"{i}. {h['title']}  [{h['recipe_id']}, {h['source']}, score {h['score']:.3f}]")
        print(f"   allergens: {', '.join(h['allergens']) or 'none'}   tags: {', '.join(h['tags']) or 'none'}")
        print(f"   ingredients: {', '.join(h['ingredient_names'][:10])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--no", nargs="+", default=[], metavar="ALLERGEN", help="allergens to exclude, e.g. --no milk peanut")
    ap.add_argument("--exclude-eval", action="store_true", help="leave out the 1,200 test-set recipes")
    ap.add_argument("--check", action="store_true", help="run the allergen filter tests (whole index, then sample queries)")
    args = ap.parse_args()
    if args.check:
        exact = check_allergen_filter_exhaustive()
        print()
        sample = check_allergen_filter()
        sys.exit(0 if exact and sample else 1)
    if not args.query:
        ap.error("give a query, or --check")
    _print_hits(search(args.query, k=args.k, exclude_allergens=args.no, exclude_eval_set=args.exclude_eval))


if __name__ == "__main__":
    main()
