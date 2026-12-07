"""Search the recipe index: dense similarity search with hard filters (allergens, recipes already shown, test set).

From code (this is what the MCP search_recipes tool will call):
    from rag.search import search
    hits = search("spicy chicken dinner", exclude_allergens=["milk"], k=5)

From the command line (project root, Qdrant running):
    python -m rag.search "spicy chicken dinner" --no milk peanut -k 5
    python -m rag.search "chicken rice spinach" --mode hybrid       # dense, bm25 or hybrid (experiment R3)
    python -m rag.search --check        # allergen filter test over every recipe in the index, then sample queries
"""
import argparse
import re
import sys

from qdrant_client import models
from qdrant_client.http.exceptions import UnexpectedResponse

from .common import DENSE, SPARSE, get_client, get_model, get_sparse_model, settings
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


# Rule-based tags (recipe_eval/labels.py). Diet tags are what a recipe must be, so they filter; the others describe
# what it is like, so they only lift matching recipes up the ranking.
DIET_TAGS = ("vegetarian", "vegan", "dairy_free", "gluten_free")
BOOST_TAGS = ("high_protein", "high_carb", "low_carb", "keto", "low_calorie", "spicy")
TAG_BOOST = 0.05      # added to the cosine score per requested boost tag a recipe has (scores mostly lie in 0.6-0.9)
BOOST_POOL = 50       # how many filtered candidates are rescored when boost tags are given

MODES = ("dense", "bm25", "hybrid")   # retrievers compared in experiment R3
HYBRID_POOL = 50      # candidates taken from each of dense and BM25 before RRF fusion (section 3 diagram)


class UnknownTag(ValueError):
    """A tag that isn't one of DIET_TAGS or BOOST_TAGS."""


def normalize_tags(tags):
    """'Gluten free', 'high-protein' -> ('gluten_free',), ('high_protein',): (diet tags, boost tags). Unknown tags
    raise UnknownTag rather than being ignored."""
    diet, boost = [], []
    for t in tags:
        key = t.strip().lower().replace("-", " ").replace(" ", "_")
        if key in DIET_TAGS:
            diet.append(key)
        elif key in BOOST_TAGS:
            boost.append(key)
        else:
            raise UnknownTag(f"unknown tag {t!r}; known: {', '.join(DIET_TAGS + BOOST_TAGS)}")
    return sorted(set(diet)), sorted(set(boost))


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


def build_filter(exclude_allergens=(), exclude_recipe_ids=(), exclude_eval_set=False, dislikes=(), diet_tags=()):
    """Filters applied inside the vector search. Allergens, shown recipes and the test set are hard and never
    relaxed; dislikes and diet tags are relaxed by the caller when too few recipes are left (see rag.tool)."""
    must, must_not = [], []
    allergens = normalize_allergens(exclude_allergens)
    if allergens:
        must_not.append(models.FieldCondition(key="allergens", match=models.MatchAny(any=allergens)))
        must.append(models.FieldCondition(key="allergens_known", match=models.MatchValue(value=True)))
        # Each recipe must have been checked for every excluded allergen, so a recipe tagged before an allergen was
        # added to allergen_map.json can't pass as safe.
        must += [models.FieldCondition(key="allergens_checked", match=models.MatchValue(value=a)) for a in allergens]
        # A missing tag looks exactly like a safe recipe, so a user with allergies only sees recipes whose ingredient
        # list could be vouched for (section 3.3).
        must.append(models.FieldCondition(key="allergen_status", match=models.MatchValue(value="verified")))
    must += [models.FieldCondition(key="tags", match=models.MatchValue(value=t)) for t in diet_tags]
    if exclude_recipe_ids:   # by recipe_id, not point ID, so it also works on chunk collections (rag.chunking)
        must_not.append(models.FieldCondition(key="recipe_id", match=models.MatchAny(any=list(exclude_recipe_ids))))
    if exclude_eval_set:
        must_not.append(models.FieldCondition(key="eval_holdout", match=models.MatchValue(value=True)))
    must_not += dislike_conditions(dislikes)
    if not (must or must_not):
        return None
    return models.Filter(must=must or None, must_not=must_not or None)


def _dense_query(query, as_document=False):
    """The query's dense vector. as_document=True embeds it like an indexed recipe, without the query prefix (HyDE,
    experiment R4: the "query" is then a made-up recipe)."""
    return next(iter(get_model().embed([query if as_document else QUERY_PREFIX + query]))).tolist()


def _sparse_query(query):
    """The query's BM25 vector, or None when nothing is left after stopwords ("what can I make?")."""
    s = next(iter(get_sparse_model().query_embed(query)))
    if not len(s.indices):
        return None
    return models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())


def search(query, k=5, exclude_allergens=(), exclude_recipe_ids=(), exclude_eval_set=False, dislikes=(),
           tags=(), mode="dense", chunking="recipe", client=None, collection=None, as_document=False):
    """Top-k recipes for a free-text query. Returns dicts: score plus the stored recipe payload.

    as_document (HyDE, experiment R4): the query is a made-up recipe, embedded like the indexed recipes (no query
    prefix). Dense search only.

    mode (experiment R3): "dense" (cosine on the full recipe text), "bm25" (keywords in the title and ingredient
    names) or "hybrid" (the best HYBRID_POOL of each, fused by rank with RRF). Every mode applies the same filters.

    chunking (experiment R1): "recipe" (one chunk per recipe, the main collection), "sections" or "fixed256" (see
    rag.chunking; dense only, best chunk per recipe, whole recipes returned, with `matched_chunk`).

    Diet tags in `tags` are filters; boost tags rescore the best BOOST_POOL filtered recipes, adding TAG_BOOST per
    matched tag to the cosine score (the score is then no longer a pure cosine similarity). Boosts are tuned for
    cosine scores, so they work in dense mode only."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, got {mode!r}")
    client = client or get_client()
    collection = collection or settings()["collection"]
    diet, boost = normalize_tags(tags)
    if boost and mode != "dense":
        raise ValueError(f"tag boosts ({', '.join(boost)}) are tuned for dense scores; in {mode} mode put mood "
                         f"words in the query instead")
    if as_document and (mode != "dense" or chunking != "recipe"):
        raise ValueError("as_document (HyDE) is for dense search on the main collection only")
    flt = build_filter(exclude_allergens, exclude_recipe_ids, exclude_eval_set, dislikes, diet)
    if chunking != "recipe":
        from .chunking import collection_name, search_chunks
        collection_name(chunking)   # raises on an unknown chunking
        if mode != "dense" or boost:
            raise ValueError("the R1 chunk collections support dense search without tag boosts only")
        return search_chunks(_dense_query(query), k, flt, chunking, client, collection)
    sparse = _sparse_query(query) if mode != "dense" else None
    if mode == "bm25" and sparse is None:
        return []   # no keyword in the query, so BM25 has nothing to match
    if mode == "bm25":
        res = client.query_points(collection_name=collection, query=sparse, using=SPARSE, limit=k,
                                  with_payload=True, query_filter=flt)
    elif mode == "hybrid" and sparse is not None:
        pool = max(HYBRID_POOL, k)
        res = client.query_points(
            collection_name=collection, limit=k, with_payload=True,
            prefetch=[models.Prefetch(query=_dense_query(query), using=DENSE, filter=flt, limit=pool),
                      models.Prefetch(query=sparse, using=SPARSE, filter=flt, limit=pool)],
            query=models.FusionQuery(fusion=models.Fusion.RRF))
    elif not boost:   # dense, or hybrid with no keyword in the query (dense alone is then the fused ranking)
        res = client.query_points(collection_name=collection, query=_dense_query(query, as_document), using=DENSE,
                                  limit=k, with_payload=True, query_filter=flt)
    else:
        vector = _dense_query(query, as_document)
        bonus = [models.MultExpression(mult=[TAG_BOOST, models.FieldCondition(key="tags",
                                                                              match=models.MatchValue(value=t))])
                 for t in boost]
        res = client.query_points(
            collection_name=collection, limit=k, with_payload=True,
            prefetch=models.Prefetch(query=vector, using=DENSE, filter=flt, limit=max(BOOST_POOL, k)),
            query=models.FormulaQuery(formula=models.SumExpression(sum=["$score", *bonus])))
    return [{"score": p.score, **p.payload} for p in res.points]


def index_allergen_coverage(client=None, collection=None):
    """{allergen: number of recipes checked for it} and the recipe count, read from the index itself."""
    client = client or get_client()
    collection = collection or settings()["collection"]
    total = client.count(collection, exact=True).count
    hits = client.facet(collection, key="allergens_checked", limit=100, exact=True).hits
    return {h.value: h.count for h in hits}, total


def index_status_count(client=None, collection=None):
    """How many recipes in the index have an allergen_status ("verified" or "unverified"); 0 for an index built
    before the field existed (the Qdrant server can't facet a field without a payload index)."""
    client = client or get_client()
    collection = collection or settings()["collection"]
    try:
        hits = client.facet(collection, key="allergen_status", limit=10, exact=True).hits
    except UnexpectedResponse:   # "No appropriate index for faceting"
        return 0
    return sum(h.count for h in hits)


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


def index_bm25_count(client=None, collection=None):
    """How many recipes in the index have a BM25 vector."""
    client = client or get_client()
    collection = collection or settings()["collection"]
    flt = models.Filter(must=[models.HasVectorCondition(has_vector=SPARSE)])
    return client.count(collection, count_filter=flt, exact=True).count


def check_allergen_filter(k=20, mode="dense", chunking="recipe", client=None, collection=None):
    """For each allergen, search without and with the filter. 'leaks' must be 0 everywhere. Returns True if it passes."""
    label = mode if chunking == "recipe" else f"{chunking}"
    mode = mode if chunking == "recipe" else "dense"
    kw = dict(k=k, mode=mode, chunking=chunking, client=client, collection=collection)
    print(f"[{label}] {'allergen':<11} {'query':<26} {'unfiltered hits with it':>24} {'filtered leaks':>15}")
    ok = True
    for allergen, queries in CHECK_QUERIES.items():
        for q in queries:
            plain = search(q, **kw)
            safe = search(q, exclude_allergens=[allergen], **kw)
            with_it = sum(allergen in h["allergens"] for h in plain)
            leaks = sum(allergen in h["allergens"] for h in safe)
            ok &= leaks == 0
            print(f"{'':<{len(label) + 3}}{allergen:<11} {q:<26} {with_it:>21}/{len(plain):<2} {leaks:>15}{'' if leaks == 0 else '  <-- LEAK'}")
    print(f"[{label}] " + ("PASS: no excluded allergen came back" if ok else "FAIL: an excluded allergen came back"))
    return ok


def check_bm25(client=None, collection=None):
    """Which modes --check can test: all three if every recipe has a BM25 vector, dense only if none has (BM25 not
    added yet). Some but not all is a failure: BM25 and hybrid would silently miss those recipes."""
    client = client or get_client()
    collection = collection or settings()["collection"]
    n, total = index_bm25_count(client, collection), client.count(collection, exact=True).count
    if n == total:
        print(f"BM25 vectors: {n}/{total}")
        return True, MODES
    if n == 0:
        print("BM25 vectors: none yet (python -m rag.build_index --add-bm25), so only dense mode is checked")
        return True, ("dense",)
    print(f"BM25 vectors: {n}/{total}  <-- INCOMPLETE: rerun python -m rag.build_index --add-bm25")
    return False, ("dense",)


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
      1. Every point's stored allergens equal the allergens recomputed from its own stored ingredients and steps,
         its allergen status matches the allergen file (and its stored tags equal the tags the current rules give).
      2. For each allergen (and each combo), the set of points that pass the filter is exactly the set of verified
         recipes whose recomputed allergens do not include it: no leaks, and nothing safe wrongly removed.
    Returns True if both pass."""
    from recipe_eval import allergens as A
    from .load import allergen_status, read_allergen_file, recipe_tags
    client = client or get_client()
    collection = collection or settings()["collection"]
    known = read_allergen_file()

    truth, rid, wrong, stale_tags, offset = {}, {}, [], [], None
    while True:
        points, offset = client.scroll(collection, limit=1000, offset=offset, with_vectors=False,
                                       with_payload=["recipe_id", "ingredients", "steps", "allergens", "allergens_known",
                                                     "allergens_checked", "allergen_status", "tags",
                                                     "nutrition_basis", "nutrition_per_serving", "nutrition_totals"])
        for p in points:
            pid, q = str(p.id), p.payload
            a = A.recipe_allergens(q["ingredients"], q["steps"])
            computed = a["allergens"]
            rid[pid] = q["recipe_id"]
            if q.get("allergen_status") != allergen_status(q["recipe_id"], a, known):
                wrong.append(q["recipe_id"])
            # what an allergen filter may let through: verified recipes, with these allergens
            truth[pid] = set(computed) if q.get("allergen_status") == "verified" else None
            if (sorted(q["allergens"]) != computed or not q.get("allergens_known")
                    or sorted(q.get("allergens_checked") or []) != sorted(ALLERGENS)):
                wrong.append(q["recipe_id"])
            if q.get("tags") != recipe_tags(q["ingredients"], q["steps"], q["nutrition_basis"],
                                            q.get("nutrition_per_serving"), q.get("nutrition_totals")):
                stale_tags.append(q["recipe_id"])
        if offset is None:
            break
    n = len(truth)
    verified = sum(al is not None for al in truth.values())
    print(f"1. stored allergens vs recomputed from each recipe's own text, checked for all {len(ALLERGENS)}, and "
          f"allergen status vs the allergen file: {n - len(wrong)}/{n} agree"
          + (f"  <-- WRONG: {', '.join(wrong[:5])}" if wrong else ""))
    print(f"   verified recipes (the only ones an allergen filter lets through): {verified}/{n}")
    print(f"   stored tags vs the current tag rules: {n - len(stale_tags)}/{n} agree"
          + (f"  <-- STALE (run --refresh): {', '.join(stale_tags[:5])}" if stale_tags else ""))

    print(f"2. {'excluded':<36} {'pass filter':>12} {'expected':>9} {'leaks':>6} {'wrongly removed':>16}")
    ok = not wrong and not stale_tags
    for group in [(a,) for a in ALLERGENS] + list(combos):
        got = _scroll_ids(client, collection, build_filter(exclude_allergens=group))
        expected = {pid for pid, al in truth.items() if al is not None and not al & set(group)}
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
    ap.add_argument("--mode", choices=MODES, default="dense", help="retriever (experiment R3)")
    ap.add_argument("--chunking", choices=("recipe", "sections", "fixed256"), default="recipe",
                    help="chunk collection (experiment R1; dense only)")
    ap.add_argument("--tags", nargs="+", default=[], metavar="TAG",
                    help=f"diet tags filter ({', '.join(DIET_TAGS)}); the others boost ({', '.join(BOOST_TAGS)})")
    ap.add_argument("--check", action="store_true", help="run the allergen filter tests (whole index, then sample queries)")
    args = ap.parse_args()
    if args.check:
        exact = check_allergen_filter_exhaustive()
        print()
        bm25_ok, modes = check_bm25()
        from .chunking import CHUNKINGS, check_chunks, collection_name
        chunks_ok = check_chunks()
        sample = True
        for mode in modes:
            print()
            sample &= check_allergen_filter(mode=mode)
        for chunking in CHUNKINGS[1:]:
            if get_client().collection_exists(collection_name(chunking)):
                print()
                sample &= check_allergen_filter(chunking=chunking)
        sys.exit(0 if exact and bm25_ok and chunks_ok and sample else 1)
    if not args.query:
        ap.error("give a query, or --check")
    _print_hits(search(args.query, k=args.k, exclude_allergens=args.no, exclude_eval_set=args.exclude_eval,
                       tags=args.tags, mode=args.mode, chunking=args.chunking))


if __name__ == "__main__":
    main()
