"""Build the Qdrant recipe index: create the collection and payload indexes, embed every recipe, upload.

Run from the project root (Qdrant must be running: docker compose up -d):
    python -m rag.build_index --source eval              # 1,200 golden recipes, to test the pipeline
    python -m rag.build_index --source pool --recreate   # the full 23,395-recipe pool
    python -m rag.build_index --refresh                  # recompute allergens, status, tags and words (no embedding)
    python -m rag.build_index --add-bm25                 # add BM25 vectors to the recipes already in the index
Options: --limit N (first N recipes only), --batch-size N, --url URL (default from config.yaml).

Re-running is safe: point IDs come from recipe_id, so existing recipes are overwritten, not duplicated.
"""
import argparse
import json
import time
from glob import glob

from qdrant_client import models

from recipe_eval import allergens as A
from recipe_eval.normalize import ingredients_norm as norm_ingredients

from .common import (DENSE, EMBED_DIM, MODEL_CACHE, SPARSE, get_client, get_model, get_sparse_model, point_id,
                     settings)
from .load import (ALLERGEN_NAMES, POOL_PATH, WEB_SOURCE, AllergenMismatch, allergen_status, bm25_text, chunk_text,
                   load, read_allergen_file, recipe_tags, recipe_words)

# Payload fields that filters use. Qdrant must index them BEFORE the bulk upload so filtered search stays fast.
PAYLOAD_INDEXES = {
    "recipe_id": models.PayloadSchemaType.KEYWORD,
    "source": models.PayloadSchemaType.KEYWORD,
    "tags": models.PayloadSchemaType.KEYWORD,
    "allergens": models.PayloadSchemaType.KEYWORD,         # hard filter: must_not contain the user's allergens
    "allergens_known": models.PayloadSchemaType.BOOL,      # only recipes whose allergens were checked pass an allergen filter
    "allergens_checked": models.PayloadSchemaType.KEYWORD, # which allergens each recipe was checked for
    "allergen_status": models.PayloadSchemaType.KEYWORD,   # only "verified" recipes reach a user with allergies
    "ingredients_norm": models.PayloadSchemaType.KEYWORD,  # plain singular ingredient names (recipe_eval/normalize.py)
    "eval_holdout": models.PayloadSchemaType.BOOL,         # test-set recipes, excluded during evaluation
    # Dislike filter (until ingredients_norm exists): exact lowercase words, the same in every Qdrant mode. A
    # full-text index would differ: in-memory Qdrant ignores its lowercasing and stemming settings.
    "words": models.PayloadSchemaType.KEYWORD,
}
MAX_TOKENS = 512   # bge-small truncates longer chunks
PAYLOAD_FIELDS = (
    "recipe_id", "title", "ingredients", "steps", "ingredient_names", "source", "category",
    "nutrition_basis", "servings", "servings_estimated", "nutrition_per_serving", "nutrition_totals",
    "single_step", "tags", "allergens", "allergens_steps_only", "allergens_known", "allergens_checked",
    "allergen_status", "ingredients_norm", "words", "url", "eval_holdout")


def create_payload_indexes(client, name):
    """Create any payload index the collection lacks (safe to call on an existing collection)."""
    existing = client.get_collection(name).payload_schema or {}
    missing = [f for f in PAYLOAD_INDEXES if f not in existing]
    for field in missing:
        client.create_payload_index(name, field_name=field, field_schema=PAYLOAD_INDEXES[field], wait=True)
    return missing


def create_collection(client, name, recreate=False):
    if client.collection_exists(name):
        if not recreate:
            print(f"collection '{name}' exists, updating it (use --recreate to start from empty)")
            added = create_payload_indexes(client, name)
            if added:
                print(f"added payload indexes: {', '.join(added)}")
            return
        client.delete_collection(name)
        print(f"deleted collection '{name}'")
    client.create_collection(
        collection_name=name,
        vectors_config={DENSE: models.VectorParams(size=EMBED_DIM, distance=models.Distance.COSINE)},
        # Declared now so BM25 can be added later without rebuilding the collection.
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    create_payload_indexes(client, name)
    print(f"created collection '{name}' with payload indexes: {', '.join(PAYLOAD_INDEXES)}")


def payload(r):
    """Everything the app needs to show and filter a recipe, so search needs no second lookup."""
    return {k: r[k] for k in PAYLOAD_FIELDS}


def token_report(texts):
    """How many chunks are longer than the model's 512-token limit (their end is cut off when embedded)."""
    try:
        from tokenizers import Tokenizer
        path = glob(str(MODEL_CACHE / "**" / "tokenizer.json"), recursive=True)[0]
        tok = Tokenizer.from_file(path)
        tok.no_truncation()
        tok.no_padding()
    except (ImportError, IndexError) as e:
        print(f"token report skipped ({e!r})")
        return
    lengths = sorted(len(enc.ids) for enc in tok.encode_batch(texts))
    over = sum(n > MAX_TOKENS for n in lengths)
    print(f"tokens per chunk: median {lengths[len(lengths) // 2]}, max {lengths[-1]}; "
          f"{over} of {len(lengths)} ({over / len(lengths):.1%}) over {MAX_TOKENS} and truncated")


def sparse_vector(embedding):
    """fastembed SparseEmbedding -> Qdrant SparseVector."""
    return models.SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


def add_bm25(client, name, batch=512):
    """Add the BM25 vector to every recipe already in the index, from its stored title and ingredient names. Only
    the SPARSE vector is written: dense vectors and payloads stay as they are. Safe to rerun (it overwrites)."""
    model, t0, done, offset = get_sparse_model(), time.perf_counter(), 0, None
    while True:
        points, offset = client.scroll(name, limit=batch, offset=offset, with_vectors=False,
                                       with_payload=["title", "ingredient_names"])
        if points:
            sparse = model.embed([bm25_text(p.payload) for p in points], batch_size=batch)
            client.update_vectors(name, wait=True, points=[
                models.PointVectors(id=p.id, vector={SPARSE: sparse_vector(s)}) for p, s in zip(points, sparse)])
        done += len(points)
        print(f"  {done} recipes", end="\r", flush=True)
        if offset is None:
            break
    print(f"\nadded BM25 vectors to {done} recipes in {time.perf_counter() - t0:.0f}s")


def index_recipes(client, name, recipes, batch_size=64, report=True):
    """Embed recipes and upload them. Shortest first: each batch is padded to its longest text, so similar
    lengths per batch embed about 2x faster."""
    recipes = sorted(recipes, key=lambda r: len(chunk_text(r)))
    texts = [chunk_text(r) for r in recipes]
    model, sparse_model = get_model(), get_sparse_model()
    if report:
        token_report(texts)
    t1 = time.perf_counter()
    for start in range(0, len(recipes), batch_size):
        batch = recipes[start: start + batch_size]
        vectors = model.embed(texts[start: start + batch_size], batch_size=batch_size)
        sparse = sparse_model.embed([bm25_text(r) for r in batch], batch_size=batch_size)
        client.upsert(name, wait=True, points=[
            models.PointStruct(id=point_id(r["recipe_id"]), vector={DENSE: v.tolist(), SPARSE: sparse_vector(s)},
                               payload=payload(r))
            for r, v, s in zip(batch, vectors, sparse)])
        if report:
            done = start + len(batch)
            rate = done / (time.perf_counter() - t1)
            print(f"  {done}/{len(recipes)} indexed, {rate:.0f} recipes/s", end="\r", flush=True)
    secs = time.perf_counter() - t1
    if report:
        print(f"\nembedded and uploaded {len(recipes)} recipes in {secs:.0f}s ({len(recipes) / max(secs, 1e-9):.0f}/s)")


def _pool_rows(path=POOL_PATH):
    """{recipe_id: (ingredient lines, url)} from the pool file, or {} if it isn't there."""
    if not path.exists():
        return {}
    with open(path, encoding="utf8") as f:
        rows = (json.loads(line) for line in f if line.strip())
        return {r["recipe_id"]: (r["ingredients"], r.get("url") or None) for r in rows}


def refresh_fields(client, name, batch=500, allergens_path=None, pool_path=POOL_PATH):
    """Recompute every recipe's allergens (with the current allergen_map.json), allergen status (from
    data/recipe_allergens.json), tags (with the current recipe_eval/labels.py rules), normalized ingredients and word
    list from its own stored text and nutrition, and its link from the pool file, without re-embedding: minutes
    instead of a 40-minute rebuild. Run after allergen_map.json, the allergen file or the tag rules change, then
    check with: python -m rag.search --check

    Stops before writing anything (AllergenMismatch) if the allergen file disagrees with the stored recipes' text, as
    a rebuild would: its allergen_status would then belong to other recipes."""
    create_payload_indexes(client, name)
    known, pool = read_allergen_file(allergens_path), _pool_rows(pool_path)
    points, mismatches, offset = [], [], None
    while True:   # read and check everything first, so a mismatch leaves the index untouched
        page, offset = client.scroll(name, limit=2000, offset=offset, with_vectors=False,
                                     with_payload=["recipe_id", "ingredients", "steps", "allergens", "tags",
                                                   "source", "url",
                                                   "nutrition_basis", "nutrition_per_serving", "nutrition_totals"])
        for p in page:
            q = p.payload
            q["_a"] = A.recipe_allergens(q["ingredients"], q["steps"])
            k = known.get(q["recipe_id"])
            if k and sorted(k["allergens"]) != sorted(q["_a"]["allergens"]):
                mismatches.append(q["recipe_id"])
        points += page
        if offset is None:
            break
    if mismatches:
        raise AllergenMismatch(
            f"{len(mismatches)} recipes in the index have different allergens in the allergen file than their own "
            f"text gives (first: {', '.join(mismatches[:5])}). Rerun scripts/add_pool_fields.py, then refresh again.")

    t0, done, changed, retagged, verified = time.perf_counter(), 0, 0, 0, 0
    for start in range(0, len(points), batch):
        ops = []
        for p in points[start: start + batch]:
            q, a = p.payload, p.payload["_a"]
            row = pool.get(q["recipe_id"])
            new = {"allergens": a["allergens"], "allergens_steps_only": a["steps_only"],
                   "allergens_known": True, "allergens_checked": list(ALLERGEN_NAMES),
                   "allergen_status": allergen_status(q["recipe_id"], a, known),
                   "ingredients_norm": norm_ingredients(q["ingredients"]),
                   "tags": recipe_tags(q["ingredients"], q["steps"], q["nutrition_basis"],
                                       q.get("nutrition_per_serving"), q.get("nutrition_totals")),
                   "words": recipe_words(q["ingredients"], q["steps"]),
                   # the pool's link, only if that pool row is the same recipe; a scraped recipe keeps its own
                   "url": q.get("url") if q.get("source") == WEB_SOURCE
                   else row[1] if row and row[0] == q["ingredients"] else None}
            changed += q.get("allergens") != new["allergens"]
            retagged += q.get("tags") != new["tags"]
            verified += new["allergen_status"] == "verified"
            ops.append(models.SetPayloadOperation(set_payload=models.SetPayload(payload=new, points=[p.id])))
        client.batch_update_points(name, update_operations=ops, wait=True)
        done += len(ops)
        print(f"  {done} recipes refreshed", end="\r", flush=True)
    print(f"\nrefreshed {done} recipes: allergens ({', '.join(ALLERGEN_NAMES)}), allergen status, tags, normalized "
          f"ingredients, words and links, in {time.perf_counter() - t0:.0f}s; {changed} got different allergens and "
          f"{retagged} different tags than before; {verified} of {done} are verified")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["eval", "pool"], default="eval")
    ap.add_argument("--recreate", action="store_true", help="delete and rebuild the collection")
    ap.add_argument("--limit", type=int, help="index only the first N recipes")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--url", help="Qdrant URL (default from config.yaml); ':memory:' for a throwaway test")
    ap.add_argument("--refresh", action="store_true",
                    help="recompute allergens, status, tags and words of the recipes already in the index "
                         "(no embedding), then exit")
    ap.add_argument("--add-bm25", action="store_true",
                    help="add BM25 vectors to the recipes already in the index (no dense embedding), then exit")
    args = ap.parse_args()

    name = settings()["collection"]
    client = get_client(args.url)
    if args.refresh or args.add_bm25:
        if args.refresh:
            refresh_fields(client, name)
            from .chunking import sync_chunk_payloads
            sync_chunk_payloads(client, name)   # the R1 chunk collections carry copies of the filter fields
        if args.add_bm25:
            add_bm25(client, name)
        return client

    t0 = time.perf_counter()
    recipes = load(args.source)[: args.limit]
    print(f"loaded {len(recipes)} recipes from '{args.source}' in {time.perf_counter() - t0:.1f}s")
    create_collection(client, name, args.recreate)
    index_recipes(client, name, recipes, args.batch_size)
    print(f"collection '{name}' now holds {client.count(name, exact=True).count} points")
    return client


if __name__ == "__main__":
    main()
