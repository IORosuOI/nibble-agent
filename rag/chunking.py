"""Experiment R1: other ways to chunk a recipe, each in its own Qdrant collection next to the main one.

  recipe    one chunk per recipe (the main collection, section 3.1; nothing to build)
  sections  two chunks per recipe: title + ingredient names, and title + directions
  fixed256  windows of 256 tokens with 64 tokens of overlap over the full recipe text (the control)

Search always returns whole recipes: chunks are grouped by recipe_id (best chunk per recipe), and the full recipe is
read from the main collection. Every chunk carries its recipe's filter fields (allergens, allergen status, tags,
words, test-set flag), so the hard filters work exactly as on the main collection.

Run from the project root, after the main collection is built, refreshed and checked:
    python -m rag.chunking --build sections        # about 40 minutes on a laptop CPU
    python -m rag.chunking --build fixed256
    python -m rag.chunking --check                 # chunk filter fields match their recipe, for every chunk
The chunks are built from the main collection's stored recipes, not from the data files, so both stay in step.
`python -m rag.build_index --refresh` re-copies the filter fields to every chunk collection that exists.
"""
import argparse
import sys
import time
from glob import glob

from qdrant_client import models

from .common import DENSE, EMBED_DIM, MODEL_CACHE, get_client, get_model, point_id, settings
from .load import WEB_SOURCE, chunk_text

CHUNKINGS = ("recipe", "sections", "fixed256")
WINDOW, OVERLAP = 256, 64
# What the filters read (see search.build_filter); copied from the recipe to each of its chunks.
FILTER_FIELDS = ("recipe_id", "allergens", "allergens_known", "allergens_checked", "allergen_status", "tags", "words",
                 "eval_holdout")


def collection_name(chunking, base=None):
    """The collection a chunking lives in: the main one for 'recipe', '<main>_<chunking>' otherwise."""
    if chunking not in CHUNKINGS:
        raise ValueError(f"chunking must be one of {', '.join(CHUNKINGS)}, got {chunking!r}")
    base = base or settings()["collection"]
    return base if chunking == "recipe" else f"{base}_{chunking}"


def _tokenizer():
    from tokenizers import Tokenizer
    path = glob(str(MODEL_CACHE / "*bge-small-en-v1.5*" / "**" / "tokenizer.json"), recursive=True)
    path = path or glob(str(MODEL_CACHE / "**" / "tokenizer.json"), recursive=True)
    tok = Tokenizer.from_file(path[0])
    tok.no_truncation()
    tok.no_padding()
    return tok


def section_chunks(r):
    """Title + ingredient names, and title + directions."""
    return [f"{r['title']}\nIngredients: {', '.join(r['ingredient_names'])}",
            f"{r['title']}\nDirections: {' '.join(r['steps'])}"]


def fixed_chunks(r, tok, window=WINDOW, overlap=OVERLAP):
    """The full recipe text (the same template as the main collection) cut into windows of `window` tokens of the
    embedding model's own tokenizer, each starting `window - overlap` tokens after the last. Cuts fall anywhere,
    mid-sentence included: that is what this control tests."""
    ids = tok.encode(chunk_text(r), add_special_tokens=False).ids
    step = window - overlap
    starts = range(0, max(len(ids) - overlap, 1), step)
    return [tok.decode(ids[s: s + window]) for s in starts]


def recipe_chunks(r, chunking, tok=None):
    if chunking == "sections":
        return section_chunks(r)
    if chunking == "fixed256":
        return fixed_chunks(r, tok or _tokenizer())
    raise ValueError(f"no chunks to build for {chunking!r}")


def _read_recipes(client, main, fields, batch=2000):
    out, offset = [], None
    while True:
        points, offset = client.scroll(main, limit=batch, offset=offset, with_vectors=False, with_payload=list(fields))
        out += [p.payload for p in points]
        if offset is None:
            return out


def build_chunks(client, chunking, main=None, batch_size=64, report=True):
    """(Re)create the chunk collection for `chunking` from the recipes in the main collection and embed it."""
    from .build_index import PAYLOAD_INDEXES
    main = main or settings()["collection"]
    name = collection_name(chunking, main)
    recipes = _read_recipes(client, main, FILTER_FIELDS + ("title", "ingredient_names", "steps"))
    tok = _tokenizer() if chunking == "fixed256" else None
    chunks = []   # (point id, payload, text)
    for r in recipes:
        filt = {f: r.get(f) for f in FILTER_FIELDS}
        for i, text in enumerate(recipe_chunks(r, chunking, tok)):
            chunks.append((point_id(f"{r['recipe_id']}#{i}"), {**filt, "chunk_no": i, "text": text}, text))
    if report:
        print(f"{len(recipes)} recipes -> {len(chunks)} '{chunking}' chunks ({len(chunks) / max(len(recipes), 1):.2f} "
              f"per recipe)")

    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, vectors_config={
        DENSE: models.VectorParams(size=EMBED_DIM, distance=models.Distance.COSINE)})
    for field in FILTER_FIELDS:   # before the upload, so the filter-aware HNSW links get built
        client.create_payload_index(name, field_name=field, field_schema=PAYLOAD_INDEXES[field], wait=True)

    chunks.sort(key=lambda c: len(c[2]))   # similar lengths per batch embed faster
    model, t0 = get_model(), time.perf_counter()
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start: start + batch_size]
        vectors = model.embed([c[2] for c in batch], batch_size=batch_size)
        client.upsert(name, wait=True, points=[models.PointStruct(id=c[0], vector={DENSE: v.tolist()}, payload=c[1])
                                               for c, v in zip(batch, vectors)])
        if report:
            done = start + len(batch)
            print(f"  {done}/{len(chunks)} chunks, {done / (time.perf_counter() - t0):.0f}/s", end="\r", flush=True)
    if report:
        print(f"\nembedded and uploaded {len(chunks)} chunks into '{name}' in {time.perf_counter() - t0:.0f}s")
    return len(chunks)


def sync_chunk_payloads(client, main=None, batch=500, report=True):
    """Copy every recipe's filter fields from the main collection to its chunks, in each chunk collection that
    exists. Called by rag.build_index --refresh, so a re-tagged recipe is never left unsafe in a chunk collection."""
    main = main or settings()["collection"]
    names = [collection_name(c, main) for c in CHUNKINGS[1:]]
    names = [n for n in names if client.collection_exists(n)]
    if not names:
        return
    recipes = _read_recipes(client, main, FILTER_FIELDS)
    for name in names:
        t0 = time.perf_counter()
        for start in range(0, len(recipes), batch):
            ops = [models.SetPayloadOperation(set_payload=models.SetPayload(
                payload={f: r.get(f) for f in FILTER_FIELDS},
                filter=models.Filter(must=[models.FieldCondition(key="recipe_id",
                                                                 match=models.MatchValue(value=r["recipe_id"]))])))
                   for r in recipes[start: start + batch]]
            client.batch_update_points(name, update_operations=ops, wait=True)
        if report:
            print(f"synced filter fields of {len(recipes)} recipes to '{name}' in {time.perf_counter() - t0:.0f}s")


def search_chunks(vector, k, flt, chunking, client, main):
    """Top-k whole recipes from a chunk collection: best chunk per recipe, full recipe read from the main collection.
    Each hit also says which chunk matched (`matched_chunk`)."""
    res = client.query_points_groups(collection_name(chunking, main), query=vector, using=DENSE, group_by="recipe_id",
                                     limit=k, group_size=1, query_filter=flt, with_payload=["chunk_no"])
    groups = [(g.id, g.hits[0]) for g in res.groups]
    parents = {p.payload["recipe_id"]: p.payload
               for p in client.retrieve(main, [point_id(rid) for rid, _ in groups], with_payload=True)}
    return [{"score": hit.score, **parents[rid], "matched_chunk": hit.payload.get("chunk_no")}
            for rid, hit in groups if rid in parents]


def check_chunks(client=None, main=None):
    """For each chunk collection that exists: every chunk's filter fields equal its recipe's (so the main collection's
    exact-filter proof carries over), and every recipe has at least one chunk, except scraped ones: R1 is decided, so
    rag/ingest.py adds recipes to the main collection only. Returns True if all pass."""
    client = client or get_client()
    main = main or settings()["collection"]
    recipes = {r["recipe_id"]: r for r in _read_recipes(client, main, FILTER_FIELDS + ("source",))}
    scraped = {rid for rid, r in recipes.items() if r.get("source") == WEB_SOURCE}
    ok, total = True, len(recipes) - len(scraped)
    for chunking in CHUNKINGS[1:]:
        name = collection_name(chunking, main)
        if not client.collection_exists(name):
            print(f"'{name}': not built (python -m rag.chunking --build {chunking})")
            continue
        chunks = _read_recipes(client, name, FILTER_FIELDS)
        wrong = [c["recipe_id"] for c in chunks
                 if c["recipe_id"] not in recipes or any(c.get(f) != recipes[c["recipe_id"]].get(f)
                                                         for f in FILTER_FIELDS)]
        missing = set(recipes) - scraped - {c["recipe_id"] for c in chunks}
        good = not wrong and not missing
        ok &= good
        print(f"'{name}': {len(chunks)} chunks for {total - len(missing)}/{total} recipes"
              + (f" ({len(scraped)} scraped ones left out)" if scraped else "") + "; "
              f"filter fields match their recipe in {len(chunks) - len(wrong)}/{len(chunks)}"
              + ("" if good else f"  <-- WRONG: {', '.join(sorted(set(wrong) | missing)[:5])} "
                                 f"(rerun python -m rag.build_index --refresh, or --build)"))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", choices=CHUNKINGS[1:], help="(re)build this chunk collection from the main one")
    ap.add_argument("--check", action="store_true", help="check every chunk collection against the main one")
    ap.add_argument("--url", help="Qdrant URL (default from config.yaml)")
    args = ap.parse_args()
    client = get_client(args.url)
    if args.build:
        build_chunks(client, args.build)
    if args.check:
        sys.exit(0 if check_chunks(client) else 1)
    if not (args.build or args.check):
        ap.error("give --build CHUNKING or --check")


if __name__ == "__main__":
    main()
