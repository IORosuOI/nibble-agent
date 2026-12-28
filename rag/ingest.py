"""Add newly scraped recipes to the existing Qdrant index (new-data ingestion, section 3.1 of docs/MILESTONE2.md).

Run from the project root, with Qdrant running and the main collection built:
    python -m rag.ingest data/scraped_recipes.jsonl --dry-run   # what would be added, nothing written
    python -m rag.ingest data/scraped_recipes.jsonl

The file is the output of scripts/scrape_recipes.py: one recipe per line, in the pool's schema. Only these recipes are
embedded (dense and BM25), so there is no full rebuild. Re-running is safe: a recipe_id comes from the page's URL, so a
page scraped again replaces its earlier version.

Allergens, tags, normalized ingredients and words are computed here from the recipe's own text, with the same code as
for the pool; the file's own values are not trusted. Every scraped recipe is "unverified" (nobody measured how many of
its ingredient lines are recognised), so it never reaches a user with allergies.

Left out, with the reason printed:
  - rows without a web recipe_id, a title, ingredients or steps
  - recipes the index already has under another id: the same page, or the same title and ingredients. This also keeps
    copies of the golden test recipes out, which would otherwise get past the test-set filter during evaluation
"""
import argparse
import sys
import time
from urllib.parse import parse_qsl, urlencode, urlsplit

from .build_index import create_payload_indexes, index_recipes
from .common import get_client, point_id, settings
from .load import WEB_SOURCE, load_scraped


def url_key(url):
    """The same page written differently (http or https, www, trailing slash, fragment, utm_ parameters) -> one key."""
    if not url:
        return None
    u = urlsplit(url.strip())
    query = urlencode(sorted((k, v) for k, v in parse_qsl(u.query) if not k.lower().startswith("utm_")))
    return f"{u.netloc.lower().removeprefix('www.')}{u.path.rstrip('/')}" + (f"?{query}" if query else "")


def content_key(recipe):
    """Same title and same set of ingredients, whatever the amounts and order."""
    return " ".join(recipe["title"].lower().split()), tuple(sorted(set(recipe["ingredients_norm"])))


def index_keys(client, collection, batch=2000):
    """What the index already holds: {recipe_id}, {url key: recipe_id} and {content key: recipe_id}."""
    ids, urls, contents, offset = set(), {}, {}, None
    while True:
        points, offset = client.scroll(collection, limit=batch, offset=offset, with_vectors=False,
                                       with_payload=["recipe_id", "title", "ingredients_norm", "url"])
        for p in points:
            q = p.payload
            ids.add(q["recipe_id"])
            if q.get("url"):
                urls.setdefault(url_key(q["url"]), q["recipe_id"])
            if q.get("ingredients_norm"):
                contents.setdefault(content_key(q), q["recipe_id"])
        if offset is None:
            return ids, urls, contents


def split_new(recipes, ids, urls, contents):
    """(new, updated, skipped): skipped is [(recipe, reason)]. Recipes earlier in the file count as already there."""
    urls, contents = dict(urls), dict(contents)
    new, updated, skipped = [], [], []
    for r in recipes:
        rid, u, c = r["recipe_id"], url_key(r["url"]), content_key(r)
        if urls.get(u, rid) != rid:
            skipped.append((r, f"same page as {urls[u]}"))
        elif contents.get(c, rid) != rid:
            skipped.append((r, f"same title and ingredients as {contents[c]}"))
        else:
            urls[u] = contents[c] = rid
            (updated if rid in ids else new).append(r)
    return new, updated, skipped


def ingest(path, client=None, collection=None, dry_run=False):
    """Add the recipes in `path` to the collection. Returns {"new", "updated", "skipped", "invalid"} counts."""
    client = client or get_client()
    collection = collection or settings()["collection"]
    if not client.collection_exists(collection):
        raise SystemExit(f"collection '{collection}' doesn't exist yet: run python -m rag.build_index first")
    recipes, invalid = load_scraped(path)
    for reason in invalid:
        print(f"  left out: {reason}")
    new, updated, skipped = split_new(recipes, *index_keys(client, collection))
    for r, reason in skipped:
        print(f"  left out: {r['title']!r} ({r['url']}): {reason}")
    for label, group in (("new", new), ("update", updated)):
        for r in group:
            print(f"  {label}: {r['title']!r}, allergens: {', '.join(r['allergens']) or 'none found'}")

    todo = new + updated
    if todo and not dry_run:
        create_payload_indexes(client, collection)
        t0 = time.perf_counter()
        index_recipes(client, collection, todo, report=False)
        stored = {p.payload["recipe_id"]: p.payload for p in client.retrieve(
            collection, [point_id(r["recipe_id"]) for r in todo], with_payload=["recipe_id", "allergens",
                                                                                "allergen_status"])}
        bad = [r["recipe_id"] for r in todo if stored.get(r["recipe_id"], {}).get("allergens") != r["allergens"]
               or stored[r["recipe_id"]]["allergen_status"] != "unverified"]
        if bad:
            raise RuntimeError(f"{len(bad)} recipes were not stored as expected: {', '.join(bad[:5])}")
        print(f"embedded, uploaded and read back {len(todo)} recipes in {time.perf_counter() - t0:.0f}s")
    counts = {"new": len(new), "updated": len(updated), "skipped": len(skipped), "invalid": len(invalid)}
    print(("dry run, nothing written: " if dry_run else "") + ", ".join(f"{n} {k}" for k, n in counts.items())
          + f"; '{collection}' holds {client.count(collection, exact=True).count} recipes")
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="JSON lines file written by scripts/scrape_recipes.py")
    ap.add_argument("--dry-run", action="store_true", help="show what would be added, write nothing")
    ap.add_argument("--url", help="Qdrant URL (default from config.yaml)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")   # titles from the web may not fit the Windows console's encoding
    ingest(args.path, client=get_client(args.url), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
