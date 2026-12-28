# rag

Qdrant indexing, retrieval and the RAG experiments (section 3).

Owner: Mihai

## How to run

All commands run from the project root, in the project's virtual environment.

**1. Install the packages** (`qdrant-client` and `fastembed` are in `requirements.txt`):

```
pip install -r requirements.txt
```

**2. Start Qdrant** (needs Docker Desktop running):

```
docker compose up -d
```

Qdrant then runs at http://localhost:6333, with a dashboard at http://localhost:6333/dashboard. Its data is kept in
`qdrant_storage/` (not in git), so the index survives restarts and the container starts again with Docker.
`docker compose down` stops it without deleting the data.

**3. Get the data.** The full pool, `data/recipes_merged.jsonl`, is not in git (see `DATASET_SUMMARY.md`); get it from
the dataset owner and put it in `data/`. The 1,200 test recipes in `data/eval_examples.jsonl` are in git and are enough
to try the pipeline.

**4. Build the index.** The first run downloads the embedding model (about 70 MB, into `.cache/`, not in git).

```
python -m rag.build_index --source eval --recreate   # 1,200 test recipes, a few minutes
python -m rag.build_index --source pool --recreate   # all 23,395 recipes, about 40 minutes on a laptop CPU
```

`--recreate` deletes the collection first. Without it, recipes are overwritten in place (point IDs come from
`recipe_id`), but recipes that are no longer in the data stay in the index. Use `--recreate` when switching between
`eval` and `pool`. Other options: `--limit N` (first N recipes only), `--url :memory:` (throwaway in-process test, no
Docker needed).

**5. Search:**

```
python -m rag.search "spicy chicken dinner" --no milk peanut -k 5
python -m rag.search "pasta" --exclude-eval     # leave out the 1,200 test recipes (use this during evaluation)
```

`--no` takes allergens in plain words ("dairy", "nuts", "peanuts", "crustacean", "sulfites" work). The tagged
allergens are whatever `data/allergen_map.json` lists, today all 14 EU families (gluten, crustaceans, egg, fish,
peanut, soy, milk, tree_nut, celery, mustard, sesame, sulphites, lupin, molluscs) plus shellfish (crustaceans or
molluscs) and wheat. An EU allergen the map or the index doesn't cover raises `UnfilterableAllergen` instead of being
ignored; any other unknown word raises `UnknownAllergen`.

**After `data/allergen_map.json`, `data/recipe_allergens.json` or the tag rules in `recipe_eval/labels.py` change**,
re-tag the index in place. It recomputes every recipe's allergens, tags, normalized ingredients and word list from its
stored text and nutrition, reads its `allergen_status` from `data/recipe_allergens.json` and its link from the pool
file (scraped recipes stay unverified and keep their own link), without re-embedding (about 15 minutes). It stops without writing anything if the allergen file disagrees with
the recipes' text (rerun `scripts/add_pool_fields.py` first):

```
python -m rag.build_index --refresh
```

Until then, search refuses the new allergen rather than return recipes that weren't checked for it.

**BM25 vectors** (for experiment R3). New builds add them automatically. To add them to an index built before BM25
existed, without re-embedding anything (a few minutes; the first run downloads the `Qdrant/bm25` model, about 10 MB,
into `.cache/`):

```
python -m rag.build_index --add-bm25
```

BM25 indexes only the title and ingredient names. Search then takes `--mode dense` (default), `bm25` or `hybrid`
(dense top 50 and BM25 top 50 fused by rank with RRF); every mode applies the same filters. BM25 only returns recipes
that share a word with the query, so it can return fewer than k. Tag boosts are tuned for dense scores and raise an
error in the other modes.

**Chunk collections** (for experiment R1). Two other ways to chunk the same recipes, each in its own collection
next to the main one, built from the main collection's stored recipes (about 40 minutes each):

```
python -m rag.chunking --build sections    # recipes_sections: title + ingredients, and title + directions
python -m rag.chunking --build fixed256    # recipes_fixed256: 256-token windows with 64 tokens of overlap
python -m rag.search "chicken rice spinach" --chunking sections
```

Search on them is dense only: the best chunk per recipe counts, and whole recipes come back (read from the main
collection, with `matched_chunk`). Every chunk carries its recipe's filter fields, so the filters are the same;
`--refresh` re-copies them to every chunk collection, and `--check` verifies them.

**Add scraped recipes** to an index that is already built (new-data ingestion). The input is the file written by
`scripts/scrape_recipes.py`; only its recipes are embedded, so there is no rebuild:

```
python -m rag.ingest data/scraped_recipes.jsonl --dry-run   # what would be added, nothing written
python -m rag.ingest data/scraped_recipes.jsonl
```

- Allergens and tags are recomputed from the recipe's own text; the file's values are not trusted. Every scraped recipe
  is `unverified`, so it never reaches a user with allergies.
- A page scraped again replaces its earlier version. A recipe the index already has under another id (same page, or same
  title and ingredients) is left out, which also keeps copies of the test recipes out. So are incomplete rows.
- A nutrition label whose calories don't fit its macros (15% or more off, the dataset's own rule) is dropped; the recipe stays.
- `--recreate` deletes scraped recipes too: run the ingestion again afterwards. `--refresh` keeps them.
- They go into the main collection only, not into the R1 chunk collections. Rerunning an experiment on an index with
  scraped recipes in it can give other results than the ones reported in section 3.4.

**6. Check the allergen filter** (after every rebuild, refresh or ingestion):

```
python -m rag.search --check
```

It checks every recipe in the index: stored allergens must match the recipe's own text, `allergen_status` must match
the allergen file, stored tags must match the current tag rules, every recipe must have a BM25 vector (or none yet),
the sample queries run in every available mode, and for each allergen (and
some common combinations) the recipes that pass the filter must be exactly the safe ones. It exits with code 1 on any
failure.

**7. Run experiments R1 and R3** (needs the BM25 vectors and both chunk collections; about 20 minutes, plugged in
with other apps closed, since every query is timed):

```
python -m rag.experiments                                   # 5 setups x 1,760 requests
python -m rag.experiments --setups baseline bm25 --limit 50 # a quick try
```

Every request in `data/golden_v2.jsonl` (560 cases with profiles) and `data/eval_examples.jsonl` (1,200 first-set
requests) goes through `search_recipes` in five setups: `baseline` (one chunk per recipe, dense), `sections` and
`fixed256` (R1), `bm25` and `hybrid` (R3). The query is the raw request (craving, mood tags as words, ingredients);
profile allergens and dislikes, and diet tags, are filters exactly as in the tool; tag boosts are off; the 1,200 golden
recipes are excluded. The setups run interleaved: all five on one request, in an order that rotates from request to
request, before the next request. A slow patch of the laptop then slows every setup alike instead of one, so their
latencies stay comparable. A dropped connection to Qdrant is retried once. It writes into `results/rag/`:

- `runs/<setup>.jsonl`: per request, the query, filters, time in ms, top 10 (`recipe_id`, score, title), what was
  relaxed, and any leaked or unverified recipe (checked again against what came back).
- `pool.jsonl`: per request, the union of every setup's top 10 with each setup's rank: the recipes to label for
  nDCG@5 and Precision@5 in week 10.
- `summary.json`: per setup and set, the leak rate, recipes returned, requests short of k or relaxed, p50 and p95
  latency, and the top-10 overlap with the baseline. It exits with code 1 if any setup leaked.

**8. Experiment R4, labels and scoring.** R4 calls the SLM before retrieval, so it runs on the labelling sample only.
It needs an OpenAI-compatible server: LM Studio with `qwen3.5-4b` (Q4_K_M) by default, or Ollama with `--llm-url
http://localhost:11434/v1 --llm-model qwen3.5:4b`.

```
python -m rag.labelling sample      # 150 golden set v2 requests, fixed seed -> results/rag/sample.json
python -m rag.experiments --sets golden_v2 --setups baseline rewrite hyde --cases results/rag/sample.json --out results/rag/r4
python -m rag.labelling file        # every setup's top 5 for the sample -> results/rag/labels/to_label.csv
python -m rag.score                 # after grading -> nDCG@5, Precision@5, bootstrap intervals, the decision
python -m rag.spotcheck build       # 268 rows of 20 requests to grade by hand -> results/rag/labels/spot_check.csv
python -m rag.spotcheck compare     # human vs AI grades: agreement, kappa, nDCG@5 per setup on both
```

The grades in `results/rag/labels/labels.csv` were made by Claude agents. The spot check has a person grade a part of
the same rows blind, and compares the two. Result (Dec 28): the human grades didn't confirm the setups the AI grades
favour, so the baseline stays (`docs/MILESTONE2.md`, section 3.4).

- `rewrite`: the SLM turns the request into `{"query", "exclude", "tags"}`; the query is searched, `exclude` is added
  to the filters (an allergen word becomes a hard filter), diet tags become filters. `hyde`: the SLM writes a short
  made-up recipe, embedded like an indexed recipe and searched. A missing or unusable answer falls back to the raw
  query and is counted. Profile allergens are hard filters whatever the model writes.
- The model's answers are cached in `results/rag/r4/llm.jsonl` with their time (`slm_ms`), so retrieval can be rerun
  without calling the model. The summary reports the model call next to retrieval latency.
- Grading instructions for the labels are in [docs/retrieval-labels.md](docs/retrieval-labels.md). The scorer
  applies the rule from section 3.4: a setup replaces the baseline only with 0 leaks, nDCG@5 at least 0.02 higher, a
  95% interval above zero and p95 retrieval latency within 1 s.

**The `search_recipes` tool** (what the MCP server exposes; the logic is in `tool.py`):

```python
from rag.tool import search_recipes

result = search_recipes("slow cooker chicken", profile_id="demo", exclude=["olives"], shown_ids=[], k=5,
                        tags=["gluten_free", "spicy"])
for r in result.recipes:
    print(r.title, r.score, r.allergens, r.allergen_status, r.url)
print(result.relaxed)   # dislikes and diet tags that had to be let go because too few recipes were left
```

- The profile's allergens, and words in `exclude` that are tagged allergens ("dairy"), are hard filters, never relaxed.
  When there are any, only recipes with `allergen_status` "verified" come back (section 3.3 of the plan): a recipe is
  unverified when an allergen appears only in its steps or too few of its ingredient lines were recognised, so its
  allergens can't be vouched for.
- The profile's dislikes and the other `exclude` words remove recipes whose ingredient lines or steps contain them
  (singular and plural; every word of a phrase like "green peppers"). Diet tags in `tags` (`vegetarian`, `vegan`,
  `dairy_free`, `gluten_free`) keep only recipes that have them. If fewer than k recipes are left, the rest are filled
  without both, and the dislikes those recipes contain and the diet tags they lack are listed in `relaxed`.
- The other `tags` (`high_protein`, `high_carb`, `low_carb`, `keto`, `low_calorie`, `spicy`) remove nothing: the 50
  best filtered recipes are re-ranked with +0.05 on the score per matching tag. An unknown tag raises `UnknownTag`.
- `shown_ids` never come back. With the environment variable `NIBBLE_EVAL_MODE=1`, the 1,200 golden-set recipes never
  come back either (set it on the server for evaluation runs).
- Errors: unknown profile (`KeyError`), empty query or `k` outside 1 to 10 (`ValueError`), unknown tag (`UnknownTag`),
  a profile allergen that can't be filtered, also when the index hasn't been refreshed for it or has no
  `allergen_status` yet (`UnfilterableAllergen`), or a word that isn't an allergen at all (`UnknownAllergen`).

Lower level, without profiles: `rag.search.search(query, k, exclude_allergens, exclude_recipe_ids, exclude_eval_set,
dislikes, tags, mode, chunking, as_document)` returns each hit as the full stored recipe plus its `score`.
`search_recipes` also takes `mode`, `chunking` and `as_document` (keyword only, for the experiments; the MCP server
leaves them at dense, recipe and off). From the command line:
`python -m rag.search "chicken dinner" --no milk --tags vegan spicy`.

**Tests** (no Docker needed: they build a throwaway in-memory index of 150 test recipes, about a minute):

```
python -m unittest discover -s tests -t . -v
```

## Files

| File | What it does |
| --- | --- |
| `common.py` | Settings (Qdrant URL and collection from `config.yaml`), embedding model, point IDs |
| `load.py` | Reads the pool or the test set into one shape; adds tags, allergens, the word list and the test-set flag; builds the text that is embedded |
| `build_index.py` | Creates the collection and payload indexes, embeds every recipe, uploads; `--refresh` re-tags in place |
| `ingest.py` | Adds scraped recipes to the existing index: duplicates and incomplete rows left out, `--dry-run` |
| `search.py` | Search with filters (allergens, dislikes, diet tags, recipes already shown, test set) in dense, BM25 or hybrid mode, and the allergen filter checks |
| `chunking.py` | The R1 chunk collections (`sections`, `fixed256`): build, grouped search, payload sync and check |
| `tool.py` | `search_recipes`: profile in, top k safe recipes out (wrapped by `mcp_server/server.py`) |
| `experiments.py` | Experiments R1, R3 and R4: test requests through each setup, top 10 and time saved, labelling pool, summary |
| `rewrite.py` | R4: the SLM rewrite and HyDE prompts, the model client, answer parsing and cache |
| `labelling.py` | The labelling sample and the file of recipes to grade; reads the grades back |
| `score.py` | nDCG@5, Precision@5, paired bootstrap intervals and the decision rule |
| `spotcheck.py` | The human spot check of the AI-made labels: the file to grade, agreement and kappa, setups rescored |
| `../tests/test_rag_scoring.py` | Tests for R4 parsing, the labelling file, the scorer and the spot check (no Qdrant needed) |
| `../tests/test_rag_tool.py` | Tests for the tool, on an in-memory index |
| `../tests/test_rag_ingest.py` | Tests for adding scraped recipes, on an in-memory index |

## Reports

- [Week 7: recipe index in Qdrant](docs/week7-rag-index.md): setup, data, allergen filter results, open issues.
- [Grading retrieved recipes](docs/retrieval-labels.md): how to grade the pooled top 5 of R1, R3 and R4, and how to
  score them.
