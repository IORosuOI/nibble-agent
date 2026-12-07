"""Experiment R4: query rewriting by the SLM before retrieval (docs/MILESTONE2.md section 3.4).

  raw      the request as one query (the baseline; rag.experiments.raw_query)
  rewrite  the SLM turns the request into {"query", "exclude", "tags"}: the query is searched, `exclude` is added to
           the filters (an allergen word becomes a hard filter, anything else a dislike), diet tags become filters
  hyde     the SLM writes a short made-up recipe in the index's own template, embedded like a recipe and searched

Both call the SLM once per request. The model's answers are cached per request and method (results/rag/r4/llm.jsonl)
with the time each took, so retrieval can be rerun without calling the model again. The profile's allergens are hard
filters whatever the model writes, and every returned recipe is checked for leaks again (rag.experiments).

The model is any OpenAI-compatible server, by default LM Studio with qwen3.5-4b (Q4_K_M, the same build as Ollama's
qwen3.5:4b), with thinking off and temperature 0.
"""
import json
import re
import time
from pathlib import Path

from .search import BOOST_TAGS, DIET_TAGS

LLM_URL = "http://localhost:1234/v1"   # LM Studio; Ollama is http://localhost:11434/v1
LLM_MODEL = "qwen3.5-4b"
METHODS = ("rewrite", "hyde")
PROMPT_VERSION = 2   # bump when a prompt changes, so cached answers of the old prompt aren't reused
TAGS = tuple(DIET_TAGS) + tuple(BOOST_TAGS)

REWRITE_PROMPT = f"""You turn a cooking request into a recipe search. Answer with one JSON object and nothing else:
{{"query": "...", "exclude": [...], "tags": [...]}}
- query: a short search text, at most 12 words, naming the kind of dish, its main ingredients and its style. Leave out
  anything the user does not want.
- exclude: only ingredients the request explicitly says to avoid ("no mushrooms", "without nuts"), as plain
  ingredient names. Never exclude an available ingredient. An empty list if the request doesn't say to avoid anything.
- tags: only from this list, and only when the request asks for it: {", ".join(TAGS)}.
Use only ingredients the user mentioned."""

HYDE_PROMPT = """Write a short, plausible recipe that fits the cooking request. Answer with exactly three lines:
the name of the dish
Ingredients: the ingredient names, separated by commas, without amounts
Directions: three to five short sentences
Use the available ingredients where they fit. Stay under 150 words."""

MAX_TOKENS = {"rewrite": 200, "hyde": 350}


def request_text(request):
    """The request as the model sees it: the same information as the raw query (craving, mood tags, ingredients)."""
    lines = []
    if request.get("craving"):
        lines.append(f"Craving: {request['craving'].strip()}")
    if request.get("tags"):
        lines.append(f"Wanted: {', '.join(t.replace('_', ' ') for t in request['tags'])}")
    if request.get("ingredients"):
        lines.append(f"Available ingredients: {', '.join(request['ingredients'])}")
    return "\n".join(lines)


def messages(request, method):
    system = {"rewrite": REWRITE_PROMPT, "hyde": HYDE_PROMPT}[method]
    return [{"role": "system", "content": system}, {"role": "user", "content": request_text(request)}]


def _strip(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"</?title>", "", text).strip()
    return re.sub(r"^```[a-z]*\s*|\s*```$", "", text).strip()


def parse_rewrite(text):
    """{"query": str, "exclude": [str], "tags": [known tags]} from the model's answer, or None if it isn't usable
    (the search then falls back to the raw query, and the fallback is counted)."""
    text = _strip(text)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("query"), str) or not d["query"].strip():
        return None
    exclude = d.get("exclude") or []
    tags = d.get("tags") or []
    if not isinstance(exclude, list) or not isinstance(tags, list):
        return None
    return {"query": d["query"].strip(),
            "exclude": [str(w).strip() for w in exclude if str(w).strip()],
            "tags": [t for t in (str(x).strip().lower().replace(" ", "_") for x in tags) if t in TAGS]}


def parse_hyde(text):
    """The made-up recipe text, or None if the model gave nothing usable."""
    text = _strip(text)
    return text if len(text.split()) >= 5 else None


class LLM:
    """An OpenAI-compatible chat model with thinking off. call(messages, max_tokens) -> (text, ms)."""

    def __init__(self, base_url=LLM_URL, model=LLM_MODEL, timeout=600):
        from openai import OpenAI
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key="local", timeout=timeout)

    def call(self, msgs, max_tokens):
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(model=self.model, messages=msgs, temperature=0,
                                                max_tokens=max_tokens, reasoning_effort="none")
        return r.choices[0].message.content or "", (time.perf_counter() - t0) * 1000


def load_cache(path):
    """{(case_id, method): record} from the cache file, for the current prompt version."""
    out = {}
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("prompt_version") == PROMPT_VERSION:
                        out[(r["case_id"], r["method"])] = r
    return out


def generate(cases, methods, llm, cache_path, report=True):
    """Ask the model for every (case, method) not in the cache yet; each answer is appended to the cache as soon as
    it arrives, so an interrupted run resumes where it stopped. Returns the cache as {(case_id, method): record}."""
    cache = load_cache(cache_path)
    todo = [(c, m) for c in cases for m in methods if (c["case_id"], m) not in cache]
    if not todo:
        return cache
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    llm.call([{"role": "user", "content": "Say OK."}], 5)   # load the model before timing
    t0 = time.perf_counter()
    with open(cache_path, "a", encoding="utf-8") as f:
        for i, (case, method) in enumerate(todo, 1):
            try:
                text, ms = llm.call(messages(case["request"], method), MAX_TOKENS[method])
                error = None
            except Exception as e:   # recorded; the search falls back to the raw query
                text, ms, error = "", None, f"{type(e).__name__}: {e}"
            rec = {"case_id": case["case_id"], "method": method, "model": llm.model, "prompt_version": PROMPT_VERSION,
                   "text": text, "slm_ms": None if ms is None else round(ms, 1), "error": error}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            cache[(case["case_id"], method)] = rec
            if report:
                left = (time.perf_counter() - t0) / i * (len(todo) - i)
                print(f"  model: {i}/{len(todo)} answers, about {left / 60:.0f} min left", end="\r", flush=True)
    if report:
        print(f"\n  model: {len(todo)} answers in {(time.perf_counter() - t0) / 60:.1f} min")
    return cache


def search_input(request, method, cached):
    """What the search gets for this method: (query, extra exclude words, extra tags, as_document, fallback)."""
    from .experiments import raw_query
    if method == "rewrite":
        rw = parse_rewrite(cached["text"]) if cached else None
        if rw:
            return rw["query"], rw["exclude"], rw["tags"], False, False
    elif method == "hyde":
        doc = parse_hyde(cached["text"]) if cached else None
        if doc:
            return doc, [], [], True, False
    return raw_query(request), [], [], False, method != "raw"
