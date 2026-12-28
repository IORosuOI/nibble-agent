"""Training data in the pipeline's adapt format (docs/MILESTONE2.md section 5).

The fine-tuned model is used in one place: the adapt step of agent/pipeline.py, which gets a retrieved recipe plus the
user's request and profile and returns the adapted recipe as JSON. This script runs the real pipeline on training
requests and keeps the adaptations that pass every check, so the training examples have exactly the prompt the model
sees in the app (rejection sampling with the base model as teacher).

    NIBBLE_EVAL_MODE=1 python scripts/build_adapt_train.py --n 1500
    NIBBLE_EVAL_MODE=1 python scripts/build_adapt_train.py --n 1500 --model qwen3.5:4b --seed 11

Needs Qdrant with the index built and Ollama serving the model. NIBBLE_EVAL_MODE=1 keeps the golden-set recipes out of
retrieval. Output: data/adapt_train.jsonl and data/adapt_val.jsonl (about 5% of rows, chosen by recipe id), in the same
`messages` format as data/train_examples.jsonl, so training/train_qlora.py reads them directly:
    python training/train_qlora.py --train data/adapt_train.jsonl --val data/adapt_val.jsonl
The script appends and skips requests already done, so it can be stopped and restarted.

Requests: the ingredients and mood tags of a training example (data/train_examples.jsonl), a random profile (allergens
from the 14 EU families, dislikes) and that training recipe marked as already shown, so retrieval returns a different
recipe and the model has to adapt it. An answer is kept when the pipeline accepts it on the first recipe it tries and
it also passes the filters in keep() (dislikes absent, no notes or options in list items, most source ingredients kept).
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.pipeline import run  # noqa: E402
from recipe_eval.prompt import parse_response, target_json  # noqa: E402

TRAIN_FILE, VAL_FILE = ROOT / "data" / "adapt_train.jsonl", ROOT / "data" / "adapt_val.jsonl"
# Frequencies roughly follow the golden set v2 profiles; lupin, molluscs and sulphites are rare in recipes.
ALLERGENS = ["gluten"] * 6 + ["milk"] * 5 + ["egg"] * 4 + ["tree_nut"] * 4 + ["peanut"] * 4 + ["crustaceans"] * 4 + \
            ["fish"] * 3 + ["soy"] * 3 + ["sesame"] * 2 + ["mustard", "celery"]
DISLIKES = ["mushrooms", "onion", "garlic", "cilantro", "olives", "tomato", "bell pepper", "spinach", "eggplant",
            "zucchini", "coconut", "raisins", "blue cheese", "anchovies", "celery", "cucumber", "honey", "cinnamon",
            "ginger", "beets", "brussels sprouts", "peas", "pork", "lamb", "tofu"]
# Notes the model invents ("(omit if unavailable)", "substitute: shallot"). Notes copied from the source recipe, such as
# "(optional)" or "or to taste", are normal recipe text and are kept.
NOTE = re.compile(r"\b(omit|if unavailable|if available|substitut\w*|instead of|optional additions?)\b", re.I)


def profile_for(rng, pantry):
    n_all = rng.choices([0, 1, 2], weights=[4, 4, 2])[0]
    n_dis = rng.choices([0, 1, 2], weights=[5, 3, 2])[0]
    pantry_text = " ".join(pantry).lower()
    dislikes = [d for d in rng.sample(DISLIKES, n_dis) if d not in pantry_text]   # nobody dislikes what they listed
    return {"allergens": sorted(set(rng.sample(ALLERGENS, n_all))), "dislikes": dislikes}


def words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def keep(recipe, source_ingredients, profile):
    """(ok, reason). Extra filters on top of the pipeline's own checks."""
    ings, steps = recipe["ingredients"], recipe["steps"]
    if len(ings) < 2 or not steps:
        return False, "too short"
    for d in profile["dislikes"]:
        if any(words(d) <= words(line) for line in ings):
            return False, f"dislike kept: {d}"
    if any(NOTE.search(item) for item in ings + steps):
        return False, "note or option in a list item"
    if source_ingredients and len(ings) < 0.6 * len(source_ingredients):
        return False, "dropped too many ingredients"
    return True, None


def split_of(recipe_id):
    return "val" if int(hashlib.md5(recipe_id.encode()).hexdigest(), 16) % 20 == 0 else "train"


def done_ids():
    ids = set()
    for f in (TRAIN_FILE, VAL_FILE):
        if f.exists():
            ids |= {json.loads(line)["recipe_id"] for line in open(f, encoding="utf-8") if line.strip()}
    return ids


def source_ingredients(messages):
    """The retrieved recipe's ingredient lines, from the 'Recipe:' block of the adapt prompt."""
    user = messages[-1]["content"]
    try:
        return json.loads(user.split("Recipe:\n", 1)[1])["ingredients"]
    except (IndexError, ValueError, KeyError):
        return []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=1500, help="examples to keep in total (train + val)")
    ap.add_argument("--model", default=None, help="Ollama model name (default: config.yaml)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--source", default="data/train_examples.jsonl")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    rows = [json.loads(line) for line in open(ROOT / args.source, encoding="utf-8") if line.strip()]
    rng.shuffle(rows)
    done = done_ids()
    kept, tried, rejected, start = len(done), 0, {}, time.time()
    print(f"{kept} examples already kept; target {args.n}")

    for row in rows:
        if kept >= args.n:
            break
        if row["recipe_id"] in done:
            continue
        request = {"ingredients": row["request"]["ingredients"], "tags": row["request"]["tags"], "craving": None}
        profile = profile_for(rng, request["ingredients"])
        tried += 1
        result = run(request, profile, model=args.model, shown_ids=[row["recipe_id"]])
        if "Error executing tool" in (result["reason"] or ""):
            sys.exit(f"stopped: a tool failed ({result['reason']}). Is Qdrant running? kept {kept} so far")
        adapts = [s for s in result["trace"] if s["step"] == "adapt"]
        if result["status"] != "recipe" or result["attempts"] != 1 or not adapts:
            reason = "refused" if result["status"] != "recipe" else "first recipe failed a check"
        else:
            step = adapts[0]
            recipe = parse_response(step["raw"])   # the model's own answer, before the code scales the amounts
            ok, reason = keep(recipe, source_ingredients(step["messages"]), profile)
            if ok:
                out = {"recipe_id": row["recipe_id"], "source_recipe_id": step["source_recipe_id"],
                       "request": request, "profile": profile, "model": args.model,
                       "warnings": [w["message"] for w in result["warnings"]],
                       "messages": step["messages"] + [{"role": "assistant", "content": target_json(recipe)}]}
                path = VAL_FILE if split_of(row["recipe_id"]) == "val" else TRAIN_FILE
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(out, ensure_ascii=False) + "\n")
                kept += 1
        if reason:
            rejected[reason.split(":")[0]] = rejected.get(reason.split(":")[0], 0) + 1
        if tried % 10 == 0 or kept >= args.n:
            mins = (time.time() - start) / 60
            print(f"kept {kept}/{args.n} | tried {tried} this run | {mins:.0f} min | rejected {rejected}", flush=True)
    print(f"done: {kept} examples in {TRAIN_FILE.name} and {VAL_FILE.name}; rejected this run: {rejected}")


if __name__ == "__main__":
    main()
