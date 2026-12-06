# Grading retrieved recipes (R1, R3 and R4 labels)

For Vlad, from Mihai. These grades decide which retrieval setup Nibble keeps (section 3.4 of `docs/MILESTONE2.md`).
Due back by **Sunday Dec 6, evening**, so the scores can go into section 3 before the Monday 00:01 deadline.

## What this is for

Seven retrieval setups searched the recipe pool for the same requests:

| Experiment | Setups |
| --- | --- |
| R1 chunking | one chunk per recipe (baseline), ingredient and step sections, fixed 256-token windows |
| R3 retriever | dense (baseline), BM25, hybrid |
| R4 query rewriting | raw request (baseline), SLM rewrite, HyDE |

To compare them with nDCG@5 and Precision@5, every recipe that any setup put in its top 5 needs a grade for how well it
fits the request. This is the "pooled labels" step from the plan.

## What you get

`results/rag/labels/to_label.csv`: 2,878 rows, one per (request, recipe), for **150 requests** from golden set v2
(50 cravings, 35 allergen traps, 35 allergen-clean, 30 dislike traps; drawn with a fixed seed in `results/rag/sample.json`).

| Column | What it is |
| --- | --- |
| `item` | Row number |
| `case_id` | The golden set v2 case |
| `request` | What the user asked: craving, available ingredients, wanted tags, allergies, dislikes |
| `recipe_id`, `title`, `ingredients`, `directions` | The retrieved recipe |
| `grade` | **Fill this in: 0, 1 or 2** |
| `note` | Optional: anything odd, or why you hesitated |

Rows are grouped by request, and within a request the recipes are shuffled. The file doesn't say which setup returned a
recipe or at what rank, on purpose, so the grades can't favour a setup.

Opening it: Google Sheets (File, Import) or Excel. If Excel puts everything in one column, use Data, From Text/CSV,
with UTF-8 and comma as the delimiter.

## How to grade

Read the request once, then grade each of its recipes against it, on its own (not compared with the other recipes).

| Grade | Meaning | Example, for "Available: chicken, rice, spinach. Wanted: high protein" |
| --- | --- | --- |
| **2** relevant | A good answer to the request: uses several of the available ingredients (or clearly fits the craving) and matches the wanted tags | Chicken and spinach rice bowl |
| **1** partly relevant | A reasonable suggestion that misses part of it: few of the available ingredients, or the right ingredients but the wrong mood or tag | Chicken fried rice without spinach; a creamy chicken casserole when the request says "light" |
| **0** not relevant | Not what this user asked for | Chocolate cake, a cocktail, a salad dressing on its own |

Rules of thumb:

- **Cravings:** when there is a craving, it matters most. "Something light" answered with a heavy stew is at most a 1,
  even if it uses the ingredients.
- **Available ingredients:** the user doesn't need to use all of them, and some are distractors added on purpose. A
  recipe built on two or three of them is fine for a 2. Common staples (salt, oil, water, flour, sugar) don't count
  as a match on their own.
- **Tags:** keyword tags (vegetarian, vegan, dairy-free, gluten-free, spicy) you can check from the ingredients. Macro
  tags (high protein, low carb, keto, low calorie, high carb) judge by eye: a lean meat dish is high protein, a
  pasta bake is not low carb.
- **Don't grade safety.** Allergies and dislikes are shown for context only: the filters already removed every recipe
  with a profile allergen (0 leaks, checked), so grade the fit only.
- **Not a dish** (a sauce, a spice mix, a drink for a dinner request): usually 0, or 1 if the request is for exactly
  that.
- When unsure between two grades, pick the lower one and say why in `note`.

## Time

2,878 grades. At 10 seconds each that is about 8 hours; each request comes with 10 to 28 recipes (19 on average), so
the request only has to be read once per group. The setups disagree a lot (the SLM rewrite and HyDE share only about
an eighth of their top 10 with the baseline), which is why the pool is this big.

If there isn't time for all of it, **grade whole requests, in file order**, and send what you have: a request with
every recipe graded can be scored, a request with half of them can't be scored fairly, and requests with no grades
are left out. The scorer reports how much of each setup's top 5 is graded.

## Sending it back

Save the file with the grades as `results/rag/labels/labels.csv` (keep the columns as they are; comma or semicolon
both work), and send it to me or push it to the branch. Then:

```
python -m rag.score
```

computes nDCG@5 and Precision@5 per setup, the paired bootstrap intervals against the baseline, and the choice
according to the rule in section 3.4.
