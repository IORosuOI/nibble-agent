# UI API

This document describes a proposed JSON API contract for the Nibble UI. It covers profile management and the recipe workflows. The current HTML prototype keeps profiles and recipes in browser memory and does not call a backend.

## Conventions

- All endpoints use the `/api` base path.
- Requests with a body use `Content-Type: application/json`; successful responses return JSON.
- Errors use the shared `Error` model documented below.

## Shared Data Models

### Profile

`id` identifies the profile; the UI creates one for new profiles. The other fields match the profile editor and picker.

```json
{
  "id": "p1732992000000",
  "name": "Ana",
  "allergens": ["lactose"],
  "dislikes": ["mushrooms"],
  "likes": ["garlic", "lemon", "spicy food"]
}
```

`allergens`, `dislikes`, and `likes` are arrays of strings and may be empty.

### Recipe

The required recipe fields match the JSON requested by `recipe_eval/prompt.py`. `id` and the optional display fields support recipe cards in the UI.

```json
{
  "id": "r1",
  "title": "One-pot lemon garlic chicken with spinach rice",
  "servings": 2,
  "ingredients": ["300 g chicken thighs", "150 g basmati rice", "100 g spinach"],
  "steps": ["Brown the chicken in a pot.", "Cook the rice, then stir in the spinach."],
  "time": 35,
  "tags": ["comforting", "one pot", "high protein"],
  "src": "Adapted from a saved web recipe",
  "pairing": "Garlic with lemon",
  "notes": [],
  "label": "Original"
}
```

- `title` is a string; `servings` is a number or `null`; `ingredients` and `steps` are arrays of strings.
- `id`, `time`, `tags`, `src`, `pairing`, `notes`, and `label` are UI-specific display metadata. `time`, `tags`, `src`, and `pairing` may be `null` when unavailable.
- A model refusal is represented by `{"refusal": "short reason"}` instead of a recipe.

### Error

All API errors use this JSON shape:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Profile name is required."
  }
}
```

Common statuses are `400` for invalid input, `404` for a missing profile, and `500` for an unexpected server error.

## Profiles

### List profiles

`GET /api/profiles`

Returns all profiles available to the current user. This populates the UI's saved-profile picker. No request body.

Example response:

```json
{
  "profiles": [
    {
      "id": "p1",
      "name": "Ana",
      "allergens": ["lactose"],
      "dislikes": ["mushrooms"],
      "likes": ["garlic", "lemon", "spicy food"]
    }
  ]
}
```

### Load a profile

`GET /api/profiles/{profile_id}`

Returns the profile selected by its ID. No request body.

Example response:

```json
{
  "id": "p1",
  "name": "Ana",
  "allergens": ["lactose"],
  "dislikes": ["mushrooms"],
  "likes": ["garlic", "lemon", "spicy food"]
}
```

### Create a profile

`POST /api/profiles`

The profile editor requires a non-empty name and allows each preference list to be empty. The prototype creates an ID in the browser (`p` followed by a timestamp), so the request includes the ID.

Example request:

```json
{
  "id": "p1732992000000",
  "name": "Ana",
  "allergens": ["lactose"],
  "dislikes": ["mushrooms"],
  "likes": ["garlic", "lemon", "spicy food"]
}
```

Example response (`201 Created`):

```json
{
  "id": "p1732992000000",
  "name": "Ana",
  "allergens": ["lactose"],
  "dislikes": ["mushrooms"],
  "likes": ["garlic", "lemon", "spicy food"]
}
```

### Update a profile

`PUT /api/profiles/{profile_id}`

The profile editor allows changing the name and all three preference lists. The profile ID comes from the path.

Example request:

```json
{
  "name": "Ana",
  "allergens": ["milk", "peanuts"],
  "dislikes": ["mushrooms"],
  "likes": ["garlic", "lemon"]
}
```

Example response:

```json
{
  "id": "p1",
  "name": "Ana",
  "allergens": ["milk", "peanuts"],
  "dislikes": ["mushrooms"],
  "likes": ["garlic", "lemon"]
}
```

### Select a profile

`PUT /api/profiles/active`

The UI triggers this when the user selects a saved profile and presses **Use this profile**. The prototype stores the choice in browser memory; this endpoint provides a backend contract for associating the active profile with the current user or session.

Example request:

```json
{
  "profile_id": "p1"
}
```

Example response:

```json
{
  "active_profile": {
    "id": "p1",
    "name": "Ana",
    "allergens": ["lactose"],
    "dislikes": ["mushrooms"],
    "likes": ["garlic", "lemon", "spicy food"]
  }
}
```

## Recipe Request

### Generate a recipe

`POST /api/recipe`

The UI triggers this when the user submits the recipe form after choosing a profile. The request includes the selected profile and every form value: pantry ingredients, free-text craving, and serving count. The prototype derives matching tags from the craving with `parseCraving`; clients send the craving text, not derived `filters`. The backend can adapt this to the recipe prompt schema (`ingredients`, `tags`, optional `craving`, and profile `allergens`/`dislikes`) used by `recipe_eval/prompt.py`.

Constraints from the UI:

- Require at least one pantry ingredient or a non-empty craving.
- `servings` is an integer from 1 through 12.
- The prototype excludes recipes that conflict with profile allergens or dislikes. It sends `likes` as part of the profile context, but the current candidate scorer and `recipe_eval/prompt.py` do not use likes; a backend may treat them as soft preferences rather than hard constraints.
- The model recipe output has `title` (string), `servings` (number), `ingredients` (string array), and `steps` (string array). The API adds `id` for UI tracking. If no safe recipe is possible due to allergens, the model may return a refusal instead.

Example request:

```json
{
  "profile": {
    "id": "p1",
    "name": "Ana",
    "allergens": ["lactose"],
    "dislikes": ["mushrooms"],
    "likes": ["garlic", "lemon", "spicy food"]
  },
  "pantry": ["chicken", "rice", "spinach"],
  "craving": "Something comforting, with only one pot to wash",
  "servings": 2
}
```

Example successful response:

```json
{
  "id": "r1",
  "title": "One-pot lemon garlic chicken with spinach rice",
  "servings": 2,
  "ingredients": [
    "300 g chicken thighs",
    "150 g basmati rice",
    "100 g spinach",
    "2 cloves garlic",
    "1/2 lemon"
  ],
  "steps": [
    "Brown the chicken in a pot.",
    "Add rice and liquid, cover, and cook until tender.",
    "Stir in spinach, garlic, and lemon before serving."
  ]
}
```

Example refusal response:

```json
{
  "refusal": "I couldn't make a recipe that avoids the listed allergens."
}
```

The refusal shape follows `recipe_eval/prompt.py`. Invalid requests use the shared `Error` response model (for example, `400 Bad Request` when both pantry and craving are empty).

## Reroll

### Generate another recipe

`POST /api/recipe/reroll`

The UI triggers this when the user selects **Another recipe**. It resubmits the current profile and form values, and includes recipe IDs already shown so the backend can avoid returning duplicates. The same pantry/craving and serving constraints as `POST /api/recipe` apply.

Example request:

```json
{
  "profile": {
    "id": "p1",
    "name": "Ana",
    "allergens": ["lactose"],
    "dislikes": ["mushrooms"],
    "likes": ["garlic", "lemon", "spicy food"]
  },
  "pantry": ["chicken", "rice", "spinach"],
  "craving": "Something comforting, with only one pot to wash",
  "servings": 2,
  "exclude_recipe_ids": ["r1", "r2"]
}
```

Example response:

```json
{
  "id": "r3",
  "title": "Ginger chicken, spinach and rice soup",
  "servings": 2,
  "ingredients": [
    "240 g chicken thighs",
    "80 g basmati rice",
    "100 g spinach",
    "2 cloves garlic",
    "1 tbsp fresh ginger"
  ],
  "steps": [
    "Bring stock to a simmer with garlic and ginger.",
    "Poach the chicken until cooked through, then shred it.",
    "Add rice and simmer until tender. Return the chicken and stir in spinach."
  ]
}
```

The response uses the same recipe JSON fields as `POST /api/recipe`, with a new `id` that can be excluded in a later reroll.

## Swap Ingredient

### Swap an ingredient

`POST /api/recipe/swap`

The UI opens swap options from a predefined substitute list for each ingredient. Options already present in the recipe are omitted, and options that conflict with the selected profile are disabled. The UI applies the selected swap to the current recipe version, then runs its safety and nutrition checks. `ingredient_index` is zero-based in the recipe's ordered `ingredients` array.

Example request:

```json
{
  "profile": {
    "id": "p1",
    "name": "Ana",
    "allergens": ["lactose"],
    "dislikes": ["mushrooms"],
    "likes": ["garlic", "lemon", "spicy food"]
  },
  "recipe": {
    "id": "r1",
    "title": "One-pot lemon garlic chicken with spinach rice",
    "servings": 2,
    "ingredients": [
      "300 g chicken thighs",
      "150 g basmati rice",
      "100 g spinach",
      "2 cloves garlic",
      "1/2 lemon"
    ],
    "steps": [
      "Brown the chicken in a pot.",
      "Add rice and liquid, cover, and cook until tender.",
      "Stir in spinach, garlic, and lemon before serving."
    ]
  },
  "ingredient_index": 1,
  "replacement": "quinoa"
}
```

Example response:

```json
{
  "id": "r1",
  "title": "One-pot lemon garlic chicken with spinach rice",
  "servings": 2,
  "ingredients": [
    "300 g chicken thighs",
    "150 g quinoa",
    "100 g spinach",
    "2 cloves garlic",
    "1/2 lemon"
  ],
  "steps": [
    "Brown the chicken in a pot.",
    "Add quinoa and liquid, cover, and cook until tender.",
    "Stir in spinach, garlic, and lemon before serving."
  ]
}
```

## Refine Recipe

### Refine the current recipe

`POST /api/recipe/refine`

The UI triggers this from a refine chip or a supported free-text refinement. The available chips and corresponding `operation` values are:

| UI chip | `operation` |
|---|---|
| Make it spicier | `spicier` |
| Make it richer | `richer` |
| Make it simpler | `simpler` |
| Less salt | `lesssalt` |
| More protein | `protein` |

The operation is applied to the selected recipe version and profile context; the UI then runs safety and nutrition checks and stores the result as a new version.

Example request:

```json
{
  "profile": {
    "id": "p1",
    "name": "Ana",
    "allergens": ["lactose"],
    "dislikes": ["mushrooms"],
    "likes": ["garlic", "lemon", "spicy food"]
  },
  "recipe": {
    "id": "r1",
    "title": "One-pot lemon garlic chicken with spinach rice",
    "servings": 2,
    "ingredients": [
      "300 g chicken thighs",
      "150 g basmati rice",
      "100 g spinach",
      "2 cloves garlic",
      "1/2 lemon"
    ],
    "steps": [
      "Brown the chicken in a pot.",
      "Add rice and liquid, cover, and cook until tender.",
      "Stir in spinach, garlic, and lemon before serving."
    ]
  },
  "operation": "protein"
}
```

Example response:

```json
{
  "id": "r1",
  "title": "One-pot lemon garlic chicken with spinach rice",
  "servings": 2,
  "ingredients": [
    "390 g chicken thighs",
    "150 g basmati rice",
    "100 g spinach",
    "2 cloves garlic",
    "1/2 lemon"
  ],
  "steps": [
    "Brown the chicken in a pot.",
    "Add rice and liquid, cover, and cook until tender.",
    "Stir in spinach, garlic, and lemon before serving."
  ]
}
```

## Saved Recipes

### Save a recipe

`POST /api/saved-recipes`

The UI triggers this when the user selects **Save recipe** on a card. Save the recipe thread and all its versions, including any swaps and refinements.

Example request:

```json
{
  "id": "t1",
  "profile_id": "p1",
  "servings": 2,
  "pantry": ["chicken", "rice", "spinach"],
  "versions": [
    {
      "id": "r1",
      "title": "One-pot lemon garlic chicken with spinach rice",
      "servings": 2,
      "ingredients": ["300 g chicken thighs", "150 g basmati rice", "100 g spinach"],
      "steps": ["Brown the chicken in a pot.", "Cook the rice, then stir in the spinach."],
      "label": "Original"
    },
    {
      "id": "r2",
      "title": "One-pot lemon garlic chicken with spinach rice",
      "servings": 2,
      "ingredients": ["390 g chicken thighs", "150 g basmati rice", "100 g spinach"],
      "steps": ["Brown the chicken in a pot.", "Cook the rice, then stir in the spinach."],
      "label": "More protein"
    }
  ]
}
```

Example response (`201 Created`):

```json
{
  "id": "t1",
  "saved": true,
  "saved_at": "2026-11-30T19:24:26Z"
}
```

### Get the saved recipes list

`GET /api/saved-recipes`

The UI triggers this when the user opens the **Saved** tab. Entries are ordered by most recently saved first and show the latest version's title, version count, and profile name.

Example request: no request body.

Example response:

```json
{
  "saved_recipes": [
    {
      "id": "t1",
      "title": "One-pot lemon garlic chicken with spinach rice",
      "profile": {"id": "p1", "name": "Ana"},
      "version_count": 2,
      "saved_at": "2026-11-30T19:24:26Z"
    }
  ]
}
```

When there are no saved recipes, `saved_recipes` is an empty array.

### Load a saved recipe

`GET /api/saved-recipes/{saved_recipe_id}`

The UI triggers this when the user opens an item from the saved list. The detail view shows all versions; the user can switch between them, refine the selected version, or unsave the thread.

Example request: no request body.

Example response:

```json
{
  "id": "t1",
  "profile": {
    "id": "p1",
    "name": "Ana",
    "allergens": ["lactose"],
    "dislikes": ["mushrooms"],
    "likes": ["garlic", "lemon", "spicy food"]
  },
  "servings": 2,
  "pantry": ["chicken", "rice", "spinach"],
  "saved_at": "2026-11-30T19:24:26Z",
  "versions": [
    {
      "id": "r1",
      "title": "One-pot lemon garlic chicken with spinach rice",
      "servings": 2,
      "ingredients": ["300 g chicken thighs", "150 g basmati rice", "100 g spinach"],
      "steps": ["Brown the chicken in a pot.", "Cook the rice, then stir in the spinach."],
      "label": "Original"
    },
    {
      "id": "r2",
      "title": "One-pot lemon garlic chicken with spinach rice",
      "servings": 2,
      "ingredients": ["390 g chicken thighs", "150 g basmati rice", "100 g spinach"],
      "steps": ["Brown the chicken in a pot.", "Cook the rice, then stir in the spinach."],
      "label": "More protein"
    }
  ]
}
```

### Unsave a recipe

`DELETE /api/saved-recipes/{saved_recipe_id}`

The UI triggers this when the user toggles **Saved** off on a recipe card, removing the item from the saved list.

Example request: no request body.

Example response:

```json
{
  "id": "t1",
  "deleted": true
}
```
