# UI API

This document describes the JSON API contract for the Nibble UI. The current HTML prototype keeps profiles and recipes in browser memory and does not call a backend.

## Conventions

- All endpoints use the `/api` base path.
- Requests with a body use `Content-Type: application/json`; successful responses return JSON.
- Errors use a consistent envelope:

  ```json
  {
    "error": {
      "code": "VALIDATION_ERROR",
      "message": "Profile name is required."
    }
  }
  ```

- Common error statuses are `400` for invalid input, `404` for a missing profile, and `500` for an unexpected server error.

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

## Profiles

### List profiles

`GET /api/profiles`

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

The client may provide the `id` as the prototype does; otherwise the server assigns one.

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
