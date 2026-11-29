# safety

> Allergen taxonomy, poisonous blocklist, nutrition and cooking checks (section 6).

---

## Components

* **`allergens.py`** — checks all 14 EU allergen families, also compound ingredients and derivatives
* **`check_safety.py`** — uses the 2 json files to determine whether the recipe is being cooked safe, with enough inner temperature and doesn't contain unsafe, poisonous or inedible ingredients.
* **`cooking_rules.json`** — json structured database with the minimum inner temperature for mainly meat based ingredient types. Links to various food safety references based on EU, US and Romania jurisdictions
* **`poisonous_inedible_blocklist.json`** — large json containing prohibited ingredients (ex: Amanita phalloides), conditionally unsafe ingredients which could cause harm if cooked improperly (ex: red kidney beans) along with various food safety hazards. All were documented in sources based of on various european and US juridictions and World Health Organization documents.

---

## How to run the tests locally (in 'nibble-agent' directory)

* **for `check_safety.py`:**

  ```bash
  python -m unittest -v tests/test_check_safety.py
  ```

* **for `allergens.py:`:**

  ```bash
  python -m unittest -v tests/test_allergens_v2.py
  ```

---

**Owner: Marius**
