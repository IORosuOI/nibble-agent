# safety

Allergen taxonomy, poisonous blocklist, nutrition and cooking checks (section 6).

allergens.py - checks all 14 EU allergen families, also compound ingredients and derivatives

check_safety.py - uses the 2 json files to determine whether the recipe is being cooked safe, with enough inner temperature and doesn't contain unsafe, poisonous or inedible ingredients.

cooking_rules.json - json structured database with the minimum inner temperature for mainly meat based ingredient types. Links to various food safety references based on EU, US and Romania jurisdictions


poisonous_inedible_blocklist.json - large


How to run the tests locally (in .. directory)
for check_safety.py:
python -m unittest -v tests/test_check_safety.py
OR
pytest -v tests/test_check_safety.py
if you have pytest installed

Owner: Marius
