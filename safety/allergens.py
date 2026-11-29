"""
Wrapper de siguranta peste recipe_eval.allergens pentru verificarea profilului de alergeni.

Returneaza tuple (status, culpable_items):
  - ("BLOCK", [...])   -> Alergeni din profil detectati direct in ingrediente sau pasi.
  - ("UNKNOWN", [...]) -> Ingrediente lipsa/invalide sau alergen necunoscut in profil.
  - ("WARN", [...])    -> Urme ("may contain" / "traces"), ingrediente optionale sau ambigue.
  - ("PASS", [])       -> Niciun alergen din profil detectat.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from recipe_eval.allergens import (
    allergens_in_line,
    leaks,
    normalize_allergen,
    normalize_allergens,
)

# Formulari care indica urme / contaminare incrucisata sau caracter optional
_TRACE_OR_OPTIONAL_RE = re.compile(
    r"\b(?:"
    r"may contain|traces? of|trace amounts?|cross[- ]?contact|"
    r"shared equipment|same facility|processed in a facility|optional"
    r")\b",
    re.IGNORECASE,
)

# Termeni generici ambigui care pot ascunde un alergen din profil daca nu sunt calificati
_AMBIGUOUS_ALLERGEN_HINTS: dict[str, tuple[re.Pattern[str], Optional[re.Pattern[str]]]] = {
    "soy": (
        re.compile(r"\blecithin\b", re.IGNORECASE),
        re.compile(r"\b(?:sunflower|rapeseed|canola)\s+lecithin\b", re.IGNORECASE),
    ),
    "egg": (
        re.compile(r"\blecithin\b", re.IGNORECASE),
        re.compile(r"\b(?:sunflower|rapeseed|canola|soy|soya)\s+lecithin\b", re.IGNORECASE),
    ),
    "celery": (
        re.compile(r"\b(?:stock|broth|seasoning|spices?|natural flavo(?:u)?rs?)\b", re.IGNORECASE),
        None,
    ),
    "mustard": (
        re.compile(r"\b(?:seasoning|spices?|salad dressing|marinade)\b", re.IGNORECASE),
        None,
    ),
}


def _extract_line_text(item: Any) -> Optional[str]:
    """Extrage textul analizabil dintr-un ingredient (str sau dict). Intoarce None daca e invalid."""
    if isinstance(item, str):
        text = item.strip()
    elif isinstance(item, dict):
        parts = [
            str(item.get(k, "")).strip()
            for k in ("raw_name", "name", "ingredient", "state", "part", "notes")
            if item.get(k)
        ]
        text = " ".join(parts).strip()
    else:
        return None

    # Trebuie sa contina cel putin o litera pentru a fi un ingredient verificabil
    if not text or not re.search(r"[a-zA-Z]", text):
        return None
    return text


def _expand_wanted(normalized_codes: list[str]) -> set[str]:
    """Extinde convenience tag-ul 'shellfish' la 'crustaceans' si 'molluscs'."""
    wanted = set(normalized_codes)
    if "shellfish" in wanted:
        wanted |= {"crustaceans", "molluscs"}
    return wanted


def _is_ambiguous_hint(line: str, wanted_codes: set[str]) -> bool:
    """Verifica daca linia contine un termen generic ambiguu relevant pentru profilul utilizatorului."""
    for code in wanted_codes:
        hint = _AMBIGUOUS_ALLERGEN_HINTS.get(code)
        if not hint:
            continue
        include_pat, exclude_pat = hint
        if include_pat.search(line):
            if exclude_pat is None or not exclude_pat.search(line):
                return True
    return False


def check_allergens(
    ingredients: list,
    profile_allergens: list,
    steps: Optional[list] = None,
) -> tuple[str, list]:
    """
    Verifica ingredientele (si optional pasii) unei retete fata de alergenii declarati de utilizator.

    Args:
        ingredients: Lista de ingrediente (string-uri precum "2 cups whole milk" sau dict-uri).
        profile_allergens: Lista de alergeni din profilul utilizatorului (ex. ["milk", "peanut"]).
        steps: Optional, lista de pasi ai retetei pentru a detecta alergeni mentionati doar in preparare.

    Returns:
        ("PASS", [])       - Niciun alergen din profil detectat.
        ("WARN", [...])    - Ingrediente cu urme/contaminare, optionale sau generice ambigue.
        ("BLOCK", [...])   - Ingredientele (sau pasii) vinovate care contin alergeni din profil.
        ("UNKNOWN", [...]) - Ingrediente lipsa/invalide sau alergen necunoscut in profil.
    """
    if not ingredients:
        return "UNKNOWN", []

    unknown: list[Any] = []
    valid_entries: list[tuple[Any, str]] = []

    for raw_item in ingredients:
        parsed = _extract_line_text(raw_item)
        if parsed is None:
            unknown.append(raw_item)
        else:
            valid_entries.append((raw_item, parsed))

    valid_steps: list[str] = []
    for raw_step in steps or []:
        parsed_step = _extract_line_text(raw_step)
        if parsed_step is not None:
            valid_steps.append(parsed_step)

    if not profile_allergens:
        if unknown:
            return "UNKNOWN", unknown
        return "PASS", []

    try:
        normalized_profile = normalize_allergens(profile_allergens)
    except ValueError:
        invalid_profiles = [
            a for a in profile_allergens if normalize_allergen(a) is None
        ]
        return "UNKNOWN", invalid_profiles or list(profile_allergens)

    wanted = _expand_wanted(normalized_profile)

    direct_entries: list[tuple[Any, str]] = []
    advisory_entries: list[tuple[Any, str]] = []

    for raw_item, text in valid_entries:
        if _TRACE_OR_OPTIONAL_RE.search(text):
            advisory_entries.append((raw_item, text))
        else:
            direct_entries.append((raw_item, text))

    # 1. Verificare certa (BLOCK) prin recipe_eval.allergens.leaks() pe liniile directe + pasi
    direct_lines = [text for _, text in direct_entries]
    leaked_codes = set(leaks(normalized_profile, direct_lines, valid_steps))

    blocked: list[Any] = []
    if leaked_codes:
        for raw_item, text in direct_entries:
            if allergens_in_line(text) & leaked_codes:
                blocked.append(raw_item)

        # Daca alergenul a aparut doar in pasii de preparare (steps_only)
        if not blocked:
            for step_text in valid_steps:
                if allergens_in_line(step_text) & leaked_codes:
                    blocked.append(step_text)

        return "BLOCK", blocked

    # 2. Prioritate UNKNOWN peste WARN (ex. ingredient gol/corupt in reteta)
    if unknown:
        return "UNKNOWN", unknown

    # 3. Verificare avertismente (WARN): urme/optional sau termeni generici ambigui
    warned: list[Any] = []
    for raw_item, text in advisory_entries:
        if allergens_in_line(text) & wanted:
            warned.append(raw_item)

    for raw_item, text in direct_entries:
        if _is_ambiguous_hint(text, wanted):
            warned.append(raw_item)

    if warned:
        return "WARN", warned

    return "PASS", []