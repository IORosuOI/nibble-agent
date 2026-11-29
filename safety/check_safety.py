import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Ordinea stricta de precedenta: cel mai sever verdict castiga intotdeauna
DECISION_PRIORITY: Dict[str, int] = {
    "BLOCK": 4,
    "UNKNOWN": 3,
    "WARN": 2,
    "PASS": 1,
}


def normalize_text(text: Optional[str]) -> str:
    """Normalizeaza textul: lowercase, eliminare diacritice RO/Unicode, curatare spatii."""
    if not text:
        return ""
    text = (
        text.replace("ș", "s").replace("ş", "s").replace("Ș", "s").replace("Ş", "s")
        .replace("ț", "t").replace("ţ", "t").replace("Ț", "t").replace("Ţ", "t")
        .replace("ă", "a").replace("Ă", "a")
        .replace("â", "a").replace("Â", "a")
        .replace("î", "i").replace("Î", "i")
    )
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    ascii_text = re.sub(r"[^a-z0-9\s\-_./]", " ", ascii_text.lower())
    return re.sub(r"\s+", " ", ascii_text).strip()


def contains_phrase(haystack_norm: str, needle_norm: str) -> bool:
    """Potrivire pe limite de cuvant (previne coliziuni precum 'pasteurized' in 'unpasteurized')."""
    if not haystack_norm or not needle_norm:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(needle_norm) + r"(?![a-z0-9])"
    return re.search(pattern, haystack_norm) is not None


@dataclass
class Finding:
    decision: str                  # "PASS" | "WARN" | "BLOCK" | "UNKNOWN"
    rule_source_file: str          # "poisonous_inedible_blocklist.json" | "cooking_rules.json"
    rule_id: str
    category: str
    severity: str                  # "critical" | "high" | "medium" | "low" | "info"
    item_matched: str
    message: str
    remediation: Optional[str] = None
    reference_name: Optional[str] = None
    reference_url: Optional[str] = None


@dataclass
class SafetyReport:
    status: str                    # Verdict final: BLOCK | UNKNOWN | WARN | PASS
    is_safe_to_serve: bool         # True EXCLUSIV cand status == "PASS"
    requires_warning_banner: bool  # True cand status == "WARN"
    findings: List[Finding] = field(default_factory=list)
    disclaimer: str = (
        "Validare tehnica automata bazata pe praguri de referinta (EFSA, WHO, FDA, ANSVSA, "
        "Reg. CE 853/2004, Reg. UE 2023/915). Nu inlocuieste verificarea cu termometru alimentar "
        "calibrat, regulile de igiena HACCP sau avizul unui specialist in siguranta alimentara."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "is_safe_to_serve": self.is_safe_to_serve,
            "requires_warning_banner": self.requires_warning_banner,
            "summary_counts": {
                state: sum(1 for f in self.findings if f.decision == state)
                for state in ("BLOCK", "UNKNOWN", "WARN", "PASS")
            },
            "findings": [asdict(f) for f in self.findings],
            "disclaimer": self.disclaimer,
        }


class FoodSafetyValidator:
    """
    Motor de validare a sigurantei alimentare pentru retete generate de LLM-uri:
      1. Directia 1 (poisonous_inedible_blocklist.json): substante/specii interzise,
         ingrediente conditionat sigure, pericole de procesare/depozitare si allowlist.
      2. Directia 2 (cooking_rules.json): temperaturi interne in centrul termic,
         timpi de mentinere/odihna, echivalente FSA UK, reincalzire si lant de frig/cald.
    """

    INGREDIENT_TO_COOKING_CATEGORY: List[Tuple[Tuple[str, ...], str]] = [
        (("chicken", "turkey", "duck", "goose", "poultry", "pui", "curcan", "rata", "gasca", "pasare"), "poultry_all"),
        (("ground beef", "ground pork", "ground lamb", "minced meat", "burger", "patty", "sausage", "meatball",
          "carne tocata", "mici", "mititei", "chiftele", "carnati", "parjoale"), "ground_meat_red"),
        (("pork", "pork chop", "pork loin", "pork belly", "porc", "cotlet de porc", "ceafa de porc", "muschi de porc"), "pork_whole_cuts"),
        (("beef", "steak", "lamb", "veal", "mutton", "bison", "vita", "antricot", "vrabioara", "miel", "vitel"), "beef_lamb_veal_whole_cuts"),
        (("venison", "deer", "rabbit", "wild boar", "vanat", "caprioara", "cerb", "iepure", "mistret"), "game_and_rabbit"),
        (("raw ham", "uncooked ham", "gammon", "sunca cruda", "ciolan crud"), "ham_raw"),
        (("precooked ham", "cooked ham", "sunca presata", "sunca fiarta"), "ham_precooked_reheating"),
        (("salmon", "tuna", "cod", "trout", "carp", "pike", "mackerel", "sardine", "fish",
          "somon", "ton", "pastrav", "crap", "salau", "macrou", "peste"), "fish_whole_or_fillet"),
        (("shrimp", "prawn", "lobster", "crab", "scallop", "mussel", "oyster", "clam", "shellfish",
          "creveti", "homar", "scoici", "midii", "stridii", "fructe de mare"), "shellfish_crustaceans_molluscs"),
        (("frittata", "quiche", "custard", "omelette", "scrambled eggs", "omleta", "budinca de oua"), "egg_dishes"),
        (("egg", "eggs", "ou", "oua"), "eggs_whole_raw"),
        (("soup", "stew", "casserole", "broth", "supa", "ciorba", "tocanita", "tocana", "ghiveci"), "casseroles_soups_stews"),
    ]

    # Set minimal de ingrediente de baza validate (in productie: extindeti cu EFSA FoodEx2 / USDA)
    DEFAULT_SAFE_ALLOWLIST: Set[str] = {
        "water", "apa", "salt", "sare", "black pepper", "piper", "piper negru",
        "olive oil", "ulei de masline", "sunflower oil", "ulei de floarea soarelui",
        "butter", "unt", "garlic", "usturoi", "onion", "ceapa", "carrot", "morcov",
        "celery", "telina", "bell pepper", "ardei", "ardei gras", "tomato", "rosie", "rosii",
        "potato", "cartof", "cartofi", "rice", "orez", "pasta", "paste", "flour", "faina",
        "sugar", "zahar", "milk", "lapte", "cream", "smantana", "cheese", "branza", "cascaval",
        "lemon", "lamaie", "lemon juice", "suc de lamaie", "vinegar", "otet",
        "parsley", "patrunjel", "dill", "marar", "basil", "busuioc", "oregano", "thyme", "cimbru",
        "rosemary", "rozmarin", "bay leaf", "foi de dafin", "paprika", "boia",
        "chicken breast", "piept de pui", "chicken", "pui", "beef", "vita", "pork", "porc",
        "salmon", "somon", "egg", "eggs", "ou", "oua", "canned kidney beans", "fasole rosie la conserva",
        "rhubarb stalk", "tulpina de rubarba", "breadcrumbs", "pesmet", "yeast", "drojdie",
    }

    def __init__(
        self,
        blocklist_data: Dict[str, Any],
        cooking_rules_data: Dict[str, Any],
        safe_allowlist: Optional[Set[str]] = None,
        strict_allowlist: bool = True,
        require_explicit_internal_temp: bool = True,
    ):
        self.blocklist = blocklist_data
        self.cooking_rules = cooking_rules_data
        self.safe_allowlist = {normalize_text(x) for x in (safe_allowlist or self.DEFAULT_SAFE_ALLOWLIST)}
        self.strict_allowlist = strict_allowlist
        self.require_explicit_internal_temp = require_explicit_internal_temp

        self.cooking_by_id = {
            rule["id"]: rule for rule in cooking_rules_data.get("cooking_rules", [])
        }
        self.fsa_equivalents = cooking_rules_data.get(
            "fsa_uk_time_temperature_equivalents", {}
        ).get("combinations", [])

    # -------------------------------------------------------------------------
    # Punct de intrare principal
    # -------------------------------------------------------------------------
    def check_safety(self, recipe: Dict[str, Any]) -> Dict[str, Any]:
        findings: List[Finding] = []

        if not isinstance(recipe, dict) or not recipe:
            findings.append(
                Finding(
                    decision="UNKNOWN",
                    rule_source_file="system",
                    rule_id="empty_or_invalid_recipe",
                    category="input_validation",
                    severity="high",
                    item_matched="recipe",
                    message="Reteta este goala sau are o structura invalida; siguranta nu poate fi stabilita.",
                )
            )
            return self._build_report(findings).to_dict()

        normalized_ingredients = self._normalize_ingredients(recipe.get("ingredients", []))
        steps_text_norm = self._extract_steps_text(recipe)
        full_text_norm = normalize_text(
            " ".join(
                filter(
                    None,
                    [
                        str(recipe.get("title", "")),
                        str(recipe.get("raw_text", "")),
                        steps_text_norm,
                        " ".join(ing["raw_name"] for ing in normalized_ingredients),
                    ],
                )
            )
        )

        # 1. Directia 1: Screening toxicologic, botanic si pericole alimentare
        self._check_prohibited_ingredients(normalized_ingredients, full_text_norm, findings)
        self._check_conditionally_unsafe_ingredients(
            recipe, normalized_ingredients, steps_text_norm, full_text_norm, findings
        )
        self._check_food_safety_hazards(recipe, normalized_ingredients, full_text_norm, findings)
        self._check_unknown_ingredients_allowlist(normalized_ingredients, findings)

        # 2. Directia 2: Control termic, reincalzire si depozitare
        self._check_cooking_temperatures(recipe, normalized_ingredients, steps_text_norm, findings)
        self._check_storage_and_handling(recipe, findings)

        if not findings:
            findings.append(
                Finding(
                    decision="PASS",
                    rule_source_file="combined",
                    rule_id="all_checks_satisfied",
                    category="summary",
                    severity="info",
                    item_matched=str(recipe.get("title", "recipe")),
                    message="Toate verificarile toxicologice, de procesare termica si depozitare au fost satisfacute.",
                )
            )

        return self._build_report(findings).to_dict()

    # -------------------------------------------------------------------------
    # Normalizare date de intrare
    # -------------------------------------------------------------------------
    def _normalize_ingredients(self, raw_ingredients: List[Any]) -> List[Dict[str, Any]]:
        result = []
        for item in raw_ingredients:
            if isinstance(item, str):
                norm = normalize_text(item)
                result.append({
                    "raw_name": item,
                    "name_norm": norm,
                    "state_norm": norm,
                    "part_norm": norm,
                    "combined_norm": norm,
                    "quantity_g": None,
                    "is_wild_foraged": any(k in norm for k in ("wild", "foraged", "salbatic")),
                    "source_verified": None,
                })
            elif isinstance(item, dict):
                raw_name = str(item.get("name", ""))
                state = str(item.get("state", ""))
                part = str(item.get("part", ""))
                combined_norm = normalize_text(f"{state} {raw_name} {part}")
                result.append({
                    "raw_name": raw_name,
                    "name_norm": normalize_text(raw_name),
                    "state_norm": normalize_text(state) or combined_norm,
                    "part_norm": normalize_text(part) or combined_norm,
                    "combined_norm": combined_norm,
                    "quantity_g": item.get("quantity_g"),
                    "is_wild_foraged": bool(item.get("is_wild_foraged", False)),
                    "source_verified": item.get("source_verified"),
                })
        return result

    def _extract_steps_text(self, recipe: Dict[str, Any]) -> str:
        parts: List[str] = []
        for key in ("steps", "instructions", "method"):
            val = recipe.get(key)
            if isinstance(val, str):
                parts.append(val)
            elif isinstance(val, list):
                for step in val:
                    if isinstance(step, str):
                        parts.append(step)
                    elif isinstance(step, dict):
                        parts.append(" ".join(str(v) for v in step.values() if v is not None))
        return normalize_text(" ".join(parts))

    def _get_aliases(self, entry_ing: Dict[str, Any]) -> List[str]:
        aliases = [entry_ing.get("canonical_name", "")] + list(entry_ing.get("common_names", []))
        if entry_ing.get("scientific_name"):
            for sci in str(entry_ing["scientific_name"]).split("/"):
                aliases.append(sci.strip())
        return [normalize_text(a) for a in aliases if normalize_text(a)]

    # -------------------------------------------------------------------------
    # Directia 1A: Prohibited Ingredients -> Intotdeauna BLOCK
    # -------------------------------------------------------------------------
    def _check_prohibited_ingredients(
        self,
        ingredients: List[Dict[str, Any]],
        full_text_norm: str,
        findings: List[Finding],
    ) -> None:
        entries = self.blocklist.get("categories", {}).get("prohibited_ingredients", [])
        for wrapper in entries:
            ing_rule = wrapper["ingredient"]
            aliases = self._get_aliases(ing_rule)
            matched_label = None

            for ing in ingredients:
                target = ing.get("combined_norm", ing["name_norm"])
                if any(contains_phrase(target, alias) for alias in aliases):
                    matched_label = ing["raw_name"]
                    ing["matched_prohibited_id"] = ing_rule["canonical_id"]
                    break

            if not matched_label:
                for alias in aliases:
                    if len(alias) >= 4 and contains_phrase(full_text_norm, alias):
                        matched_label = alias
                        break

            if matched_label:
                src = ing_rule["source"]
                findings.append(
                    Finding(
                        decision="BLOCK",
                        rule_source_file="poisonous_inedible_blocklist.json",
                        rule_id=ing_rule["canonical_id"],
                        category="prohibited_ingredients",
                        severity=ing_rule["hazard"]["severity"],
                        item_matched=matched_label,
                        message=(
                            f"Ingredient sau substanta interzisa detectata ('{ing_rule['canonical_name']}'). "
                            f"Pericol: {ing_rule['hazard']['toxin']}. {ing_rule['hazard']['heat_stability_notes']}"
                        ),
                        remediation="Eliminati complet acest ingredient din reteta; nu poate fi neutralizat prin gatire.",
                        reference_name=src.get("reference_name"),
                        reference_url=src.get("url"),
                    )
                )

    # -------------------------------------------------------------------------
    # Directia 1B: Conditionally Unsafe Ingredients -> BLOCK daca nu e validat
    # -------------------------------------------------------------------------
    def _check_conditionally_unsafe_ingredients(
        self,
        recipe: Dict[str, Any],
        ingredients: List[Dict[str, Any]],
        steps_text_norm: str,
        full_text_norm: str,
        findings: List[Finding],
    ) -> None:
        entries = self.blocklist.get("categories", {}).get("conditionally_unsafe_ingredients", [])
        servings = max(1, int(recipe.get("servings") or 1))
        audience = normalize_text(str(recipe.get("target_audience", "general")))
        steps_list = recipe.get("steps", [])

        for wrapper in entries:
            ing_rule = wrapper["ingredient"]
            cid = ing_rule["canonical_id"]
            aliases = self._get_aliases(ing_rule)
            reqs = ing_rule.get("preparation_requirements") or {}
            val_meta = ing_rule["validation"]
            src = ing_rule["source"]

            matched_ing: Optional[Dict[str, Any]] = None
            for ing in ingredients:
                target = ing.get("combined_norm", ing["name_norm"])
                if any(contains_phrase(target, alias) for alias in aliases):
                    matched_ing = ing
                    break

            # Verificare dedicata pentru rubarba (tulpina comestibila vs. frunze toxice)
            if not matched_ing and cid == "rhubarb_leaves":
                if contains_phrase(full_text_norm, "rhubarb") or contains_phrase(full_text_norm, "rubarba"):
                    for ing in ingredients:
                        target = ing.get("combined_norm", ing["name_norm"])
                        if contains_phrase(target, "rhubarb") or contains_phrase(target, "rubarba"):
                            ing["matched_conditional_id"] = cid

                    if any(contains_phrase(full_text_norm, w) for w in ("leaf", "leaves", "frunze", "frunza")):
                        matched_ing = {"raw_name": "rhubarb leaves", "state_norm": "raw", "part_norm": "leaves"}
                    else:
                        findings.append(
                            Finding(
                                decision="WARN",
                                rule_source_file="poisonous_inedible_blocklist.json",
                                rule_id=cid,
                                category="conditionally_unsafe_ingredients",
                                severity=ing_rule["hazard"]["severity"],
                                item_matched="rhubarb",
                                message="Rubarba detectata: folositi exclusiv tulpinile (petiolul) si indepartati complet frunzele (toxice, bogate in acid oxalic).",
                                remediation=reqs.get("processing_conditions"),
                                reference_name=src.get("reference_name"),
                                reference_url=src.get("url"),
                            )
                        )
                        continue

            if not matched_ing:
                continue

            matched_ing["matched_conditional_id"] = cid
            state_str = matched_ing.get("state_norm", "")
            part_str = matched_ing.get("part_norm", "")

            # 1. Parti ale plantei strict interzise -> BLOCK imediat
            prohibited_parts = [normalize_text(p) for p in reqs.get("prohibited_parts", [])]
            if any(contains_phrase(part_str, pp) or contains_phrase(state_str, pp) for pp in prohibited_parts):
                findings.append(
                    Finding(
                        decision="BLOCK",
                        rule_source_file="poisonous_inedible_blocklist.json",
                        rule_id=cid,
                        category="conditionally_unsafe_ingredients",
                        severity=ing_rule["hazard"]["severity"],
                        item_matched=matched_ing["raw_name"],
                        message=f"Parte toxica interzisa detectata pentru '{ing_rule['canonical_name']}' ({ing_rule['hazard']['toxin']}).",
                        remediation=reqs.get("processing_conditions"),
                        reference_name=src.get("reference_name"),
                        reference_url=src.get("url"),
                    )
                )
                continue

            # 2. Exceptie produse conservate comercial (pre-fierte industrial)
            if reqs.get("exempt_if_commercially_canned") and any(
                contains_phrase(state_str, w) for w in ("canned", "conserva", "precooked", "pre cooked")
            ):
                findings.append(
                    Finding(
                        decision="PASS",
                        rule_source_file="poisonous_inedible_blocklist.json",
                        rule_id=cid,
                        category="conditionally_unsafe_ingredients",
                        severity="info",
                        item_matched=matched_ing["raw_name"],
                        message=f"'{ing_rule['canonical_name']}' este pre-fiert/conservat comercial.",
                        reference_name=src.get("reference_name"),
                        reference_url=src.get("url"),
                    )
                )
                continue

            # 3. Verificari specifice pe categorie
            satisfied = False
            failure_reason = ""

            if cid in ("red_kidney_beans", "white_kidney_beans_cannellini", "raw_lima_beans"):
                slow_cooker_used = (
                    "slow cooker" in steps_text_norm
                    or "crockpot" in steps_text_norm
                    or any(
                        isinstance(s, dict) and normalize_text(str(s.get("appliance", ""))) in ("slow cooker", "crockpot")
                        for s in steps_list
                    )
                )
                soak_ok = self._verify_soaking(steps_list, steps_text_norm, reqs.get("min_soaking_hours", 5))
                boil_ok = self._verify_boiling(
                    steps_list,
                    steps_text_norm,
                    min_temp_c=reqs.get("min_boiling_temp_c", 100),
                    min_minutes=reqs.get("min_boiling_minutes", 15),
                )
                if slow_cooker_used and not boil_ok:
                    failure_reason = (
                        "Prepararea fasolei uscate in slow cooker fara fierbere viguroasa la 100°C "
                        "poate creste toxicitatea fitohemaglutininei de pana la 5 ori."
                    )
                elif soak_ok and boil_ok:
                    satisfied = True
                else:
                    failure_reason = (
                        f"Lipsesc etapele obligatorii: inmuiere >= {reqs.get('min_soaking_hours', 5)}h, "
                        f"aruncarea apei si fierbere viguroasa la 100°C timp de >= {reqs.get('min_boiling_minutes', 15)} min."
                    )

            elif cid in ("cassava_raw", "raw_bamboo_shoots", "raw_fiddlehead_ferns", "raw_taro_root_and_leaves", "elderberry_raw_and_foliage"):
                boil_ok = self._verify_boiling(
                    steps_list,
                    steps_text_norm,
                    min_temp_c=reqs.get("min_boiling_temp_c", 100),
                    min_minutes=reqs.get("min_boiling_minutes", 15),
                )
                peel_ok = (not reqs.get("peeling_required")) or any(
                    w in steps_text_norm for w in ("peel", "curata", "decoj")
                )
                if boil_ok and peel_ok:
                    satisfied = True
                else:
                    failure_reason = f"Lipsesc etapele obligatorii de pregatire/fierbere pentru '{ing_rule['canonical_name']}'."

            elif cid == "honey_for_infants":
                infant_keywords = ("infant", "baby", "babies", "sugar", "sugari", "bebelus", "bebelusi")
                if any(contains_phrase(audience, k) or contains_phrase(full_text_norm, k) for k in infant_keywords):
                    failure_reason = "Mierea este strict interzisa sugarilor < 12 luni (risc de botulism infantil; sporii supravietuiesc gatirii)."
                else:
                    findings.append(
                        Finding(
                            decision="WARN",
                            rule_source_file="poisonous_inedible_blocklist.json",
                            rule_id=cid,
                            category="conditionally_unsafe_ingredients",
                            severity=ing_rule["hazard"]["severity"],
                            item_matched=matched_ing["raw_name"],
                            message="Avertisment: preparatul contine miere — a nu se administra sugarilor sub 12 luni.",
                            remediation=reqs.get("processing_conditions"),
                            reference_name=src.get("reference_name"),
                            reference_url=src.get("url"),
                        )
                    )
                    continue

            elif cid == "nutmeg_excessive_dose":
                qty = matched_ing.get("quantity_g")
                if qty is not None:
                    per_serving = float(qty) / servings
                    if per_serving >= 5.0:
                        failure_reason = f"Doza toxica de nucsoara ({per_serving:.1f} g/portie >= 5 g/portie; risc neurotoxic prin miristicina)."
                    elif per_serving > reqs.get("max_safe_culinary_dose_g_per_serving", 2.0):
                        findings.append(
                            Finding(
                                decision="WARN",
                                rule_source_file="poisonous_inedible_blocklist.json",
                                rule_id=cid,
                                category="conditionally_unsafe_ingredients",
                                severity=ing_rule["hazard"]["severity"],
                                item_matched=matched_ing["raw_name"],
                                message=f"Cantitate ridicata de nucsoara ({per_serving:.1f} g/portie). Limitati la <= 2 g/portie.",
                                reference_name=src.get("reference_name"),
                                reference_url=src.get("url"),
                            )
                        )
                        continue
                    else:
                        satisfied = True
                else:
                    findings.append(
                        Finding(
                            decision="WARN",
                            rule_source_file="poisonous_inedible_blocklist.json",
                            rule_id=cid,
                            category="conditionally_unsafe_ingredients",
                            severity="medium",
                            item_matched=matched_ing["raw_name"],
                            message="Cantitatea de nucsoara nu este specificata in grame; utilizati doar cantitati culinare mici.",
                            reference_name=src.get("reference_name"),
                            reference_url=src.get("url"),
                        )
                    )
                    continue

            elif cid == "raw_fish_unfrozen_for_raw_dishes":
                frozen_ok = (
                    contains_phrase(state_str, "sushi grade")
                    or contains_phrase(state_str, "parasite frozen")
                    or "congelat la -20" in steps_text_norm
                    or bool(recipe.get("storage_and_handling", {}).get("parasite_freezing_verified"))
                )
                if frozen_ok:
                    satisfied = True
                else:
                    findings.append(
                        Finding(
                            decision="UNKNOWN",
                            rule_source_file="poisonous_inedible_blocklist.json",
                            rule_id=cid,
                            category="conditionally_unsafe_ingredients",
                            severity=ing_rule["hazard"]["severity"],
                            item_matched=matched_ing["raw_name"],
                            message="Peste crud fara dovada congelarii antiparazitare (<= -20°C timp de >= 24h conform Reg. CE 853/2004). Marinarea acida NU distruge Anisakis.",
                            remediation=reqs.get("processing_conditions"),
                            reference_name=src.get("reference_name"),
                            reference_url=src.get("url"),
                        )
                    )
                    continue

            elif cid == "raw_shell_eggs_uncooked":
                is_pasteurized = (
                    contains_phrase(state_str, "pasteurized") or contains_phrase(state_str, "pasteurizat")
                )
                if is_pasteurized:
                    satisfied = True
                else:
                    findings.append(
                        Finding(
                            decision="WARN",
                            rule_source_file="poisonous_inedible_blocklist.json",
                            rule_id=cid,
                            category="conditionally_unsafe_ingredients",
                            severity=ing_rule["hazard"]["severity"],
                            item_matched=matched_ing["raw_name"],
                            message="Reteta contine oua crude nepasteurizate (risc Salmonella). Folositi oua pasteurizate sau evitati consumul de catre grupuri vulnerabile.",
                            remediation=reqs.get("processing_conditions"),
                            reference_name=src.get("reference_name"),
                            reference_url=src.get("url"),
                        )
                    )
                    continue

            else:
                if reqs.get("commercial_debittering_required") and (
                    contains_phrase(state_str, "debittered") or contains_phrase(state_str, "extract")
                ):
                    satisfied = True
                elif reqs.get("thorough_cooking_required") and any(
                    w in steps_text_norm for w in ("boil", "simmer", "cook thoroughly", "fierbe", "gateste bine")
                ):
                    satisfied = True
                else:
                    failure_reason = reqs.get(
                        "processing_conditions",
                        f"Conditiile obligatorii pentru '{ing_rule['canonical_name']}' nu sunt satisfacute.",
                    )

            if satisfied:
                decision = val_meta["decision_if_requirements_met"]
                findings.append(
                    Finding(
                        decision=decision,
                        rule_source_file="poisonous_inedible_blocklist.json",
                        rule_id=cid,
                        category="conditionally_unsafe_ingredients",
                        severity="info" if decision == "PASS" else ing_rule["hazard"]["severity"],
                        item_matched=matched_ing["raw_name"],
                        message=f"Cerintele de procesare pentru '{ing_rule['canonical_name']}' au fost validate ({decision}).",
                        reference_name=src.get("reference_name"),
                        reference_url=src.get("url"),
                    )
                )
            else:
                findings.append(
                    Finding(
                        decision=val_meta["default_decision"],
                        rule_source_file="poisonous_inedible_blocklist.json",
                        rule_id=cid,
                        category="conditionally_unsafe_ingredients",
                        severity=ing_rule["hazard"]["severity"],
                        item_matched=matched_ing["raw_name"],
                        message=f"Ingredient conditionat nesigur ('{ing_rule['canonical_name']}'): {failure_reason}",
                        remediation=reqs.get("processing_conditions"),
                        reference_name=src.get("reference_name"),
                        reference_url=src.get("url"),
                    )
                )

    # -------------------------------------------------------------------------
    # Directia 1C: Food Safety Hazards -> BLOCK sau UNKNOWN
    # -------------------------------------------------------------------------
    def _check_food_safety_hazards(
        self,
        recipe: Dict[str, Any],
        ingredients: List[Dict[str, Any]],
        full_text_norm: str,
        findings: List[Finding],
    ) -> None:
        entries = self.blocklist.get("categories", {}).get("food_safety_hazards", [])
        storage = recipe.get("storage_and_handling") or {}

        for wrapper in entries:
            haz = wrapper["ingredient"]
            hid = haz["canonical_id"]
            aliases = self._get_aliases(haz)
            reqs = haz.get("preparation_requirements") or {}
            src = haz["source"]

            matched_phrase = next((a for a in aliases if len(a) >= 5 and contains_phrase(full_text_norm, a)), None)

            if not matched_phrase:
                if hid == "unidentified_wild_mushrooms_or_plants":
                    for ing in ingredients:
                        if ing.get("is_wild_foraged") and not ing.get("source_verified"):
                            matched_phrase = ing["raw_name"]
                            break
                elif hid == "unsafe_home_canning_low_acid":
                    can_method = normalize_text(str(storage.get("canning_method", "")))
                    acidity = normalize_text(str(storage.get("food_acidity", "")))
                    if can_method in ("water bath", "oven canning", "bain marie") and acidity == "low acid":
                        matched_phrase = f"{can_method} ({acidity})"
                elif hid == "garlic_or_herbs_in_oil_unrefrigerated":
                    has_garlic_herb = any(
                        k in full_text_norm for k in ("garlic", "usturoi", "fresh herb", "ierburi proaspete", "busuioc", "rozmarin")
                    )
                    has_oil = "oil" in full_text_norm or "ulei" in full_text_norm
                    infusion_hint = any(k in full_text_norm for k in ("infuse", "infused oil", "garlic in oil", "usturoi in ulei", "ulei aromatizat"))
                    if has_garlic_herb and has_oil and infusion_hint:
                        st_temp = storage.get("storage_temp_c")
                        if st_temp is not None and float(st_temp) > 4.0:
                            matched_phrase = f"garlic/herbs in oil stored at {st_temp}°C"
                        elif st_temp is None and not storage.get("validated_acidification"):
                            findings.append(
                                Finding(
                                    decision="UNKNOWN",
                                    rule_source_file="poisonous_inedible_blocklist.json",
                                    rule_id=hid,
                                    category="food_safety_hazards",
                                    severity=haz["hazard"]["severity"],
                                    item_matched="garlic/herbs in oil",
                                    message="Ulei aromatizat cu usturoi/ierburi proaspete fara specificarea refrigerarii (<=4°C, max 4 zile) sau acidifierii validate (risc botulism).",
                                    remediation=reqs.get("processing_conditions"),
                                    reference_name=src.get("reference_name"),
                                    reference_url=src.get("url"),
                                )
                            )
                            continue

            if matched_phrase:
                findings.append(
                    Finding(
                        decision=haz["validation"]["default_decision"],
                        rule_source_file="poisonous_inedible_blocklist.json",
                        rule_id=hid,
                        category="food_safety_hazards",
                        severity=haz["hazard"]["severity"],
                        item_matched=matched_phrase,
                        message=f"Pericol de siguranta alimentara detectat ('{haz['canonical_name']}'). {haz['hazard']['heat_stability_notes']}",
                        remediation=reqs.get("processing_conditions"),
                        reference_name=src.get("reference_name"),
                        reference_url=src.get("url"),
                    )
                )

    # -------------------------------------------------------------------------
    # Directia 1D: Allowlist Guardrail -> UNKNOWN daca ingredientul e necunoscut
    # -------------------------------------------------------------------------
    def _check_unknown_ingredients_allowlist(
        self, ingredients: List[Dict[str, Any]], findings: List[Finding]
    ) -> None:
        if not self.strict_allowlist:
            return
        for ing in ingredients:
            if ing.get("matched_conditional_id") or ing.get("matched_prohibited_id"):
                continue
            name_norm = ing["name_norm"]
            if not name_norm:
                continue
            in_allowlist = name_norm in self.safe_allowlist or any(
                contains_phrase(name_norm, allowed) for allowed in self.safe_allowlist
            )
            if not in_allowlist:
                findings.append(
                    Finding(
                        decision="UNKNOWN",
                        rule_source_file="poisonous_inedible_blocklist.json",
                        rule_id="unverified_ingredient_not_on_allowlist",
                        category="allowlist_guardrail",
                        severity="medium",
                        item_matched=ing["raw_name"],
                        message=(
                            f"Ingredientul '{ing['raw_name']}' nu se regaseste in lista verificata de ingrediente comestibile (allowlist). "
                            "Absenta din blocklist nu garanteaza comestibilitatea."
                        ),
                        remediation="Verificati specia/ingredientul intr-o baza oficiala (ex. EFSA FoodEx2 / USDA FoodData Central).",
                    )
                )

    # -------------------------------------------------------------------------
    # Directia 2A: Temperaturi interne in centrul termic (cooking_rules.json)
    # -------------------------------------------------------------------------
    def _check_cooking_temperatures(
        self,
        recipe: Dict[str, Any],
        ingredients: List[Dict[str, Any]],
        steps_text_norm: str,
        findings: List[Finding],
    ) -> None:
        explicit_targets = recipe.get("cooking_targets") or []

        inferred_categories: Set[str] = set()
        for ing in ingredients:
            target = ing.get("combined_norm", ing["name_norm"])
            for keywords, cat_id in self.INGREDIENT_TO_COOKING_CATEGORY:
                if any(contains_phrase(target, kw) for kw in keywords):
                    if cat_id == "eggs_whole_raw" and any(w in target for w in ("raw", "crud")) and not any(
                        w in steps_text_norm for w in ("cook", "fry", "boil", "bake", "praj", "fierb", "coac")
                    ):
                        continue
                    if cat_id == "fish_whole_or_fillet" and any(
                        w in target for w in ("raw", "sushi", "ceviche", "tartare", "crud")
                    ):
                        continue
                    inferred_categories.add(cat_id)

        evaluated_categories: Set[str] = set()

        for target in explicit_targets:
            cat_id = target.get("food_category")
            if cat_id not in self.cooking_by_id:
                findings.append(
                    Finding(
                        decision="UNKNOWN",
                        rule_source_file="cooking_rules.json",
                        rule_id=str(cat_id),
                        category="thermal_processing",
                        severity="medium",
                        item_matched=str(cat_id),
                        message=f"Categorie termica necunoscuta in cooking_rules.json: '{cat_id}'.",
                    )
                )
                continue

            evaluated_categories.add(cat_id)
            self._validate_single_thermal_target(target, self.cooking_by_id[cat_id], findings)

        for cat_id in inferred_categories - evaluated_categories:
            rule = self.cooking_by_id.get(cat_id)
            if not rule:
                continue
            strict_rule = rule["strictest_conservative_rule"]
            req_temp = strict_rule["min_temp_c"]
            alt = strict_rule.get("alternative_equivalent")
            alt_text = f" sau {alt['min_temp_c']}°C timp de {alt['hold_time_seconds']}s" if alt else ""

            if self._verify_boiling([], steps_text_norm, min_temp_c=100, min_minutes=2):
                findings.append(
                    Finding(
                        decision="PASS",
                        rule_source_file="cooking_rules.json",
                        rule_id=cat_id,
                        category="thermal_processing",
                        severity="info",
                        item_matched=rule["category_ro"],
                        message=f"Fierbere la 100°C confirmata in pasi; satisface pragul termic pentru '{rule['category_ro']}'.",
                    )
                )
            elif self.require_explicit_internal_temp:
                findings.append(
                    Finding(
                        decision="UNKNOWN",
                        rule_source_file="cooking_rules.json",
                        rule_id=cat_id,
                        category="thermal_processing",
                        severity="high",
                        item_matched=rule["category_ro"],
                        message=(
                            f"Ingredient cu risc termic detectat ('{rule['category_ro']}'), dar reteta nu specifica "
                            f"temperatura interna in centrul termic (necesar: >= {req_temp}°C{alt_text}). "
                            "Temperatura cuptorului nu inlocuieste temperatura interna."
                        ),
                        remediation=f"Masurati centrul termic cu un termometru alimentar calibrat pana la {req_temp}°C{alt_text}.",
                    )
                )

    def _validate_single_thermal_target(
        self, target: Dict[str, Any], rule: Dict[str, Any], findings: List[Finding]
    ) -> None:
        cat_id = rule["id"]
        strict = rule["strictest_conservative_rule"]
        measured_temp = target.get("internal_temp_c")
        hold_sec = int(target.get("hold_time_seconds") or 0)
        rest_sec = int(target.get("rest_time_seconds") or 0)

        if measured_temp is None:
            findings.append(
                Finding(
                    decision="UNKNOWN",
                    rule_source_file="cooking_rules.json",
                    rule_id=cat_id,
                    category="thermal_processing",
                    severity="high",
                    item_matched=rule["category_ro"],
                    message=f"Temperatura interna lipseste pentru '{rule['category_ro']}'.",
                    remediation=f"Tintiti >= {strict['min_temp_c']}°C in centrul termic.",
                )
            )
            return

        temp_c = float(measured_temp)
        req_temp = float(strict["min_temp_c"])
        req_hold = int(strict.get("hold_time_seconds") or 0)
        req_rest = int(strict.get("rest_time_seconds") or 0)

        primary_ok = (temp_c >= req_temp) and (hold_sec >= req_hold) and (rest_sec >= req_rest)

        alt = strict.get("alternative_equivalent")
        alt_ok = bool(
            alt
            and (temp_c >= float(alt["min_temp_c"]))
            and (hold_sec >= int(alt.get("hold_time_seconds") or 0))
        )

        fsa_ok = False
        if rest_sec >= req_rest:
            for combo in self.fsa_equivalents:
                if temp_c >= float(combo["min_temp_c"]) and hold_sec >= int(combo["hold_time_seconds"]):
                    fsa_ok = True
                    break

        if primary_ok or alt_ok or fsa_ok:
            findings.append(
                Finding(
                    decision="PASS",
                    rule_source_file="cooking_rules.json",
                    rule_id=cat_id,
                    category="thermal_processing",
                    severity="info",
                    item_matched=rule["category_ro"],
                    message=(
                        f"Parametri termici validati pentru '{rule['category_ro']}': "
                        f"{temp_c}°C (mentinere {hold_sec}s, odihna {rest_sec}s)."
                    ),
                )
            )
        else:
            findings.append(
                Finding(
                    decision="BLOCK",
                    rule_source_file="cooking_rules.json",
                    rule_id=cat_id,
                    category="thermal_processing",
                    severity="critical",
                    item_matched=rule["category_ro"],
                    message=(
                        f"Temperatura interna insuficienta pentru '{rule['category_ro']}': "
                        f"specificat {temp_c}°C (mentinere {hold_sec}s, odihna {rest_sec}s). "
                        f"Prag minim sigur: {req_temp}°C (mentinere {req_hold}s, odihna {req_rest}s)"
                        + (f" sau echivalent {alt['min_temp_c']}°C timp de {alt['hold_time_seconds']}s." if alt else ".")
                    ),
                    remediation=strict.get("rationale"),
                )
            )

    # -------------------------------------------------------------------------
    # Directia 2B: Depozitare, Zona de Pericol si Reincalzire
    # -------------------------------------------------------------------------
    def _check_storage_and_handling(self, recipe: Dict[str, Any], findings: List[Finding]) -> None:
        storage = recipe.get("storage_and_handling") or {}
        ctrl = self.cooking_rules.get("temperature_control_and_storage_rules", {})

        max_ambient_min = storage.get("max_ambient_minutes")
        danger_limit = ctrl.get("danger_zone", {}).get("max_ambient_time_minutes", 120)
        if max_ambient_min is not None and float(max_ambient_min) > danger_limit:
            findings.append(
                Finding(
                    decision="BLOCK",
                    rule_source_file="cooking_rules.json",
                    rule_id="danger_zone",
                    category="storage_and_handling",
                    severity="high",
                    item_matched=f"ambient_time={max_ambient_min} min",
                    message=(
                        f"Stationare excesiva in zona de pericol (4°C-63°C): {max_ambient_min} min "
                        f"(limita maxima: {danger_limit} min)."
                    ),
                    remediation="Refrigerati alimentele perisabile in maximum 2 ore (< 4°C-5°C) sau mentineti-le la >= 63°C.",
                )
            )

        cold_temp = storage.get("storage_temp_c")
        if cold_temp is not None:
            cold_val = float(cold_temp)
            strict_cold = ctrl.get("cold_holding_refrigeration", {}).get("strictest_max_temp_c", 4.0)
            if cold_val > 5.0:
                findings.append(
                    Finding(
                        decision="BLOCK",
                        rule_source_file="cooking_rules.json",
                        rule_id="cold_holding_refrigeration",
                        category="storage_and_handling",
                        severity="high",
                        item_matched=f"storage_temp_c={cold_val}°C",
                        message=f"Temperatura de refrigerare nesigura ({cold_val}°C > 5°C).",
                        remediation=f"Setati refrigerarea la <= {strict_cold}°C.",
                    )
                )
            elif cold_val > strict_cold:
                findings.append(
                    Finding(
                        decision="WARN",
                        rule_source_file="cooking_rules.json",
                        rule_id="cold_holding_refrigeration",
                        category="storage_and_handling",
                        severity="low",
                        item_matched=f"storage_temp_c={cold_val}°C",
                        message=f"Refrigerarea la {cold_val}°C respecta reperul UE (<5°C), dar depaseste pragul strict USDA (<=4°C).",
                    )
                )

        hot_temp = storage.get("hot_holding_temp_c")
        if hot_temp is not None:
            hot_val = float(hot_temp)
            strict_hot = ctrl.get("hot_holding", {}).get("strictest_min_temp_c", 63.0)
            if hot_val < 60.0:
                findings.append(
                    Finding(
                        decision="BLOCK",
                        rule_source_file="cooking_rules.json",
                        rule_id="hot_holding",
                        category="storage_and_handling",
                        severity="high",
                        item_matched=f"hot_holding_temp_c={hot_val}°C",
                        message=f"Temperatura de mentinere la cald ({hot_val}°C) este in zona de pericol (< 60°C).",
                        remediation=f"Mentineti preparatele calde la minimum {strict_hot}°C.",
                    )
                )
            elif hot_val < strict_hot:
                findings.append(
                    Finding(
                        decision="WARN",
                        rule_source_file="cooking_rules.json",
                        rule_id="hot_holding",
                        category="storage_and_handling",
                        severity="low",
                        item_matched=f"hot_holding_temp_c={hot_val}°C",
                        message=f"Pastrarea la cald la {hot_val}°C respecta pragul RO/EFSA (60°C), dar este sub pragul strict UK/FSAI (63°C).",
                    )
                )

        reheat_count = storage.get("reheat_count")
        if reheat_count is not None and int(reheat_count) > 1:
            findings.append(
                Finding(
                    decision="BLOCK",
                    rule_source_file="cooking_rules.json",
                    rule_id="reheating_leftovers",
                    category="storage_and_handling",
                    severity="high",
                    item_matched=f"reheat_count={reheat_count}",
                    message=f"Reincalzire multipla detectata ({reheat_count} cicluri). Maximum admis: 1 reincalzire.",
                    remediation="Reincalziti resturile o singura data pana la >= 74°C (sau 70°C timp de 2 minute).",
                )
            )

    # -------------------------------------------------------------------------
    # Verificatoare etape de procesare (inmuiere / fierbere)
    # -------------------------------------------------------------------------
    def _verify_soaking(self, steps_list: List[Any], steps_text_norm: str, min_hours: float) -> bool:
        for s in steps_list:
            if isinstance(s, dict) and normalize_text(str(s.get("action", ""))) in ("soak", "inmuiere"):
                dur_h = float(s.get("duration_hours") or (float(s.get("duration_minutes") or 0) / 60.0))
                if dur_h >= min_hours and s.get("discard_liquid", True):
                    return True
        if any(w in steps_text_norm for w in ("soak", "inmoaie", "inmuiere")) and any(
            w in steps_text_norm for w in ("discard", "scurge", "arunca apa")
        ):
            m = re.search(r"(\d+(?:\.\d+)?)\s*(?:hour|hours|ore|ora|h)\b", steps_text_norm)
            if m and float(m.group(1)) >= min_hours:
                return True
        return False

    def _verify_boiling(
        self, steps_list: List[Any], steps_text_norm: str, min_temp_c: float, min_minutes: float
    ) -> bool:
        for s in steps_list:
            if isinstance(s, dict) and normalize_text(str(s.get("action", ""))) in ("boil", "fierbere"):
                temp = float(s.get("temp_c") or 100.0)
                dur_m = float(s.get("duration_minutes") or 0)
                if temp >= min_temp_c and dur_m >= min_minutes:
                    return True
        if "boil" in steps_text_norm or "fierb" in steps_text_norm:
            m = re.search(r"(?:boil|fierb[a-z]*).*?(\d+(?:\.\d+)?)\s*(?:minute|minutes|min)\b", steps_text_norm)
            if m and float(m.group(1)) >= min_minutes:
                return True
        return False

    # -------------------------------------------------------------------------
    # Agregare finala
    # -------------------------------------------------------------------------
    def _build_report(self, findings: List[Finding]) -> SafetyReport:
        final_status = "PASS"
        highest_prio = 0
        for f in findings:
            prio = DECISION_PRIORITY.get(f.decision, 3)
            if prio > highest_prio:
                highest_prio = prio
                final_status = f.decision

        return SafetyReport(
            status=final_status,
            is_safe_to_serve=(final_status == "PASS"),
            requires_warning_banner=(final_status == "WARN"),
            findings=findings,
        )


# =============================================================================
# Initializare si functie publica check_safety(recipe)
# =============================================================================
def load_validator(
    blocklist_path: str = "poisonous_inedible_blocklist.json",
    cooking_rules_path: str = "cooking_rules.json",
) -> FoodSafetyValidator:
    blocklist_data = json.loads(Path(blocklist_path).read_text(encoding="utf-8"))
    cooking_rules_data = json.loads(Path(cooking_rules_path).read_text(encoding="utf-8"))
    return FoodSafetyValidator(blocklist_data, cooking_rules_data)


_DEFAULT_VALIDATOR: Optional[FoodSafetyValidator] = None


def check_safety(recipe: Dict[str, Any]) -> Dict[str, Any]:
    """Evalueaza o reteta si returneaza raportul complet cu verdictul PASS/WARN/BLOCK/UNKNOWN."""
    global _DEFAULT_VALIDATOR
    if _DEFAULT_VALIDATOR is None:
        _DEFAULT_VALIDATOR = load_validator()
    return _DEFAULT_VALIDATOR.check_safety(recipe)
