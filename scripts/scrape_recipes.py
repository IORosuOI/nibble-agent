#!/usr/bin/env python3
"""Scrape schema.org Recipe JSON-LD into recipes_merged.jsonl-compatible rows.

Examples:
    python scripts/scrape_recipes.py https://example.com/recipe --output data/scraped_recipes.jsonl
    python scripts/scrape_recipes.py --urls-file recipe_urls.txt --limit 25

Only HTTP(S) pages are fetched. Every redirect is checked separately against
robots.txt, and requests to each host honor both the CLI delay and the site's
crawl-delay/request-rate directives.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from recipe_eval import allergens as A  # noqa: E402
from recipe_eval.normalize import ingredients_norm  # noqa: E402

MAX_BYTES = 10 * 1024 * 1024
MAX_REDIRECTS = 5
DEFAULT_USER_AGENT = "NibbleRecipeScraper/1.0"
NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


class ScrapeError(ValueError):
    pass


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _JSONLDParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._capture = False
        self._parts: list[str] = []
        self.documents: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "script":
            return
        attributes = {name.lower(): value for name, value in attrs}
        if (attributes.get("type") or "").split(";", 1)[0].strip().lower() != "application/ld+json":
            return
        self._capture = True
        self._parts = []

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._capture:
            self.documents.append("".join(self._parts))
            self._capture = False
            self._parts = []


class _TextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


@dataclass(frozen=True)
class RobotsRules:
    parser: RobotFileParser
    delay: float


class PoliteFetcher:
    """urllib fetcher with conservative robots and per-host rate limiting."""

    def __init__(self, user_agent: str = DEFAULT_USER_AGENT, delay: float = 1.0, timeout: float = 20.0) -> None:
        self.user_agent = user_agent
        self.delay = delay
        self.timeout = timeout
        self.opener = build_opener(_NoRedirect())
        self._robots: dict[str, RobotsRules] = {}
        self._last_request: dict[str, float] = {}

    def get(self, url: str) -> tuple[str, str]:
        current = _validate_url(url)
        for _ in range(MAX_REDIRECTS + 1):
            rules = self._rules_for(current)
            if not rules.parser.can_fetch(self.user_agent, current):
                raise ScrapeError(f"robots.txt disallows {current}")
            self._wait(current, rules.delay)
            try:
                response = self._open(current)
            except HTTPError as exc:
                location = exc.headers.get("Location")
                if 300 <= exc.code < 400 and location:
                    current = urljoin(current, location)
                    _validate_url(current)
                    continue
                if exc.code == 429:
                    retry_after = exc.headers.get("Retry-After")
                    detail = f"; Retry-After={retry_after}" if retry_after else ""
                    raise ScrapeError(f"HTTP 429 rate limit for {current}{detail}") from exc
                raise ScrapeError(f"HTTP {exc.code} for {current}") from exc
            except URLError as exc:
                raise ScrapeError(f"could not fetch {current}: {exc.reason}") from exc
            data = response.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ScrapeError(f"{current} exceeds the {MAX_BYTES // (1024 * 1024)} MB page limit")
            charset = response.headers.get_content_charset() or "utf-8"
            return data.decode(charset, errors="replace"), response.geturl()
        raise ScrapeError(f"too many redirects for {url}")

    def _open(self, url: str):
        return self.opener.open(
            Request(url, headers={"User-Agent": self.user_agent, "Accept": "text/html,application/xhtml+xml",
                                  "Accept-Encoding": "identity"}),
            timeout=self.timeout,
        )

    def _rules_for(self, url: str) -> RobotsRules:
        parts = urlsplit(url)
        origin = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
        if origin in self._robots:
            return self._robots[origin]

        robots_url = origin + "/robots.txt"
        parser = RobotFileParser(robots_url)
        try:
            self._wait(robots_url, self.delay)
            response = self._open(robots_url)
            if response.status != 200:
                raise ScrapeError(f"HTTP {response.status}")
            text = response.read(MAX_BYTES + 1).decode("utf-8", errors="replace")
            parser.parse(text.splitlines())
        except HTTPError as exc:
            if 400 <= exc.code < 500:
                parser.parse([])
            else:
                raise ScrapeError(f"could not verify robots.txt for {origin}") from exc
        except (URLError, OSError, ScrapeError) as exc:
            raise ScrapeError(f"could not verify robots.txt for {origin}: {exc}") from exc

        crawl_delay = float(parser.crawl_delay(self.user_agent) or 0.0)
        request_rate = parser.request_rate(self.user_agent)
        rate_delay = float(request_rate.seconds) / request_rate.requests if request_rate else 0.0
        rules = RobotsRules(parser=parser, delay=max(self.delay, crawl_delay, rate_delay))
        self._robots[origin] = rules
        return rules

    def _wait(self, url: str, delay: float) -> None:
        host = urlsplit(url).netloc.lower()
        elapsed = time.monotonic() - self._last_request.get(host, 0.0)
        if delay > elapsed:
            time.sleep(delay - elapsed)
        self._last_request[host] = time.monotonic()


def _validate_url(url: str) -> str:
    parsed = urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ScrapeError(f"URL must be absolute HTTP(S): {url!r}")
    if parsed.username or parsed.password:
        raise ScrapeError("URLs containing credentials are not supported")
    return url


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    parser = _TextParser()
    parser.feed(str(value))
    parser.close()
    return " ".join(html.unescape("".join(parser.parts)).split())


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _first_text(value: Any) -> str:
    for item in _as_list(value):
        if isinstance(item, dict):
            text = item.get("name") or item.get("text") or item.get("@id")
        else:
            text = item
        cleaned = _clean_text(text)
        if cleaned:
            return cleaned
    return ""


def _recipe_nodes(value: Any):
    if isinstance(value, list):
        for item in value:
            yield from _recipe_nodes(item)
        return
    if not isinstance(value, dict):
        return
    types = _as_list(value.get("@type"))
    if any(str(item).split("/")[-1].split("#")[-1].lower() == "recipe" for item in types):
        yield value
    for key in ("@graph", "mainEntity", "mainEntityOfPage"):
        if key in value:
            yield from _recipe_nodes(value[key])


def find_recipe_jsonld(document: str) -> dict[str, Any]:
    parser = _JSONLDParser()
    parser.feed(document)
    parser.close()
    recipes: list[dict[str, Any]] = []
    for raw in parser.documents:
        raw = raw.strip()
        if not raw:
            continue
        try:
            recipes.extend(_recipe_nodes(json.loads(raw)))
        except json.JSONDecodeError:
            continue
    if not recipes:
        raise ScrapeError("no schema.org Recipe JSON-LD found")
    return recipes[0]


def parse_ingredients(value: Any) -> list[str]:
    lines = [_clean_text(item) for item in _as_list(value)]
    return list(dict.fromkeys(line for line in lines if line))


def parse_instructions(value: Any) -> list[str]:
    steps: list[str] = []

    def add(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, list):
            for child in item:
                add(child)
            return
        if isinstance(item, dict):
            for key in ("itemListElement", "steps"):
                if key in item:
                    add(item[key])
                    return
            text = item.get("text") or item.get("name")
            if text:
                cleaned = _clean_text(text)
                if cleaned:
                    steps.append(cleaned)
            return
        text = _clean_text(item)
        if text:
            steps.extend(part for part in (line.strip() for line in re.split(r"[\r\n]+", text)) if part)

    add(value)
    return list(dict.fromkeys(steps))


def parse_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    match = NUMBER.search(_clean_text(value))
    if not match:
        return None
    return float(match.group(0).replace(",", "."))


def _grams(value: Any) -> float | None:
    number = parse_number(value)
    if number is None:
        return None
    unit = _clean_text(value).lower()
    if re.search(r"\bmg\b", unit):
        return number / 1000.0
    if re.search(r"\bkg\b", unit):
        return number * 1000.0
    return number


def _milligrams(value: Any) -> float | None:
    number = parse_number(value)
    if number is None:
        return None
    unit = _clean_text(value).lower()
    if re.search(r"\bg\b", unit) and not re.search(r"\bmg\b", unit):
        return number * 1000.0
    return number


def parse_servings(value: Any) -> float | None:
    for item in _as_list(value):
        servings = parse_number(item)
        if servings is not None and servings > 0:
            return servings
    return None


def recipe_id_for(url: str) -> str:
    return "web_" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def content_key(title: str, normalized_ingredients: list[str]) -> str:
    clean_title = " ".join(title.lower().split())
    return hashlib.sha1("|".join([clean_title] + sorted(normalized_ingredients)).encode("utf-8")).hexdigest()[:12]


def recipe_from_jsonld(node: dict[str, Any], url: str) -> dict[str, Any]:
    title = _clean_text(node.get("name"))
    ingredients = parse_ingredients(node.get("recipeIngredient") or node.get("ingredients"))
    directions = parse_instructions(node.get("recipeInstructions") or node.get("instructions"))
    if not title or not ingredients or not directions:
        missing = [name for name, value in (("name", title), ("ingredients", ingredients), ("instructions", directions))
                   if not value]
        raise ScrapeError(f"Recipe JSON-LD is missing: {', '.join(missing)}")

    nutrition = node.get("nutrition")
    if isinstance(nutrition, list):
        nutrition = nutrition[0] if nutrition else {}
    if not isinstance(nutrition, dict):
        nutrition = {}
    kcal = parse_number(nutrition.get("calories"))
    protein_g = _grams(nutrition.get("proteinContent"))
    carb_g = _grams(nutrition.get("carbohydrateContent"))
    fat_g = _grams(nutrition.get("fatContent"))
    fiber_g = _grams(nutrition.get("fiberContent"))
    sodium_mg = _milligrams(nutrition.get("sodiumContent"))
    has_nutrition = all(value is not None for value in (kcal, protein_g, carb_g, fat_g))

    normalized = ingredients_norm(ingredients)
    allergen_result = A.recipe_allergens(ingredients, directions)
    notes = [f"steps_only:{code}" for code in allergen_result["steps_only"]]
    notes.append("low_ingredient_coverage")
    category = _first_text(node.get("recipeCategory"))
    cuisine = _first_text(node.get("recipeCuisine"))
    return {
        "recipe_id": recipe_id_for(url),
        "recipe_title": title,
        "category": category or cuisine,
        "subcategory": cuisine or category,
        "description": _clean_text(node.get("description")),
        "ingredients": ingredients,
        "directions": directions,
        "single_step": len(directions) < 2,
        "source": "web",
        "nutrition_basis": "label, schema.org" if has_nutrition else "none",
        "servings": parse_servings(node.get("recipeYield") or node.get("yield")),
        "kcal": kcal,
        "protein_g": protein_g,
        "carb_g": carb_g,
        "fat_g": fat_g,
        "fiber_g": fiber_g,
        "sodium_mg": sodium_mg,
        "has_nutrition": has_nutrition,
        "calc_kcal_total": None,
        "calc_protein_total": None,
        "calc_carb_total": None,
        "calc_fat_total": None,
        "calc_coverage": None,
        "servings_estimated": False,
        "ingredients_norm": normalized,
        "content_key": content_key(title, normalized),
        "url": url,
        "allergens": allergen_result["allergens"],
        "steps_only": allergen_result["steps_only"],
        "allergen_status": "unverified",
        "allergen_notes": notes,
    }


def scrape_url(fetcher: PoliteFetcher, url: str) -> dict[str, Any]:
    document, final_url = fetcher.get(url)
    return recipe_from_jsonld(find_recipe_jsonld(document), final_url)


def read_urls(positional: list[str], urls_file: Path | None) -> list[str]:
    urls = list(positional)
    if urls_file:
        urls.extend(
            line.strip() for line in urls_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return list(dict.fromkeys(urls))


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    )
    try:
        with handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(handle.name, path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def nonnegative_float(value: str) -> float:
    number = float(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urls", nargs="*", help="recipe page URLs")
    parser.add_argument("--urls-file", type=Path, help="text file with one URL per line")
    parser.add_argument("--output", "-o", type=Path, default=Path("data/scraped_recipes.jsonl"))
    parser.add_argument("--limit", type=positive_int, help="maximum number of input URLs to process")
    parser.add_argument("--delay", type=nonnegative_float, default=1.0,
                        help="minimum seconds between requests to one host (default: 1)")
    parser.add_argument("--timeout", type=nonnegative_float, default=20.0,
                        help="per-request timeout in seconds (default: 20)")
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT)
    args = parser.parse_args(argv)
    if not args.urls and not args.urls_file:
        parser.error("provide recipe URLs or --urls-file")
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    urls = read_urls(args.urls, args.urls_file)
    if args.limit:
        urls = urls[:args.limit]
    fetcher = PoliteFetcher(args.user_agent, args.delay, args.timeout)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    failures = 0
    for url in urls:
        try:
            row = scrape_url(fetcher, url)
            if row["content_key"] in seen:
                print(f"skip duplicate: {url}", file=sys.stderr)
                continue
            seen.add(row["content_key"])
            rows.append(row)
            print(f"scraped {row['recipe_title']} <- {row['url']}")
        except (ScrapeError, OSError) as exc:
            failures += 1
            print(f"skip {url}: {exc}", file=sys.stderr)
    write_jsonl_atomic(args.output, rows)
    print(f"wrote {len(rows)} recipes to {args.output} ({failures} failed)")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
