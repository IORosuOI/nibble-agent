"""Nibble MCP server. Each tool is a thin wrapper; the logic lives in its owner's folder."""

from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from backend.profiles import Profile, load_profile
from rag.tool import SearchResult
from rag.tool import search_recipes as _search_recipes
from safety.allergens import check_allergens as _check_allergens
from safety.check_safety import check_safety as _check_safety

mcp = MCPServer("nibble")


@mcp.tool()
def get_profile(profile_id: str) -> Profile:
    """Return the user's allergens, dislikes and likes."""
    return load_profile(profile_id)


@mcp.tool()
def search_recipes(query: str, profile_id: str | None = None, exclude: list[str] = [],
                   shown_ids: list[str] = [], k: int = 5, tags: list[str] = []) -> SearchResult:
    """Top k real recipes for the query (1 to 10, default 5), best first. Recipes with the profile's allergens never
    come back, and with allergens only verified recipes do. Dislikes and the words in `exclude` are avoided; diet
    tags in `tags` (vegetarian, vegan, dairy_free, gluten_free) are required; both are listed in `relaxed` if too few
    recipes were left without them. Other tags (high_protein, high_carb, low_carb, keto, low_calorie, spicy) rank
    matching recipes higher. `shown_ids` are recipe_ids already shown, for rerolls. Fails rather than return recipes
    when a profile allergen can't be filtered yet."""
    try:
        return _search_recipes(query, profile_id=profile_id, exclude=exclude, shown_ids=shown_ids, k=k, tags=tags,
                               get_profile=load_profile)
    except (KeyError, ValueError) as e:   # unknown profile, bad k, unknown tag, unfilterable or unknown allergen
        raise ToolError(f"{type(e).__name__}: {e.args[0] if e.args else e}") from e


@mcp.tool()
def check_allergens(
    ingredients: List[Any],
    profile_allergens: List[str],
    steps: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Check recipe ingredients (and optional steps) against a profile's allergens."""
    status, items = _check_allergens(
        ingredients=ingredients,
        profile_allergens=profile_allergens,
        steps=steps,
    )
    return {
        "status": status,
        "items": items,
    }


@mcp.tool()
def check_safety(recipe: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a recipe for toxicological, botanical, thermal and storage safety."""
    return _check_safety(recipe)


if __name__ == "__main__":
    mcp.run()
