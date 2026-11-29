"""Nibble MCP server. Each tool is a thin wrapper; the logic lives in its owner's folder."""

from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer

from backend.profiles import Profile, load_profile
from safety.allergens import check_allergens as _check_allergens
from safety.check_safety import check_safety as _check_safety

mcp = MCPServer("nibble")


@mcp.tool()
def get_profile(profile_id: str) -> Profile:
    """Return the user's allergens, dislikes and likes."""
    return load_profile(profile_id)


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
