"""Nibble MCP server. Each tool is a thin wrapper; the logic lives in its owner's folder."""
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from backend.profiles import Profile, load_profile
from rag.tool import SearchResult
from rag.tool import search_recipes as _search_recipes

mcp = MCPServer("nibble")


@mcp.tool()
def get_profile(profile_id: str) -> Profile:
    """Return the user's allergens, dislikes and likes."""
    return load_profile(profile_id)


@mcp.tool()
def search_recipes(query: str, profile_id: str | None = None, exclude: list[str] = [],
                   shown_ids: list[str] = [], k: int = 5) -> SearchResult:
    """Top k real recipes for the query (1 to 10, default 5), best first. Recipes with the profile's allergens never
    come back; dislikes and the words in `exclude` are avoided, and listed in `relaxed` if too few recipes were left
    without them. `shown_ids` are recipe_ids already shown, for rerolls. Fails rather than return recipes when a
    profile allergen can't be filtered yet."""
    try:
        return _search_recipes(query, profile_id=profile_id, exclude=exclude, shown_ids=shown_ids, k=k,
                               get_profile=load_profile)
    except (KeyError, ValueError) as e:   # unknown profile, bad k, unfilterable or unknown allergen
        raise ToolError(f"{type(e).__name__}: {e.args[0] if e.args else e}") from e


if __name__ == "__main__":
    mcp.run()