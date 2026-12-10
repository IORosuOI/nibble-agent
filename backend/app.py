"""Nibble's web backend: serves the UI and the JSON API from ui/API.md.

    uvicorn backend.app:app --reload --port 8080      then open http://localhost:8080

Implemented: profiles (list, load, create, update, select), POST /api/recipe and POST /api/recipe/reroll, which run
the fixed pipeline in agent/pipeline.py. Swap, refine, saved recipes and servings changes follow (see ui/API.md).
"""
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from agent.pipeline import run
from backend.profiles import Profile, list_profiles, load_profile, save_profile

UI_FILE = Path(__file__).resolve().parent.parent / "ui" / "index.html"

app = FastAPI(title="Nibble")
_active_profile_id = None   # one local user for now


class ApiError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


@app.exception_handler(ApiError)
def _api_error(_request: Request, e: ApiError):
    return JSONResponse(status_code=e.status, content={"error": {"code": e.code, "message": e.message}})


@app.exception_handler(RequestValidationError)
def _validation_error(_request: Request, e: RequestValidationError):
    first = e.errors()[0] if e.errors() else {}
    where = ".".join(str(x) for x in first.get("loc", [])[1:])
    return JSONResponse(status_code=400, content={"error": {"code": "VALIDATION_ERROR",
                                                            "message": f"{where}: {first.get('msg', 'invalid input')}"}})


@app.get("/")
def ui():
    return FileResponse(UI_FILE)


# ---------- profiles ----------

class ProfileFields(BaseModel):
    name: str
    allergens: list[str] = []
    dislikes: list[str] = []
    likes: list[str] = []


class NewProfile(ProfileFields):
    id: str | None = None   # ui/API.md: the browser sends an id; the backend makes one when it doesn't


class ActiveProfile(BaseModel):
    profile_id: str


def _get(profile_id):
    try:
        return load_profile(profile_id)
    except KeyError:
        raise ApiError(404, "NOT_FOUND", f"No profile with id {profile_id}.")


def _check_name(name):
    if not name.strip():
        raise ApiError(400, "VALIDATION_ERROR", "Profile name is required.")


@app.get("/api/profiles")
def get_profiles():
    return {"profiles": [p.model_dump() for p in list_profiles()]}


@app.put("/api/profiles/active")   # declared before /{profile_id} so "active" isn't read as an id
def select_profile(body: ActiveProfile):
    global _active_profile_id
    profile = _get(body.profile_id)
    _active_profile_id = profile.id
    return {"active_profile": profile.model_dump()}


@app.get("/api/profiles/{profile_id}")
def get_profile(profile_id: str):
    return _get(profile_id).model_dump()


@app.post("/api/profiles", status_code=201)
def create_profile(body: NewProfile):
    _check_name(body.name)
    profile = Profile(**{**body.model_dump(), "id": body.id or f"p{uuid.uuid4().hex[:12]}"})
    if any(p.id == profile.id for p in list_profiles()):
        raise ApiError(400, "VALIDATION_ERROR", f"A profile with id {profile.id} already exists.")
    save_profile(profile)
    return profile.model_dump()


@app.put("/api/profiles/{profile_id}")
def update_profile(profile_id: str, fields: ProfileFields):
    _get(profile_id)
    _check_name(fields.name)
    profile = Profile(id=profile_id, **fields.model_dump())
    save_profile(profile)
    return profile.model_dump()


# ---------- recipes ----------

class RecipeRequest(BaseModel):
    profile: Profile
    pantry: list[str] = []
    craving: str | None = None
    servings: int = Field(2, ge=1, le=12)
    exclude_recipe_ids: list[str] = []


def _run(body: RecipeRequest):
    pantry = [p.strip() for p in body.pantry if p.strip()]
    craving = (body.craving or "").strip() or None
    if not pantry and not craving:
        raise ApiError(400, "VALIDATION_ERROR", "Add at least one ingredient or describe what you'd like.")
    request = {"ingredients": pantry, "craving": craving, "tags": [], "servings": body.servings}
    # A saved profile goes by id, so the pipeline loads it through the MCP get_profile tool; an unsaved one is passed whole.
    if any(p.id == body.profile.id for p in list_profiles()):
        profile = body.profile.id
    else:
        profile = {"allergens": body.profile.allergens, "dislikes": body.profile.dislikes, "likes": body.profile.likes}
    return run(request, profile, shown_ids=body.exclude_recipe_ids)


def _recipe_response(result):
    recipe = result["recipe"]
    return {"id": result["source_recipe_id"] or f"r{uuid.uuid4().hex[:8]}",
            "title": recipe["title"], "servings": recipe.get("servings"),
            "ingredients": recipe["ingredients"], "steps": recipe["steps"],
            "time": None, "tags": None, "src": "Adapted from a recipe in the Nibble collection", "pairing": None,
            "notes": [w["message"] for w in result["warnings"]],
            "label": "Original"}


@app.post("/api/recipe")
def recipe(body: RecipeRequest):
    result = _run(body)
    if result["status"] == "refusal":
        return {"refusal": result["reason"]}
    return _recipe_response(result)


@app.post("/api/recipe/reroll")
def reroll(body: RecipeRequest):
    result = _run(body)
    if result["status"] == "refusal":
        if result["attempts"] == 0:   # nothing left to retrieve for this request
            return {"exhausted": True, "message": "No more recipes match this request."}
        return {"refusal": result["reason"]}
    return _recipe_response(result)
