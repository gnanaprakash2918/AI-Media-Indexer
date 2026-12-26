"""Local model comparison. Ballots contain candidate indices, never media or prompts."""

from decimal import Decimal
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import Field, StrictBool

from indexer.domain.types import Contract

from .models import owner

router = APIRouter(prefix="/councils", dependencies=[Depends(owner)])
Kind = Literal["vlm", "asr", "rerank", "audio_event"]
Mode = Literal["oss_only", "commercial_only", "combined"]
Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")]
Weight = Annotated[float, Field(gt=0, le=100, strict=True)]


class Model(Contract):
    name: Name
    model_id: str = Field(max_length=120, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_./-]*$")
    model_type: Literal["oss", "commercial"]
    enabled: StrictBool = True
    weight: Weight = 1


class Change(Contract):
    enabled: StrictBool | None = None
    weight: Weight | None = None


class Selection(Contract):
    mode: Mode


class Ballot(Contract):
    votes: dict[Name, Annotated[int, Field(ge=0, lt=10000, strict=True)]] = Field(max_length=32)


def defaults():
    return {
        kind: (Model(name=model, model_id=model, model_type="oss"),)
        for kind, model in (
            ("asr", "Whisper"),
            ("vlm", "Qwen3-VL"),
            ("rerank", "MiniLM"),
            ("audio_event", "Zipformer"),
        )
    }


class Roster(Contract):
    mode: Mode = "oss_only"
    councils: dict[str, tuple[Model, ...]] = Field(default_factory=defaults)

    def enabled(self, kind):
        return [
            m
            for m in self.councils[kind]
            if m.enabled and (self.mode == "combined" or self.mode == m.model_type + "_only")
        ]

    def vote(self, kind, votes):
        # Missing votes count against quorum. Require an absolute weighted majority.
        weights = {m.name: Decimal(str(m.weight)) for m in self.enabled(kind)}
        if not votes.keys() <= weights.keys():
            raise HTTPException(422)
        total = sum(weights.values(), Decimal(0))
        scores: dict[int, Decimal] = {}
        for name, index in votes.items():
            scores[index] = scores.get(index, Decimal(0)) + weights[name]
        winner = next((i for i, w in scores.items() if 2 * w > total), None)
        return {"choice": winner, "received": len(votes), "eligible": len(weights)}


def rosters(request):
    # Match the original API's process lifetime. No mutable provider configuration
    # or downloads are shared with indexing and no ballot is retained.
    if not hasattr(request.app.state, "rosters"):
        request.app.state.rosters = {}
    return request.app.state.rosters


@router.get("")
async def configuration(request: Request, library_id: UUID) -> Roster:
    return rosters(request).get(library_id, Roster())


@router.get("/{council_name}")
async def council(request: Request, library_id: UUID, council_name: Kind):
    value = await configuration(request, library_id)
    return {"mode": value.mode, "models": value.councils[council_name]}


@router.get("/{council_name}/enabled")
async def enabled_models(request: Request, library_id: UUID, council_name: Kind):
    value = await configuration(request, library_id)
    return {"mode": value.mode, "models": value.enabled(council_name)}


@router.put("/mode")
async def select_mode(request: Request, library_id: UUID, body: Selection) -> Roster:
    value = await configuration(request, library_id)
    updated = value.model_copy(update={"mode": body.mode})
    rosters(request)[library_id] = updated
    return updated


def replace(request, library_id, value, kind, models):
    updated = value.model_copy(update={"councils": value.councils | {kind: models}})
    rosters(request)[library_id] = updated
    return updated


@router.post("/{council_name}/models", status_code=201)
async def add_model(request: Request, library_id: UUID, council_name: Kind, body: Model) -> Roster:
    value = await configuration(request, library_id)
    models = value.councils[council_name]
    if len(models) >= 32 or any(m.name == body.name or m.model_id == body.model_id for m in models):
        raise HTTPException(409)
    return replace(request, library_id, value, council_name, (*models, body))


@router.patch("/{council_name}/models/{model_name}")
async def update_model(
    request: Request, library_id: UUID, council_name: Kind, model_name: Name, body: Change
) -> Roster:
    value = await configuration(request, library_id)
    changes = body.model_dump(exclude_none=True)
    if not changes:
        raise HTTPException(422)
    models = value.councils[council_name]
    if not any(m.name == model_name for m in models):
        raise HTTPException(404)
    changed = tuple(m.model_copy(update=changes) if m.name == model_name else m for m in models)
    return replace(request, library_id, value, council_name, changed)


@router.post("/{council_name}/vote")
async def vote(request: Request, library_id: UUID, council_name: Kind, body: Ballot):
    value = await configuration(request, library_id)
    return value.vote(council_name, body.votes)
