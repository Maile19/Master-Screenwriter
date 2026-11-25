"""FastAPI Local RAG Bridge for Polya AI Screenwriter Trainer (port 8766)."""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from polia_screenwriter.config import settings
from polia_screenwriter.retriever import ScreenwriterRetriever
from polia_screenwriter.vector_store import TABLES, ScreenwriterVectorStore

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("polia_screenwriter.api")

app = FastAPI(
    title="Polya AI Screenwriter Trainer - Local RAG Bridge",
    version=settings.APP_VERSION,
    docs_url="/docs",
)

_store = ScreenwriterVectorStore()
_retriever = ScreenwriterRetriever(vector_store=_store)


def get_retriever() -> ScreenwriterRetriever:
    return _retriever


# ----------------------------------------------------------------------
# Request Schemas
# ----------------------------------------------------------------------
class StructureRulesRequest(BaseModel):
    query: str = Field(default="", description="Screenwriting topic, dramatic problem, or beat query")
    style: Optional[str] = Field(default=None, description="Style code (#Style 01..#Style 18) or family")
    style_code: Optional[str] = Field(default=None, description="Alias for style code")
    structure_type: Optional[str] = Field(default=None, description="3_act, 4_act, 5_act, youtube_viral")
    act_number: Optional[int] = Field(default=None, ge=0, le=5)
    rule_category: Optional[str] = Field(default=None)
    top_k: int = Field(default=5, ge=1, le=20)


class TreatmentBeatsRequest(BaseModel):
    query: str = Field(default="", description="Treatment goal, conflict, or act focus")
    style: Optional[str] = Field(default=None)
    style_code: Optional[str] = Field(default=None)
    structure_type: Optional[str] = Field(default=None)
    act_number: Optional[int] = Field(default=None, ge=1, le=5)
    act_stage: Optional[str] = Field(default=None)
    total_scenes: Optional[int] = Field(default=None, ge=1, le=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class SceneCraftRequest(BaseModel):
    query: str = Field(default="", description="Scene dramatic beat or visual goal")
    style: Optional[str] = Field(default=None)
    style_code: Optional[str] = Field(default=None)
    act_number: Optional[int] = Field(default=None, ge=1, le=5)
    act_stage: Optional[str] = Field(default=None)
    narrative_function: Optional[str] = Field(default=None)
    duration_tier: Optional[str] = Field(default=None, description="5s_max14, 10s_max28, 15s_max42")
    duration_bucket: Optional[str] = Field(default=None, description="Alias for duration_tier")
    max_words: Optional[int] = Field(default=None, ge=1, le=200)
    top_k: int = Field(default=4, ge=1, le=20)


class DialogueCutRequest(BaseModel):
    query: str = Field(default="", description="Dialogue intent, conflict, or verbose draft line")
    style: Optional[str] = Field(default=None)
    style_code: Optional[str] = Field(default=None)
    duration_tier: Optional[str] = Field(default=None, description="5s_max14, 10s_max28, 15s_max42")
    max_words: Optional[int] = Field(default=None, ge=1, le=200)
    transition_type: Optional[str] = Field(default=None, description="J_CUT, L_CUT, HARD_CUT")
    subtext_type: Optional[str] = Field(default=None)
    top_k: int = Field(default=4, ge=1, le=20)


class CharacterVoiceRequest(BaseModel):
    query: str = Field(default="", description="Character motivation, tone, or arc query")
    style: Optional[str] = Field(default=None)
    style_code: Optional[str] = Field(default=None)
    role_archetype: Optional[str] = Field(default=None, description="PROTAGONIST, ANTAGONIST, MENTOR/ALLY, SHADOW/WILDCARD")
    top_k: int = Field(default=4, ge=1, le=20)


def _pick_style(style: Optional[str], style_code: Optional[str]) -> Optional[str]:
    return (style_code or "").strip() or (style or "").strip() or None


# ----------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "polia-screenwriter-api",
        "version": settings.APP_VERSION,
        "port": settings.PORT,
    }


@app.get("/ready")
def ready() -> dict[str, Any]:
    try:
        counts = _store.get_table_counts()
    except Exception as exc:
        logger.exception("Readiness DB check failed")
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc

    empty_tables = [t for t in TABLES if counts.get(t, 0) <= 0]
    if empty_tables:
        raise HTTPException(
            status_code=503,
            detail={"status": "not_ready", "empty_tables": empty_tables, "counts": counts},
        )

    return {
        "status": "ready",
        "db_path": str(_store.db_path),
        "counts": counts,
    }


@app.post("/retrieve/structure_rules")
def retrieve_structure_rules(req: StructureRulesRequest) -> dict[str, Any]:
    return _retriever.retrieve_structure_rules(
        query=req.query,
        style=_pick_style(req.style, req.style_code),
        structure_type=req.structure_type,
        act_number=req.act_number,
        rule_category=req.rule_category,
        top_k=req.top_k,
    )


@app.post("/retrieve/treatment_beats")
def retrieve_treatment_beats(req: TreatmentBeatsRequest) -> dict[str, Any]:
    return _retriever.retrieve_treatment_beats(
        query=req.query,
        style=_pick_style(req.style, req.style_code),
        structure_type=req.structure_type,
        act_number=req.act_number,
        act_stage=req.act_stage,
        total_scenes=req.total_scenes,
        top_k=req.top_k,
    )


@app.post("/retrieve/scene_craft")
def retrieve_scene_craft(req: SceneCraftRequest) -> dict[str, Any]:
    return _retriever.retrieve_scene_craft(
        query=req.query,
        style=_pick_style(req.style, req.style_code),
        act_number=req.act_number,
        act_stage=req.act_stage,
        narrative_function=req.narrative_function,
        duration_tier=req.duration_tier or req.duration_bucket,
        max_words=req.max_words,
        top_k=req.top_k,
    )


@app.post("/retrieve/dialogue_cut")
def retrieve_dialogue_cut(req: DialogueCutRequest) -> dict[str, Any]:
    return _retriever.retrieve_dialogue_cut(
        query=req.query,
        style=_pick_style(req.style, req.style_code),
        duration_tier=req.duration_tier,
        max_words=req.max_words,
        transition_type=req.transition_type,
        subtext_type=req.subtext_type,
        top_k=req.top_k,
    )


@app.post("/retrieve/character_voice")
def retrieve_character_voice(req: CharacterVoiceRequest) -> dict[str, Any]:
    return _retriever.retrieve_character_voice(
        query=req.query,
        style=_pick_style(req.style, req.style_code),
        role_archetype=req.role_archetype,
        top_k=req.top_k,
    )
