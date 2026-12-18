"""FastAPI Local RAG Bridge for Polya AI Screenwriter Trainer (port 8766)."""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from polia_screenwriter.config import settings
from polia_screenwriter.retriever import ScreenwriterRetriever
from polia_screenwriter.vector_store import TABLES, ScreenwriterVectorStore
from polia_screenwriter.knowledge_store import ScreenwriterKnowledgeStore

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
_knowledge_store = ScreenwriterKnowledgeStore()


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
    total_scenes: Optional[int] = Field(default=None, ge=1, le=500, description="Scales the v6.1 contract act window")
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


class YouTubeIngestRequest(BaseModel):
    url: str = Field(..., description="YouTube video, Shorts, playlist item, or watch URL")
    style_code: str = Field(..., description="#Style 01..#Style 18 or an isolated special genre slug")
    style_family: Optional[str] = Field(default=None, description="photorealistic, stylized_3d, stop_motion, anime_2d")
    title: Optional[str] = Field(default=None)


class KnowledgeChunk(BaseModel):
    chunk_id: str
    track: str = "screenwriter"
    source_type: str = "note"
    source_id: str = ""
    title: str = ""
    content: str
    priority: int = 0


class KnowledgeIngestRequest(BaseModel):
    namespace: str = Field(description="Exact isolated style namespace")
    chunks: list[KnowledgeChunk] = Field(default_factory=list)


class KnowledgeRetrieveRequest(BaseModel):
    namespace: str = Field(description="Exact isolated style namespace")
    query: str = ""
    top_k: int = Field(default=5, ge=1, le=20)
    track: Optional[str] = Field(default="screenwriter")


def _pick_style(style: Optional[str], style_code: Optional[str]) -> Optional[str]:
    return (style_code or "").strip() or (style or "").strip() or None


def _with_style_knowledge(
    result: dict[str, Any],
    style: Optional[str],
    query: str,
    *,
    style_code: Optional[str] = None,
) -> dict[str, Any]:
    """Inject isolated custom knowledge into every screenwriter prompt block."""
    namespace = style_code or style
    if not namespace:
        return result
    try:
        items = _knowledge_store.retrieve(
            namespace, query, top_k=5, track="screenwriter"
        )
        result["style_knowledge"] = items
        if items:
            lines = [
                f"[POLYA AI SCREENWRITER ISOLATED STYLE KNOWLEDGE | namespace={namespace}]",
                "Manual directives (highest priority) first:",
            ]
            for item in items:
                label = "MANUAL NOTE" if item["source_type"] == "note" else "REFERENCE DOCUMENT"
                lines.append(f"- [{label}] {item['title'] or item['chunk_id']}: {item['content']}")
            result["prompt_block"] = (
                str(result.get("prompt_block") or "").rstrip() + "\n" + "\n".join(lines)
            )
    except Exception as exc:
        result["style_knowledge"] = []
        result["style_knowledge_error"] = str(exc)
    return result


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
    result = _retriever.retrieve_structure_rules(
        query=req.query,
        style=_pick_style(req.style, req.style_code),
        structure_type=req.structure_type,
        act_number=req.act_number,
        rule_category=req.rule_category,
        total_scenes=req.total_scenes,
        top_k=req.top_k,
    )
    return _with_style_knowledge(result, req.style, req.query, style_code=result.get("style_code"))


@app.post("/retrieve/treatment_beats")
def retrieve_treatment_beats(req: TreatmentBeatsRequest) -> dict[str, Any]:
    result = _retriever.retrieve_treatment_beats(
        query=req.query,
        style=_pick_style(req.style, req.style_code),
        structure_type=req.structure_type,
        act_number=req.act_number,
        act_stage=req.act_stage,
        total_scenes=req.total_scenes,
        top_k=req.top_k,
    )
    return _with_style_knowledge(result, req.style, req.query, style_code=result.get("style_code"))


@app.post("/retrieve/scene_craft")
def retrieve_scene_craft(req: SceneCraftRequest) -> dict[str, Any]:
    result = _retriever.retrieve_scene_craft(
        query=req.query,
        style=_pick_style(req.style, req.style_code),
        act_number=req.act_number,
        act_stage=req.act_stage,
        narrative_function=req.narrative_function,
        duration_tier=req.duration_tier or req.duration_bucket,
        max_words=req.max_words,
        top_k=req.top_k,
    )
    return _with_style_knowledge(result, req.style, req.query, style_code=result.get("style_code"))


@app.post("/retrieve/dialogue_cut")
def retrieve_dialogue_cut(req: DialogueCutRequest) -> dict[str, Any]:
    result = _retriever.retrieve_dialogue_cut(
        query=req.query,
        style=_pick_style(req.style, req.style_code),
        duration_tier=req.duration_tier,
        max_words=req.max_words,
        transition_type=req.transition_type,
        subtext_type=req.subtext_type,
        top_k=req.top_k,
    )
    return _with_style_knowledge(result, req.style, req.query, style_code=result.get("style_code"))


@app.post("/retrieve/character_voice")
def retrieve_character_voice(req: CharacterVoiceRequest) -> dict[str, Any]:
    result = _retriever.retrieve_character_voice(
        query=req.query,
        style=_pick_style(req.style, req.style_code),
        role_archetype=req.role_archetype,
        top_k=req.top_k,
    )
    return _with_style_knowledge(result, req.style, req.query, style_code=result.get("style_code"))


@app.post("/knowledge/ingest")
def ingest_style_knowledge(req: KnowledgeIngestRequest) -> dict[str, Any]:
    """Index custom text chunks into one strict Screenwriter namespace."""
    try:
        written = _knowledge_store.ingest(req.namespace, [c.model_dump() for c in req.chunks])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "status": "indexed",
        "namespace": req.namespace,
        "chunks_indexed": written,
        "namespace_total": _knowledge_store.count(req.namespace),
    }


@app.post("/knowledge/retrieve")
def retrieve_style_knowledge(req: KnowledgeRetrieveRequest) -> dict[str, Any]:
    """Retrieve custom knowledge from exactly one Screenwriter namespace."""
    try:
        items = _knowledge_store.retrieve(
            req.namespace,
            req.query,
            top_k=req.top_k,
            track=req.track,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"namespace": req.namespace, "items": items}


@app.delete("/knowledge/{namespace}")
def delete_style_knowledge(
    namespace: str,
    source_type: Optional[str] = None,
    source_id: Optional[str] = None,
) -> dict[str, Any]:
    deleted = _knowledge_store.delete(
        namespace, source_type=source_type, source_id=source_id
    )
    return {"status": "DELETED", "namespace": namespace, "chunks_deleted": deleted}


@app.post("/ingest/youtube")
def ingest_youtube_endpoint(req: YouTubeIngestRequest) -> dict[str, Any]:
    """Download captions, distill craft, and persist into the requested isolated namespace."""
    from polia_screenwriter.youtube_ingest import YouTubeIngestError, ingest_youtube

    style_family = (req.style_family or "").strip()
    if not style_family:
        style_family, _ = _retriever.normalize_style(req.style_code)
    try:
        result = ingest_youtube(
            url=req.url,
            style_code=req.style_code,
            style_family=style_family,
            title=req.title or "",
            vector_store=_store,
        )
    except YouTubeIngestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("YouTube ingest endpoint failed")
        raise HTTPException(status_code=500, detail=f"YouTube ingest failed: {exc}") from exc

    if result.get("status") != "completed":
        raise HTTPException(status_code=502, detail=result)
    return result
