"""9Router LLM screenplay distillation agent with strict word-gate & 429 cooldown."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
from pydantic import BaseModel, Field

from polia_screenwriter.config import settings
from polia_screenwriter.extractor import extract_and_select_scenes
from polia_screenwriter.parser import count_dialogue_metrics, parse_structured_slugline
from polia_screenwriter.vector_store import ScreenwriterVectorStore

logger = logging.getLogger(__name__)

RATE_LIMIT_EXIT_CODE = 75


class RateLimitError(RuntimeError):
    """Raised when 9Router / upstream LLM returns HTTP 429 or quota exhaustion."""

    def __init__(self, message: str, retry_delay_seconds: int | None = None):
        super().__init__(message)
        self.retry_delay_seconds = retry_delay_seconds


# ----------------------------------------------------------------------
# Pydantic Validation Models for LLM Distillation Output
# ----------------------------------------------------------------------
class DistilledSceneBeat(BaseModel):
    title: str
    act_stage: str
    narrative_function: str
    value_shift: str
    slugline: str
    action_beat: str
    dialogue_sample: str = ""
    transition_type: str = "HARD_CUT"
    why_it_works: str


class DistilledDialoguePattern(BaseModel):
    subtext_type: str
    transition_type: str = "J_CUT"
    audio_lead_seconds: float = 1.0
    verbose_before: str
    subtext_after: str
    craft_note: str


class DistilledCharacterVoiceArc(BaseModel):
    role_archetype: str
    cadence_signature: str
    voice_dna_example: str
    contrast_rule: str
    state_01: str
    state_02: str
    state_03: str
    state_04: str
    state_05: str


class DistilledCraftRule(BaseModel):
    title: str
    structure_type: str = "universal"
    act_number: int = Field(default=0, ge=0, le=5)
    rule_category: str = "scene_craft"
    rule_text: str
    anti_pattern: str


class DistilledScriptPackage(BaseModel):
    scene_beats: list[DistilledSceneBeat] = Field(default_factory=list)
    dialogue_micro_patterns: list[DistilledDialoguePattern] = Field(default_factory=list)
    character_voice_arcs: list[DistilledCharacterVoiceArc] = Field(default_factory=list)
    craft_rules: list[DistilledCraftRule] = Field(default_factory=list)


# ----------------------------------------------------------------------
# Rate-limit & Cooldown Helpers
# ----------------------------------------------------------------------
def is_rate_limit_response(status_code: int, body_or_err: str) -> bool:
    if status_code == 429:
        return True
    lower = (body_or_err or "").lower()
    return any(
        kw in lower
        for kw in ("resource_exhausted", "too many requests", "quota exceeded", "rate limit", "rate-limit")
    )


def parse_retry_delay_seconds(text: str, default_seconds: int) -> int:
    if not text:
        return default_seconds
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", text, re.IGNORECASE)
    if m:
        val = math.ceil(float(m.group(1)))
        if val > 0:
            return val
    m = re.search(r"retry\s+in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s", text, re.IGNORECASE)
    if m:
        total = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + math.ceil(float(m.group(3)))
        if total > 0:
            return total
    m = re.search(r"retry-after['\"]?\s*[:=]\s*['\"]?(\d+)", text, re.IGNORECASE)
    if m:
        val = int(m.group(1))
        if val > 0:
            return val
    return default_seconds


def read_cooldown_state(cooldown_path: Path | None = None) -> dict[str, Any] | None:
    path = Path(cooldown_path or settings.COOLDOWN_PATH)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        until = float(data.get("cooldown_until_epoch", 0))
        if time.time() < until:
            data["remaining_seconds"] = int(math.ceil(until - time.time()))
            return data
        path.unlink(missing_ok=True)
    except Exception:
        return None
    return None


def write_cooldown_state(
    delay_seconds: int,
    reason: str,
    cooldown_path: Path | None = None,
) -> dict[str, Any]:
    path = Path(cooldown_path or settings.COOLDOWN_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    delay = max(60, int(delay_seconds))
    until_epoch = time.time() + delay
    until_iso = datetime.fromtimestamp(until_epoch, tz=timezone.utc).isoformat()
    payload = {
        "cooldown_until_epoch": until_epoch,
        "cooldown_until_iso": until_iso,
        "delay_seconds": delay,
        "reason": reason[:400],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _normalize_transition(val: str) -> str:
    upper = (val or "").strip().upper().replace("-", "_")
    if "J_CUT" in upper or upper == "J":
        return "J_CUT"
    if "L_CUT" in upper or upper == "L":
        return "L_CUT"
    return "HARD_CUT"


def _strip_json_fences(raw: str) -> str:
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _extract_9router_content(resp: httpx.Response) -> str:
    raw_text = (resp.text or "").strip()
    if raw_text.startswith("data:"):
        chunks: list[str] = []
        for line in raw_text.splitlines():
            s = line.strip()
            if not s.startswith("data:"):
                continue
            payload_str = s[5:].strip()
            if payload_str == "[DONE]":
                break
            try:
                chunk = json.loads(payload_str)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                if isinstance(delta.get("content"), str):
                    chunks.append(delta["content"])
            except Exception:
                continue
        return "".join(chunks).strip()
    data = resp.json()
    return str(data["choices"][0]["message"]["content"]).strip()


# ----------------------------------------------------------------------
# Core Ingestion Agent
# ----------------------------------------------------------------------
class ScreenwriterIngestAgent:
    """Distills selected screenplay scenes via 9Router into validated KB records."""

    def __init__(
        self,
        vector_store: ScreenwriterVectorStore | None = None,
        cooldown_path: Path | None = None,
        llm_base_url: str | None = None,
        llm_api_key: str | None = None,
        llm_model: str | None = None,
    ):
        self.vector_store = vector_store or ScreenwriterVectorStore()
        self.cooldown_path = Path(cooldown_path or settings.COOLDOWN_PATH)
        self.llm_base_url = (llm_base_url or settings.LLM_BASE_URL).rstrip("/")
        self.llm_api_key = (llm_api_key if llm_api_key is not None else settings.LLM_API_KEY).strip()
        self.llm_model = (llm_model or settings.LLM_MODEL).strip()

    @staticmethod
    def _build_scene_digest(scenes: list[dict[str, Any]]) -> str:
        blocks: list[str] = []
        for sc in scenes:
            action = " ".join(sc.get("action_lines", [])[:4])[:450]
            dlgs = []
            for d in sc.get("dialogue_blocks", [])[:4]:
                dlgs.append(f"{d.get('character', 'SPEAKER')}: {d.get('text', '')[:180]}")
            dlg_text = " | ".join(dlgs) if dlgs else "[VISUAL / NON-VERBAL BEAT]"
            blocks.append(
                f"--- SCENE {sc.get('scene_number')} ({sc.get('arc_slot', 'beat')}) ---\n"
                f"SLUG: {sc.get('slugline')}\n"
                f"ACTION: {action}\n"
                f"DIALOGUE: {dlg_text}"
            )
        return "\n\n".join(blocks)

    def _call_llm(self, title: str, style_family: str, scenes: list[dict[str, Any]]) -> DistilledScriptPackage:
        scene_digest = self._build_scene_digest(scenes)
        system_prompt = (
            "You are a senior Hollywood script doctor and Polya AI Screenwriter curator. "
            "Distill masterclass screenplay craft from the provided scene digest into STRICT valid JSON ONLY. "
            "CRITICAL WORD BUDGET LAW: Every `dialogue_sample` and `subtext_after` MUST be <= 42 words "
            "(prefer punchy 4-14 words for 5s beats, 15-28 words for 10s beats, or 29-42 words for 15s beats). "
            "DIALOGUE COMPRESSION LAW: For every `dialogue_micro_patterns` entry, `verbose_before` MUST be a wordy, "
            "on-the-nose draft line, and `subtext_after` MUST be a STRICTLY SHORTER spoken screenplay dialogue line "
            "(or literally '[NON-VERBAL]') carrying the subtext — NEVER an analytical prose explanation of the subtext. "
            "Use `transition_type` strictly from J_CUT, L_CUT, HARD_CUT."
        )
        user_prompt = (
            f"SCRIPT TITLE: {title}\n"
            f"STYLE FAMILY: {style_family}\n\n"
            f"SELECTED SCENES:\n{scene_digest}\n\n"
            "Return JSON matching this exact top-level schema:\n"
            "{\n"
            '  "scene_beats": [{"title": str, "act_stage": "Act 1..5", "narrative_function": str, '
            '"value_shift": str, "slugline": str, "action_beat": str, "dialogue_sample": str, '
            '"transition_type": "J_CUT|L_CUT|HARD_CUT", "why_it_works": str}],\n'
            '  "dialogue_micro_patterns": [{"subtext_type": str, "transition_type": "J_CUT|L_CUT|HARD_CUT", '
            '"audio_lead_seconds": float, "verbose_before": str, "subtext_after": str, "craft_note": str}],\n'
            '  "character_voice_arcs": [{"role_archetype": "PROTAGONIST|ANTAGONIST|MENTOR/ALLY|SHADOW/WILDCARD", '
            '"cadence_signature": str, "voice_dna_example": str, "contrast_rule": str, '
            '"state_01": str, "state_02": str, "state_03": str, "state_04": str, "state_05": str}],\n'
            '  "craft_rules": [{"title": str, "structure_type": "3_act|4_act|5_act|youtube_viral|universal", '
            '"act_number": 0..5, "rule_category": str, "rule_text": str, "anti_pattern": str}]\n'
            "}\n"
            "Produce 3-5 scene_beats, 3-5 dialogue_micro_patterns, 1-2 character_voice_arcs, and 1-2 novel craft_rules."
        )

        headers = {"Content-Type": "application/json"}
        if self.llm_api_key:
            headers["Authorization"] = f"Bearer {self.llm_api_key}"

        payload = {
            "model": self.llm_model,
            "stream": False,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        with httpx.Client(timeout=float(settings.LLM_TIMEOUT_SECONDS)) as client:
            resp = client.post(f"{self.llm_base_url}/chat/completions", headers=headers, json=payload)

        if is_rate_limit_response(resp.status_code, resp.text):
            retry_after = resp.headers.get("Retry-After", "")
            combined = f"Retry-After: {retry_after}\n{resp.text}"
            delay = parse_retry_delay_seconds(combined, default_seconds=settings.COOLDOWN_SECONDS)
            raise RateLimitError(f"9Router rate limited ({resp.status_code}): {resp.text[:300]}", retry_delay_seconds=delay)

        resp.raise_for_status()
        content = _strip_json_fences(_extract_9router_content(resp))
        parsed = json.loads(content)
        return DistilledScriptPackage(**parsed)

    # ------------------------------------------------------------------
    # Hard Programmatic Quality Gate
    # ------------------------------------------------------------------
    def validate_and_persist(
        self,
        package: DistilledScriptPackage,
        source_key: str,
        title: str,
        style_family: str,
        style_code: str = "",
        prestige_score: float = 0.0,
        awards_tags: str = "",
        audience_rating: float = 0.0,
        release_year: int = 0,
    ) -> dict[str, int]:
        """Enforce strict <=42 word gate & slugline normalization before SQLite upsert."""
        yr = int(release_year or 0)
        if 0 < yr < 2000:
            raise ValueError(f"Modern Masterpiece Policy rejects pre-2000 release_year={yr} for '{title}'")
        key_hash = hashlib.blake2b(source_key.encode("utf-8"), digest_size=4).hexdigest().upper()
        source_label = f"Ingested Script: {title}"
        inserted = {"scene_beats": 0, "dialogue_micro_patterns": 0, "character_voice_arcs": 0, "craft_rules": 0, "rejected": 0}
        meta = {
            "style_code": style_code,
            "prestige_score": float(prestige_score),
            "awards_tags": awards_tags,
            "audience_rating": float(audience_rating),
            "release_year": yr,
        }

        for idx, b in enumerate(package.scene_beats, 1):
            if not b.title.strip() or not b.action_beat.strip() or not b.slugline.strip():
                inserted["rejected"] += 1
                continue
            dlg = b.dialogue_sample.strip()
            metrics = count_dialogue_metrics(dlg)
            if metrics["duration_tier"] == "over_limit":
                logger.info("Rejected scene_beat (%d words > 42): %s", metrics["word_count"], b.title)
                inserted["rejected"] += 1
                continue

            slug_norm = parse_structured_slugline(b.slugline)["normalized"] or b.slugline.strip().upper()
            self.vector_store.upsert_scene_beat({
                "beat_code": f"ING-BEAT-{key_hash}-{idx:02d}",
                "title": b.title.strip(),
                "act_stage": b.act_stage.strip() or "Act 1",
                "narrative_function": b.narrative_function.strip() or "scene_beat",
                "value_shift": b.value_shift.strip() or "Tension -> Shift",
                "duration_bucket": metrics["duration_tier"],
                "style_family": style_family,
                "slugline": slug_norm,
                "action_beat": b.action_beat.strip(),
                "dialogue_sample": dlg,
                "transition_type": _normalize_transition(b.transition_type),
                "why_it_works": b.why_it_works.strip() or "Craft exemplar.",
                "source": source_label,
                **meta,
            })
            inserted["scene_beats"] += 1

        for idx, p in enumerate(package.dialogue_micro_patterns, 1):
            verbose = p.verbose_before.strip()
            subtext = p.subtext_after.strip()
            if not verbose or not subtext:
                inserted["rejected"] += 1
                continue
            verbose_metrics = count_dialogue_metrics(verbose)
            metrics = count_dialogue_metrics(subtext)
            is_nonverbal = subtext.upper() == "[NON-VERBAL]"
            if metrics["duration_tier"] == "over_limit":
                logger.info("Rejected dialogue_pattern (%d words > 42): %s", metrics["word_count"], subtext[:40])
                inserted["rejected"] += 1
                continue
            if not is_nonverbal and (
                metrics["word_count"] == 0 or metrics["word_count"] >= verbose_metrics["word_count"]
            ):
                logger.info(
                    "Rejected non-compressed dialogue_pattern (%dw >= %dw): %s",
                    metrics["word_count"],
                    verbose_metrics["word_count"],
                    subtext[:50],
                )
                inserted["rejected"] += 1
                continue

            self.vector_store.upsert_dialogue_pattern({
                "pattern_code": f"ING-DLG-{key_hash}-{idx:02d}",
                "style_family": style_family,
                "subtext_type": p.subtext_type.strip() or "subtext_cut",
                "duration_tier": metrics["duration_tier"],
                "transition_type": _normalize_transition(p.transition_type),
                "audio_lead_seconds": max(0.0, min(5.0, float(p.audio_lead_seconds))),
                "verbose_before": verbose,
                "subtext_after": "[NON-VERBAL]" if is_nonverbal else subtext,
                "craft_note": p.craft_note.strip() or "Distilled subtext compression.",
                "source": source_label,
                **meta,
            })
            inserted["dialogue_micro_patterns"] += 1

        for idx, a in enumerate(package.character_voice_arcs, 1):
            if not a.cadence_signature.strip() or not a.voice_dna_example.strip():
                inserted["rejected"] += 1
                continue
            self.vector_store.upsert_character_voice_arc({
                "arc_code": f"ING-ARC-{key_hash}-{idx:02d}",
                "role_archetype": a.role_archetype.strip().upper() or "PROTAGONIST",
                "style_family": style_family,
                "cadence_signature": a.cadence_signature.strip(),
                "voice_dna_example": a.voice_dna_example.strip(),
                "contrast_rule": a.contrast_rule.strip() or "Distinct syntactic rhythm.",
                "state_01": a.state_01.strip() or "Baseline",
                "state_02": a.state_02.strip() or "Complication",
                "state_03": a.state_03.strip() or "Fracture",
                "state_04": a.state_04.strip() or "Crisis",
                "state_05": a.state_05.strip() or "Resolution",
                "source": source_label,
                **meta,
            })
            inserted["character_voice_arcs"] += 1

        for idx, r in enumerate(package.craft_rules, 1):
            if not r.title.strip() or not r.rule_text.strip():
                inserted["rejected"] += 1
                continue
            self.vector_store.upsert_craft_rule({
                "rule_code": f"ING-RULE-{key_hash}-{idx:02d}",
                "title": r.title.strip(),
                "structure_type": r.structure_type.strip() or "universal",
                "act_number": int(r.act_number),
                "style_family": style_family,
                "rule_category": r.rule_category.strip() or "scene_craft",
                "rule_text": r.rule_text.strip(),
                "anti_pattern": r.anti_pattern.strip() or "Generic exposition.",
                "source": source_label,
                **meta,
            })
            inserted["craft_rules"] += 1

        return inserted

    def ingest_pending(self, limit: int = 2, dry_run: bool = False) -> dict[str, Any]:
        """Process up to `limit` pending jobs subject to cooldown and DAILY_LIMIT."""
        cooldown = read_cooldown_state(self.cooldown_path)
        if cooldown and not dry_run:
            return {
                "status": "cooldown_active",
                "cooldown": cooldown,
                "processed": 0,
                "rate_limited": True,
            }

        job_counts = self.vector_store.get_job_counts()
        done_today = int(job_counts.get("completed_today_utc", 0))
        remaining_quota = max(0, settings.DAILY_LIMIT - done_today)
        if remaining_quota == 0 and not dry_run:
            return {
                "status": "daily_limit_reached",
                "daily_limit": settings.DAILY_LIMIT,
                "completed_today_utc": done_today,
                "processed": 0,
                "rate_limited": False,
            }

        effective_limit = min(limit, remaining_quota) if not dry_run else limit
        pending = self.vector_store.get_next_pending_jobs_round_robin(limit=effective_limit)
        if not pending:
            return {"status": "queue_empty", "processed": 0, "results": [], "rate_limited": False}

        results: list[dict[str, Any]] = []
        rate_limited = False

        for job in pending:
            src_key = job["source_key"]
            title = job["title"]
            style_family = job["style_family"]
            job_year = int(job.get("release_year") or 0)
            if 0 < job_year < 2000:
                if not dry_run:
                    self.vector_store.update_job_status(
                        src_key, "skipped", error_message=f"Rejected pre-2000 release_year={job_year}"
                    )
                results.append({"source_key": src_key, "status": "skipped", "reason": "pre_2000_rejected"})
                continue

            if not dry_run:
                self.vector_store.update_job_status(src_key, "processing")

            try:
                total_scenes, selected = extract_and_select_scenes(
                    src_key, max_scenes=settings.MAX_SCENES_PER_SCRIPT
                )
                if not selected:
                    if not dry_run:
                        self.vector_store.update_job_status(
                            src_key, "skipped", scenes_extracted=total_scenes,
                            error_message="No valid slugline scenes found"
                        )
                    results.append({"source_key": src_key, "status": "skipped", "total_scenes": total_scenes})
                    continue

                if dry_run:
                    results.append({
                        "source_key": src_key,
                        "title": title,
                        "style_family": style_family,
                        "status": "dry_run_ok",
                        "total_scenes": total_scenes,
                        "selected_scenes": len(selected),
                    })
                    continue

                package = self._call_llm(title=title, style_family=style_family, scenes=selected)
                counts = self.validate_and_persist(
                    package=package,
                    source_key=src_key,
                    title=title,
                    style_family=style_family,
                    style_code=str(job.get("style_code") or ""),
                    prestige_score=float(job.get("prestige_score") or 0.0),
                    awards_tags=str(job.get("awards_tags") or ""),
                    audience_rating=float(job.get("audience_rating") or 0.0),
                    release_year=job_year,
                )
                total_inserted = (
                    counts["scene_beats"]
                    + counts["dialogue_micro_patterns"]
                    + counts["character_voice_arcs"]
                    + counts["craft_rules"]
                )
                self.vector_store.update_job_status(
                    src_key,
                    "completed",
                    scenes_extracted=len(selected),
                    records_inserted=total_inserted,
                    error_message="",
                )
                results.append({
                    "source_key": src_key,
                    "title": title,
                    "style_family": style_family,
                    "status": "completed",
                    "scenes_extracted": len(selected),
                    "inserted": counts,
                })
            except RateLimitError as exc:
                delay = exc.retry_delay_seconds or settings.COOLDOWN_SECONDS
                cd = write_cooldown_state(delay, str(exc), self.cooldown_path)
                # Leave job pending for the next cycle
                self.vector_store.update_job_status(src_key, "pending", error_message=str(exc)[:300])
                rate_limited = True
                results.append({"source_key": src_key, "status": "rate_limited", "cooldown": cd})
                break
            except Exception as exc:
                logger.exception("Failed ingesting %s", src_key)
                if not dry_run:
                    self.vector_store.update_job_status(src_key, "failed", error_message=str(exc)[:400])
                results.append({"source_key": src_key, "status": "failed", "error": str(exc)[:300]})

        return {
            "status": "rate_limited" if rate_limited else "ok",
            "processed": len(results),
            "rate_limited": rate_limited,
            "results": results,
        }
