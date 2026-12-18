"""Taxonomy-aware Screenwriter Retriever & LLM Prompt Block Formatter."""

from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from polia_screenwriter.config import settings
from polia_screenwriter.vector_store import ScreenwriterVectorStore

_STYLE_CODE_RE = re.compile(r"^#?\s*style[\s_-]*0?(\d{1,2})$", re.IGNORECASE)


@lru_cache(maxsize=4)
def load_taxonomy(taxonomy_path: str | None = None) -> dict[str, Any]:
    path = Path(taxonomy_path or settings.TAXONOMY_PATH)
    return json.loads(path.read_text(encoding="utf-8"))


MASTER_BLUEPRINT_PATH = settings.ROOT_DIR / "config" / "master_blueprint_v61.json"


@lru_cache(maxsize=4)
def load_master_blueprint(snapshot_path: str | None = None) -> dict[str, Any]:
    """Load the canonical Master Blueprint v6.1 snapshot (contract layer).

    Returns {} when the snapshot is absent/unreadable so retrieval falls
    back to taxonomy-only behavior instead of failing. Regenerate via
    scripts/export_master_blueprint_v61.py; never hand-edit the snapshot.
    """
    path = Path(snapshot_path or MASTER_BLUEPRINT_PATH)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _round_half_even(x: float) -> int:
    floor = int(x)  # x >= 0 in all contract-scaling uses
    diff = x - floor
    if diff < 0.5:
        return floor
    if diff > 0.5:
        return floor + 1
    return floor if floor % 2 == 0 else floor + 1


def compute_contract_act_bounds(
    total_scenes: int, ratios: list[float]
) -> list[tuple[int, int]]:
    """Replicate backend compute_scaled_act_bounds (cumulative half-even)."""
    valid = [float(r) for r in ratios if float(r) > 0]
    if not valid:
        return []
    safe_total = max(len(valid), int(total_scenes or 50))
    total_ratio = sum(valid) or 1.0
    bounds: list[tuple[int, int]] = []
    cum = 0.0
    prev_end = 0
    for idx, ratio in enumerate(valid):
        cum += ratio / total_ratio
        if idx == len(valid) - 1:
            end = safe_total
        else:
            end = max(prev_end + 1, _round_half_even(safe_total * cum))
            remaining = len(valid) - 1 - idx
            if end > safe_total - remaining:
                end = safe_total - remaining
        bounds.append((prev_end + 1, end))
        prev_end = end
    return bounds


class ScreenwriterRetriever:
    """High-signal local retriever for Polya AI Screenwriter RAG endpoints."""

    def __init__(
        self,
        vector_store: ScreenwriterVectorStore | None = None,
        taxonomy_path: Path | None = None,
        master_blueprint: dict[str, Any] | None = None,
    ):
        self.vector_store = vector_store or ScreenwriterVectorStore()
        self.taxonomy = load_taxonomy(str(taxonomy_path or settings.TAXONOMY_PATH))
        self.master_blueprint = (
            master_blueprint if master_blueprint is not None else load_master_blueprint()
        )

    def normalize_style(self, style_input: str | None) -> tuple[str, str | None]:
        """Map any `#Style 01`..`#Style 18` or family alias to `(style_family, canonical_style_code)`."""
        raw = (style_input or "").strip()
        if not raw:
            return "photorealistic", None

        match = _STYLE_CODE_RE.match(raw)
        if match:
            num = int(match.group(1))
            if 1 <= num <= 18:
                code = f"#Style {num:02d}"
                entry = self.taxonomy.get("style_catalog", {}).get(code)
                if entry:
                    return entry["family"], code

        lowered = raw.lower().replace("-", "_").replace(" ", "_")
        special_namespaces = {
            "roblox_movie": "stylized_3d",
            "roblox": "stylized_3d",
            "minecraft_movie": "stylized_3d",
            "minecraft": "stylized_3d",
            "gacha_life_movie": "anime_2d",
            "gacha_life": "anime_2d",
            "gacha": "anime_2d",
        }
        if lowered in special_namespaces:
            canonical = lowered if lowered.endswith("_movie") else (
                "gacha_life_movie" if lowered in ("gacha_life", "gacha") else f"{lowered}_movie"
            )
            return special_namespaces[lowered], canonical

        families = self.taxonomy.get("style_taxonomy_families", {})
        if lowered in families:
            return lowered, None

        alias_map = {
            "live_action": "photorealistic",
            "photoreal": "photorealistic",
            "3d": "stylized_3d",
            "pixar": "stylized_3d",
            "arcane": "stylized_3d",
            "clay": "stop_motion",
            "miniature": "stop_motion",
            "2d": "anime_2d",
            "anime": "anime_2d",
            "ghibli": "anime_2d",
            "graphic_novel": "anime_2d",
        }
        for key, fam in alias_map.items():
            if key in lowered:
                return fam, None

        return "photorealistic", None

    def get_writing_directives(self, style_family: str) -> dict[str, Any]:
        fam_data = self.taxonomy.get("style_taxonomy_families", {}).get(style_family, {})
        return dict(fam_data.get("writing_directives", {}))

    # ------------------------------------------------------------------
    # Master Blueprint v6.1 contract layer (source of truth)
    # ------------------------------------------------------------------
    def _contract_config(self) -> dict[str, Any]:
        resolved = self.master_blueprint.get("resolved_contract_200") or {}
        return resolved.get("screenwriter_config") or {}

    def get_blueprint_version(self) -> str:
        return str((self.master_blueprint.get("blueprint") or {}).get("version") or "")

    def get_contract_act_window(
        self,
        act_number: int | None,
        total_scenes: int | None = None,
        structure_type: str | None = None,
    ) -> dict[str, Any] | None:
        """Act window from the v6.1 contract, scaled to ``total_scenes``.

        Applies only when the requested structure matches the snapshot's
        resolved structure (default 4_act); other structures keep the
        taxonomy guide. Bounds use the backend's cumulative half-even
        partition over the snapshot ratios.
        """
        config = self._contract_config()
        dist = config.get("freytag_act_distribution") or []
        snap_structure = config.get("structure_type")
        if not dist or act_number is None:
            return None
        act = int(act_number)
        if act < 1 or act > len(dist):
            return None
        if structure_type and snap_structure and str(structure_type) != str(snap_structure):
            return None
        ratios = [float(i.get("ratio") or 0) for i in dist]
        if any(r <= 0 for r in ratios):
            return None
        total = int(total_scenes or 0) or int(config.get("total_scenes") or 200)
        bounds = compute_contract_act_bounds(total, ratios)
        if act > len(bounds):
            return None
        item = dist[act - 1]
        mandates = (self.master_blueprint.get("content") or {}).get("act_mandates") or {}
        start, end = bounds[act - 1]
        return {
            "act_number": act,
            "stage_name": item.get("stage_name") or "",
            "start_scene": start,
            "end_scene": end,
            "scene_count": end - start + 1,
            "total_scenes": total,
            "ratio": ratios[act - 1],
            "dramatic_mandate": mandates.get(str(act)) or item.get("dramatic_mandate") or "",
        }

    def get_contract_cold_open(self) -> dict[str, Any]:
        return dict(self._contract_config().get("cold_open") or {})

    def get_contract_word_cap(self, duration_tier: str | None) -> int | None:
        """Dialogue word cap for a duration tier from the v6.1 contract."""
        if not duration_tier:
            return None
        tiers = (
            (self._contract_config().get("dialogue_calibration") or {}).get(
                "max_words_by_duration"
            )
            or {}
        )
        match = re.match(r"\s*(\d+)\s*s", str(duration_tier))
        if not match:
            return None
        cap = tiers.get(f"{match.group(1)}s")
        return int(cap) if cap is not None else None

    @staticmethod
    def _act_stage_filter(act_number: int | None, act_stage: str | None) -> str | None:
        if act_stage and act_stage.strip():
            return act_stage.strip()
        if act_number is not None:
            return f"Act {int(act_number)}"
        return None

    # ------------------------------------------------------------------
    # Endpoint Retrieval Handlers
    # ------------------------------------------------------------------
    def retrieve_structure_rules(
        self,
        query: str = "",
        style: str | None = None,
        structure_type: str | None = None,
        act_number: int | None = None,
        rule_category: str | None = None,
        total_scenes: int | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        style_family, style_code = self.normalize_style(style)
        directives = self.get_writing_directives(style_family)

        effective_query = " ".join(
            p for p in [query, structure_type or "", f"act {act_number}" if act_number else "", rule_category or "", style_family] if p
        )
        items = self.vector_store.search_craft_rules(
            query=effective_query,
            style_family=style_family,
            style_code=style_code,
            structure_type=structure_type,
            act_number=act_number,
            rule_category=rule_category,
            top_k=top_k,
        )

        struct_meta = self.taxonomy.get("narrative_structures", {}).get(structure_type or "", {})
        lines = [
            f"[SCREENWRITER CRAFT] style={style_family}"
            + (f" ({style_code})" if style_code else "")
            + (f" | structure={structure_type}" if structure_type else "")
            + (f" | act={act_number}" if act_number else ""),
            f"DIRECTIVES: density={directives.get('dialogue_density', '')} | subtext={directives.get('subtext_ratio', '')}",
        ]
        if struct_meta:
            lines.append(f"STRUCTURE: {struct_meta.get('label', '')} — {struct_meta.get('description', '')}")
        contract_window = self.get_contract_act_window(act_number, total_scenes, structure_type)
        if contract_window:
            lines.append(
                f"CONTRACT ACT WINDOW (Master Blueprint v{self.get_blueprint_version()}): "
                f"Act {contract_window['act_number']} ({contract_window['stage_name']}) "
                f"scenes {contract_window['start_scene']}-{contract_window['end_scene']} "
                f"of {contract_window['total_scenes']} — {contract_window['dramatic_mandate']}"
            )
        for it in items:
            lines.append(
                f"- [{it['rule_code']}] ({it['source']}) {it['title']}: {it['rule_text']} | AVOID: {it['anti_pattern']}"
            )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "style_family": style_family,
            "style_code": style_code,
            "writing_directives": directives,
            "contract_act_window": contract_window,
            "items": items,
            "prompt_block": "\n".join(lines),
            "latency_ms": latency_ms,
        }

    def retrieve_treatment_beats(
        self,
        query: str = "",
        style: str | None = None,
        structure_type: str | None = None,
        act_number: int | None = None,
        act_stage: str | None = None,
        total_scenes: int | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        style_family, style_code = self.normalize_style(style)
        directives = self.get_writing_directives(style_family)
        stage_filter = self._act_stage_filter(act_number, act_stage)

        effective_query = " ".join(
            p for p in [query, stage_filter or "", structure_type or "", style_family] if p
        )
        beats = self.vector_store.search_scene_beats(
            query=effective_query,
            style_family=style_family,
            style_code=style_code,
            act_stage=stage_filter,
            top_k=top_k,
        )
        rules = self.vector_store.search_craft_rules(
            query=effective_query,
            style_family=style_family,
            style_code=style_code,
            structure_type=structure_type or "5_act",
            act_number=act_number,
            top_k=2,
        )

        # Contract layer wins over the taxonomy Freytag guide when the
        # requested structure matches the v6.1 snapshot structure.
        contract_window = self.get_contract_act_window(act_number, total_scenes, structure_type)
        freytag_guide = ""
        if contract_window:
            freytag_guide = (
                f"ACT {contract_window['act_number']} ({contract_window['stage_name']}) "
                f"scenes {contract_window['start_scene']}-{contract_window['end_scene']} "
                f"of {contract_window['total_scenes']} (Master Blueprint v{self.get_blueprint_version()} contract): "
                f"{contract_window['dramatic_mandate']}"
            )
        elif act_number and 1 <= int(act_number) <= 5:
            fn = self.taxonomy.get("freytag_5act_scale_guide", {}).get("act_functions", {}).get(str(int(act_number)), {})
            if fn:
                freytag_guide = f"ACT {act_number} ({fn.get('stage', '')}): {fn.get('value_shift_mandate', '')}"
                if total_scenes:
                    freytag_guide += f" [scale={total_scenes} scenes]"

        lines = [
            f"[SCREENWRITER CRAFT] Treatment Architecture | style={style_family}"
            + (f" ({style_code})" if style_code else "")
            + (f" | {stage_filter}" if stage_filter else ""),
        ]
        if freytag_guide:
            lines.append(freytag_guide)
        if act_number and int(act_number) == 1:
            cold = self.get_contract_cold_open()
            if cold:
                lines.append(
                    f"COLD OPEN (v{self.get_blueprint_version()} contract): "
                    f"mode={cold.get('mode', '')} scenes "
                    f"{(cold.get('scene_range') or [1, 3])[0]}-{(cold.get('scene_range') or [1, 3])[-1]} "
                    f"({cold.get('duration_seconds', '')}s) — {cold.get('separation_rule', '')}"
                )
        for r in rules:
            lines.append(f"LAW [{r['rule_code']}]: {r['title']} — {r['rule_text']}")

        lines.append("[SCENE & DIALOGUE EXEMPLARS]")
        for b in beats:
            lines.append(
                f"- [{b['beat_code']}] {b['act_stage']} | {b['narrative_function']} | Shift: {b['value_shift']} | {b['slugline']}"
            )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "style_family": style_family,
            "style_code": style_code,
            "writing_directives": directives,
            "contract_act_window": contract_window,
            "items": beats,
            "craft_rules": rules,
            "prompt_block": "\n".join(lines),
            "latency_ms": latency_ms,
        }

    def retrieve_scene_craft(
        self,
        query: str = "",
        style: str | None = None,
        act_number: int | None = None,
        act_stage: str | None = None,
        narrative_function: str | None = None,
        duration_tier: str | None = None,
        max_words: int | None = None,
        top_k: int = 4,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        style_family, style_code = self.normalize_style(style)
        directives = self.get_writing_directives(style_family)
        stage_filter = self._act_stage_filter(act_number, act_stage)

        contract_cap = self.get_contract_word_cap(duration_tier)
        effective_max_words = max_words if max_words is not None else contract_cap

        effective_query = " ".join(
            p for p in [query, narrative_function or "", stage_filter or "", style_family] if p
        )
        items = self.vector_store.search_scene_beats(
            query=effective_query,
            style_family=style_family,
            style_code=style_code,
            act_stage=stage_filter,
            narrative_function=narrative_function,
            duration_bucket=duration_tier,
            max_words=effective_max_words,
            top_k=top_k,
        )

        lines = [
            f"[SCREENWRITER CRAFT] style={style_family}"
            + (f" ({style_code})" if style_code else "")
            + (f" | tier={duration_tier}" if duration_tier else ""),
            f"ACTION GRAMMAR: {directives.get('action_beat_grammar', '')}",
            f"PACING: {directives.get('pacing_rules', '')}",
        ]
        if duration_tier and contract_cap is not None:
            lines.append(
                f"DIALOGUE CAP (Master Blueprint v{self.get_blueprint_version()} contract): "
                f"{duration_tier} <= {contract_cap} words"
            )
        lines.append("[SCENE & DIALOGUE EXEMPLARS]")
        for b in items:
            lines.append(
                f"- [{b['beat_code']}] {b['slugline']} ({b['duration_bucket']}, {b['dialogue_word_count']}w, {b['transition_type']})\n"
                f"  ACTION: {b['action_beat']}\n"
                f"  DIALOGUE: \"{b['dialogue_sample']}\"\n"
                f"  SHIFT: {b['value_shift']} | WHY: {b['why_it_works']}"
            )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "style_family": style_family,
            "style_code": style_code,
            "writing_directives": directives,
            "contract_word_cap": contract_cap,
            "items": items,
            "prompt_block": "\n".join(lines),
            "latency_ms": latency_ms,
        }

    def retrieve_dialogue_cut(
        self,
        query: str = "",
        style: str | None = None,
        duration_tier: str | None = None,
        max_words: int | None = None,
        transition_type: str | None = None,
        subtext_type: str | None = None,
        top_k: int = 4,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        style_family, style_code = self.normalize_style(style)
        directives = self.get_writing_directives(style_family)

        contract_cap = self.get_contract_word_cap(duration_tier)
        effective_max_words = max_words if max_words is not None else contract_cap

        effective_query = " ".join(
            p for p in [query, subtext_type or "", transition_type or "", duration_tier or "", style_family] if p
        )
        items = self.vector_store.search_dialogue_patterns(
            query=effective_query,
            style_family=style_family,
            style_code=style_code,
            duration_tier=duration_tier,
            max_words=effective_max_words,
            transition_type=transition_type,
            subtext_type=subtext_type,
            top_k=top_k,
        )

        lines = [
            f"[SCREENWRITER CRAFT] Dialogue & Audio Cut | style={style_family}"
            + (f" ({style_code})" if style_code else "")
            + (f" | tier={duration_tier}" if duration_tier else ""),
            f"SUBTEXT RATIO: {directives.get('subtext_ratio', '')}",
            f"J/L CADENCE: {directives.get('preferred_jl_cut_cadence', '')}",
        ]
        if duration_tier and contract_cap is not None:
            lines.append(
                f"DIALOGUE CAP (Master Blueprint v{self.get_blueprint_version()} contract): "
                f"{duration_tier} <= {contract_cap} words"
            )
        lines.append("[SCENE & DIALOGUE EXEMPLARS]")
        for p in items:
            lines.append(
                f"- [{p['pattern_code']}] {p['subtext_type']} | {p['duration_tier']} ({p['word_count']}w) | {p['transition_type']} (lead {p['audio_lead_seconds']}s)\n"
                f"  CUT VERBOSE: \"{p['verbose_before']}\" -> SUBTEXT: \"{p['subtext_after']}\"\n"
                f"  NOTE: {p['craft_note']}"
            )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "style_family": style_family,
            "style_code": style_code,
            "writing_directives": directives,
            "contract_word_cap": contract_cap,
            "items": items,
            "prompt_block": "\n".join(lines),
            "latency_ms": latency_ms,
        }

    def retrieve_character_voice(
        self,
        query: str = "",
        style: str | None = None,
        role_archetype: str | None = None,
        top_k: int = 4,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        style_family, style_code = self.normalize_style(style)
        directives = self.get_writing_directives(style_family)

        effective_query = " ".join(
            p for p in [query, role_archetype or "", style_family] if p
        )
        items = self.vector_store.search_character_voice_arcs(
            query=effective_query,
            style_family=style_family,
            style_code=style_code,
            role_archetype=role_archetype,
            top_k=top_k,
        )

        lines = [
            f"[VOICE DNA & 5-STATE ARC] style={style_family}"
            + (f" ({style_code})" if style_code else "")
            + (f" | archetype={role_archetype}" if role_archetype else ""),
            f"DENSITY: {directives.get('dialogue_density', '')}",
        ]
        for a in items:
            lines.append(
                f"- [{a['arc_code']}] {a['role_archetype']} | Cadence: {a['cadence_signature']}\n"
                f"  VOICE DNA: {a['voice_dna_example']}\n"
                f"  CONTRAST: {a['contrast_rule']}\n"
                f"  5-STATE ARC: #State 01: {a['state_01']} -> #State 02: {a['state_02']} -> #State 03: {a['state_03']} -> #State 04: {a['state_04']} -> #State 05: {a['state_05']}"
            )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "style_family": style_family,
            "style_code": style_code,
            "writing_directives": directives,
            "items": items,
            "prompt_block": "\n".join(lines),
            "latency_ms": latency_ms,
        }
