"""Local deterministic hybrid SQLite FTS5 BM25 + numpy n-gram vector store."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from polia_screenwriter.config import settings
from polia_screenwriter.parser import count_dialogue_metrics, tier_to_max_words

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_#]+")

TABLES = (
    "craft_rules",
    "scene_beats",
    "dialogue_micro_patterns",
    "character_voice_arcs",
)

_PARITY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("style_code", "TEXT DEFAULT ''"),
    ("prestige_score", "REAL DEFAULT 0"),
    ("awards_tags", "TEXT DEFAULT ''"),
    ("audience_rating", "REAL DEFAULT 0"),
    ("release_year", "INTEGER DEFAULT 0"),
)

_JOB_PARITY_COLUMNS: tuple[tuple[str, str], ...] = _PARITY_COLUMNS + (
    ("vetting_status", "TEXT DEFAULT 'pending_review'"),
    ("genre_tags", "TEXT DEFAULT ''"),
    ("script_source_type", "TEXT DEFAULT ''"),
)


def compute_local_embedding(text: str, dim: int | None = None) -> np.ndarray:
    """Compute a deterministic 512-dim L2-normalized word+char n-gram embedding.

    Uses zero external models or network calls:
    - word unigrams (weight 1.0)
    - word bigrams (weight 1.3)
    - character 3-grams and 4-grams (weight 0.55)
    """
    target_dim = dim or settings.EMBEDDING_DIM
    vec = np.zeros(target_dim, dtype=np.float32)
    normalized = (text or "").lower().strip()
    if not normalized:
        return vec

    tokens = _TOKEN_RE.findall(normalized)
    features: dict[str, float] = {}

    for tok in tokens:
        features[f"w1:{tok}"] = features.get(f"w1:{tok}", 0.0) + 1.0
        if len(tok) >= 3:
            padded = f"<{tok}>"
            for n in (3, 4):
                if len(padded) >= n:
                    for idx in range(len(padded) - n + 1):
                        cg = padded[idx : idx + n]
                        key = f"c{n}:{cg}"
                        features[key] = features.get(key, 0.0) + 0.55

    for idx in range(len(tokens) - 1):
        bg = f"w2:{tokens[idx]}_{tokens[idx + 1]}"
        features[bg] = features.get(bg, 0.0) + 1.3

    for feat, raw_weight in features.items():
        weight = 1.0 + math.log1p(raw_weight)
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h_val = int.from_bytes(digest, "little")
        bucket = h_val % target_dim
        sign = 1.0 if ((h_val >> 63) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec /= norm
    return vec.astype(np.float32)


def _fts_query_from_text(text: str) -> str:
    """Build a safe OR-joined FTS5 MATCH expression from free text."""
    tokens = [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) >= 2]
    # Strip leading '#' which breaks FTS5 syntax unless quoted
    cleaned = [t.lstrip("#") for t in tokens if t.lstrip("#")]
    if not cleaned:
        return ""
    deduped = list(dict.fromkeys(cleaned))[:18]
    return " OR ".join(f'"{t}"' for t in deduped)


class ScreenwriterVectorStore:
    """SQLite WAL + FTS5 BM25 + numpy cosine hybrid knowledge store."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path or settings.DB_PATH)
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._get_conn() as conn:
            # 1. craft_rules
            conn.execute("""
                CREATE TABLE IF NOT EXISTS craft_rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rule_code TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    structure_type TEXT NOT NULL,
                    act_number INTEGER NOT NULL,
                    style_family TEXT NOT NULL,
                    rule_category TEXT NOT NULL,
                    rule_text TEXT NOT NULL,
                    anti_pattern TEXT NOT NULL,
                    source TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_craft_rules_filter ON craft_rules(style_family, structure_type, act_number, rule_category)")
            conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS craft_rules_fts USING fts5(
                    rule_code, title, structure_type, style_family, rule_category, rule_text, anti_pattern, source,
                    content='craft_rules', content_rowid='id', tokenize='porter unicode61'
                )
            """)
            conn.executescript("""
                CREATE TRIGGER IF NOT EXISTS craft_rules_ai AFTER INSERT ON craft_rules BEGIN
                    INSERT INTO craft_rules_fts(rowid, rule_code, title, structure_type, style_family, rule_category, rule_text, anti_pattern, source)
                    VALUES (new.id, new.rule_code, new.title, new.structure_type, new.style_family, new.rule_category, new.rule_text, new.anti_pattern, new.source);
                END;
                CREATE TRIGGER IF NOT EXISTS craft_rules_ad AFTER DELETE ON craft_rules BEGIN
                    INSERT INTO craft_rules_fts(craft_rules_fts, rowid, rule_code, title, structure_type, style_family, rule_category, rule_text, anti_pattern, source)
                    VALUES ('delete', old.id, old.rule_code, old.title, old.structure_type, old.style_family, old.rule_category, old.rule_text, old.anti_pattern, old.source);
                END;
                CREATE TRIGGER IF NOT EXISTS craft_rules_au AFTER UPDATE ON craft_rules BEGIN
                    INSERT INTO craft_rules_fts(craft_rules_fts, rowid, rule_code, title, structure_type, style_family, rule_category, rule_text, anti_pattern, source)
                    VALUES ('delete', old.id, old.rule_code, old.title, old.structure_type, old.style_family, old.rule_category, old.rule_text, old.anti_pattern, old.source);
                    INSERT INTO craft_rules_fts(rowid, rule_code, title, structure_type, style_family, rule_category, rule_text, anti_pattern, source)
                    VALUES (new.id, new.rule_code, new.title, new.structure_type, new.style_family, new.rule_category, new.rule_text, new.anti_pattern, new.source);
                END;
            """)

            # 2. scene_beats
            conn.execute("""
                CREATE TABLE IF NOT EXISTS scene_beats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    beat_code TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    act_stage TEXT NOT NULL,
                    narrative_function TEXT NOT NULL,
                    value_shift TEXT NOT NULL,
                    duration_bucket TEXT NOT NULL,
                    dialogue_word_count INTEGER NOT NULL DEFAULT 0,
                    style_family TEXT NOT NULL,
                    slugline TEXT NOT NULL,
                    action_beat TEXT NOT NULL,
                    dialogue_sample TEXT NOT NULL,
                    transition_type TEXT NOT NULL,
                    why_it_works TEXT NOT NULL,
                    source TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_scene_beats_filter ON scene_beats(style_family, act_stage, duration_bucket, dialogue_word_count)")
            conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS scene_beats_fts USING fts5(
                    beat_code, title, act_stage, narrative_function, value_shift, style_family, slugline, action_beat, dialogue_sample, why_it_works, source,
                    content='scene_beats', content_rowid='id', tokenize='porter unicode61'
                )
            """)
            conn.executescript("""
                CREATE TRIGGER IF NOT EXISTS scene_beats_ai AFTER INSERT ON scene_beats BEGIN
                    INSERT INTO scene_beats_fts(rowid, beat_code, title, act_stage, narrative_function, value_shift, style_family, slugline, action_beat, dialogue_sample, why_it_works, source)
                    VALUES (new.id, new.beat_code, new.title, new.act_stage, new.narrative_function, new.value_shift, new.style_family, new.slugline, new.action_beat, new.dialogue_sample, new.why_it_works, new.source);
                END;
                CREATE TRIGGER IF NOT EXISTS scene_beats_ad AFTER DELETE ON scene_beats BEGIN
                    INSERT INTO scene_beats_fts(scene_beats_fts, rowid, beat_code, title, act_stage, narrative_function, value_shift, style_family, slugline, action_beat, dialogue_sample, why_it_works, source)
                    VALUES ('delete', old.id, old.beat_code, old.title, old.act_stage, old.narrative_function, old.value_shift, old.style_family, old.slugline, old.action_beat, old.dialogue_sample, old.why_it_works, old.source);
                END;
                CREATE TRIGGER IF NOT EXISTS scene_beats_au AFTER UPDATE ON scene_beats BEGIN
                    INSERT INTO scene_beats_fts(scene_beats_fts, rowid, beat_code, title, act_stage, narrative_function, value_shift, style_family, slugline, action_beat, dialogue_sample, why_it_works, source)
                    VALUES ('delete', old.id, old.beat_code, old.title, old.act_stage, old.narrative_function, old.value_shift, old.style_family, old.slugline, old.action_beat, old.dialogue_sample, old.why_it_works, old.source);
                    INSERT INTO scene_beats_fts(rowid, beat_code, title, act_stage, narrative_function, value_shift, style_family, slugline, action_beat, dialogue_sample, why_it_works, source)
                    VALUES (new.id, new.beat_code, new.title, new.act_stage, new.narrative_function, new.value_shift, new.style_family, new.slugline, new.action_beat, new.dialogue_sample, new.why_it_works, new.source);
                END;
            """)

            # 3. dialogue_micro_patterns
            conn.execute("""
                CREATE TABLE IF NOT EXISTS dialogue_micro_patterns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pattern_code TEXT UNIQUE NOT NULL,
                    style_family TEXT NOT NULL,
                    subtext_type TEXT NOT NULL,
                    duration_tier TEXT NOT NULL,
                    word_count INTEGER NOT NULL,
                    transition_type TEXT NOT NULL,
                    audio_lead_seconds REAL NOT NULL,
                    verbose_before TEXT NOT NULL,
                    subtext_after TEXT NOT NULL,
                    craft_note TEXT NOT NULL,
                    source TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_dialogue_filter ON dialogue_micro_patterns(style_family, duration_tier, word_count, transition_type)")
            conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS dialogue_micro_patterns_fts USING fts5(
                    pattern_code, style_family, subtext_type, duration_tier, transition_type, verbose_before, subtext_after, craft_note, source,
                    content='dialogue_micro_patterns', content_rowid='id', tokenize='porter unicode61'
                )
            """)
            conn.executescript("""
                CREATE TRIGGER IF NOT EXISTS dialogue_ai AFTER INSERT ON dialogue_micro_patterns BEGIN
                    INSERT INTO dialogue_micro_patterns_fts(rowid, pattern_code, style_family, subtext_type, duration_tier, transition_type, verbose_before, subtext_after, craft_note, source)
                    VALUES (new.id, new.pattern_code, new.style_family, new.subtext_type, new.duration_tier, new.transition_type, new.verbose_before, new.subtext_after, new.craft_note, new.source);
                END;
                CREATE TRIGGER IF NOT EXISTS dialogue_ad AFTER DELETE ON dialogue_micro_patterns BEGIN
                    INSERT INTO dialogue_micro_patterns_fts(dialogue_micro_patterns_fts, rowid, pattern_code, style_family, subtext_type, duration_tier, transition_type, verbose_before, subtext_after, craft_note, source)
                    VALUES ('delete', old.id, old.pattern_code, old.style_family, old.subtext_type, old.duration_tier, old.transition_type, old.verbose_before, old.subtext_after, old.craft_note, old.source);
                END;
                CREATE TRIGGER IF NOT EXISTS dialogue_au AFTER UPDATE ON dialogue_micro_patterns BEGIN
                    INSERT INTO dialogue_micro_patterns_fts(dialogue_micro_patterns_fts, rowid, pattern_code, style_family, subtext_type, duration_tier, transition_type, verbose_before, subtext_after, craft_note, source)
                    VALUES ('delete', old.id, old.pattern_code, old.style_family, old.subtext_type, old.duration_tier, old.transition_type, old.verbose_before, old.subtext_after, old.craft_note, old.source);
                    INSERT INTO dialogue_micro_patterns_fts(rowid, pattern_code, style_family, subtext_type, duration_tier, transition_type, verbose_before, subtext_after, craft_note, source)
                    VALUES (new.id, new.pattern_code, new.style_family, new.subtext_type, new.duration_tier, new.transition_type, new.verbose_before, new.subtext_after, new.craft_note, new.source);
                END;
            """)

            # 4. character_voice_arcs
            conn.execute("""
                CREATE TABLE IF NOT EXISTS character_voice_arcs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    arc_code TEXT UNIQUE NOT NULL,
                    role_archetype TEXT NOT NULL,
                    style_family TEXT NOT NULL,
                    cadence_signature TEXT NOT NULL,
                    voice_dna_example TEXT NOT NULL,
                    contrast_rule TEXT NOT NULL,
                    state_01 TEXT NOT NULL,
                    state_02 TEXT NOT NULL,
                    state_03 TEXT NOT NULL,
                    state_04 TEXT NOT NULL,
                    state_05 TEXT NOT NULL,
                    source TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_voice_filter ON character_voice_arcs(style_family, role_archetype)")
            conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS character_voice_arcs_fts USING fts5(
                    arc_code, role_archetype, style_family, cadence_signature, voice_dna_example, contrast_rule, state_01, state_02, state_03, state_04, state_05, source,
                    content='character_voice_arcs', content_rowid='id', tokenize='porter unicode61'
                )
            """)
            conn.executescript("""
                CREATE TRIGGER IF NOT EXISTS voice_ai AFTER INSERT ON character_voice_arcs BEGIN
                    INSERT INTO character_voice_arcs_fts(rowid, arc_code, role_archetype, style_family, cadence_signature, voice_dna_example, contrast_rule, state_01, state_02, state_03, state_04, state_05, source)
                    VALUES (new.id, new.arc_code, new.role_archetype, new.style_family, new.cadence_signature, new.voice_dna_example, new.contrast_rule, new.state_01, new.state_02, new.state_03, new.state_04, new.state_05, new.source);
                END;
                CREATE TRIGGER IF NOT EXISTS voice_ad AFTER DELETE ON character_voice_arcs BEGIN
                    INSERT INTO character_voice_arcs_fts(character_voice_arcs_fts, rowid, arc_code, role_archetype, style_family, cadence_signature, voice_dna_example, contrast_rule, state_01, state_02, state_03, state_04, state_05, source)
                    VALUES ('delete', old.id, old.arc_code, old.role_archetype, old.style_family, old.cadence_signature, old.voice_dna_example, old.contrast_rule, old.state_01, old.state_02, old.state_03, old.state_04, old.state_05, old.source);
                END;
                CREATE TRIGGER IF NOT EXISTS voice_au AFTER UPDATE ON character_voice_arcs BEGIN
                    INSERT INTO character_voice_arcs_fts(character_voice_arcs_fts, rowid, arc_code, role_archetype, style_family, cadence_signature, voice_dna_example, contrast_rule, state_01, state_02, state_03, state_04, state_05, source)
                    VALUES ('delete', old.id, old.arc_code, old.role_archetype, old.style_family, old.cadence_signature, old.voice_dna_example, old.contrast_rule, old.state_01, old.state_02, old.state_03, old.state_04, old.state_05, old.source);
                    INSERT INTO character_voice_arcs_fts(rowid, arc_code, role_archetype, style_family, cadence_signature, voice_dna_example, contrast_rule, state_01, state_02, state_03, state_04, state_05, source)
                    VALUES (new.id, new.arc_code, new.role_archetype, new.style_family, new.cadence_signature, new.voice_dna_example, new.contrast_rule, new.state_01, new.state_02, new.state_03, new.state_04, new.state_05, new.source);
                END;
            """)

            # 5. ingestion_jobs (Phase 2 additive migration)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_key TEXT UNIQUE NOT NULL,
                    source_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    style_family TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    scenes_extracted INTEGER NOT NULL DEFAULT 0,
                    records_inserted INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_status ON ingestion_jobs(status, id)")

            # 6. Additive 18-Style + Prestige Metadata Parity Columns (zero loss on existing rows)
            for tbl in TABLES:
                self._ensure_columns(conn, tbl, _PARITY_COLUMNS)
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{tbl}_style_code ON {tbl}(style_code)")
            self._ensure_columns(conn, "ingestion_jobs", _JOB_PARITY_COLUMNS)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_style_code ON ingestion_jobs(style_code, vetting_status)"
            )
            conn.commit()

    @staticmethod
    def _ensure_columns(conn: sqlite3.Connection, table: str, col_defs: Sequence[tuple[str, str]]) -> None:
        """Safely add missing columns via ALTER TABLE without altering existing rows."""
        existing = {
            str(r["name"]).lower()
            for r in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for col_name, col_type in col_defs:
            if col_name.lower() not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type}")

    # ------------------------------------------------------------------
    # Upsert helpers (idempotent by *_code)
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_parity_meta(item: dict[str, Any]) -> tuple[str, float, str, float, int]:
        return (
            str(item.get("style_code") or "").strip(),
            float(item.get("prestige_score") or 0.0),
            str(item.get("awards_tags") or "").strip(),
            float(item.get("audience_rating") or 0.0),
            int(item.get("release_year") or 0),
        )

    def upsert_craft_rule(self, item: dict[str, Any]) -> None:
        style_code, prestige_score, awards_tags, audience_rating, release_year = self._extract_parity_meta(item)
        embed_text = " ".join([
            str(item["title"]), str(item["structure_type"]), f"act {item['act_number']}",
            str(item["style_family"]), style_code, str(item["rule_category"]),
            str(item["rule_text"]), str(item["anti_pattern"]), str(item["source"]),
        ])
        emb_blob = compute_local_embedding(embed_text).tobytes()
        with self._get_conn() as conn:
            conn.execute("""
                INSERT INTO craft_rules (
                    rule_code, title, structure_type, act_number, style_family,
                    rule_category, rule_text, anti_pattern, source, embedding,
                    style_code, prestige_score, awards_tags, audience_rating, release_year
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rule_code) DO UPDATE SET
                    title=excluded.title,
                    structure_type=excluded.structure_type,
                    act_number=excluded.act_number,
                    style_family=excluded.style_family,
                    rule_category=excluded.rule_category,
                    rule_text=excluded.rule_text,
                    anti_pattern=excluded.anti_pattern,
                    source=excluded.source,
                    embedding=excluded.embedding,
                    style_code=excluded.style_code,
                    prestige_score=excluded.prestige_score,
                    awards_tags=excluded.awards_tags,
                    audience_rating=excluded.audience_rating,
                    release_year=excluded.release_year
            """, (
                item["rule_code"], item["title"], item["structure_type"], int(item["act_number"]),
                item["style_family"], item["rule_category"], item["rule_text"],
                item["anti_pattern"], item["source"], emb_blob,
                style_code, prestige_score, awards_tags, audience_rating, release_year,
            ))
            conn.commit()

    def upsert_scene_beat(self, item: dict[str, Any]) -> None:
        style_code, prestige_score, awards_tags, audience_rating, release_year = self._extract_parity_meta(item)
        dialogue_sample = str(item["dialogue_sample"]).strip()
        word_count = count_dialogue_metrics(dialogue_sample)["word_count"]
        embed_text = " ".join([
            str(item["title"]), str(item["act_stage"]), str(item["narrative_function"]),
            str(item["value_shift"]), str(item["duration_bucket"]), str(item["style_family"]),
            style_code, str(item["slugline"]), str(item["action_beat"]), dialogue_sample,
            str(item["transition_type"]), str(item["why_it_works"]),
        ])
        emb_blob = compute_local_embedding(embed_text).tobytes()
        with self._get_conn() as conn:
            conn.execute("""
                INSERT INTO scene_beats (
                    beat_code, title, act_stage, narrative_function, value_shift,
                    duration_bucket, dialogue_word_count, style_family, slugline,
                    action_beat, dialogue_sample, transition_type, why_it_works,
                    source, embedding,
                    style_code, prestige_score, awards_tags, audience_rating, release_year
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(beat_code) DO UPDATE SET
                    title=excluded.title,
                    act_stage=excluded.act_stage,
                    narrative_function=excluded.narrative_function,
                    value_shift=excluded.value_shift,
                    duration_bucket=excluded.duration_bucket,
                    dialogue_word_count=excluded.dialogue_word_count,
                    style_family=excluded.style_family,
                    slugline=excluded.slugline,
                    action_beat=excluded.action_beat,
                    dialogue_sample=excluded.dialogue_sample,
                    transition_type=excluded.transition_type,
                    why_it_works=excluded.why_it_works,
                    source=excluded.source,
                    embedding=excluded.embedding,
                    style_code=excluded.style_code,
                    prestige_score=excluded.prestige_score,
                    awards_tags=excluded.awards_tags,
                    audience_rating=excluded.audience_rating,
                    release_year=excluded.release_year
            """, (
                item["beat_code"], item["title"], item["act_stage"], item["narrative_function"],
                item["value_shift"], item["duration_bucket"], word_count, item["style_family"],
                item["slugline"], item["action_beat"], dialogue_sample,
                item["transition_type"], item["why_it_works"], item["source"], emb_blob,
                style_code, prestige_score, awards_tags, audience_rating, release_year,
            ))
            conn.commit()

    def upsert_dialogue_pattern(self, item: dict[str, Any]) -> None:
        style_code, prestige_score, awards_tags, audience_rating, release_year = self._extract_parity_meta(item)
        subtext_after = str(item["subtext_after"]).strip()
        measured_wc = count_dialogue_metrics(subtext_after)["word_count"]
        embed_text = " ".join([
            str(item["style_family"]), style_code, str(item["subtext_type"]), str(item["duration_tier"]),
            str(item["transition_type"]), str(item["verbose_before"]), subtext_after,
            str(item["craft_note"]), str(item["source"]),
        ])
        emb_blob = compute_local_embedding(embed_text).tobytes()
        with self._get_conn() as conn:
            conn.execute("""
                INSERT INTO dialogue_micro_patterns (
                    pattern_code, style_family, subtext_type, duration_tier, word_count,
                    transition_type, audio_lead_seconds, verbose_before, subtext_after,
                    craft_note, source, embedding,
                    style_code, prestige_score, awards_tags, audience_rating, release_year
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pattern_code) DO UPDATE SET
                    style_family=excluded.style_family,
                    subtext_type=excluded.subtext_type,
                    duration_tier=excluded.duration_tier,
                    word_count=excluded.word_count,
                    transition_type=excluded.transition_type,
                    audio_lead_seconds=excluded.audio_lead_seconds,
                    verbose_before=excluded.verbose_before,
                    subtext_after=excluded.subtext_after,
                    craft_note=excluded.craft_note,
                    source=excluded.source,
                    embedding=excluded.embedding,
                    style_code=excluded.style_code,
                    prestige_score=excluded.prestige_score,
                    awards_tags=excluded.awards_tags,
                    audience_rating=excluded.audience_rating,
                    release_year=excluded.release_year
            """, (
                item["pattern_code"], item["style_family"], item["subtext_type"],
                item["duration_tier"], measured_wc, item["transition_type"],
                float(item["audio_lead_seconds"]), item["verbose_before"], subtext_after,
                item["craft_note"], item["source"], emb_blob,
                style_code, prestige_score, awards_tags, audience_rating, release_year,
            ))
            conn.commit()

    def upsert_character_voice_arc(self, item: dict[str, Any]) -> None:
        style_code, prestige_score, awards_tags, audience_rating, release_year = self._extract_parity_meta(item)
        embed_text = " ".join([
            str(item["role_archetype"]), str(item["style_family"]), style_code, str(item["cadence_signature"]),
            str(item["voice_dna_example"]), str(item["contrast_rule"]),
            str(item["state_01"]), str(item["state_02"]), str(item["state_03"]),
            str(item["state_04"]), str(item["state_05"]), str(item["source"]),
        ])
        emb_blob = compute_local_embedding(embed_text).tobytes()
        with self._get_conn() as conn:
            conn.execute("""
                INSERT INTO character_voice_arcs (
                    arc_code, role_archetype, style_family, cadence_signature,
                    voice_dna_example, contrast_rule,
                    state_01, state_02, state_03, state_04, state_05, source, embedding,
                    style_code, prestige_score, awards_tags, audience_rating, release_year
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(arc_code) DO UPDATE SET
                    role_archetype=excluded.role_archetype,
                    style_family=excluded.style_family,
                    cadence_signature=excluded.cadence_signature,
                    voice_dna_example=excluded.voice_dna_example,
                    contrast_rule=excluded.contrast_rule,
                    state_01=excluded.state_01,
                    state_02=excluded.state_02,
                    state_03=excluded.state_03,
                    state_04=excluded.state_04,
                    state_05=excluded.state_05,
                    source=excluded.source,
                    embedding=excluded.embedding,
                    style_code=excluded.style_code,
                    prestige_score=excluded.prestige_score,
                    awards_tags=excluded.awards_tags,
                    audience_rating=excluded.audience_rating,
                    release_year=excluded.release_year
            """, (
                item["arc_code"], item["role_archetype"], item["style_family"],
                item["cadence_signature"], item["voice_dna_example"], item["contrast_rule"],
                item["state_01"], item["state_02"], item["state_03"],
                item["state_04"], item["state_05"], item["source"], emb_blob,
                style_code, prestige_score, awards_tags, audience_rating, release_year,
            ))
            conn.commit()

    # ------------------------------------------------------------------
    # Generic Hybrid Ranker (SQL Filters + FTS5 BM25 + Cosine)
    # ------------------------------------------------------------------
    def _hybrid_query(
        self,
        table: str,
        fts_table: str,
        code_col: str,
        query_text: str,
        filter_tiers: Sequence[tuple[str, Sequence[Any]]],
        top_k: int,
        style_code: str | None = None,
        style_family: str | None = None,
    ) -> list[dict[str, Any]]:
        query_emb = compute_local_embedding(query_text)
        fts_expr = _fts_query_from_text(query_text)

        collected: dict[str, dict[str, Any]] = {}
        ordered_codes: list[str] = []

        with self._get_conn() as conn:
            # FTS5 BM25 map (rowid -> normalized score in [0, 1])
            bm25_scores: dict[int, float] = {}
            if fts_expr:
                try:
                    fts_rows = conn.execute(
                        f"SELECT rowid, bm25({fts_table}) AS rank FROM {fts_table} WHERE {fts_table} MATCH ? LIMIT 100",
                        (fts_expr,),
                    ).fetchall()
                    for fr in fts_rows:
                        raw_rank = float(fr["rank"])
                        # SQLite FTS5 bm25() is negative: lower = better match
                        pos_rel = max(0.0, -raw_rank)
                        bm25_scores[int(fr["rowid"])] = pos_rel / (1.0 + pos_rel)
                except sqlite3.OperationalError as exc:
                    logger.warning("FTS5 query fallback for %s (%s): %s", fts_table, fts_expr, exc)

            for tier_idx, (where_sql, params) in enumerate(filter_tiers):
                sql = f"SELECT * FROM {table}" + (f" WHERE {where_sql}" if where_sql else "")
                rows = conn.execute(sql, tuple(params)).fetchall()
                if not rows:
                    continue

                scored: list[tuple[float, float, float, sqlite3.Row]] = []
                valid_rows: list[sqlite3.Row] = []
                emb_list: list[np.ndarray] = []

                for row in rows:
                    emb = np.frombuffer(row["embedding"], dtype=np.float32)
                    if emb.shape != query_emb.shape:
                        continue
                    valid_rows.append(row)
                    emb_list.append(emb)

                if not valid_rows:
                    continue

                emb_matrix = np.vstack(emb_list)
                cos_sims = np.dot(emb_matrix, query_emb)
                tier_bonus = max(0.0, 0.24 - tier_idx * 0.03)

                for idx, row in enumerate(valid_rows):
                    cos_norm = max(0.0, min(1.0, (float(cos_sims[idx]) + 1.0) / 2.0))
                    bm25_norm = bm25_scores.get(int(row["id"]), 0.0)
                    row_keys = row.keys()
                    row_style_code = (row["style_code"] or "") if "style_code" in row_keys else ""
                    row_style_family = (row["style_family"] or "") if "style_family" in row_keys else ""
                    row_prestige = float(row["prestige_score"] or 0.0) if "prestige_score" in row_keys else 0.0

                    style_boost = 0.0
                    if style_code and row_style_code == style_code:
                        style_boost = 0.12
                    elif style_family and row_style_family == style_family:
                        style_boost = 0.04

                    prestige_tiebreaker = 0.05 * max(0.0, min(1.0, row_prestige / 100.0))
                    hybrid = 0.55 * cos_norm + 0.45 * bm25_norm + tier_bonus + style_boost + prestige_tiebreaker
                    scored.append((hybrid, cos_norm, bm25_norm, row))

                scored.sort(key=lambda x: x[0], reverse=True)
                for hybrid, cos_norm, bm25_norm, row in scored:
                    code = row[code_col]
                    if code in collected:
                        continue
                    record = {k: row[k] for k in row.keys() if k != "embedding"}
                    record["score"] = round(hybrid, 4)
                    record["cosine_sim"] = round(cos_norm, 4)
                    record["bm25_norm"] = round(bm25_norm, 4)
                    record["filter_tier"] = tier_idx
                    collected[code] = record
                    ordered_codes.append(code)
                    if len(ordered_codes) >= top_k:
                        break

                if len(ordered_codes) >= top_k:
                    break

        return [collected[c] for c in ordered_codes[:top_k]]

    @staticmethod
    def _dedup_tiers(raw_tiers: Sequence[tuple[str, list[Any]]]) -> list[tuple[str, list[Any]]]:
        seen: set[tuple[str, tuple[Any, ...]]] = set()
        unique_tiers: list[tuple[str, list[Any]]] = []
        for w, p in raw_tiers:
            key = (w, tuple(p))
            if key not in seen:
                seen.add(key)
                unique_tiers.append((w, p))
        return unique_tiers

    # ------------------------------------------------------------------
    # Table-specific Hybrid Search Methods
    # ------------------------------------------------------------------
    def search_craft_rules(
        self,
        query: str,
        style_family: str | None = None,
        style_code: str | None = None,
        structure_type: str | None = None,
        act_number: int | None = None,
        rule_category: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        def _build(
            use_style_code: bool,
            use_style: bool,
            use_struct: bool,
            use_act: bool,
            use_cat: bool,
        ) -> tuple[str, list[Any]]:
            clauses: list[str] = []
            params: list[Any] = []
            if use_style_code and style_code:
                clauses.append("style_code = ?")
                params.append(style_code)
            if use_style and style_family:
                clauses.append("style_family IN (?, 'universal')")
                params.append(style_family)
            if use_struct and structure_type:
                clauses.append("structure_type IN (?, 'universal')")
                params.append(structure_type)
            if use_act and act_number is not None:
                clauses.append("act_number IN (?, 0)")
                params.append(int(act_number))
            if use_cat and rule_category:
                clauses.append("rule_category = ?")
                params.append(rule_category)
            return (" AND ".join(clauses), params)

        raw_tiers: list[tuple[str, list[Any]]] = []
        if style_code:
            # Tier 0: exact #Style XX matches first
            raw_tiers.extend([
                _build(True, False, True, True, True),
                _build(True, False, True, False, False),
                _build(True, False, False, False, False),
            ])
        # Tier 1+: same style_family & universal fallbacks
        raw_tiers.extend([
            _build(False, True, True, True, True),
            _build(False, True, True, False, False),
            _build(False, True, False, False, False),
            _build(False, False, True, True, False),
            _build(False, False, False, False, False),
        ])

        unique_tiers = self._dedup_tiers(raw_tiers)
        return self._hybrid_query(
            "craft_rules",
            "craft_rules_fts",
            "rule_code",
            query,
            unique_tiers,
            top_k,
            style_code=style_code,
            style_family=style_family,
        )

    def search_scene_beats(
        self,
        query: str,
        style_family: str | None = None,
        style_code: str | None = None,
        act_stage: str | None = None,
        narrative_function: str | None = None,
        duration_bucket: str | None = None,
        max_words: int | None = None,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        tier_limit = tier_to_max_words(duration_bucket)
        effective_max_words = min(x for x in (max_words, tier_limit) if x is not None) if (max_words is not None or tier_limit is not None) else None

        def _build(
            use_style_code: bool,
            use_style: bool,
            use_act: bool,
            use_func: bool,
            use_bucket: bool,
        ) -> tuple[str, list[Any]]:
            clauses: list[str] = []
            params: list[Any] = []
            # NEVER relax max_words constraint
            if effective_max_words is not None:
                clauses.append("dialogue_word_count <= ?")
                params.append(int(effective_max_words))
            if use_style_code and style_code:
                clauses.append("style_code = ?")
                params.append(style_code)
            if use_style and style_family:
                clauses.append("style_family = ?")
                params.append(style_family)
            if use_act and act_stage:
                clauses.append("LOWER(act_stage) LIKE ?")
                params.append(f"%{act_stage.strip().lower()}%")
            if use_func and narrative_function:
                clauses.append("LOWER(narrative_function) LIKE ?")
                params.append(f"%{narrative_function.strip().lower()}%")
            if use_bucket and duration_bucket:
                clauses.append("duration_bucket = ?")
                params.append(duration_bucket)
            return (" AND ".join(clauses), params)

        raw_tiers: list[tuple[str, list[Any]]] = []
        if style_code:
            # Tier 0: exact #Style XX matches first (still honoring max_words)
            raw_tiers.extend([
                _build(True, False, True, True, True),
                _build(True, False, True, False, True),
                _build(True, False, False, False, True),
                _build(True, False, False, False, False),
            ])
        # Tier 1+: same style_family & broader fallbacks
        raw_tiers.extend([
            _build(False, True, True, True, True),
            _build(False, True, True, False, True),
            _build(False, True, False, False, True),
            _build(False, False, True, False, True),
            _build(False, True, False, False, False),
            _build(False, False, False, False, False),
        ])

        unique_tiers = self._dedup_tiers(raw_tiers)
        return self._hybrid_query(
            "scene_beats",
            "scene_beats_fts",
            "beat_code",
            query,
            unique_tiers,
            top_k,
            style_code=style_code,
            style_family=style_family,
        )

    def search_dialogue_patterns(
        self,
        query: str,
        style_family: str | None = None,
        style_code: str | None = None,
        duration_tier: str | None = None,
        max_words: int | None = None,
        transition_type: str | None = None,
        subtext_type: str | None = None,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        tier_limit = tier_to_max_words(duration_tier)
        effective_max_words = min(x for x in (max_words, tier_limit) if x is not None) if (max_words is not None or tier_limit is not None) else None

        def _build(
            use_style_code: bool,
            use_style: bool,
            use_tier: bool,
            use_trans: bool,
            use_subtext: bool,
        ) -> tuple[str, list[Any]]:
            clauses: list[str] = []
            params: list[Any] = []
            # HARD INVARIANT: NEVER violate max_words on dialogue retrieval
            if effective_max_words is not None:
                clauses.append("word_count <= ?")
                params.append(int(effective_max_words))
            if use_style_code and style_code:
                clauses.append("style_code = ?")
                params.append(style_code)
            if use_style and style_family:
                clauses.append("style_family = ?")
                params.append(style_family)
            if use_tier and duration_tier:
                clauses.append("duration_tier = ?")
                params.append(duration_tier)
            if use_trans and transition_type:
                clauses.append("UPPER(transition_type) = ?")
                params.append(transition_type.strip().upper())
            if use_subtext and subtext_type:
                clauses.append("LOWER(subtext_type) LIKE ?")
                params.append(f"%{subtext_type.strip().lower()}%")
            return (" AND ".join(clauses), params)

        raw_tiers: list[tuple[str, list[Any]]] = []
        if style_code:
            # Tier 0: exact #Style XX matches first (still honoring max_words)
            raw_tiers.extend([
                _build(True, False, True, True, True),
                _build(True, False, True, True, False),
                _build(True, False, True, False, False),
                _build(True, False, False, False, False),
            ])
        # Tier 1+: same style_family & broader fallbacks
        raw_tiers.extend([
            _build(False, True, True, True, True),
            _build(False, True, True, True, False),
            _build(False, True, True, False, False),
            _build(False, False, True, False, False),
            _build(False, True, False, False, False),
            _build(False, False, False, False, False),
        ])

        unique_tiers = self._dedup_tiers(raw_tiers)
        return self._hybrid_query(
            "dialogue_micro_patterns",
            "dialogue_micro_patterns_fts",
            "pattern_code",
            query,
            unique_tiers,
            top_k,
            style_code=style_code,
            style_family=style_family,
        )

    def search_character_voice_arcs(
        self,
        query: str,
        style_family: str | None = None,
        style_code: str | None = None,
        role_archetype: str | None = None,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        def _build(use_style_code: bool, use_style: bool, use_role: bool) -> tuple[str, list[Any]]:
            clauses: list[str] = []
            params: list[Any] = []
            if use_style_code and style_code:
                clauses.append("style_code = ?")
                params.append(style_code)
            if use_style and style_family:
                clauses.append("style_family = ?")
                params.append(style_family)
            if use_role and role_archetype:
                clauses.append("UPPER(role_archetype) LIKE ?")
                params.append(f"%{role_archetype.strip().upper()}%")
            return (" AND ".join(clauses), params)

        raw_tiers: list[tuple[str, list[Any]]] = []
        if style_code:
            raw_tiers.extend([
                _build(True, False, True),
                _build(True, False, False),
            ])
        raw_tiers.extend([
            _build(False, True, True),
            _build(False, True, False),
            _build(False, False, True),
            _build(False, False, False),
        ])

        unique_tiers = self._dedup_tiers(raw_tiers)
        return self._hybrid_query(
            "character_voice_arcs",
            "character_voice_arcs_fts",
            "arc_code",
            query,
            unique_tiers,
            top_k,
            style_code=style_code,
            style_family=style_family,
        )

    def get_table_counts(self) -> dict[str, int]:
        with self._get_conn() as conn:
            counts: dict[str, int] = {}
            for table in TABLES:
                counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            return counts

    # ------------------------------------------------------------------
    # Ingestion Job Queue Tracking (Phase 2)
    # ------------------------------------------------------------------
    def enqueue_job(
        self,
        source_key: str,
        source_type: str,
        title: str,
        style_family: str,
        style_code: str = "",
        prestige_score: float = 0.0,
        awards_tags: str = "",
        audience_rating: float = 0.0,
        vetting_status: str = "pending_review",
        genre_tags: str = "",
        script_source_type: str = "",
        release_year: int = 0,
    ) -> bool:
        yr = int(release_year or 0)
        if 0 < yr < 2000:
            raise ValueError(f"Modern Masterpiece Policy rejects pre-2000 release_year={yr} for '{title}'")
        with self._get_conn() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO ingestion_jobs (
                    source_key, source_type, title, style_family, status,
                    style_code, prestige_score, awards_tags, audience_rating,
                    vetting_status, genre_tags, script_source_type, release_year
                )
                VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_key,
                    source_type,
                    title,
                    style_family,
                    style_code,
                    float(prestige_score),
                    awards_tags,
                    float(audience_rating),
                    vetting_status,
                    genre_tags,
                    script_source_type,
                    yr,
                ),
            )
            conn.commit()
            return cur.rowcount > 0

    def get_job(self, source_key: str) -> dict[str, Any] | None:
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM ingestion_jobs WHERE source_key = ?", (source_key,)).fetchone()
            return dict(row) if row else None

    def get_pending_jobs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE status = 'pending' ORDER BY id ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_next_pending_jobs_round_robin(self, limit: int = 2) -> list[dict[str, Any]]:
        """Pick pending jobs balanced across #Style 01..#Style 18 (fewest completed first)."""
        if limit <= 0:
            return []
        with self._get_conn() as conn:
            completed_rows = conn.execute(
                """
                SELECT COALESCE(NULLIF(style_code, ''), style_family) AS style_bucket, COUNT(*) AS cnt
                FROM ingestion_jobs
                WHERE status = 'completed'
                GROUP BY style_bucket
                """
            ).fetchall()
            completed_counts: dict[str, int] = {
                str(r["style_bucket"]): int(r["cnt"]) for r in completed_rows
            }
            pending_rows = conn.execute(
                """
                SELECT * FROM ingestion_jobs
                WHERE status = 'pending'
                ORDER BY prestige_score DESC, release_year DESC, id ASC
                """
            ).fetchall()

        if not pending_rows:
            return []

        buckets: dict[str, list[dict[str, Any]]] = {}
        for row in pending_rows:
            d = dict(row)
            # Enforce Modern Policy at scheduling time too
            yr = int(d.get("release_year") or 0)
            if 0 < yr < 2000:
                continue
            key = str(d.get("style_code") or "").strip() or str(d.get("style_family") or "photorealistic")
            buckets.setdefault(key, []).append(d)

        picked: list[dict[str, Any]] = []
        session_counts: dict[str, int] = dict(completed_counts)

        while len(picked) < limit and buckets:
            # Lowest (completed + already-picked) count first, deterministic tie-break by style key
            next_key = min(
                buckets.keys(),
                key=lambda k: (session_counts.get(k, 0), k),
            )
            job = buckets[next_key].pop(0)
            picked.append(job)
            session_counts[next_key] = session_counts.get(next_key, 0) + 1
            if not buckets[next_key]:
                del buckets[next_key]

        return picked

    def update_job_status(
        self,
        source_key: str,
        status: str,
        scenes_extracted: int | None = None,
        records_inserted: int | None = None,
        error_message: str | None = None,
    ) -> None:
        fields = ["status = ?", "updated_at = CURRENT_TIMESTAMP"]
        params: list[Any] = [status]
        if scenes_extracted is not None:
            fields.append("scenes_extracted = ?")
            params.append(int(scenes_extracted))
        if records_inserted is not None:
            fields.append("records_inserted = ?")
            params.append(int(records_inserted))
        if error_message is not None:
            fields.append("error_message = ?")
            params.append(error_message)
        params.append(source_key)

        with self._get_conn() as conn:
            conn.execute(f"UPDATE ingestion_jobs SET {', '.join(fields)} WHERE source_key = ?", tuple(params))
            conn.commit()

    def get_job_counts(self) -> dict[str, int]:
        with self._get_conn() as conn:
            counts: dict[str, int] = {
                "pending": 0,
                "processing": 0,
                "completed": 0,
                "failed": 0,
                "skipped": 0,
                "total": 0,
                "completed_today_utc": 0,
            }
            for row in conn.execute("SELECT status, COUNT(*) AS cnt FROM ingestion_jobs GROUP BY status"):
                counts[row["status"]] = int(row["cnt"])
                counts["total"] += int(row["cnt"])
            row_today = conn.execute(
                "SELECT COUNT(*) FROM ingestion_jobs WHERE status = 'completed' AND date(updated_at) = date('now')"
            ).fetchone()
            counts["completed_today_utc"] = int(row_today[0]) if row_today else 0
            return counts
