#!/usr/bin/env python3
"""Conformance gate: trainer craft layer must stay submitted to the
Master Blueprint v6.1 snapshot (docs/SOURCE_OF_TRUTH.md).

Checks (any failure exits 1 with the drift listed):
  1. Snapshot shape: resolved distribution contiguous at snapshot total,
     cold_open + dialogue tiers present.
  2. Taxonomy vs snapshot: 4_act ratios equal the contract ratios;
     duration-tier word caps equal the contract tiers where both speak.
     (3_act/5_act/youtube_viral guides and per-family directives are
     craft-layer guidance for non-default structures — the contract
     silently wins only where it speaks, via retriever precedence.)
  3. Seed vs snapshot: contract_seed_rules derives the two canonical
     V61 rules from this snapshot; seed act buckets stay within 1..5.
  4. Live KB (when the DB exists): V61 contract rules present.
  5. MovieAIProducer DB (when present): active blueprint version equals
     the snapshot version — a mismatch means "regenerate the snapshot".

Usage:
    .venv/bin/python scripts/check_blueprint_conformance.py
    MOVIEAI_DB_PATH=/path/movieai.db .venv/bin/python scripts/check_blueprint_conformance.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_PATH = REPO_ROOT / "config" / "master_blueprint_v61.json"
TAXONOMY_PATH = REPO_ROOT / "config" / "screenwriter_taxonomy.json"
KB_DB_PATH = REPO_ROOT / "data" / "polia_screenwriter_kb.db"
MOVIEAI_DB_PATH = Path(
    os.environ.get(
        "MOVIEAI_DB_PATH", "/home/ubuntu/MovieAIProducer/data/movieai.db"
    )
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def check_snapshot(snap: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    blueprint = snap.get("blueprint") or {}
    if not blueprint.get("version"):
        issues.append("snapshot: blueprint.version missing")
    config = (
        (snap.get("resolved_contract_200") or {}).get("screenwriter_config") or {}
    )
    total = int(config.get("total_scenes") or 0)
    dist = config.get("freytag_act_distribution") or []
    if not dist or total <= 0:
        issues.append("snapshot: resolved contract distribution/total missing")
        return issues
    if sum(int(i.get("scene_count") or 0) for i in dist) != total:
        issues.append("snapshot: act scene_counts do not sum to total_scenes")
    if dist[0].get("start_scene") != 1 or dist[-1].get("end_scene") != total:
        issues.append("snapshot: act bounds do not span 1..total_scenes")
    for prev, cur in zip(dist, dist[1:]):
        if cur.get("start_scene") != (prev.get("end_scene") or 0) + 1:
            issues.append("snapshot: act bounds are not contiguous")
            break
    if not (config.get("cold_open") or {}).get("scene_range"):
        issues.append("snapshot: cold_open.scene_range missing")
    tiers = (config.get("dialogue_calibration") or {}).get(
        "max_words_by_duration"
    ) or {}
    if not tiers:
        issues.append("snapshot: dialogue max_words_by_duration missing")
    return issues


def check_taxonomy(taxonomy: dict[str, Any], snap: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    config = (
        (snap.get("resolved_contract_200") or {}).get("screenwriter_config") or {}
    )
    dist = config.get("freytag_act_distribution") or []
    contract_ratios = [float(i.get("ratio") or 0) for i in dist]
    structures = taxonomy.get("narrative_structures") or {}
    tax_4act = structures.get("4_act") or {}
    tax_ratios = [float(r) for r in (tax_4act.get("ratios") or [])]
    if contract_ratios and tax_ratios != contract_ratios:
        issues.append(
            f"taxonomy: 4_act ratios {tax_ratios} != contract ratios "
            f"{contract_ratios} (contract wins — align taxonomy)"
        )
    snap_tiers = (
        (config.get("dialogue_calibration") or {}).get("max_words_by_duration")
        or {}
    )
    tax_tiers = taxonomy.get("duration_tiers") or {}
    for tier, cap in snap_tiers.items():
        tax_cap = (tax_tiers.get(f"{tier}_max{cap}") or {}).get("max_words")
        if tax_cap is None:
            tax_cap = (tax_tiers.get(tier) or {}).get("max_words")
        if tax_cap is not None and int(tax_cap) != int(cap):
            issues.append(
                f"taxonomy: duration tier {tier} cap {tax_cap} != contract cap {cap}"
            )
    return issues


def _load_seed_module(repo_root: Path):
    spec = importlib.util.spec_from_file_location(
        "seed_craft_rules", repo_root / "scripts" / "seed_craft_rules.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load seed_craft_rules.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_seed(snap: dict[str, Any], repo_root: Path = REPO_ROOT) -> list[str]:
    issues: list[str] = []
    seed = _load_seed_module(repo_root)
    derived = seed.contract_seed_rules(snap)
    codes = [r.get("rule_code") for r in derived]
    if codes != ["V61-COLD-OPEN", "V61-DIALOGUE-TIERS"]:
        issues.append(f"seed: contract_seed_rules codes {codes} != canonical V61 pair")
    config = (
        (snap.get("resolved_contract_200") or {}).get("screenwriter_config") or {}
    )
    cold = config.get("cold_open") or {}
    if derived and cold.get("separation_rule"):
        if cold["separation_rule"][:40] not in derived[0].get("rule_text", ""):
            issues.append("seed: V61-COLD-OPEN rule_text does not carry contract separation_rule")
    for beat in getattr(seed, "SCENE_BEATS", []):
        stage = str(beat.get("act_stage") or "")
        if stage and stage not in {f"Act {n}" for n in range(1, 6)}:
            issues.append(f"seed: scene beat act_stage {stage!r} outside Act 1..5 buckets")
            break
    for rule in getattr(seed, "CRAFT_RULES", []):
        if rule.get("structure_type") == "4_act" and int(rule.get("act_number") or 0) > 4:
            issues.append(
                f"seed: 4_act rule {rule.get('rule_code')} act_number "
                f"{rule.get('act_number')} exceeds contract acts"
            )
            break
    return issues


def check_kb(db_path: Path) -> list[str]:
    if not db_path.exists():
        return []
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        codes = {
            row[0]
            for row in con.execute(
                "SELECT rule_code FROM craft_rules WHERE rule_code LIKE 'V61%'"
            )
        }
    finally:
        con.close()
    missing = {"V61-COLD-OPEN", "V61-DIALOGUE-TIERS"} - codes
    if missing:
        return [
            f"live KB: contract rules missing {sorted(missing)} — "
            "re-run scripts/seed_craft_rules.py"
        ]
    return []


def check_movieai_db_version(snap: dict[str, Any], db_path: Path) -> list[str]:
    if not db_path.exists():
        return []
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT version FROM screenwriter_blueprints WHERE is_active = 1 "
            "ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
    finally:
        con.close()
    live_version = str(row[0]) if row else ""
    snap_version = str((snap.get("blueprint") or {}).get("version") or "")
    if live_version and snap_version and live_version != snap_version:
        return [
            f"snapshot stale: MovieAIProducer active blueprint v{live_version} "
            f"!= snapshot v{snap_version} — regenerate via "
            "scripts/export_master_blueprint_v61.py"
        ]
    return []


def collect_issues(
    repo_root: Path = REPO_ROOT,
    *,
    kb_db: Path | None = None,
    movieai_db: Path | None = None,
) -> list[str]:
    snap_path = repo_root / "config" / "master_blueprint_v61.json"
    if not snap_path.exists():
        return [f"snapshot missing: {snap_path} — run export_master_blueprint_v61.py"]
    snap = load_json(snap_path)
    issues = check_snapshot(snap)
    tax_path = repo_root / "config" / "screenwriter_taxonomy.json"
    if tax_path.exists():
        issues += check_taxonomy(load_json(tax_path), snap)
    issues += check_seed(snap, repo_root)
    issues += check_kb(kb_db or (repo_root / "data" / "polia_screenwriter_kb.db"))
    issues += check_movieai_db_version(
        snap, movieai_db or MOVIEAI_DB_PATH
    )
    return issues


def main() -> int:
    issues = collect_issues()
    if issues:
        print("BLUEPRINT CONFORMANCE FAILED:")
        for issue in issues:
            print(f" - {issue}")
        return 1
    print(
        "Blueprint conformance OK: taxonomy, seed, live KB (when present) "
        "and MovieAIProducer DB (when present) all submit to the "
        "committed v6.1 snapshot."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
