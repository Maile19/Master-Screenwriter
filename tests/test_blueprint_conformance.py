"""Anti-drift gate: taxonomy, seed, live KB placeholders and the
MovieAIProducer DB version must stay submitted to the committed v6.1
snapshot. If this fails, regenerate the snapshot and re-align — never
edit the snapshot or these checks to force a pass.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sqlite3
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_PATH = REPO_ROOT / "config" / "master_blueprint_v61.json"
TAXONOMY_PATH = REPO_ROOT / "config" / "screenwriter_taxonomy.json"


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_blueprint_conformance",
        REPO_ROOT / "scripts" / "check_blueprint_conformance.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


def test_repo_conformance_clean():
    assert checker.collect_issues(REPO_ROOT) == []


def test_taxonomy_ratio_drift_detected():
    snap = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    tax = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(tax)
    mutated["narrative_structures"]["4_act"]["ratios"] = [0.4, 0.3, 0.2, 0.1]
    issues = checker.check_taxonomy(mutated, snap)
    assert any("4_act ratios" in i for i in issues)


def test_taxonomy_tier_cap_drift_detected():
    snap = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    tax = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(tax)
    mutated["duration_tiers"]["5s_max14"]["max_words"] = 20
    # Snapshot tier key is "5s" with cap 14; taxonomy key carries the cap.
    issues = checker.check_taxonomy(mutated, snap)
    assert any("duration tier 5s" in i for i in issues)


def test_snapshot_bounds_drift_detected():
    snap = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(snap)
    dist = mutated["resolved_contract_200"]["screenwriter_config"][
        "freytag_act_distribution"
    ]
    dist[1]["start_scene"] = dist[1]["start_scene"] + 5
    issues = checker.check_snapshot(mutated)
    assert issues  # non-contiguous / span broken


def test_stale_snapshot_version_detected(tmp_path: Path):
    snap = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    db = tmp_path / "movieai.db"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE screenwriter_blueprints "
        "(version TEXT, is_active INTEGER, sequence INTEGER)"
    )
    con.execute(
        "INSERT INTO screenwriter_blueprints VALUES ('6.2.0', 1, 2)"
    )
    con.commit()
    con.close()
    issues = checker.check_movieai_db_version(snap, db)
    assert any("snapshot stale" in i for i in issues)
