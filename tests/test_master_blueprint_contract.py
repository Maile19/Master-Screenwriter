"""Retriever + seed must submit to the Master Blueprint v6.1 snapshot
(config/master_blueprint_v61.json) as the screenwriting source of truth.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from polia_screenwriter.retriever import (
    ScreenwriterRetriever,
    compute_contract_act_bounds,
    load_master_blueprint,
)
from polia_screenwriter.vector_store import ScreenwriterVectorStore

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def retriever(tmp_path: Path) -> ScreenwriterRetriever:
    store = ScreenwriterVectorStore(db_path=tmp_path / "contract.db")
    return ScreenwriterRetriever(vector_store=store)


def test_snapshot_loads_v61(retriever):
    assert retriever.get_blueprint_version() == "6.1.0"
    assert load_master_blueprint()["blueprint"]["version"] == "6.1.0"


def test_contract_bounds_match_backend_half_even():
    assert compute_contract_act_bounds(50, [0.25] * 4) == [
        (1, 12), (13, 25), (26, 38), (39, 50),
    ]
    assert compute_contract_act_bounds(450, [0.25] * 4) == [
        (1, 112), (113, 225), (226, 338), (339, 450),
    ]


def test_structure_rules_contract_window_scaled(retriever):
    result = retriever.retrieve_structure_rules(
        query="cold open", structure_type="4_act", act_number=1, total_scenes=450
    )
    window = result["contract_act_window"]
    assert window is not None
    assert (window["start_scene"], window["end_scene"]) == (1, 112)
    assert "Cold Open" in window["stage_name"]
    assert "CONTRACT ACT WINDOW" in result["prompt_block"]
    assert "scenes 1-112" in result["prompt_block"]


def test_structure_mismatch_falls_back_to_taxonomy(retriever):
    result = retriever.retrieve_structure_rules(
        query="midpoint", structure_type="3_act", act_number=1, total_scenes=450
    )
    assert result["contract_act_window"] is None
    assert "CONTRACT ACT WINDOW" not in result["prompt_block"]


def test_treatment_beats_contract_and_cold_open(retriever):
    result = retriever.retrieve_treatment_beats(
        query="opening", structure_type="4_act", act_number=1, total_scenes=200
    )
    window = result["contract_act_window"]
    assert (window["start_scene"], window["end_scene"]) == (1, 50)
    assert "COLD OPEN (v6.1.0 contract)" in result["prompt_block"]
    assert "scenes 1-3" in result["prompt_block"]


def test_dialogue_and_scene_caps_come_from_contract(retriever):
    dialogue = retriever.retrieve_dialogue_cut(duration_tier="5s_max14")
    assert dialogue["contract_word_cap"] == 14
    assert "DIALOGUE CAP (Master Blueprint v6.1.0 contract)" in dialogue["prompt_block"]

    scene = retriever.retrieve_scene_craft(duration_tier="10s_max28")
    assert scene["contract_word_cap"] == 28
    assert "10s_max28 <= 28 words" in scene["prompt_block"]


def test_missing_snapshot_falls_back_cleanly(tmp_path: Path):
    store = ScreenwriterVectorStore(db_path=tmp_path / "nosnap.db")
    retriever = ScreenwriterRetriever(vector_store=store, master_blueprint={})
    assert retriever.get_contract_act_window(1, 450, "4_act") is None
    assert retriever.get_contract_word_cap("5s_max14") is None
    result = retriever.retrieve_treatment_beats(act_number=1, total_scenes=200)
    assert result["contract_act_window"] is None


def _load_seed_module():
    spec = importlib.util.spec_from_file_location(
        "seed_craft_rules", REPO_ROOT / "scripts" / "seed_craft_rules.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_seed_contract_rules_derived_from_snapshot():
    seed = _load_seed_module()
    snapshot = seed.load_master_blueprint_snapshot()
    assert snapshot["blueprint"]["version"] == "6.1.0"
    rules = seed.contract_seed_rules(snapshot)
    codes = [r["rule_code"] for r in rules]
    assert codes == ["V61-COLD-OPEN", "V61-DIALOGUE-TIERS"]
    cold = rules[0]
    assert "scenes 1-3" in cold["rule_text"]
    assert "v6.1.0" in cold["source"]
    tiers_rule = rules[1]
    assert "5s <= 14 words" in tiers_rule["rule_text"]
    assert "10s <= 28 words" in tiers_rule["rule_text"]


def test_seed_run_includes_contract_rules(tmp_path: Path):
    seed = _load_seed_module()
    db_path = tmp_path / "seeded.db"
    counts = seed.run_seed(db_path=db_path)
    assert counts["craft_rules"] >= len(seed.CRAFT_RULES) + 2
    store = ScreenwriterVectorStore(db_path=db_path)
    found = store.search_craft_rules(
        query="cold open separation climax", style_family="universal", top_k=10
    )
    codes = {r["rule_code"] for r in found}
    assert "V61-COLD-OPEN" in codes
