"""Snapshot contract: the committed v6.1 snapshot must stay structurally
valid — if MovieAIProducer's blueprint changes shape, this fails instead
of silently drifting. Regenerate via scripts/export_master_blueprint_v61.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

SNAPSHOT = (
    Path(__file__).resolve().parent.parent
    / "config" / "master_blueprint_v61.json"
)


@pytest.fixture(scope="module")
def snap() -> dict:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def test_snapshot_identity(snap):
    assert snap["_meta"]["blueprint_id"] == "master_screenwriter_blueprint"
    assert snap["_meta"]["snapshot_total_scenes"] == 200
    assert snap["blueprint"]["slug"] == "master_screenwriter_blueprint"
    assert snap["blueprint"]["version"] == "6.1.0"
    assert snap["blueprint"]["is_active"] is True


def test_snapshot_content_layers_present(snap):
    content = snap["content"]
    assert len(content["pillars"]) >= 5
    assert len(content["prompt_block"]) > 1000
    assert content["quality_aspects"]
    assert content["act_mandates"]


def test_snapshot_resolved_contract_shape(snap):
    contract = snap["resolved_contract_200"]
    config = contract["screenwriter_config"]
    assert config["total_scenes"] == 200
    dist = config["freytag_act_distribution"]
    assert sum(i["scene_count"] for i in dist) == 200
    assert dist[0]["start_scene"] == 1 and dist[-1]["end_scene"] == 200
    for prev, cur in zip(dist, dist[1:]):
        assert cur["start_scene"] == prev["end_scene"] + 1
    assert config["cold_open"]["scene_range"] == [1, 3]
    tiers = config["dialogue_calibration"]["max_words_by_duration"]
    assert tiers["5s"] == 14 and tiers["10s"] == 28
    assert contract["qc_thresholds"]["gate_enforcement"] == (
        "STRICT_CRITICAL_REJECTION"
    )
