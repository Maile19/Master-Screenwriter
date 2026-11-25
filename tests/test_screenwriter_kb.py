"""Comprehensive tests for Polya AI Screenwriter Trainer & Local RAG Bridge."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from polia_screenwriter.api import app
from polia_screenwriter.parser import (
    count_dialogue_metrics,
    parse_structured_slugline,
    split_script_into_scenes,
)
from polia_screenwriter.retriever import ScreenwriterRetriever
from polia_screenwriter.vector_store import ScreenwriterVectorStore


EXPECTED_STYLE_MAP = {
    "#Style 01": "photorealistic",
    "#Style 02": "photorealistic",
    "#Style 03": "photorealistic",
    "#Style 04": "photorealistic",
    "#Style 05": "photorealistic",
    "#Style 06": "stylized_3d",
    "#Style 07": "photorealistic",
    "#Style 08": "photorealistic",
    "#Style 09": "stylized_3d",
    "#Style 10": "stylized_3d",
    "#Style 11": "stylized_3d",
    "#Style 12": "photorealistic",
    "#Style 13": "stop_motion",
    "#Style 14": "anime_2d",
    "#Style 15": "anime_2d",
    "#Style 16": "anime_2d",
    "#Style 17": "anime_2d",
    "#Style 18": "photorealistic",
}


def test_parse_structured_slugline_edge_cases():
    s1 = parse_structured_slugline("EXT. ASH WASTES - TWILIGHT")
    assert s1["int_ext"] == "EXT."
    assert s1["location"] == "ASH WASTES"
    assert s1["sub_location"] == ""
    assert s1["time_of_day"] == "TWILIGHT"
    assert s1["normalized"] == "EXT. ASH WASTES - TWILIGHT"
    assert s1["is_valid"] is True

    s2 = parse_structured_slugline("INT./EXT. MECH COCKPIT - RAINY NIGHT")
    assert s2["int_ext"] == "INT./EXT."
    assert s2["location"] == "MECH COCKPIT"
    assert s2["time_of_day"] == "RAINY NIGHT"
    assert s2["normalized"] == "INT./EXT. MECH COCKPIT - RAINY NIGHT"

    s3 = parse_structured_slugline("i/e. armored van / bridge - dawn")
    assert s3["int_ext"] == "I/E"
    assert s3["location"] == "ARMORED VAN"
    assert s3["sub_location"] == "BRIDGE"
    assert s3["time_of_day"] == "DAWN"
    assert s3["normalized"] == "I/E ARMORED VAN / BRIDGE - DAWN"

    s4 = parse_structured_slugline("int. bunker corridor")
    assert s4["int_ext"] == "INT."
    assert s4["location"] == "BUNKER CORRIDOR"
    assert s4["time_of_day"] == ""
    assert s4["normalized"] == "INT. BUNKER CORRIDOR"

    s5 = parse_structured_slugline("INT. CITADEL - WAR ROOM - MIDNIGHT")
    assert s5["int_ext"] == "INT."
    assert s5["location"] == "CITADEL"
    assert s5["sub_location"] == "WAR ROOM"
    assert s5["time_of_day"] == "MIDNIGHT"
    assert s5["normalized"] == "INT. CITADEL / WAR ROOM - MIDNIGHT"


def test_count_dialogue_metrics_and_script_splitter():
    m5 = count_dialogue_metrics("Move. Your shadow's already cut.")
    assert m5["word_count"] == 5
    assert m5["estimated_seconds"] == 2.0
    assert m5["duration_tier"] == "5s_max14"

    m10 = count_dialogue_metrics(" ".join(["word"] * 20))
    assert m10["duration_tier"] == "10s_max28"

    m15 = count_dialogue_metrics(" ".join(["word"] * 35))
    assert m15["duration_tier"] == "15s_max42"

    over = count_dialogue_metrics(" ".join(["word"] * 43))
    assert over["duration_tier"] == "over_limit"

    script = """Title: Test Script
Author: Polya

INT. DINER - NIGHT
Rain hits glass.

MARA
(whispering)
EXT. HIGHWAY - NIGHT is where we left it.
Keep your head down.

EXT. ASH WASTES - TWILIGHT
Wind howls across rusted steel.

KAI
Nobody comes back from the ridge.
"""
    scenes = split_script_into_scenes(script)
    assert len(scenes) == 2
    assert scenes[0]["slugline"] == "INT. DINER - NIGHT"
    assert len(scenes[0]["dialogue_blocks"]) == 1
    assert scenes[0]["dialogue_blocks"][0]["character"] == "MARA"
    assert "EXT. HIGHWAY - NIGHT" in scenes[0]["dialogue_blocks"][0]["text"]
    assert scenes[1]["slugline"] == "EXT. ASH WASTES - TWILIGHT"
    assert scenes[1]["dialogue_blocks"][0]["metrics"]["word_count"] == 6


def test_numbered_shooting_script_sluglines():
    s1 = parse_structured_slugline("14 EXT. FLIGHT DECK - DAY 14")
    assert s1["is_valid"] is True
    assert s1["normalized"] == "EXT. FLIGHT DECK - DAY"

    s2 = parse_structured_slugline("A12. INT. COCKPIT - NIGHT A12")
    assert s2["is_valid"] is True
    assert s2["normalized"] == "INT. COCKPIT - NIGHT"

    s3 = parse_structured_slugline("104B  INT./EXT. HANGAR BAY - CONTINUOUS  104B")
    assert s3["is_valid"] is True
    assert s3["normalized"] == "INT./EXT. HANGAR BAY - CONTINUOUS"

    # Preserve genuine location numbers when not trailing scene numbers
    s4 = parse_structured_slugline("INT. SECTOR 4")
    assert s4["is_valid"] is True
    assert s4["normalized"] == "INT. SECTOR 4"

    shooting_script = """
14 EXT. FLIGHT DECK - DAY 14
Steam curls across catapult tracks.

MAVERICK
Talk to me, Goose.

A12. INT. COCKPIT - NIGHT A12
Gauges glow emerald.

ROOSTER
Time to fly.

104B  INT./EXT. HANGAR BAY - CONTINUOUS  104B
Sirens wail as doors part.
"""
    scenes = split_script_into_scenes(shooting_script)
    assert len(scenes) == 3
    assert [sc["slugline"] for sc in scenes] == [
        "EXT. FLIGHT DECK - DAY",
        "INT. COCKPIT - NIGHT",
        "INT./EXT. HANGAR BAY - CONTINUOUS",
    ]
    assert scenes[0]["dialogue_blocks"][0]["character"] == "MAVERICK"
    assert scenes[1]["dialogue_blocks"][0]["character"] == "ROOSTER"

    # Glued duplicated PDF shooting-script numbers & no blank lines before uppercase sluglines
    s5 = parse_structured_slugline("EXT. CARRIER DECK - DAWN1 1")
    assert s5["is_valid"] is True
    assert s5["normalized"] == "EXT. CARRIER DECK - DAWN"

    s6 = parse_structured_slugline("INT. LONG CORRIDOR - DAYAA17 AA17")
    assert s6["is_valid"] is True
    assert s6["normalized"] == "INT. LONG CORRIDOR - DAY"

    s7 = parse_structured_slugline("INT. CONTROL ROOMA21 A21")
    assert s7["is_valid"] is True
    assert s7["normalized"] == "INT. CONTROL ROOM"

    compact_pdf_script = """EXT. CARRIER ELEVATOR - DAWNA3 A3
MAVERICK
Talk to me, Goose...
And as the pilot turns we MATCH CUT TO:
INT. AIRSTREAM - DAYA12 A12
Pete opens his eyes.
EXT. HANGAR - DESERT ROAD 13 13
VROOOM.
"""
    scenes = split_script_into_scenes(compact_pdf_script)
    assert [sc["slugline"] for sc in scenes] == [
        "EXT. CARRIER ELEVATOR - DAWN",
        "INT. AIRSTREAM - DAY",
        "EXT. HANGAR / DESERT ROAD",
    ]
    assert scenes[0]["dialogue_blocks"][0]["character"] == "MAVERICK"


def test_all_18_styles_normalize_to_4_families():
    retriever = ScreenwriterRetriever()
    for code, expected_family in EXPECTED_STYLE_MAP.items():
        fam, norm_code = retriever.normalize_style(code)
        assert fam == expected_family
        assert norm_code == code

        # Variants without '#' or leading zero
        compact = code.replace("#", "").replace(" 0", " ").lower()
        fam2, norm_code2 = retriever.normalize_style(compact)
        assert fam2 == expected_family
        assert norm_code2 == code


def test_api_health_ready_and_all_retrieve_endpoints():
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    r = client.get("/ready")
    assert r.status_code == 200
    counts = r.json()["counts"]
    assert counts["craft_rules"] >= 45
    assert counts["scene_beats"] >= 24
    assert counts["dialogue_micro_patterns"] >= 32
    assert counts["character_voice_arcs"] >= 16

    endpoints = [
        (
            "/retrieve/structure_rules",
            {"query": "5-act freytag turning point value shift", "style": "#Style 07", "structure_type": "5_act", "act_number": 3},
        ),
        (
            "/retrieve/treatment_beats",
            {"query": "youtube cold open retention hook", "style": "#Style 11", "structure_type": "youtube_viral", "act_number": 1, "total_scenes": 120},
        ),
        (
            "/retrieve/scene_craft",
            {"query": "establish_isolation", "style": "#Style 14", "act_number": 1, "narrative_function": "establish_isolation", "duration_tier": "5s_max14"},
        ),
        (
            "/retrieve/dialogue_cut",
            {"query": "betrayal subtext confrontation", "style": "#Style 02", "duration_tier": "5s_max14", "transition_type": "J_CUT"},
        ),
        (
            "/retrieve/character_voice",
            {"query": "antagonist contrast voice dna", "style": "#Style 13", "role_archetype": "ANTAGONIST"},
        ),
    ]

    for path, payload in endpoints:
        resp = client.post(path, json=payload)
        assert resp.status_code == 200, f"{path} failed: {resp.text}"
        data = resp.json()
        assert data["style_family"] in ("photorealistic", "stylized_3d", "stop_motion", "anime_2d")
        assert isinstance(data["writing_directives"], dict) and len(data["writing_directives"]) > 0
        assert isinstance(data["items"], list) and len(data["items"]) > 0
        assert isinstance(data["prompt_block"], str) and len(data["prompt_block"]) > 20
        assert data["latency_ms"] < 150.0


def test_strict_max_words_enforcement():
    client = TestClient(app)

    # 5s_max14 must NEVER return > 14 words across any style, even with top_k=20
    for style in ["#Style 01", "#Style 09", "#Style 13", "#Style 14"]:
        d_resp = client.post(
            "/retrieve/dialogue_cut",
            json={"query": "argument betrayal warning", "style": style, "duration_tier": "5s_max14", "top_k": 20},
        )
        assert d_resp.status_code == 200
        d_items = d_resp.json()["items"]
        assert len(d_items) > 0
        for item in d_items:
            assert item["word_count"] <= 14
            assert count_dialogue_metrics(item["subtext_after"])["word_count"] <= 14

        s_resp = client.post(
            "/retrieve/scene_craft",
            json={"query": "isolation conflict", "style": style, "duration_tier": "5s_max14", "top_k": 20},
        )
        assert s_resp.status_code == 200
        s_items = s_resp.json()["items"]
        assert len(s_items) > 0
        for item in s_items:
            assert item["dialogue_word_count"] <= 14
            assert count_dialogue_metrics(item["dialogue_sample"])["word_count"] <= 14

    # Explicit tighter max_words=7 must also be strictly honored
    tight_resp = client.post(
        "/retrieve/dialogue_cut",
        json={"query": "threat warning", "style": "#Style 14", "max_words": 7, "top_k": 10},
    )
    assert tight_resp.status_code == 200
    for item in tight_resp.json()["items"]:
        assert item["word_count"] <= 7


def test_ready_returns_503_on_empty_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    empty_store = ScreenwriterVectorStore(db_path=tmp_path / "empty.db")
    import polia_screenwriter.api as api_mod

    monkeypatch.setattr(api_mod, "_store", empty_store)
    client = TestClient(app)
    resp = client.get("/ready")
    assert resp.status_code == 503


def test_18_style_tier0_boost_prestige_tiebreaker_and_max_words(tmp_path: Path):
    store = ScreenwriterVectorStore(db_path=tmp_path / "style_tier.db")

    # Seed same-family (#Style 15 / anime_2d) vs exact #Style 14 (anime_2d) + prestige differences
    store.upsert_scene_beat({
        "beat_code": "TST-S15-HIGH",
        "title": "Rain Rooftop Standoff",
        "act_stage": "Act 1",
        "narrative_function": "establish_isolation",
        "value_shift": "Calm -> Dread",
        "duration_bucket": "5s_max14",
        "style_family": "anime_2d",
        "style_code": "#Style 15",
        "prestige_score": 96.0,
        "awards_tags": "Japan Academy Prize",
        "audience_rating": 8.5,
        "slugline": "EXT. ROOFTOP - NIGHT",
        "action_beat": "Rain hits steel railing.",
        "dialogue_sample": "Stay back from the ledge.",
        "transition_type": "J_CUT",
        "why_it_works": "Tight tension.",
        "source": "Test",
    })
    store.upsert_scene_beat({
        "beat_code": "TST-S14-LOW",
        "title": "Rain Rooftop Standoff",
        "act_stage": "Act 1",
        "narrative_function": "establish_isolation",
        "value_shift": "Calm -> Dread",
        "duration_bucket": "5s_max14",
        "style_family": "anime_2d",
        "style_code": "#Style 14",
        "prestige_score": 82.0,
        "awards_tags": "Annie Winner",
        "audience_rating": 7.8,
        "slugline": "EXT. ROOFTOP - NIGHT",
        "action_beat": "Rain hits steel railing.",
        "dialogue_sample": "Stay back from the ledge.",
        "transition_type": "J_CUT",
        "why_it_works": "Tight tension.",
        "source": "Test",
    })
    store.upsert_scene_beat({
        "beat_code": "TST-S14-HIGH",
        "title": "Rain Rooftop Standoff",
        "act_stage": "Act 1",
        "narrative_function": "establish_isolation",
        "value_shift": "Calm -> Dread",
        "duration_bucket": "5s_max14",
        "style_family": "anime_2d",
        "style_code": "#Style 14",
        "prestige_score": 98.0,
        "awards_tags": "Oscar Winner",
        "audience_rating": 8.8,
        "slugline": "EXT. ROOFTOP - NIGHT",
        "action_beat": "Rain hits steel railing.",
        "dialogue_sample": "Stay back from the ledge.",
        "transition_type": "J_CUT",
        "why_it_works": "Tight tension.",
        "source": "Test",
    })
    # Over max_words for 5s_max14 even with matching #Style 14 and high prestige -> MUST NEVER return
    store.upsert_scene_beat({
        "beat_code": "TST-S14-VERBOSE",
        "title": "Rain Rooftop Standoff",
        "act_stage": "Act 1",
        "narrative_function": "establish_isolation",
        "value_shift": "Calm -> Dread",
        "duration_bucket": "10s_max28",
        "style_family": "anime_2d",
        "style_code": "#Style 14",
        "prestige_score": 99.0,
        "awards_tags": "Oscar Winner",
        "audience_rating": 9.0,
        "slugline": "EXT. ROOFTOP - NIGHT",
        "action_beat": "Rain hits steel railing.",
        "dialogue_sample": " ".join(["word"] * 20),
        "transition_type": "J_CUT",
        "why_it_works": "Too long for 5s tier.",
        "source": "Test",
    })

    retriever = ScreenwriterRetriever(vector_store=store)
    res = retriever.retrieve_scene_craft(
        query="rain rooftop standoff",
        style="#Style 14",
        duration_tier="5s_max14",
        top_k=4,
    )
    codes = [it["beat_code"] for it in res["items"]]
    assert "TST-S14-VERBOSE" not in codes
    assert codes[0] == "TST-S14-HIGH"
    assert codes[1] == "TST-S14-LOW"
    assert codes[2] == "TST-S15-HIGH"
    for it in res["items"]:
        assert it["dialogue_word_count"] <= 14


def test_elite_catalog_builder_18_styles_no_dups(tmp_path: Path):
    from polia_screenwriter.elite_curator import build_elite_catalog, normalize_title

    out_json = tmp_path / "elite.json"
    out_md = tmp_path / "audit.md"
    payload = build_elite_catalog(
        output_json_path=out_json,
        report_md_path=out_md,
        verify_online=False,
    )
    assert out_json.exists() and out_md.exists()
    assert payload["global_summary"]["total_styles"] == 18
    assert len(payload["style_summary"]) == 18

    seen_titles: set[str] = set()
    for row in payload["style_summary"]:
        code = row["style_code"]
        assert 1 <= row["total_vetted"] <= 50
        for item in payload["styles"][code]["items"]:
            assert item["prestige_score"] >= 80
            assert 0 <= item["awards_prestige_score"] <= 40
            assert 0 <= item["audience_proof_score"] <= 35
            assert 0 <= item["style_dna_fit_score"] <= 25
            norm = normalize_title(item["title"])
            assert norm not in seen_titles, f"Duplicate title across styles: {item['title']}"
            assert item["release_year"] >= 2000
            seen_titles.add(norm)


def test_seed_18style_mastery_tier0_coverage_all_18(tmp_path: Path):
    import sys
    from pathlib import Path as _P
    scripts_dir = str(_P(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from seed_18style_mastery import seed_all_18_styles

    db_path = tmp_path / "mastery18.db"
    counts = seed_all_18_styles(db_path=db_path)
    assert counts["craft_rules"] == 36
    assert counts["scene_beats"] == 36
    assert counts["dialogue_micro_patterns"] == 36
    assert counts["character_voice_arcs"] == 18

    retriever = ScreenwriterRetriever(vector_store=ScreenwriterVectorStore(db_path=db_path))
    for n in range(1, 19):
        code = f"#Style {n:02d}"
        sc = retriever.retrieve_scene_craft(query="tension", style=code, top_k=2)
        dc = retriever.retrieve_dialogue_cut(query="subtext", style=code, top_k=2)
        cv = retriever.retrieve_character_voice(query="voice", style=code, top_k=2)
        tb = retriever.retrieve_treatment_beats(query="act", style=code, top_k=2)
        assert sc["items"][0]["style_code"] == code and sc["items"][0]["filter_tier"] == 0
        assert dc["items"][0]["style_code"] == code and dc["items"][0]["filter_tier"] == 0
        assert cv["items"][0]["style_code"] == code and cv["items"][0]["filter_tier"] == 0
        assert tb["items"][0]["style_code"] == code and tb["items"][0]["filter_tier"] == 0
