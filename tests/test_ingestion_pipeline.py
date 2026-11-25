"""Unit & integration tests for Phase 2 curation, extraction, quality gate, and ingestion."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from polia_screenwriter.curator_agent import ScreenplayCurator
from polia_screenwriter.extractor import (
    extract_script_text,
    extract_text_from_html,
    select_high_value_scenes,
)
from polia_screenwriter.ingest_agent import (
    DistilledCharacterVoiceArc,
    DistilledCraftRule,
    DistilledDialoguePattern,
    DistilledSceneBeat,
    DistilledScriptPackage,
    ScreenwriterIngestAgent,
    read_cooldown_state,
    write_cooldown_state,
)
from polia_screenwriter.parser import count_dialogue_metrics, split_script_into_scenes
from polia_screenwriter.retriever import ScreenwriterRetriever
from polia_screenwriter.vector_store import ScreenwriterVectorStore


def _build_sample_imsdb_html(num_scenes: int = 24) -> str:
    scene_blocks = []
    for i in range(1, num_scenes + 1):
        scene_blocks.append(
            f"{i}  INT. ARCHIVE CORRIDOR {i} - NIGHT  {i}\n\n"
            f"Fluorescent tubes hum over wet tile. Elena checks her watch.\n\n"
            f"ELENA\n"
            f"Door {i} closes in five seconds.\n\n"
            f"MARCUS\n"
            f"Then stop talking and pull the latch.\n"
        )
    return (
        "<html><head><title>Test Script</title></head><body>"
        "<nav>IMSDB Navigation Junk</nav>"
        "<td class='scrtext'><pre>\n"
        + "\n".join(scene_blocks)
        + "\n</pre></td></body></html>"
    )


def test_html_and_fountain_extraction_and_scene_selection(tmp_path: Path):
    html = _build_sample_imsdb_html(24)
    text = extract_text_from_html(html)
    assert "IMSDB Navigation Junk" not in text
    scenes = split_script_into_scenes(text)
    assert len(scenes) == 24

    selected = select_high_value_scenes(scenes, max_scenes=8)
    assert len(selected) == 8
    # Preserves chronological order
    nums = [s["scene_number"] for s in selected]
    assert nums == sorted(nums)
    # Covers opening through climax arc slots
    slots = {s["arc_slot"] for s in selected}
    assert "opening_hook" in slots
    assert "midpoint" in slots
    assert "climax" in slots

    # Local .fountain extraction
    fountain_file = tmp_path / "[anime_2d] sample_hook.fountain"
    fountain_file.write_text(
        "Title: Sample\n\nINT. ROOFTOP - DUSK\nRain pours.\n\nKAI\nRun now.\n\nEXT. STREET - NIGHT\nNeon reflects.\n",
        encoding="utf-8",
    )
    f_text = extract_script_text(fountain_file)
    f_scenes = split_script_into_scenes(f_text)
    assert len(f_scenes) == 2
    assert f_scenes[0]["slugline"] == "INT. ROOFTOP - DUSK"


def test_hard_quality_gate_rejects_over_limit_and_classifies_tiers(tmp_path: Path):
    store = ScreenwriterVectorStore(db_path=tmp_path / "gate.db")
    agent = ScreenwriterIngestAgent(vector_store=store, cooldown_path=tmp_path / "cd.json")

    over_42 = " ".join(["word"] * 45)
    assert count_dialogue_metrics("[NON-VERBAL]")["word_count"] == 0
    assert count_dialogue_metrics("[NON-VERBAL]")["duration_tier"] == "5s_max14"
    assert count_dialogue_metrics("(beat) [SILENT]")["word_count"] == 0

    pkg = DistilledScriptPackage(
        scene_beats=[
            DistilledSceneBeat(
                title="Valid 5s Beat",
                act_stage="Act 1",
                narrative_function="establish_isolation",
                value_shift="Calm -> Threat",
                slugline="ext. ash wastes - twilight",
                action_beat="Dust swirls across rusted steel.",
                dialogue_sample="Stay inside until the siren dies.",  # 6 words -> 5s_max14
                transition_type="J_CUT",
                why_it_works="Punchy 5s hook.",
            ),
            DistilledSceneBeat(
                title="Valid Nonverbal Beat",
                act_stage="Act 4",
                narrative_function="dark_night",
                value_shift="Despair -> Resolve",
                slugline="INT. WORKSHOP - NIGHT",
                action_beat="He wipes grease from the wrench.",
                dialogue_sample="[NON-VERBAL]",
                transition_type="HARD_CUT",
                why_it_works="Pure behavioral resolve.",
            ),
            DistilledSceneBeat(
                title="Too Verbose Scene",
                act_stage="Act 2",
                narrative_function="exposition",
                value_shift="Static",
                slugline="INT. LAB - DAY",
                action_beat="Two scientists talk.",
                dialogue_sample=over_42,  # MUST BE REJECTED
                transition_type="HARD_CUT",
                why_it_works="Should be rejected.",
            ),
        ],
        dialogue_micro_patterns=[
            DistilledDialoguePattern(
                subtext_type="veiled_warning",
                transition_type="L_CUT",
                audio_lead_seconds=1.4,
                verbose_before="Please leave right now before things get dangerous for both of us.",
                subtext_after="Coat's by the door. Rain won't wait.",  # 7 words < 12 -> 5s_max14
                craft_note="Physical prop warning.",
            ),
            DistilledDialoguePattern(
                subtext_type="medium_confrontation",
                transition_type="J_CUT",
                audio_lead_seconds=1.0,
                verbose_before=" ".join(["long"] * 25),
                subtext_after=" ".join(["sharp"] * 20),  # 20 words < 25 -> 10s_max28
                craft_note="Medium tension beat.",
            ),
            DistilledDialoguePattern(
                subtext_type="inverted_analytical_prose",
                transition_type="J_CUT",
                audio_lead_seconds=1.5,
                verbose_before="Bro! Wanna grab lunch?",  # 4 words
                subtext_after="I am already miles ahead of you; your social needs are a distraction.",  # 13 words >= 4 -> REJECTED
                craft_note="Inverted prose explanation must be rejected.",
            ),
            DistilledDialoguePattern(
                subtext_type="silent_deflection",
                transition_type="HARD_CUT",
                audio_lead_seconds=0.0,
                verbose_before="Are you mad at me?",
                subtext_after="[NON-VERBAL]",  # Allowed even though verbose_before is short
                craft_note="Silent turn.",
            ),
            DistilledDialoguePattern(
                subtext_type="too_long",
                transition_type="HARD_CUT",
                audio_lead_seconds=0.0,
                verbose_before=" ".join(["before"] * 50),
                subtext_after=over_42,  # MUST BE REJECTED
                craft_note="Should be rejected.",
            ),
        ],
    )

    counts = agent.validate_and_persist(pkg, "https://example.com/test.html", "Test Film", "photorealistic")
    assert counts["scene_beats"] == 2
    assert counts["dialogue_micro_patterns"] == 3
    assert counts["rejected"] == 3

    beats = store.search_scene_beats("ash wastes siren", style_family="photorealistic", max_words=14, top_k=5)
    assert len(beats) == 2
    assert beats[0]["title"] == "Valid 5s Beat"
    assert beats[0]["duration_bucket"] == "5s_max14"
    assert beats[0]["slugline"] == "EXT. ASH WASTES - TWILIGHT"
    assert any(b["title"] == "Valid Nonverbal Beat" and b["dialogue_word_count"] == 0 for b in beats)

    dlgs = store.search_dialogue_patterns("coat door", style_family="photorealistic", max_words=28, top_k=10)
    assert len(dlgs) == 3
    tiers = {d["pattern_code"].split("-")[-1]: d["duration_tier"] for d in dlgs}
    assert tiers["01"] == "5s_max14"
    assert tiers["02"] == "10s_max28"
    assert tiers["04"] == "5s_max14"
    for d in dlgs:
        assert count_dialogue_metrics(d["subtext_after"])["word_count"] <= 28


def test_cooldown_persistence_and_job_deduplication(tmp_path: Path):
    db_path = tmp_path / "dedup.db"
    cd_path = tmp_path / "cooldown.json"
    store = ScreenwriterVectorStore(db_path=db_path)

    # Deduplication in ingestion_jobs
    assert store.enqueue_job("https://imsdb.com/scripts/Alien.html", "url", "Alien", "photorealistic") is True
    assert store.enqueue_job("https://imsdb.com/scripts/Alien.html", "url", "Alien", "photorealistic") is False
    assert store.get_job_counts()["pending"] == 1

    # 429 cooldown state persistence blocks ingestion without calling LLM
    write_cooldown_state(300, "429 RESOURCE_EXHAUSTED", cd_path)
    loaded = read_cooldown_state(cd_path)
    assert loaded is not None
    assert loaded["remaining_seconds"] > 0

    agent = ScreenwriterIngestAgent(vector_store=store, cooldown_path=cd_path)
    res = agent.ingest_pending(limit=2)
    assert res["status"] == "cooldown_active"
    assert res["rate_limited"] is True


def test_mocked_llm_end_to_end_ingestion_and_hybrid_retrieval(tmp_path: Path):
    db_path = tmp_path / "e2e.db"
    cd_path = tmp_path / "cooldown.json"
    seeds_path = tmp_path / "seeds.json"
    queue_path = tmp_path / "queue.txt"
    inbox_dir = tmp_path / "inbox"
    inbox_dir.mkdir()

    # Drop a local fountain script in inbox with [anime_2d] tag
    script_file = inbox_dir / "[anime_2d] neon_rain_test.fountain"
    script_file.write_text(
        "\n".join(
            f"EXT. NEON BRIDGE {i} - NIGHT\nRain streaks glass.\n\nREN\nDon't look down.\n"
            for i in range(1, 10)
        ),
        encoding="utf-8",
    )
    seeds_path.write_text(json.dumps({"seeds": []}), encoding="utf-8")

    store = ScreenwriterVectorStore(db_path=db_path)
    curator = ScreenplayCurator(
        vector_store=store,
        seeds_path=seeds_path,
        queue_path=queue_path,
        inbox_dir=inbox_dir,
    )
    cur_res = curator.curate(verify_urls=False)
    assert cur_res["added_inbox"] == 1
    assert cur_res["job_counts"]["pending"] == 1

    mock_response_json = {
        "scene_beats": [
            {
                "title": "Neon Bridge Standoff",
                "act_stage": "Act 1",
                "narrative_function": "establish_isolation",
                "value_shift": "Detachment -> Alertness",
                "slugline": "ext. neon bridge - rainy night",
                "action_beat": "Neon reflections fracture across puddles as Ren freezes.",
                "dialogue_sample": "Don't look down. Keep walking.",
                "transition_type": "J_CUT",
                "why_it_works": "Tight 5-word warning creates instant vertical dread.",
            }
        ],
        "dialogue_micro_patterns": [
            {
                "subtext_type": "staccato_warning",
                "transition_type": "HARD_CUT",
                "audio_lead_seconds": 0.0,
                "verbose_before": "Please do not look over the railing or you might fall.",
                "subtext_after": "Eyes forward. Railings rot here.",
                "craft_note": "Concrete sensory warning in 5 words.",
            }
        ],
        "character_voice_arcs": [
            {
                "role_archetype": "PROTAGONIST",
                "cadence_signature": "Clipped imperatives.",
                "voice_dna_example": "Move. Shadows don't wait.",
                "contrast_rule": "Terse commands vs antagonist verbosity.",
                "state_01": "Guarded loner",
                "state_02": "Tested runner",
                "state_03": "Fractured ally",
                "state_04": "Ashen resolve",
                "state_05": "Dawn clarity",
            }
        ],
        "craft_rules": [
            {
                "title": "Bridge Elevation Tension",
                "structure_type": "5_act",
                "act_number": 1,
                "rule_category": "staging",
                "rule_text": "Stage isolation beats on narrow vertical thresholds to amplify vulnerability.",
                "anti_pattern": "Flat wide hallways with no spatial peril.",
            }
        ],
    }

    fake_resp = httpx.Response(
        status_code=200,
        json={"choices": [{"message": {"content": json.dumps(mock_response_json)}}]},
        request=httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions"),
    )

    agent = ScreenwriterIngestAgent(
        vector_store=store,
        cooldown_path=cd_path,
        llm_base_url="http://127.0.0.1:8080/v1",
        llm_api_key="test-key",
        llm_model="geminis",
    )

    with patch("httpx.Client.post", return_value=fake_resp):
        ing_res = agent.ingest_pending(limit=2)

    assert ing_res["status"] == "ok"
    assert ing_res["processed"] == 1
    assert ing_res["results"][0]["status"] == "completed"
    assert store.get_job_counts()["completed"] == 1

    # Immediate hybrid retrieval sees newly ingested records
    retriever = ScreenwriterRetriever(vector_store=store)
    sc_out = retriever.retrieve_scene_craft(
        query="neon bridge isolation",
        style="#Style 14",
        duration_tier="5s_max14",
    )
    assert len(sc_out["items"]) == 1
    assert sc_out["items"][0]["beat_code"].startswith("ING-BEAT-")
    assert sc_out["items"][0]["dialogue_word_count"] <= 14


def test_modern_policy_rejects_pre_2000_everywhere(tmp_path: Path):
    from polia_screenwriter.elite_curator import _score_entry

    with pytest.raises(ValueError, match="Modern Masterpiece Policy"):
        _score_entry("#Style 02", "photorealistic", 1, ("Old Classic", 1982, 38, 34, 24, 8.5, "Oscar", ("sci-fi",)))

    store = ScreenwriterVectorStore(db_path=tmp_path / "modern.db")
    with pytest.raises(ValueError, match="Modern Masterpiece Policy"):
        store.enqueue_job(
            "https://example.com/old.html",
            "url",
            "Old Classic",
            "photorealistic",
            style_code="#Style 02",
            release_year=1994,
        )


def test_in_memory_http_pdf_and_srt_vtt_extraction(tmp_path: Path):
    import io
    from pypdf import PdfWriter
    from polia_screenwriter.extractor import extract_script_text, extract_text_from_subtitles

    # Build a minimal valid PDF in memory (zero temp files) with enough characters (>1000)
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    # Inject PDF text content stream via pypdf generic objects
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    font_dict = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    resources = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_dict})})
    page[NameObject("/Resources")] = resources
    lines = ["INT. BUNKER - NIGHT", "Rain drums on steel."] + [
        f"ELENA: Hold the line until signal {i:02d} clears the ridge." for i in range(1, 35)
    ]
    ops = ["BT", "/F1 12 Tf", "72 720 Td"]
    for ln in lines:
        safe = ln.replace("(", "\\(").replace(")", "\\)")
        ops.append(f"({safe}) Tj 0 -14 Td")
    ops.append("ET")
    stream = DecodedStreamObject()
    stream.set_data("\n".join(ops).encode("latin-1"))
    page[NameObject("/Contents")] = stream
    buf = io.BytesIO()
    writer.write(buf)
    pdf_bytes = buf.getvalue()

    fake_pdf_resp = httpx.Response(
        status_code=200,
        content=pdf_bytes,
        headers={"content-type": "application/pdf"},
        request=httpx.Request("GET", "https://assets.scriptslug.com/live/pdf/scripts/test-2024.pdf"),
    )
    with patch("httpx.Client.get", return_value=fake_pdf_resp):
        extracted = extract_script_text("https://assets.scriptslug.com/live/pdf/scripts/test-2024.pdf")
    assert "INT. BUNKER - NIGHT" in extracted
    assert len(extracted) >= 1000

    # .srt / .vtt timestamped subtitle extraction & inbox scan
    srt_content = (
        "1\n00:00:01,000 --> 00:00:04,000\nKAI: Keep your visor down.\n\n"
        "2\n00:00:04,500 --> 00:00:07,500\nREN: Sensors are dead already.\n\n"
        "3\n00:00:20,000 --> 00:00:24,000\nKAI: Wait for the green flare.\n"
    )
    sub_script = extract_text_from_subtitles(srt_content)
    assert "INT. SUBTITLE SEQUENCE 01 - CONTINUOUS" in sub_script
    assert "INT. SUBTITLE SEQUENCE 02 - CONTINUOUS" in sub_script
    assert "[00:00:01 -> 00:00:04 | 3.0s | 4w]" in sub_script
    scenes = split_script_into_scenes(sub_script)
    assert len(scenes) == 2
    assert scenes[0]["dialogue_blocks"][0]["metrics"]["word_count"] == 4

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    srt_file = inbox / "[#Style 15] cyber_anime_ep01.srt"
    srt_file.write_text(srt_content, encoding="utf-8")
    store = ScreenwriterVectorStore(db_path=tmp_path / "srt.db")
    curator = ScreenplayCurator(vector_store=store, seeds_path=tmp_path / "none.json", queue_path=tmp_path / "q.txt", inbox_dir=inbox)
    res = curator.curate(verify_urls=False)
    assert res["added_inbox"] == 1
    job = store.get_job(str(srt_file.resolve()))
    assert job is not None and job["style_code"] == "#Style 15" and job["style_family"] == "anime_2d"


def test_round_robin_scheduler_balances_styles(tmp_path: Path):
    store = ScreenwriterVectorStore(db_path=tmp_path / "rr.db")
    # Complete one job in #Style 02 so #Style 02 has count=1 while #Style 01 and #Style 03 have 0
    store.enqueue_job("https://ex.com/s2a.pdf", "url", "S2 Done", "photorealistic", style_code="#Style 02", prestige_score=95, release_year=2023)
    store.update_job_status("https://ex.com/s2a.pdf", "completed", 8, 10)

    store.enqueue_job("https://ex.com/s2b.pdf", "url", "S2 Next", "photorealistic", style_code="#Style 02", prestige_score=99, release_year=2024)
    store.enqueue_job("https://ex.com/s1a.pdf", "url", "S1 Top", "photorealistic", style_code="#Style 01", prestige_score=90, release_year=2022)
    store.enqueue_job("https://ex.com/s1b.pdf", "url", "S1 Second", "photorealistic", style_code="#Style 01", prestige_score=85, release_year=2021)
    store.enqueue_job("https://ex.com/s3a.pdf", "url", "S3 Top", "photorealistic", style_code="#Style 03", prestige_score=88, release_year=2022)

    picked = store.get_next_pending_jobs_round_robin(limit=2)
    assert len(picked) == 2
    assert {p["style_code"] for p in picked} == {"#Style 01", "#Style 03"}
    assert picked[0]["title"] == "S1 Top"
    assert picked[1]["title"] == "S3 Top"
