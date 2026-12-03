"""YouTube transcript ingestion for isolated Screenwriter training namespaces.

Uses yt-dlp (already installed for the Director trainer) to fetch subtitles, turns
the transcript into pseudo-scenes, then reuses the existing LLM distillation and
quality gate so every namespace keeps the same schema and <=42 word law.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from polia_screenwriter.config import settings
from polia_screenwriter.ingest_agent import ScreenwriterIngestAgent
from polia_screenwriter.vector_store import ScreenwriterVectorStore

logger = logging.getLogger("polia_screenwriter.youtube")

_TS_RE = re.compile(r"^\d{2}:\d{2}:\d{2}\.\d{3}\s*-->")
_TAG_RE = re.compile(r"<[^>]+>")


class YouTubeIngestError(RuntimeError):
    pass


def _ytdlp_bin() -> str:
    configured = str(settings.YTDLP_BIN or "").strip()
    if configured and Path(configured).exists():
        return configured
    found = shutil.which("yt-dlp")
    if found:
        return found
    raise YouTubeIngestError("yt-dlp tidak tersedia; pasang di virtualenv trainer.")


def _run(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def fetch_video_meta(url: str) -> dict[str, Any]:
    proc = _run(
        [
            _ytdlp_bin(),
            "--no-warnings",
            "--skip-download",
            "--dump-single-json",
            "--no-playlist",
            url,
        ],
        timeout=90,
    )
    if proc.returncode != 0:
        raise YouTubeIngestError(f"yt-dlp metadata gagal: {proc.stderr[-300:]}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise YouTubeIngestError("Metadata yt-dlp bukan JSON valid.") from exc


def _parse_vtt(raw: str) -> str:
    lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.upper().startswith("WEBVTT") or stripped.isdigit():
            continue
        if _TS_RE.match(stripped) or stripped.startswith("NOTE "):
            continue
        clean = _TAG_RE.sub("", stripped).strip()
        if not clean:
            continue
        if lines and clean == lines[-1]:
            continue
        lines.append(clean)
    return " ".join(lines)


def fetch_transcript(url: str) -> tuple[str, dict[str, Any]]:
    meta = fetch_video_meta(url)
    with tempfile.TemporaryDirectory(prefix="polia_yt_") as tmp:
        out_tpl = str(Path(tmp) / "sub.%(ext)s")
        proc = _run(
            [
                _ytdlp_bin(),
                "--no-warnings",
                "--skip-download",
                "--write-subs",
                "--write-auto-subs",
                "--sub-langs",
                "en.*,id.*,en,id",
                "--sub-format",
                "vtt",
                "--no-playlist",
                "-o",
                out_tpl,
                url,
            ],
            timeout=150,
        )
        vtt_files = sorted(Path(tmp).glob("*.vtt"))
        if not vtt_files and proc.returncode != 0:
            raise YouTubeIngestError(f"yt-dlp subtitle gagal: {proc.stderr[-300:]}")
        transcript = ""
        for vtt in vtt_files:
            parsed = _parse_vtt(vtt.read_text(encoding="utf-8", errors="ignore"))
            if len(parsed) > len(transcript):
                transcript = parsed
    if not transcript.strip():
        raise YouTubeIngestError("Video tidak memiliki subtitle/auto-caption yang bisa dipakai.")
    return transcript, meta


def transcript_to_scenes(transcript: str, title: str, max_scenes: int = 8) -> list[dict[str, Any]]:
    words = transcript.split()
    if not words:
        return []
    chunk_size = max(120, len(words) // max(1, min(max_scenes, 8)))
    chunks = [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]
    chunks = [c for c in chunks if c.strip()][:max_scenes]
    scenes: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks, start=1):
        scenes.append(
            {
                "scene_number": idx,
                "arc_slot": f"transcript_chunk_{idx}",
                "slugline": f"INT. YOUTUBE MASTERCLASS - {title[:60].upper()} - PART {idx}",
                "action_lines": [chunk[:1800]],
                "dialogue_blocks": [],
            }
        )
    return scenes


def ingest_youtube(
    url: str,
    style_code: str,
    style_family: str,
    title: str = "",
    vector_store: ScreenwriterVectorStore | None = None,
) -> dict[str, Any]:
    store = vector_store or ScreenwriterVectorStore()
    video_meta = fetch_video_meta(url)
    video_id = str(video_meta.get("id") or "")
    resolved_title = (title or video_meta.get("title") or video_id or "YouTube Training").strip()
    source_key = f"youtube:{video_id or hashlib.sha1(url.encode()).hexdigest()[:12]}"

    store.enqueue_job(
        source_key=source_key,
        source_type="youtube_transcript",
        title=resolved_title,
        style_family=style_family,
        style_code=style_code,
        script_source_type="youtube",
        vetting_status="pending_review",
    )

    try:
        transcript, meta = fetch_transcript(url)
        resolved_title = (title or meta.get("title") or resolved_title).strip()
        scenes = transcript_to_scenes(transcript, resolved_title)
        if not scenes:
            raise YouTubeIngestError("Transcript kosong setelah parsing.")

        store.update_job_status(source_key, "processing", scenes_extracted=len(scenes))
        agent = ScreenwriterIngestAgent(vector_store=store)
        package = agent._call_llm(
            title=resolved_title,
            style_family=style_family,
            scenes=scenes,
        )
        counts = agent.validate_and_persist(
            package=package,
            source_key=source_key,
            title=resolved_title,
            style_family=style_family,
            style_code=style_code,
        )
        inserted = int(sum(int(v or 0) for v in counts.values())) if isinstance(counts, dict) else 0
        store.update_job_status(
            source_key,
            "completed",
            scenes_extracted=len(scenes),
            records_inserted=inserted,
            error_message="",
        )
        return {
            "status": "completed",
            "source_key": source_key,
            "video_id": video_id,
            "title": resolved_title,
            "style_code": style_code,
            "style_family": style_family,
            "scenes_extracted": len(scenes),
            "records_inserted": inserted,
            "counts": counts,
        }
    except Exception as exc:
        logger.warning("YouTube ingest failed for %s: %s", url, exc)
        store.update_job_status(source_key, "failed", error_message=str(exc)[:500])
        return {
            "status": "failed",
            "source_key": source_key,
            "video_id": video_id,
            "title": resolved_title,
            "style_code": style_code,
            "style_family": style_family,
            "error_message": str(exc)[:500],
        }
