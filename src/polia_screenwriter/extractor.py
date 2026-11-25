"""Lightweight script text extractor (HTML, in-memory HTTP PDF, .srt/.vtt) & scene selector."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from polia_screenwriter.parser import count_dialogue_metrics, split_script_into_scenes

_LEADING_SCENE_NUM_RE = re.compile(
    r"^(\s*)(?:\d+[A-Z]?\.?\s+)(?=(?:INT\.|EXT\.|INT\.?/EXT\.?|EXT\.?/INT\.?|I/E\.?|INTERIOR|EXTERIOR)\s+)",
    re.IGNORECASE,
)
_TRAILING_SCENE_NUM_RE = re.compile(r"\s+\d+[A-Z]?\.?\s*$")
_LONG_INT_RE = re.compile(r"^\s*INTERIOR\s*(?:[-–—]+|\.)\s*(.+)$")
_LONG_EXT_RE = re.compile(r"^\s*EXTERIOR\s*(?:[-–—]+|\.)\s*(.+)$")

# Common PDF screenplay header/watermark noise lines
_PDF_NOISE_RE = re.compile(
    r"^\s*(?:"
    r"\d{1,3}\.?"
    r"|(?:PAGE\s+)?\d{1,3}\s*(?:/\s*\d{1,3})?"
    r"|FOR\s+YOUR\s+CONSIDERATION.*"
    r"|SCRIPT\s*SLUG.*"
    r"|8FLIX(?:\.COM)?.*"
    r"|CONFIDENTIAL.*"
    r"|(?:FIRST|SECOND|FINAL|SHOOTING|BLUE|PINK|YELLOW|GREEN|GOLDENROD)\s+(?:DRAFT|REVISION).*"
    r")\s*$",
    re.IGNORECASE,
)

# SRT / VTT timestamp line matcher: supports HH:MM:SS,mmm / HH:MM:SS.mmm / MM:SS.mmm
_SUB_TIME_RE = re.compile(
    r"(?:(?P<h1>\d{1,2}):)?(?P<m1>\d{2}):(?P<s1>\d{2})[,.](?P<ms1>\d{3})"
    r"\s*-->\s*"
    r"(?:(?P<h2>\d{1,2}):)?(?P<m2>\d{2}):(?P<s2>\d{2})[,.](?P<ms2>\d{3})"
)
_SUB_TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")
_SPEAKER_PREFIX_RE = re.compile(r"^(?P<speaker>[A-Z][A-Z0-9 .'\-]{1,24}):\s+(?P<line>.+)$")


def _clean_script_lines(raw_text: str) -> str:
    """Strip common IMSDB/PDF scene-number prefixes and normalize INTERIOR/EXTERIOR headings."""
    cleaned_lines: list[str] = []
    for line in (raw_text or "").splitlines():
        normalized_ws = line.replace("\xa0", " ").rstrip()
        if _LEADING_SCENE_NUM_RE.match(normalized_ws):
            normalized_ws = _LEADING_SCENE_NUM_RE.sub("", normalized_ws, count=1)
            normalized_ws = _TRAILING_SCENE_NUM_RE.sub("", normalized_ws).strip()
        m_int = _LONG_INT_RE.match(normalized_ws)
        if m_int:
            normalized_ws = f"INT. {m_int.group(1).strip()}"
        else:
            m_ext = _LONG_EXT_RE.match(normalized_ws)
            if m_ext:
                normalized_ws = f"EXT. {m_ext.group(1).strip()}"
        cleaned_lines.append(normalized_ws)
    return "\n".join(cleaned_lines)


def _clean_pdf_pages(pages: list[str]) -> str:
    """Strip standalone page numbers and FYC/watermark headers before normalizing screenplay lines."""
    cleaned_pages: list[str] = []
    for page_text in pages:
        kept: list[str] = []
        for raw_line in (page_text or "").splitlines():
            stripped = raw_line.replace("\xa0", " ").strip()
            if stripped and _PDF_NOISE_RE.match(stripped):
                continue
            kept.append(raw_line)
        cleaned_pages.append("\n".join(kept))
    return _clean_script_lines("\n".join(cleaned_pages))


def extract_text_from_html(html: str) -> str:
    """Extract clean screenplay text from IMSDB or generic HTML script pages."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()

    scr_td = soup.find("td", class_="scrtext")
    if scr_td is not None:
        pre = scr_td.find("pre")
        raw = pre.get_text("\n") if pre is not None else scr_td.get_text("\n")
        return _clean_script_lines(raw)

    pre = soup.find("pre")
    if pre is not None:
        return _clean_script_lines(pre.get_text("\n"))

    return _clean_script_lines(soup.get_text("\n"))


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract text page-by-page from raw PDF bytes strictly in memory (zero temp files)."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return _clean_pdf_pages(pages)


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract text page-by-page from a local PDF screenplay without temp files."""
    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return _clean_pdf_pages(pages)


def _hms_to_seconds(h: str | None, m: str, s: str, ms: str) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _format_hms(sec: float) -> str:
    whole = max(0, int(sec))
    h = whole // 3600
    m = (whole % 3600) // 60
    s = whole % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def extract_text_from_subtitles(raw_sub: str) -> str:
    """Parse .srt or .vtt subtitles into timed synthetic screenplay scene blocks.

    Groups contiguous cues into 15-60s scene windows (splitting on >= 4.0s silence gaps)
    and annotates each cue with exact duration and spoken word count for J/L-cut pacing.
    """
    normalized = (raw_sub or "").replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    blocks = re.split(r"\n\s*\n+", normalized)
    cues: list[dict[str, Any]] = []

    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            continue
        if lines[0].upper().startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue

        time_idx = -1
        tm = None
        for idx, ln in enumerate(lines):
            tm = _SUB_TIME_RE.search(ln)
            if tm:
                time_idx = idx
                break
        if tm is None or time_idx < 0:
            continue

        start_s = _hms_to_seconds(tm.group("h1"), tm.group("m1"), tm.group("s1"), tm.group("ms1"))
        end_s = _hms_to_seconds(tm.group("h2"), tm.group("m2"), tm.group("s2"), tm.group("ms2"))
        dur_s = max(0.2, round(end_s - start_s, 1))

        text_lines = lines[time_idx + 1 :]
        if not text_lines:
            continue
        joined = " ".join(_SUB_TAG_RE.sub("", tl).strip() for tl in text_lines)
        joined = re.sub(r"\s+", " ", joined).strip()
        if not joined:
            continue

        speaker = "DIALOGUE"
        sp_match = _SPEAKER_PREFIX_RE.match(joined)
        if sp_match:
            speaker = sp_match.group("speaker").strip().upper()
            joined = sp_match.group("line").strip()

        wc = count_dialogue_metrics(joined)["word_count"]
        cues.append({
            "start": start_s,
            "end": end_s,
            "dur": dur_s,
            "speaker": speaker,
            "text": joined,
            "words": wc,
        })

    if not cues:
        return ""

    # Group contiguous cues into ~15-60s scene windows, splitting at >= 4.0s silence gaps
    windows: list[list[dict[str, Any]]] = []
    cur_win: list[dict[str, Any]] = []
    for cue in cues:
        if not cur_win:
            cur_win.append(cue)
            continue
        gap = cue["start"] - cur_win[-1]["end"]
        win_span = cue["end"] - cur_win[0]["start"]
        if gap >= 4.0 or (win_span >= 55.0 and (cur_win[-1]["end"] - cur_win[0]["start"]) >= 15.0):
            windows.append(cur_win)
            cur_win = [cue]
        else:
            cur_win.append(cue)
    if cur_win:
        windows.append(cur_win)

    out_lines: list[str] = []
    for idx, win in enumerate(windows, 1):
        w_start = _format_hms(win[0]["start"])
        w_end = _format_hms(win[-1]["end"])
        w_dur = round(max(0.5, win[-1]["end"] - win[0]["start"]), 1)
        total_w = sum(c["words"] for c in win)
        out_lines.append(f"INT. SUBTITLE SEQUENCE {idx:02d} - CONTINUOUS")
        out_lines.append(f"Timed dialogue sequence [{w_start} -> {w_end} | {w_dur}s total | {total_w}w].")
        out_lines.append("")
        for c in win:
            c_start = _format_hms(c["start"])
            c_end = _format_hms(c["end"])
            out_lines.append(c["speaker"])
            out_lines.append(f"[{c_start} -> {c_end} | {c['dur']}s | {c['words']}w] {c['text']}")
            out_lines.append("")

    return "\n".join(out_lines)


def extract_script_text(source: str | Path, timeout: float = 25.0) -> str:
    """Fetch and extract clean screenplay text from a URL or local file."""
    src_str = str(source).strip()
    if src_str.startswith("http://") or src_str.startswith("https://"):
        headers = {"User-Agent": "Mozilla/5.0 PoliaScreenwriter/1.0"}
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
            resp = client.get(src_str)
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "").lower()
            is_pdf = (
                src_str.lower().split("?", 1)[0].endswith(".pdf")
                or "application/pdf" in content_type
                or resp.content[:5] == b"%PDF-"
            )
            if is_pdf:
                text = extract_text_from_pdf_bytes(resp.content)
            elif src_str.lower().split("?", 1)[0].endswith((".srt", ".vtt")) or resp.text.lstrip("\ufeff").startswith("WEBVTT"):
                text = extract_text_from_subtitles(resp.text)
            elif "html" in content_type or "<html" in resp.text[:500].lower() or "<pre" in resp.text[:2000].lower():
                text = extract_text_from_html(resp.text)
            else:
                text = _clean_script_lines(resp.text)
            if len(text.strip()) < 1000:
                raise ValueError(f"Extracted script text too short ({len(text.strip())} chars) from {src_str}")
            return text

    path = Path(src_str)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Script file does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(path)
    if suffix in (".srt", ".vtt"):
        return extract_text_from_subtitles(path.read_text(encoding="utf-8", errors="replace"))
    if suffix in (".html", ".htm"):
        return extract_text_from_html(path.read_text(encoding="utf-8", errors="replace"))
    return _clean_script_lines(path.read_text(encoding="utf-8", errors="replace"))


def _scene_density_score(scene: dict[str, Any]) -> float:
    """Score scene craft richness: concise dialogue + tight action beats."""
    blocks = scene.get("dialogue_blocks", [])
    action_lines = scene.get("action_lines", [])
    wc = int(scene.get("dialogue_word_count", 0))

    if not action_lines and not blocks:
        return 0.0

    score = 0.0
    if 1 <= len(blocks) <= 6:
        score += 3.0
    elif len(blocks) > 6:
        score += 1.5

    if 4 <= wc <= 42:
        score += 4.0
    elif 43 <= wc <= 90:
        score += 2.0

    if 1 <= len(action_lines) <= 6:
        score += 2.5
    elif len(action_lines) > 6:
        score += 1.0

    # Reward multi-speaker exchange (dramatic friction)
    speakers = {b.get("character", "") for b in blocks if b.get("character")}
    if len(speakers) >= 2:
        score += 2.0

    return score


def select_high_value_scenes(scenes: list[dict[str, Any]], max_scenes: int = 8) -> list[dict[str, Any]]:
    """Deterministically sample masterclass scenes across key narrative arc milestones."""
    if not scenes or max_scenes <= 0:
        return []
    if len(scenes) <= max_scenes:
        out = []
        for idx, sc in enumerate(scenes):
            copy = dict(sc)
            copy["arc_slot"] = _infer_arc_slot(idx, len(scenes))
            out.append(copy)
        return out

    n = len(scenes)
    # Narrative anchor ratios matching Opening Hook, Inciting, Midpoint, Dark Night, Climax
    anchors = [
        ("opening_hook", 0.03),
        ("inciting_incident", 0.15),
        ("rising_turn", 0.32),
        ("midpoint", 0.50),
        ("dark_night", 0.75),
        ("climax", 0.89),
    ]

    picked_indices: dict[int, str] = {}
    for slot_name, ratio in anchors:
        if len(picked_indices) >= max_scenes:
            break
        center = min(n - 1, max(0, int(round((n - 1) * ratio))))
        window = range(max(0, center - 2), min(n, center + 3))
        best_idx = max(
            (i for i in window if i not in picked_indices),
            key=lambda i: _scene_density_score(scenes[i]),
            default=None,
        )
        if best_idx is not None:
            picked_indices[best_idx] = slot_name

    # Fill remaining budget with highest visual/subtext-density compact scenes
    if len(picked_indices) < max_scenes:
        remaining = [i for i in range(n) if i not in picked_indices]
        remaining.sort(key=lambda i: _scene_density_score(scenes[i]), reverse=True)
        for i in remaining[: max_scenes - len(picked_indices)]:
            picked_indices[i] = _infer_arc_slot(i, n)

    selected: list[dict[str, Any]] = []
    for i in sorted(picked_indices):
        copy = dict(scenes[i])
        copy["arc_slot"] = picked_indices[i]
        selected.append(copy)
    return selected


def _infer_arc_slot(idx: int, total: int) -> str:
    if total <= 1:
        return "opening_hook"
    ratio = idx / max(1, total - 1)
    if ratio <= 0.10:
        return "opening_hook"
    if ratio <= 0.24:
        return "inciting_incident"
    if ratio <= 0.44:
        return "rising_action"
    if ratio <= 0.58:
        return "midpoint"
    if ratio <= 0.80:
        return "dark_night"
    if ratio <= 0.94:
        return "climax"
    return "denouement"


def extract_and_select_scenes(source: str | Path, max_scenes: int = 8) -> tuple[int, list[dict[str, Any]]]:
    """Extract script text, split at slugline boundaries, and select high-value scenes."""
    raw_text = extract_script_text(source)
    all_scenes = split_script_into_scenes(raw_text)
    selected = select_high_value_scenes(all_scenes, max_scenes=max_scenes)
    return len(all_scenes), selected
