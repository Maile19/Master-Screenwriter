"""Screenplay parsing, slugline normalization, and acoustic dialogue metrics."""

from __future__ import annotations

import re
from typing import Any

# Canonical time-of-day tokens recognized in sluglines
_TIME_OF_DAY_KEYWORDS = {
    "DAY", "NIGHT", "DAWN", "DUSK", "TWILIGHT", "SUNRISE", "SUNSET",
    "MORNING", "AFTERNOON", "EVENING", "MIDNIGHT", "NOON", "LATER",
    "CONTINUOUS", "SAME", "SAME TIME", "MOMENTS LATER", "FLASHBACK",
    "PRESENT", "GOLDEN HOUR", "MAGIC HOUR", "BLUE HOUR", "LATE NIGHT",
    "EARLY MORNING", "NEXT DAY", "RAINY NIGHT", "STORMY NIGHT",
    "OVERCAST DAY", "FOGGY DAWN", "PRE-DAWN", "PREDAWN", "DREAM",
    "ESTABLISHING", "INTERCUT",
}

_TIME_WORD_RE = re.compile(
    r"\b(?:DAY|NIGHT|DAWN|DUSK|TWILIGHT|SUNRISE|SUNSET|MORNING|AFTERNOON|"
    r"EVENING|MIDNIGHT|NOON|LATER|CONTINUOUS|MOMENTS|FLASHBACK|HOUR|"
    r"SAME\s+TIME|PRESENT|DREAM|ECLIPSE|STORMY|RAINY|OVERCAST)\b",
    re.IGNORECASE,
)

_SLUG_PREFIX_RE = re.compile(
    r"^\s*(?P<prefix>(?:INT\.?\s*/\s*EXT\.?|EXT\.?\s*/\s*INT\.?|I\s*/\s*E\.?|INT\.?|EXT\.?))(?=\s|$)(?P<rest>.*)$",
    re.IGNORECASE,
)

# Strict line-level scene heading detector for splitting scripts cleanly
_SCENE_HEADER_LINE_RE = re.compile(
    r"^\s*(?:\.(?=[A-Za-z])|(?:INT\.?\s*/\s*EXT\.?|EXT\.?\s*/\s*INT\.?|I\s*/\s*E\.?|INT\.|EXT\.)\s+)",
    re.IGNORECASE,
)
_LEADING_PROD_NUM_RE = re.compile(
    r"^\s*(?P<num>(?:[A-Z]?\d+[A-Z]{0,2}|\d+[A-Z]{1,2}))\.?\s+(?=\.?(?:INT\.?\s*/\s*EXT\.?|EXT\.?\s*/\s*INT\.?|I\s*/\s*E\.?|INT\.|EXT\.|INTERIOR|EXTERIOR)(?=\s|$))",
    re.IGNORECASE,
)
_DUP_TRAILING_PROD_NUM_RE = re.compile(
    r"\s*(?P<num>[A-Z]{0,2}\d+[A-Z]{0,2})\s+(?P=num)\.?\s*$",
    re.IGNORECASE,
)
_TRAILING_PROD_NUM_RE = re.compile(r"(?P<sep>\s+)(?P<num>(?:[A-Z]?\d+[A-Z]{0,2}|\d+[A-Z]{1,2}))\.?\s*$", re.IGNORECASE)

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)
_CHARACTER_CUE_RE = re.compile(r"^[A-Z0-9][A-Z0-9 .'\-]{0,38}(?:\s*\((?:V\.O\.|O\.S\.|CONT'D|CONT’D|PRE-LAP|FILTERED|SUBTITLED)\))?$")


def _canonicalize_prefix(prefix: str) -> str:
    compact = re.sub(r"\s+", "", prefix.upper())
    if compact.startswith("INT") and "EXT" in compact:
        return "EXT./INT." if compact.startswith("EXT") else "INT./EXT."
    if compact in ("I/E", "I/E."):
        return "I/E"
    if compact.startswith("INT"):
        return "INT."
    if compact.startswith("EXT"):
        return "EXT."
    return compact


def _looks_like_time_of_day(segment: str) -> bool:
    upper = re.sub(r"\s+", " ", segment.strip().upper())
    if not upper:
        return False
    if upper in _TIME_OF_DAY_KEYWORDS:
        return True
    return bool(_TIME_WORD_RE.search(upper))


def strip_production_scene_numbers(raw: str) -> str:
    """Strip optional leading/trailing production shooting-script scene numbers (e.g. `14`, `A12.`, `DAWN1 1`, `ROOMA21 A21`)."""
    cleaned = re.sub(r"\s+", " ", (raw or "").strip())
    raw_stripped = (raw or "").strip()
    lead_num = ""
    m_lead = _LEADING_PROD_NUM_RE.match(raw_stripped)
    if m_lead:
        lead_num = m_lead.group("num").upper()
        cleaned = _LEADING_PROD_NUM_RE.sub("", raw_stripped, count=1).strip()

    # Strip pypdf-glued or space-separated duplicated trailing production numbers (e.g. `DAWN1 1`, `DAYAA17 AA17`, `ROAD 13 13`)
    if _DUP_TRAILING_PROD_NUM_RE.search(cleaned):
        cleaned = _DUP_TRAILING_PROD_NUM_RE.sub("", cleaned, count=1).strip()

    m_trail = _TRAILING_PROD_NUM_RE.search(cleaned)
    if m_trail:
        trail_num = m_trail.group("num").upper()
        prefix = cleaned[: m_trail.start()]
        sep = m_trail.group("sep")
        # Strip trailing number when it matches leading scene number, has 2+ spacing,
        # contains alphanumeric production suffix (A12/104B), or follows a dash-separated time-of-day.
        has_dash_tod = " - " in prefix and _looks_like_time_of_day(prefix.rsplit(" - ", 1)[-1])
        is_alpha_num = any(c.isalpha() for c in trail_num)
        if (lead_num and trail_num == lead_num) or len(sep) >= 2 or has_dash_tod or is_alpha_num:
            cleaned = prefix.strip()
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_structured_slugline(raw: str) -> dict[str, Any]:
    """Parse a screenplay slugline into canonical structured components.

    Supports ``INT.``, ``EXT.``, ``INT./EXT.``, ``I/E``, slash sub-locations,
    multi-dash sub-locations, missing time-of-day, and numbered shooting-script sluglines.
    """
    cleaned = strip_production_scene_numbers(raw)
    if cleaned.startswith(".") and not cleaned.startswith(".."):
        # Fountain forced scene heading (e.g. ".EXT. CANYON - NIGHT" or ".BUNKER")
        stripped_dot = cleaned[1:].strip()
        if _SLUG_PREFIX_RE.match(stripped_dot):
            cleaned = stripped_dot

    match = _SLUG_PREFIX_RE.match(cleaned)
    if match:
        int_ext = _canonicalize_prefix(match.group("prefix"))
        remainder = match.group("rest").strip()
    else:
        int_ext = ""
        remainder = cleaned

    # Normalize dash variants ("--", " - ", " – ", " — ")
    remainder = re.sub(r"\s*(?:--+|—|–)\s*", " - ", remainder)
    # Also normalize tight hyphen between uppercase tokens when used as separator (e.g. "WASTES-NIGHT")
    if " - " not in remainder and "-" in remainder:
        candidate_parts = [p.strip() for p in remainder.rsplit("-", 1)]
        if len(candidate_parts) == 2 and _looks_like_time_of_day(candidate_parts[1]):
            remainder = f"{candidate_parts[0]} - {candidate_parts[1]}"

    dash_parts = [p.strip().upper() for p in re.split(r"\s+-\s+", remainder) if p.strip()]

    location = ""
    sub_location = ""
    time_of_day = ""

    if len(dash_parts) == 1:
        location = dash_parts[0]
    elif len(dash_parts) == 2:
        if _looks_like_time_of_day(dash_parts[1]):
            location, time_of_day = dash_parts[0], dash_parts[1]
        else:
            location, sub_location = dash_parts[0], dash_parts[1]
    elif len(dash_parts) >= 3:
        if _looks_like_time_of_day(dash_parts[-1]):
            location = dash_parts[0]
            sub_location = " - ".join(dash_parts[1:-1])
            time_of_day = dash_parts[-1]
        else:
            location = dash_parts[0]
            sub_location = " - ".join(dash_parts[1:])

    # Support slash sub-location inside location (e.g. "CASTLE / THRONE ROOM")
    if "/" in location:
        slash_parts = [p.strip() for p in location.split("/", 1) if p.strip()]
        if len(slash_parts) == 2:
            location = slash_parts[0]
            sub_location = f"{slash_parts[1]} - {sub_location}" if sub_location else slash_parts[1]

    # Build canonical uppercase slugline
    loc_segment = f"{location} / {sub_location}" if (location and sub_location) else (location or sub_location)
    parts: list[str] = []
    if int_ext:
        parts.append(int_ext)
    if loc_segment:
        parts.append(loc_segment)
    base = " ".join(parts).strip()
    normalized = f"{base} - {time_of_day}" if (base and time_of_day) else (base or time_of_day)

    return {
        "raw": raw,
        "int_ext": int_ext,
        "location": location,
        "sub_location": sub_location,
        "time_of_day": time_of_day,
        "normalized": normalized,
        "is_valid": bool(int_ext and location),
    }


def _count_word_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    groups = _VOWEL_GROUP_RE.findall(w)
    count = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ye", "ee")) and count > 1:
        count -= 1
    return max(1, count)


_STAGE_MARKER_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")


def count_dialogue_metrics(text: str) -> dict[str, Any]:
    """Measure spoken dialogue word count, syllables, duration, and tier budget.

    Strips bracketed/parenthetical stage or silence markers (e.g. ``[NON-VERBAL]``,
    ``[SILENT]``, ``(beat)``) before counting spoken words.
    """
    cleaned = _STAGE_MARKER_RE.sub(" ", (text or "")).strip()
    if not cleaned:
        return {
            "word_count": 0,
            "syllable_count": 0,
            "estimated_seconds": 0.0,
            "duration_tier": "5s_max14",
        }

    words = _WORD_RE.findall(cleaned)
    word_count = len(words)
    syllable_count = sum(_count_word_syllables(w) for w in words)
    estimated_seconds = round(word_count / 2.5, 2)

    if word_count <= 14:
        duration_tier = "5s_max14"
    elif word_count <= 28:
        duration_tier = "10s_max28"
    elif word_count <= 42:
        duration_tier = "15s_max42"
    else:
        duration_tier = "over_limit"

    return {
        "word_count": word_count,
        "syllable_count": syllable_count,
        "estimated_seconds": estimated_seconds,
        "duration_tier": duration_tier,
    }


def tier_to_max_words(duration_tier: str | None) -> int | None:
    """Resolve canonical duration tier string into its strict max word ceiling."""
    if not duration_tier:
        return None
    t = duration_tier.strip().lower()
    mapping = {
        "5s": 14,
        "5s_max14": 14,
        "10s": 28,
        "10s_max28": 28,
        "15s": 42,
        "15s_max42": 42,
    }
    return mapping.get(t)


def split_script_into_scenes(raw_text: str) -> list[dict[str, Any]]:
    """Split a .fountain or .txt script into scene dicts at slugline boundaries.

    Never splits mid-dialogue; ignores character cues or title-page metadata.
    """
    lines = (raw_text or "").splitlines()
    scenes: list[dict[str, Any]] = []
    current_lines: list[str] = []
    current_slug: dict[str, Any] | None = None
    in_dialogue_block = False

    for line in lines:
        stripped = line.strip()

        if not stripped:
            in_dialogue_block = False
            if current_slug is not None:
                current_lines.append("")
            continue

        # Treat a line as a new scene heading when NOT mid-dialogue, OR when it is an unambiguous
        # all-uppercase heading (e.g. pypdf output lacking blank lines before `INT. AIRSTREAM - DAYA12 A12`).
        candidate_heading = strip_production_scene_numbers(stripped)
        if _SCENE_HEADER_LINE_RE.match(candidate_heading):
            is_unambiguous_upper_heading = (
                candidate_heading == candidate_heading.upper()
                and any(c.isalpha() for c in candidate_heading)
            )
            if not in_dialogue_block or is_unambiguous_upper_heading:
                parsed = parse_structured_slugline(stripped)
                if parsed["is_valid"] or (not in_dialogue_block and candidate_heading.startswith(".")):
                    if current_slug is not None:
                        scenes.append(_finalize_scene(len(scenes) + 1, current_slug, current_lines))
                    current_slug = parsed
                    current_lines = []
                    in_dialogue_block = False
                    continue

        if current_slug is None:
            # Skip title-page preamble before the first slugline
            continue

        if _CHARACTER_CUE_RE.match(stripped) and any(c.isalpha() for c in stripped):
            in_dialogue_block = True
        elif stripped.startswith("(") and stripped.endswith(")") and in_dialogue_block:
            pass
        elif not in_dialogue_block:
            in_dialogue_block = False

        current_lines.append(line.rstrip())

    if current_slug is not None:
        scenes.append(_finalize_scene(len(scenes) + 1, current_slug, current_lines))

    return scenes


def _finalize_scene(scene_number: int, slug_meta: dict[str, Any], body_lines: list[str]) -> dict[str, Any]:
    action_lines: list[str] = []
    dialogue_blocks: list[dict[str, Any]] = []

    i = 0
    n = len(body_lines)
    while i < n:
        stripped = body_lines[i].strip()
        if not stripped:
            i += 1
            continue

        if _CHARACTER_CUE_RE.match(stripped) and any(c.isalpha() for c in stripped):
            char_name = stripped
            parenthetical = ""
            spoken: list[str] = []
            i += 1
            while i < n and body_lines[i].strip():
                line_s = body_lines[i].strip()
                if line_s.startswith("(") and line_s.endswith(")") and not spoken:
                    parenthetical = line_s
                else:
                    spoken.append(line_s)
                i += 1
            text = " ".join(spoken).strip()
            if text:
                dialogue_blocks.append({
                    "character": char_name,
                    "parenthetical": parenthetical,
                    "text": text,
                    "metrics": count_dialogue_metrics(text),
                })
            continue

        action_lines.append(stripped)
        i += 1

    body = "\n".join(body_lines).strip()
    total_dialogue_words = sum(d["metrics"]["word_count"] for d in dialogue_blocks)
    return {
        "scene_number": scene_number,
        "slugline": slug_meta["normalized"],
        "slugline_meta": slug_meta,
        "body": body,
        "action_lines": action_lines,
        "dialogue_blocks": dialogue_blocks,
        "dialogue_word_count": total_dialogue_words,
    }
