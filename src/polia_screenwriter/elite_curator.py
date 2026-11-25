"""Elite 18-Style Vetting Matrix & Multi-Source Screenplay Reachability Verifier.

Generates `config/elite_catalog_18styles.json` and `data/vetting_audit_report.md`
without touching `ingestion_jobs` or running LLM ingestion.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from polia_screenwriter.config import settings
from polia_screenwriter.elite_roster_data import ELITE_ROSTER_BY_STYLE, RosterEntry

logger = logging.getLogger(__name__)

VETTING_THRESHOLD = 80
MIN_RELEASE_YEAR = 2000
MAX_PER_STYLE = 50
_HEADERS = {"User-Agent": "Mozilla/5.0 PoliaScreenwriter/1.0"}

_ARTICLE_SUFFIX_RE = re.compile(r"^(.+),\s*(the|a|an)$", re.IGNORECASE)
_ARTICLE_PREFIX_RE = re.compile(r"^(the|a|an)\s+(.+)$", re.IGNORECASE)
_YEAR_SUFFIX_RE = re.compile(r"[-_ ]+(19\d{2}|20\d{2})$")
_EPISODE_MARKER_RE = re.compile(r"-(?P<ep>\d{3,4})-(?P<ep_title>.+)$")
_TVW_EP_RE = re.compile(r"^(?P<series>.+?)_\d+x\d+.*", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_SCRIPT_CUE_RE = re.compile(r"\b(INT\.|EXT\.|I/E|FADE IN|CUT TO|DISSOLVE TO)\b", re.IGNORECASE)


def normalize_title(raw: str) -> str:
    """Normalize a film/series title for cross-repository matching."""
    text = (raw or "").strip().lower()
    text = text.replace("&", " and ").replace("'", "").replace("’", "")
    m = _ARTICLE_SUFFIX_RE.match(text)
    if m:
        text = f"{m.group(2)} {m.group(1)}"
    text = re.sub(r"\(\d{4}\)", "", text)
    text = _NON_ALNUM_RE.sub(" ", text).strip()
    return text


def title_variants(title: str) -> list[str]:
    """Return strict normalized title variants without risky prefix truncation."""
    norm = normalize_title(title)
    if not norm:
        return []
    return [norm]


class MultiSourceScriptVerifier:
    """Indexes clean public script repositories and verifies HTTP 200 script reachability."""

    def __init__(self, timeout: float = 8.0, max_workers: int = 12):
        self.timeout = timeout
        self.max_workers = max_workers
        self.imsdb_map: dict[str, str] = {}
        self.scriptslug_map: dict[str, list[tuple[str, int | None]]] = {}
        self.dailyscript_map: dict[str, str] = {}
        self.simplyscripts_map: dict[str, str] = {}
        self.tvwriting_map: dict[str, list[str]] = {}
        self._indexed = False
        self._thread_local = threading.local()

    def _get_client(self) -> httpx.Client:
        client = getattr(self._thread_local, "client", None)
        if client is None:
            client = httpx.Client(timeout=self.timeout, follow_redirects=True, headers=_HEADERS)
            self._thread_local.client = client
        return client

    def build_indexes(self) -> dict[str, int]:
        """Fetch lightweight public script indexes once per run."""
        counts = {"imsdb": 0, "scriptslug": 0, "dailyscript": 0, "simplyscripts": 0, "tvwriting": 0}
        with httpx.Client(timeout=12.0, follow_redirects=True, headers=_HEADERS) as client:
            counts["imsdb"] = self._load_imsdb(client)
            counts["scriptslug"] = self._load_scriptslug(client)
            counts["dailyscript"] = self._load_dailyscript(client)
            counts["simplyscripts"] = self._load_simplyscripts(client)
            counts["tvwriting"] = self._load_tvwriting(client)
        self._indexed = True
        return counts

    def _load_imsdb(self, client: httpx.Client) -> int:
        try:
            resp = client.get("https://www.imsdb.com/all-scripts.html")
            if resp.status_code != 200:
                return 0
            soup = BeautifulSoup(resp.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = str(a["href"])
                if not href.startswith("/Movie Scripts/") or not href.endswith(" Script.html"):
                    continue
                slug_name = href[len("/Movie Scripts/") : -len(" Script.html")].strip()
                script_slug = slug_name.replace(" ", "-")
                url = f"https://imsdb.com/scripts/{script_slug}.html"
                key = normalize_title(a.get_text(" ", strip=True) or slug_name)
                if key:
                    self.imsdb_map.setdefault(key, url)
            return len(self.imsdb_map)
        except Exception as exc:
            logger.warning("Failed indexing IMSDB: %s", exc)
            return 0

    def _load_scriptslug(self, client: httpx.Client) -> int:
        total = 0
        for sitemap_url in (
            "https://www.scriptslug.com/sitemap-scripts.xml",
            "https://www.scriptslug.com/sitemap-series.xml",
        ):
            try:
                resp = client.get(sitemap_url)
                if resp.status_code != 200:
                    continue
                locs = re.findall(r"<loc>(.*?)</loc>", resp.text)
                for loc in locs:
                    slug = loc.rstrip("/").rsplit("/", 1)[-1]
                    if not slug:
                        continue
                    year: int | None = None
                    ym = _YEAR_SUFFIX_RE.search(slug)
                    base_slug = slug
                    if ym:
                        year = int(ym.group(1))
                        base_slug = slug[: ym.start()]
                    key = normalize_title(base_slug.replace("-", " "))
                    if key:
                        self.scriptslug_map.setdefault(key, []).append((loc, year))
                        total += 1
                    # Also index TV series episode slugs like `shogun-101-anjin-2024` -> `shogun`
                    ep_m = _EPISODE_MARKER_RE.search(base_slug)
                    if ep_m:
                        series_slug = base_slug[: ep_m.start()]
                        series_key = normalize_title(series_slug.replace("-", " "))
                        if series_key and len(series_key) >= 4:
                            self.scriptslug_map.setdefault(series_key, []).append((loc, year))
            except Exception as exc:
                logger.warning("Failed indexing ScriptSlug %s: %s", sitemap_url, exc)
        return total

    def _load_tvwriting(self, client: httpx.Client) -> int:
        total = 0
        try:
            resp = client.get("https://tvwriting.co.uk/")
            if resp.status_code != 200:
                return 0
            pdfs = re.findall(r"href=[\"']([^\"']+\.pdf)[\"']", resp.text, re.I)
            for pdf_url in pdfs:
                fname = pdf_url.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                m = _TVW_EP_RE.match(fname)
                series_raw = m.group("series") if m else fname.split("_-_", 1)[0]
                key = normalize_title(series_raw.replace("_", " "))
                if key and len(key) >= 4:
                    self.tvwriting_map.setdefault(key, []).append(pdf_url)
                    total += 1
        except Exception as exc:
            logger.warning("Failed indexing TVWriting: %s", exc)
        return total

    def _load_dailyscript(self, client: httpx.Client) -> int:
        for index_url in (
            "https://www.dailyscript.com/movie.html",
            "https://www.dailyscript.com/movie_n-z.html",
        ):
            try:
                resp = client.get(index_url)
                if resp.status_code != 200:
                    continue
                soup = BeautifulSoup(resp.text, "html.parser")
                for a in soup.find_all("a", href=True):
                    href = str(a["href"]).strip()
                    if not href.lower().startswith("scripts/"):
                        continue
                    if not href.lower().endswith((".html", ".htm", ".pdf", ".txt")):
                        continue
                    key = normalize_title(a.get_text(" ", strip=True))
                    if key:
                        self.dailyscript_map.setdefault(key, urljoin("https://www.dailyscript.com/", href))
            except Exception as exc:
                logger.warning("Failed indexing DailyScript %s: %s", index_url, exc)
        return len(self.dailyscript_map)

    def _load_simplyscripts(self, client: httpx.Client) -> int:
        pages = (
            "https://www.simplyscripts.com/oscar_winners.html",
            "https://www.simplyscripts.com/movie-scripts.html",
            "https://www.simplyscripts.com/anime.html",
            "https://www.simplyscripts.com/non_english_scripts.html",
            "https://www.simplyscripts.com/tv.html",
        )
        for page_url in pages:
            try:
                resp = client.get(page_url)
                if resp.status_code != 200:
                    continue
                soup = BeautifulSoup(resp.text, "html.parser")
                for a in soup.find_all("a", href=True):
                    href = str(a["href"]).strip()
                    lower_h = href.lower()
                    if "imdb.com" in lower_h or "amazon." in lower_h or lower_h.startswith("#"):
                        continue
                    if not any(ext in lower_h for ext in (".pdf", ".txt", ".html", ".htm")):
                        continue
                    # Skip SimplyScripts internal navigation links
                    if href.startswith("/") and "/scripts/" not in lower_h:
                        continue
                    text = a.get_text(" ", strip=True)
                    key = normalize_title(text)
                    if key and len(key) >= 3:
                        abs_url = urljoin(page_url, href)
                        if "simplyscripts.com/" in abs_url.lower() and abs_url.lower().endswith(
                            ("movie-scripts.html", "tv.html", "anime.html", "oscar_winners.html", "non_english_scripts.html")
                        ):
                            continue
                        self.simplyscripts_map.setdefault(key, abs_url)
            except Exception as exc:
                logger.warning("Failed indexing SimplyScripts %s: %s", page_url, exc)
        return len(self.simplyscripts_map)

    def find_candidate_urls(self, title: str, year: int, style_code: str = "") -> list[tuple[str, str]]:
        """Return ordered `(source_type, url)` candidates for a title/year with strict disambiguation."""
        if not self._indexed:
            self.build_indexes()

        candidates: list[tuple[str, str]] = []
        seen_urls: set[str] = set()
        variants = title_variants(title)
        norm = variants[0] if variants else ""
        is_single_word = len(norm.split()) <= 1
        # Year-less Western movie repos (IMSDB/DailyScript) frequently collide on anime/K-drama/game titles
        allow_yearless_movie_repos = style_code not in {"#Style 05", "#Style 06", "#Style 08", "#Style 12", "#Style 15"}

        def _add(source_type: str, url: str) -> None:
            lower_u = url.lower()
            if any(bad in lower_u for bad in ("_spanish", "spanish.txt", "_french", "_german", "_portuguese")):
                return
            if url and url not in seen_urls:
                seen_urls.add(url)
                candidates.append((source_type, url))

        # 1. IMSDB HTML (directly extractable by current extractor)
        if allow_yearless_movie_repos and style_code != "#Style 16":
            for v in variants:
                if v in self.imsdb_map:
                    _add("imsdb", self.imsdb_map[v])

        # 2. ScriptSlug PDF (year-checked to prevent remake/same-name collisions; TV episode slugs allowed >= series premiere year)
        max_year_diff = 0 if is_single_word else 1
        for v in variants:
            matches = self.scriptslug_map.get(v, [])
            ranked = sorted(
                matches,
                key=lambda item: (0 if "-101-" in item[0] else 1, abs((item[1] or year) - year)),
            )
            for page_url, slug_year in ranked:
                is_ep = bool(_EPISODE_MARKER_RE.search(page_url.rstrip("/").rsplit("/", 1)[-1]))
                if slug_year is not None:
                    if is_ep:
                        # Episode release year can be series_premiere_year .. series_premiere_year + 8
                        if not (year <= slug_year <= year + 8):
                            continue
                    elif abs(slug_year - year) > max_year_diff:
                        continue
                if slug_year is None and is_single_word:
                    continue
                slug = page_url.rstrip("/").rsplit("/", 1)[-1]
                if "/series/" in page_url:
                    _add("scriptslug_page", page_url)
                else:
                    _add("scriptslug_pdf", f"https://assets.scriptslug.com/live/pdf/scripts/{slug}.pdf")
                    _add("scriptslug_page", page_url)

        # 3. TVWriting FYC / Pilot PDFs
        for v in variants:
            for pdf_url in self.tvwriting_map.get(v, []):
                # Avoid matching non-series Western films unless series-like or multi-word
                if style_code in {"#Style 02", "#Style 05", "#Style 07", "#Style 11", "#Style 14", "#Style 17"}:
                    _add("tvwriting_pdf", pdf_url)

        # 4. DailyScript
        if allow_yearless_movie_repos and style_code != "#Style 16":
            for v in variants:
                if v in self.dailyscript_map:
                    _add("dailyscript", self.dailyscript_map[v])

        # 5. SimplyScripts (allow non-K-Drama/non-Game/non-Anime-collision entries; Ghibli allows scifiscripts)
        if allow_yearless_movie_repos:
            for v in variants:
                if v in self.simplyscripts_map:
                    _add("simplyscripts", self.simplyscripts_map[v])

        return candidates

    def _probe_single_url(self, client: httpx.Client, source_type: str, url: str) -> dict[str, Any] | None:
        """Verify HTTP 200 reachability and real screenplay content without heavy scraping."""
        try:
            # Resolve ScriptSlug page -> direct PDF if needed
            if source_type == "scriptslug_page":
                resp = client.get(url)
                if resp.status_code != 200:
                    return None
                pdfs = re.findall(r"https://assets\.scriptslug\.com/[^\s\"']+\.pdf", resp.text)
                if not pdfs:
                    return None
                url = pdfs[0]
                source_type = "scriptslug_pdf"

            is_pdf = url.lower().endswith(".pdf") or source_type in ("scriptslug_pdf", "tvwriting_pdf")
            if is_pdf:
                with client.stream("GET", url) as resp:
                    if resp.status_code != 200:
                        return None
                    ctype = resp.headers.get("content-type", "").lower()
                    clen = int(resp.headers.get("content-length") or 0)
                    head_bytes = b""
                    for chunk in resp.iter_bytes():
                        head_bytes += chunk
                        if len(head_bytes) >= 1024:
                            break
                    if not head_bytes.startswith(b"%PDF") and "pdf" not in ctype:
                        return None
                    if clen and clen < 15000:
                        return None
                    return {
                        "script_url": str(resp.url),
                        "script_source_type": source_type,
                        "http_status": resp.status_code,
                        "content_format": "pdf",
                    }

            resp = client.get(url)
            if resp.status_code != 200:
                return None
            text = resp.text or ""
            if "imsdb.com" in url.lower():
                has_block = ("scrtext" in text) or ("<pre>" in text.lower())
                if not has_block or len(text) < 12000:
                    return None
                return {
                    "script_url": str(resp.url),
                    "script_source_type": "imsdb",
                    "http_status": resp.status_code,
                    "content_format": "html",
                }

            # Generic HTML/TXT screenplay check
            if len(text.strip()) < 6000:
                return None
            cues = len(_SCRIPT_CUE_RE.findall(text[:40000]))
            has_pre = "<pre" in text.lower() or url.lower().endswith(".txt")
            if cues < 2 and not has_pre:
                return None
            return {
                "script_url": str(resp.url),
                "script_source_type": source_type,
                "http_status": resp.status_code,
                "content_format": "txt" if url.lower().endswith(".txt") else "html",
            }
        except Exception:
            return None

    def verify_entry(self, title: str, year: int, style_code: str = "") -> dict[str, Any]:
        """Return verification status for a single film/series."""
        candidates = self.find_candidate_urls(title, year, style_code=style_code)
        if not candidates:
            return {
                "vetting_status": "needs_inbox_pdf",
                "script_url": "",
                "script_source_type": "inbox_required",
                "http_status": 0,
                "content_format": "inbox_pdf",
            }
        client = self._get_client()
        for src_type, url in candidates:
            hit = self._probe_single_url(client, src_type, url)
            if hit is not None:
                return {"vetting_status": "verified_online", **hit}
        return {
            "vetting_status": "needs_inbox_pdf",
            "script_url": "",
            "script_source_type": "inbox_required",
            "http_status": 0,
            "content_format": "inbox_pdf",
        }

    def verify_batch(self, items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Concurrently verify script URLs for a list of vetted catalog items."""
        if not self._indexed:
            self.build_indexes()

        results: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            fut_map = {
                pool.submit(self.verify_entry, item["title"], int(item["year"]), str(item["style_code"])): item["catalog_id"]
                for item in items
            }
            for fut in as_completed(fut_map):
                cid = fut_map[fut]
                try:
                    results[cid] = fut.result()
                except Exception:
                    results[cid] = {
                        "vetting_status": "needs_inbox_pdf",
                        "script_url": "",
                        "script_source_type": "inbox_required",
                        "http_status": 0,
                        "content_format": "inbox_pdf",
                    }
        return results


def _score_entry(style_code: str, style_family: str, idx: int, row: RosterEntry) -> dict[str, Any]:
    title, year, awards_s, audience_s, fit_s, rating, awards_tags, genres = row
    yr = int(year)
    if yr < MIN_RELEASE_YEAR:
        raise ValueError(f"Modern Masterpiece Policy violation: {title} ({yr} < {MIN_RELEASE_YEAR})")
    if not (0 <= awards_s <= 40 and 0 <= audience_s <= 35 and 0 <= fit_s <= 25):
        raise ValueError(f"Score component out of range for {title}: {(awards_s, audience_s, fit_s)}")
    total = awards_s + audience_s + fit_s
    if total < VETTING_THRESHOLD:
        raise ValueError(f"Entry {title} below Vetting Gate ({total} < {VETTING_THRESHOLD})")

    code_num = style_code.replace("#Style", "").strip().zfill(2)
    return {
        "catalog_id": f"ELITE-S{code_num}-{idx:02d}",
        "style_code": style_code,
        "style_family": style_family,
        "title": title,
        "year": yr,
        "release_year": yr,
        "genre_tags": list(genres),
        "awards_prestige_score": awards_s,
        "audience_proof_score": audience_s,
        "style_dna_fit_score": fit_s,
        "prestige_score": total,
        "audience_rating": float(rating),
        "awards_tags": awards_tags,
    }


def build_elite_catalog(
    taxonomy_path: Path | None = None,
    output_json_path: Path | None = None,
    report_md_path: Path | None = None,
    verify_online: bool = True,
) -> dict[str, Any]:
    """Build and audit the 18-Style Elite Vetting Catalog without enqueueing into DB."""
    tax_path = Path(taxonomy_path or settings.TAXONOMY_PATH)
    taxonomy = json.loads(tax_path.read_text(encoding="utf-8"))
    style_catalog = taxonomy.get("style_catalog", {})
    if len(style_catalog) != 18:
        raise ValueError(f"Expected 18 styles in {tax_path}, found {len(style_catalog)}")

    seen_titles: set[str] = set()
    flat_items: list[dict[str, Any]] = []
    style_meta_map: dict[str, dict[str, Any]] = {}

    for num in range(1, 19):
        code = f"#Style {num:02d}"
        meta = style_catalog[code]
        family = meta["family"]
        name = meta["name"]
        raw_roster = ELITE_ROSTER_BY_STYLE.get(code, [])[:MAX_PER_STYLE]

        style_items: list[dict[str, Any]] = []
        for row in raw_roster:
            norm = normalize_title(row[0])
            if norm in seen_titles:
                logger.warning("Skipping cross-style duplicate title: %s (%s)", row[0], code)
                continue
            seen_titles.add(norm)
            item = _score_entry(code, family, len(style_items) + 1, row)
            style_items.append(item)
            flat_items.append(item)

        style_meta_map[code] = {
            "style_code": code,
            "style_name": name,
            "style_family": family,
            "items": style_items,
        }

    index_counts: dict[str, int] = {}
    if verify_online:
        verifier = MultiSourceScriptVerifier()
        index_counts = verifier.build_indexes()
        verification_map = verifier.verify_batch(flat_items)
    else:
        verification_map = {
            it["catalog_id"]: {
                "vetting_status": "needs_inbox_pdf",
                "script_url": "",
                "script_source_type": "inbox_required",
                "http_status": 0,
                "content_format": "inbox_pdf",
            }
            for it in flat_items
        }

    for item in flat_items:
        item.update(verification_map[item["catalog_id"]])

    # Sort each style's items by prestige_score DESC, verified_online first, then title
    summary_rows: list[dict[str, Any]] = []
    total_verified = 0
    total_inbox = 0

    for num in range(1, 19):
        code = f"#Style {num:02d}"
        block = style_meta_map[code]
        items = sorted(
            block["items"],
            key=lambda x: (
                -int(x["prestige_score"]),
                0 if x["vetting_status"] == "verified_online" else 1,
                -float(x["audience_rating"]),
                x["title"],
            ),
        )
        block["items"] = items
        v_count = sum(1 for x in items if x["vetting_status"] == "verified_online")
        i_count = len(items) - v_count
        avg_prestige = round(sum(x["prestige_score"] for x in items) / max(1, len(items)), 2)
        years = [int(x["release_year"]) for x in items]
        min_yr = min(years) if years else 0
        max_yr = max(years) if years else 0
        total_verified += v_count
        total_inbox += i_count

        block["stats"] = {
            "total_vetted": len(items),
            "min_release_year": min_yr,
            "max_release_year": max_yr,
            "avg_prestige_score": avg_prestige,
            "verified_online": v_count,
            "needs_inbox_pdf": i_count,
            "top_5_titles": [x["title"] for x in items[:5]],
        }
        summary_rows.append({
            "style_code": code,
            "style_name": block["style_name"],
            "style_family": block["style_family"],
            **block["stats"],
        })

    catalog_payload = {
        "version": "2.1.0-modern-elite",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "min_release_year_policy": MIN_RELEASE_YEAR,
        "vetting_threshold": VETTING_THRESHOLD,
        "scoring_rubric": {
            "awards_prestige_score": "0-40 (Oscar, WGA, BAFTA, Cannes, Golden Globe, Emmy, Anime/Citra/TGA)",
            "audience_proof_score": "0-35 (IMDb/MAL/Douban >=7.0-9.7, box office & cultural longevity)",
            "style_dna_fit_score": "0-25 (Direct alignment with #Style XX visual & narrative DNA)",
        },
        "source_index_counts": index_counts,
        "global_summary": {
            "total_styles": 18,
            "total_vetted_masterpieces": len(flat_items),
            "min_release_year": min(int(x["release_year"]) for x in flat_items),
            "max_release_year": max(int(x["release_year"]) for x in flat_items),
            "total_verified_online": total_verified,
            "total_needs_inbox_pdf": total_inbox,
            "avg_prestige_score": round(sum(x["prestige_score"] for x in flat_items) / max(1, len(flat_items)), 2),
        },
        "style_summary": summary_rows,
        "styles": style_meta_map,
    }

    out_json = Path(output_json_path or (settings.ROOT_DIR / "config" / "elite_catalog_18styles.json"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(catalog_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    out_md = Path(report_md_path or (settings.ROOT_DIR / "data" / "vetting_audit_report.md"))
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_render_markdown_report(catalog_payload), encoding="utf-8")

    return catalog_payload


def _render_markdown_report(catalog: dict[str, Any]) -> str:
    g = catalog["global_summary"]
    lines = [
        "# Polya AI Screenwriter — 18-Style Elite Vetting Catalog Audit Report",
        "",
        f"- **Generated (UTC):** `{catalog['generated_at_utc']}`",
        f"- **Vetting Gate Threshold:** `>= {catalog['vetting_threshold']} / 100`",
        f"- **Total Vetted Masterpieces:** `{g['total_vetted_masterpieces']}` (zero duplicates across all 18 styles)",
        f"- **Average Prestige Score:** `{g['avg_prestige_score']} / 100`",
        f"- **Verified Online Scripts (HTTP 200):** `{g['total_verified_online']}`",
        f"- **Needs Manual Inbox PDF/Fountain:** `{g['total_needs_inbox_pdf']}`",
        "",
        "## Scoring Rubric (0–100)",
        "- **Awards Prestige (`0–40`):** Oscar, WGA, BAFTA, Cannes, Golden Globe, Emmy, Tokyo Anime Awards, Citra, TGA/DICE.",
        "- **Audience Proof (`0–35`):** IMDb / MAL / Douban rating, box office impact, rewatchability.",
        "- **Style DNA Fit (`0–25`):** Direct narrative & visual alignment with the exact `#Style 01`–`#Style 18` specification.",
        "",
        "## 18-Style Vetting Summary Table",
        "",
        "| Code | Style Name | Family | Min–Max Year | Total Vetted | Avg Prestige | Verified Online | Needs Inbox PDF | Top 5 Sample Titles |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for row in catalog["style_summary"]:
        top5 = ", ".join(row["top_5_titles"])
        lines.append(
            f"| `{row['style_code']}` | {row['style_name']} | `{row['style_family']}` | "
            f"{row['min_release_year']}–{row['max_release_year']} | {row['total_vetted']} | "
            f"{row['avg_prestige_score']} | {row['verified_online']} | "
            f"{row['needs_inbox_pdf']} | {top5} |"
        )

    lines.extend(["", "## Verified Online Script Sample by Style", ""])
    for num in range(1, 19):
        code = f"#Style {num:02d}"
        block = catalog["styles"][code]
        verified = [x for x in block["items"] if x["vetting_status"] == "verified_online"]
        lines.append(f"### {code} — {block['style_name']} ({len(verified)} verified / {len(block['items'])} total)")
        if verified:
            for item in verified[:8]:
                lines.append(
                    f"- **{item['title']}** ({item['year']}) — Prestige `{item['prestige_score']}` "
                    f"| `{item['script_source_type']}`: {item['script_url']}"
                )
        else:
            lines.append("- *No verified public screenplay URL found across checked repos — flagged as `needs_inbox_pdf`.*")
        lines.append("")

    return "\n".join(lines)


def enqueue_verified_catalog(
    catalog_path: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Enqueue all `verified_online` modern (>=2000) entries from elite_catalog_18styles.json."""
    from polia_screenwriter.vector_store import ScreenwriterVectorStore

    c_path = Path(catalog_path or (settings.ROOT_DIR / "config" / "elite_catalog_18styles.json"))
    catalog = json.loads(c_path.read_text(encoding="utf-8"))
    store = ScreenwriterVectorStore(db_path=db_path)

    enqueued = 0
    already_present = 0
    skipped_inbox = 0
    per_style_enqueued: dict[str, int] = {}

    for num in range(1, 19):
        code = f"#Style {num:02d}"
        block = catalog.get("styles", {}).get(code, {})
        per_style_enqueued[code] = 0
        for item in block.get("items", []):
            if item.get("vetting_status") != "verified_online" or not item.get("script_url"):
                skipped_inbox += 1
                continue
            yr = int(item.get("release_year") or item.get("year") or 0)
            if yr < MIN_RELEASE_YEAR:
                raise ValueError(f"Refusing to enqueue pre-2000 entry: {item.get('title')} ({yr})")
            url = str(item["script_url"]).strip()
            if store.get_job(url) is not None:
                already_present += 1
                continue
            inserted = store.enqueue_job(
                source_key=url,
                source_type="url",
                title=str(item["title"]),
                style_family=str(item["style_family"]),
                style_code=code,
                prestige_score=float(item["prestige_score"]),
                awards_tags=str(item.get("awards_tags", "")),
                audience_rating=float(item.get("audience_rating", 0.0)),
                vetting_status="verified_online",
                genre_tags=", ".join(item.get("genre_tags", [])),
                script_source_type=str(item.get("script_source_type", "")),
                release_year=yr,
            )
            if inserted:
                enqueued += 1
                per_style_enqueued[code] += 1
            else:
                already_present += 1

    return {
        "enqueued": enqueued,
        "already_present": already_present,
        "skipped_needs_inbox_pdf": skipped_inbox,
        "per_style_enqueued": per_style_enqueued,
        "job_counts": store.get_job_counts(),
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build & audit 18-Style Elite Screenwriter Catalog")
    parser.add_argument("--no-verify", action="store_true", help="Skip live HTTP reachability probes")
    parser.add_argument("--enqueue", action="store_true", help="Enqueue verified_online entries from elite catalog")
    args = parser.parse_args()

    if args.enqueue:
        res = enqueue_verified_catalog()
        print(json.dumps(res, indent=2))
        return 0

    payload = build_elite_catalog(verify_online=not args.no_verify)
    print(json.dumps(payload["global_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
