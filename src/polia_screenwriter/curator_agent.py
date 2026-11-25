"""Automated screenplay curator managing config/sources_queue.txt and ingestion_jobs."""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

from polia_screenwriter.config import settings
from polia_screenwriter.retriever import ScreenwriterRetriever
from polia_screenwriter.vector_store import ScreenwriterVectorStore

logger = logging.getLogger(__name__)

_INBOX_EXTENSIONS = {".pdf", ".fountain", ".txt", ".md", ".srt", ".vtt"}
_PREFIX_BRACKET_RE = re.compile(r"^\[(?P<tag>[^\]]+)\]\s*(?P<rest>.+)$")
_PREFIX_DOUBLE_UNDER_RE = re.compile(r"^(?P<tag>photorealistic|stylized_3d|stop_motion|anime_2d)__(?P<rest>.+)$", re.IGNORECASE)


def _infer_style_and_title_from_filename(path: Path, retriever: ScreenwriterRetriever) -> tuple[str, str, str]:
    stem = path.stem.strip()
    m1 = _PREFIX_BRACKET_RE.match(stem)
    if m1:
        fam, code = retriever.normalize_style(m1.group("tag"))
        title = m1.group("rest").replace("_", " ").strip() or stem
        return fam, (code or ""), title

    m2 = _PREFIX_DOUBLE_UNDER_RE.match(stem)
    if m2:
        fam, code = retriever.normalize_style(m2.group("tag"))
        title = m2.group("rest").replace("_", " ").strip() or stem
        return fam, (code or ""), title

    return "photorealistic", "", stem.replace("_", " ").strip() or path.name


def _check_url_reachable(url: str, timeout: float = 8.0) -> bool:
    """Lightweight reachability check filtering 404s and short IMSDB stub redirects."""
    headers = {"User-Agent": "Mozilla/5.0 PoliaScreenwriter/1.0"}
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
            resp = client.get(url)
            if resp.status_code != 200:
                return False
            if "imsdb.com" in url.lower():
                has_script_block = ("scrtext" in resp.text or "<pre>" in resp.text.lower())
                if not has_script_block or len(resp.text) < 12000:
                    return False
            return len(resp.text.strip()) > 500
    except Exception as exc:
        logger.debug("URL reachability check failed for %s: %s", url, exc)
        return False


class ScreenplayCurator:
    """Curates public screenplay seeds and inbox drops into sources_queue.txt + ingestion_jobs."""

    def __init__(
        self,
        vector_store: ScreenwriterVectorStore | None = None,
        seeds_path: Path | None = None,
        queue_path: Path | None = None,
        inbox_dir: Path | None = None,
    ):
        self.vector_store = vector_store or ScreenwriterVectorStore()
        self.seeds_path = Path(seeds_path or settings.SEEDS_PATH)
        self.queue_path = Path(queue_path or settings.QUEUE_PATH)
        self.inbox_dir = Path(inbox_dir or settings.INBOX_DIR)
        self.retriever = ScreenwriterRetriever(vector_store=self.vector_store)

    def _read_existing_queue_keys(self) -> set[str]:
        keys: set[str] = set()
        if not self.queue_path.exists():
            return keys
        for line in self.queue_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = [p.strip() for p in s.split("|")]
            if len(parts) >= 3:
                keys.add(parts[2])
        return keys

    def _append_to_queue(self, entries: list[tuple[str, str, str]]) -> int:
        if not entries:
            return 0
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        existing_keys = self._read_existing_queue_keys()
        need_header = not self.queue_path.exists() or self.queue_path.stat().st_size == 0

        added = 0
        with open(self.queue_path, "a", encoding="utf-8") as f:
            if need_header:
                f.write("# style_family | title | source_uri\n")
            for fam, title, uri in entries:
                if uri in existing_keys:
                    continue
                safe_title = title.replace("|", "-").replace("\n", " ").strip()
                f.write(f"{fam} | {safe_title} | {uri}\n")
                existing_keys.add(uri)
                added += 1
        return added

    def add_manual_source(
        self,
        source_uri: str,
        style_family: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Queue a manual URL or local file path cleanly with deduplication."""
        raw = source_uri.strip()
        is_url = raw.startswith("http://") or raw.startswith("https://")
        if is_url:
            source_key = raw
            source_type = "url"
            fam, code = self.retriever.normalize_style(style_family or "photorealistic")
            resolved_title = (title or raw.rsplit("/", 1)[-1].replace(".html", "").replace("-", " ")).strip()
        else:
            p = Path(raw).expanduser().resolve()
            if not p.exists() or not p.is_file():
                raise FileNotFoundError(f"Script file not found: {p}")
            source_key = str(p)
            source_type = "inbox_file"
            inferred_fam, inferred_code, inferred_title = _infer_style_and_title_from_filename(p, self.retriever)
            fam, code = self.retriever.normalize_style(style_family or inferred_code or inferred_fam)
            resolved_title = (title or inferred_title).strip()

        inserted = self.vector_store.enqueue_job(
            source_key=source_key,
            source_type=source_type,
            title=resolved_title,
            style_family=fam,
            style_code=code or "",
        )
        self._append_to_queue([(fam, resolved_title, source_key)])
        return {
            "source_key": source_key,
            "source_type": source_type,
            "title": resolved_title,
            "style_family": fam,
            "style_code": code or "",
            "newly_queued": inserted,
        }

    def curate(self, verify_urls: bool = True) -> dict[str, Any]:
        """Scan curator_seeds.json + inbox/, verify new URLs, and sync to queue & DB."""
        added_seeds = 0
        skipped_unreachable = 0
        added_inbox = 0
        new_queue_entries: list[tuple[str, str, str]] = []

        # 1. Scan curator_seeds.json
        if self.seeds_path.exists():
            raw_seeds = json.loads(self.seeds_path.read_text(encoding="utf-8")).get("seeds", [])
            unseen_seeds: list[dict[str, Any]] = []
            for seed in raw_seeds:
                url = str(seed.get("url", "")).strip()
                if not url:
                    continue
                if self.vector_store.get_job(url) is not None:
                    continue
                unseen_seeds.append(seed)

            if unseen_seeds:
                reachable_map: dict[str, bool] = {}
                if verify_urls:
                    with ThreadPoolExecutor(max_workers=8) as pool:
                        fut_map = {pool.submit(_check_url_reachable, s["url"]): s["url"] for s in unseen_seeds}
                        for fut in as_completed(fut_map):
                            u = fut_map[fut]
                            try:
                                reachable_map[u] = bool(fut.result())
                            except Exception:
                                reachable_map[u] = False
                else:
                    reachable_map = {s["url"]: True for s in unseen_seeds}

                for seed in unseen_seeds:
                    url = str(seed["url"]).strip()
                    title = str(seed.get("title", url)).strip()
                    fam, _ = self.retriever.normalize_style(seed.get("style_family", "photorealistic"))
                    if not reachable_map.get(url, False):
                        skipped_unreachable += 1
                        logger.warning("Skipping unreachable/stub seed URL: %s", url)
                        continue
                    if self.vector_store.enqueue_job(
                        source_key=url,
                        source_type="url",
                        title=title,
                        style_family=fam,
                    ):
                        added_seeds += 1
                        new_queue_entries.append((fam, title, url))

        # 2. Scan inbox/
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(self.inbox_dir.iterdir()):
            if not path.is_file() or path.name.startswith("."):
                continue
            if path.suffix.lower() not in _INBOX_EXTENSIONS:
                continue
            abs_key = str(path.resolve())
            if self.vector_store.get_job(abs_key) is not None:
                continue
            fam, code, title = _infer_style_and_title_from_filename(path, self.retriever)
            if self.vector_store.enqueue_job(
                source_key=abs_key,
                source_type="inbox_file",
                title=title,
                style_family=fam,
                style_code=code,
            ):
                added_inbox += 1
                new_queue_entries.append((fam, title, abs_key))

        # 3. Also sync any manual lines sitting in sources_queue.txt not yet in DB
        if self.queue_path.exists():
            for line in self.queue_path.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = [p.strip() for p in s.split("|")]
                if len(parts) < 3:
                    continue
                raw_fam, title, uri = parts[0], parts[1], parts[2]
                if self.vector_store.get_job(uri) is None:
                    fam, _ = self.retriever.normalize_style(raw_fam)
                    src_type = "url" if uri.startswith(("http://", "https://")) else "inbox_file"
                    self.vector_store.enqueue_job(uri, src_type, title, fam)

        self._append_to_queue(new_queue_entries)
        return {
            "added_seeds": added_seeds,
            "skipped_unreachable": skipped_unreachable,
            "added_inbox": added_inbox,
            "job_counts": self.vector_store.get_job_counts(),
        }
