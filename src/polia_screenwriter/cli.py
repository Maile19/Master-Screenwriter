"""CLI entry point `polia-sw-train` for Polya AI Screenwriter Trainer."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Sequence

from polia_screenwriter.config import settings
from polia_screenwriter.curator_agent import ScreenplayCurator
from polia_screenwriter.ingest_agent import RATE_LIMIT_EXIT_CODE, ScreenwriterIngestAgent, read_cooldown_state
from polia_screenwriter.vector_store import ScreenwriterVectorStore


def _cmd_curate(args: argparse.Namespace) -> int:
    curator = ScreenplayCurator()
    summary = curator.curate(verify_urls=not args.no_verify)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_add(args: argparse.Namespace) -> int:
    curator = ScreenplayCurator()
    res = curator.add_manual_source(
        source_uri=args.source,
        style_family=args.style_family,
        title=args.title,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    agent = ScreenwriterIngestAgent()
    res = agent.ingest_pending(limit=args.limit, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    if res.get("rate_limited") and args.exit_on_rate_limit:
        return RATE_LIMIT_EXIT_CODE
    return 0


def _cmd_status(_: argparse.Namespace) -> int:
    store = ScreenwriterVectorStore()
    table_counts = store.get_table_counts()
    job_counts = store.get_job_counts()
    cooldown = read_cooldown_state()
    payload = {
        "db_path": str(store.db_path),
        "kb_tables": table_counts,
        "kb_total_records": sum(table_counts.values()),
        "ingestion_jobs": job_counts,
        "daily_limit": settings.DAILY_LIMIT,
        "cooldown_active": cooldown is not None,
        "cooldown": cooldown,
    }
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="polia-sw-train", description="Polya AI Screenwriter Trainer CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_curate = sub.add_parser("curate", help="Populate sources queue from seeds + inbox/")
    p_curate.add_argument("--no-verify", action="store_true", help="Skip HTTP reachability probe for new URLs")
    p_curate.set_defaults(func=_cmd_curate)

    p_add = sub.add_parser("add", help="Manually queue a screenplay URL or local file")
    p_add.add_argument("source", help="URL or local file path (.pdf/.fountain/.txt/.md)")
    p_add.add_argument("--style-family", default=None, help="photorealistic|stylized_3d|stop_motion|anime_2d or #Style 01..18")
    p_add.add_argument("--title", default=None, help="Optional screenplay title")
    p_add.set_defaults(func=_cmd_add)

    p_ingest = sub.add_parser("ingest", help="Process pending ingestion jobs via 9Router")
    p_ingest.add_argument("--limit", type=int, default=2, help="Max pending jobs to process")
    p_ingest.add_argument("--dry-run", action="store_true", help="Extract and select scenes without calling LLM or writing DB")
    p_ingest.add_argument("--exit-on-rate-limit", action="store_true", help="Return exit code 75 on 429 cooldown")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_status = sub.add_parser("status", help="Show queue counts, KB table counts, daily usage, and cooldown")
    p_status.set_defaults(func=_cmd_status)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
