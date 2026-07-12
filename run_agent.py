#!/usr/bin/env python3
"""Batch / single-image runner for Doc2MarkdownAgent."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Allow `python run_agent.py` from repo root
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import AgentConfig, Doc2MarkdownAgent
from agent.config import DEFAULT_DATASET_ROOT, DEFAULT_WORK_DIR


def collect_images(dataset_root: Path, subset: str | None) -> list[Path]:
    roots: list[Path]
    if subset == "long":
        roots = [dataset_root / "finix_huge_long_rest_A" / "images"]
    elif subset == "table":
        roots = [dataset_root / "finix_huge_table_rest_A" / "images"]
    else:
        roots = [
            dataset_root / "finix_huge_long_rest_A" / "images",
            dataset_root / "finix_huge_table_rest_A" / "images",
        ]

    images: list[Path] = []
    for r in roots:
        if not r.exists():
            logging.warning("Missing image dir: %s", r)
            continue
        images.extend(sorted(r.glob("*.jpg")))
        images.extend(sorted(r.glob("*.png")))
        images.extend(sorted(r.glob("*.jpeg")))
    return images


def main() -> int:
    parser = argparse.ArgumentParser(description="Doc2Markdown Agent runner")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Single image path (overrides dataset batch mode)",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=str(DEFAULT_DATASET_ROOT),
    )
    parser.add_argument(
        "--subset",
        choices=["all", "long", "table"],
        default="all",
        help="Which A-board subset to process in batch mode",
    )
    parser.add_argument("--limit", type=int, default=0, help="Process only first N images")
    parser.add_argument("--no-layout", action="store_true", help="Skip PP-DocLayout, geometry-only chunking")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only perceive + chunk (no FinixDoc API calls)",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default=str(DEFAULT_WORK_DIR),
    )
    parser.add_argument(
        "--cookie",
        type=str,
        default=None,
        help="FinixDoc Cookie header value (or set FINIXDOC_COOKIE)",
    )
    parser.add_argument(
        "--user-id",
        type=str,
        default=None,
        help="Override with a single FinixDoc userId (default: rotate 5 IDs from config)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="FinixDoc apiKey (or set FINIXDOC_API_KEY)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    cfg = AgentConfig(
        dataset_root=Path(args.dataset_root),
        work_dir=Path(args.work_dir),
    )
    if args.cookie:
        cfg.finixdoc_cookie = args.cookie
    if args.user_id:
        cfg.finixdoc_user_ids = [args.user_id]
    if args.api_key:
        cfg.finixdoc_api_key = args.api_key
    cfg.ensure_dirs()

    agent = Doc2MarkdownAgent(cfg)

    if args.image:
        images = [Path(args.image)]
    else:
        images = collect_images(cfg.dataset_root, None if args.subset == "all" else args.subset)
        if args.limit > 0:
            images = images[: args.limit]

    if not images:
        logging.error("No images found.")
        return 1

    logging.info("Processing %s image(s)", len(images))
    ok, fail = 0, 0
    batch_t0 = time.perf_counter()
    for i, path in enumerate(images, 1):
        logging.info("==== [%s/%s] %s ====", i, len(images), path.name)
        state = agent.run(
            path,
            use_layout=not args.no_layout,
            dry_run=args.dry_run,
        )
        if state.error or not state.final_markdown:
            fail += 1
            logging.error("FAILED %s: %s", path.name, state.error)
        else:
            ok += 1
            out = cfg.work_dir / "markdown" / f"{path.stem}.md"
            logging.info(
                "OK %s -> %s (%s chars, chunks=%s, total=%ss, api_sum=%ss)",
                path.name,
                out,
                len(state.final_markdown),
                len(state.chunks),
                state.timings.get("total", "?"),
                state.timings.get("api_sum", state.timings.get("api_direct", "?")),
            )

    batch_s = time.perf_counter() - batch_t0
    logging.info(
        "Done. success=%s fail=%s batch_total=%.2fs",
        ok,
        fail,
        batch_s,
    )
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
