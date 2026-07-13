#!/usr/bin/env python3
"""Full pipeline stub test — mirrors Doc2MarkdownAgent end-to-end."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.agent import Doc2MarkdownAgent
from agent.config import AgentConfig, PROJECT_ROOT
from agent.state import AgentState

logger = logging.getLogger(__name__)

DEFAULT_IMAGE = (
    PROJECT_ROOT
    / "AFAC 训练数据集"
    / "finixdocbench_huge_table_100"
    / "images"
    / "0e8a501f-458e-46e4-af40-7a740c180d2b.jpg"
)
DEFAULT_STUB_WORK_DIR = PROJECT_ROOT / "output" / "pipeline_stub"

_CHUNK_CTX_RE = re.compile(
    r"第\s*(\d+)/(\d+)\s*块.*?区域类型=(\w+).*?坐标=\((\d+),(\d+)\)-\((\d+),(\d+)\)",
    re.DOTALL,
)


class StubCallLog:
    """Records stub VLM inputs/outputs for assertions."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def recognize(
        self,
        image_path: Path,
        cfg: AgentConfig,
        context: Optional[str] = None,
    ) -> tuple[str, float]:
        t0 = time.perf_counter()
        image_path = Path(image_path)

        chunk_index = 0
        chunk_total = 1
        region_type = "text"
        box = (0, 0, 0, 0)
        if context:
            m = _CHUNK_CTX_RE.search(context)
            if m:
                chunk_index = int(m.group(1)) - 1
                chunk_total = int(m.group(2))
                region_type = m.group(3)
                box = (
                    int(m.group(4)),
                    int(m.group(5)),
                    int(m.group(6)),
                    int(m.group(7)),
                )

        if region_type == "table":
            md = (
                f"## 表格块 {chunk_index + 1}/{chunk_total}\n\n"
                f"| 列A | 列B |\n| --- | --- |\n"
                f"| {box[0]} | {box[1]} |\n| {box[2]} | {box[3]} |\n"
            )
        else:
            md = (
                f"## 文本块 {chunk_index + 1}/{chunk_total}\n\n"
                f"来自 `{image_path.name}` 的打桩识别结果。\n"
            )

        # Simulate chunk-boundary overlap so merge/dedup is exercised.
        if chunk_index > 0:
            md = f"重复衔接行 chunk-{chunk_index - 1}\n\n" + md

        elapsed = time.perf_counter() - t0
        self.calls.append(
            {
                "image": str(image_path),
                "image_name": image_path.name,
                "context": context,
                "chunk_index": chunk_index,
                "chunk_total": chunk_total,
                "region_type": region_type,
                "box": list(box),
                "response_chars": len(md),
                "response_preview": md[:200],
                "elapsed_s": round(elapsed, 4),
            }
        )
        logger.info(
            "STUB VLM %s chunk=%s/%s region=%s chars=%s",
            image_path.name,
            chunk_index + 1,
            chunk_total,
            region_type,
            len(md),
        )
        return md, elapsed


def build_summary(state: AgentState, stub_log: StubCallLog) -> dict[str, Any]:
    p = state.perception
    return {
        "image_path": str(state.image_path),
        "error": state.error,
        "perception": None
        if p is None
        else {
            "width": p.width,
            "height": p.height,
            "kind": p.kind.value,
            "needs_chunk": p.needs_chunk,
            "reason": p.reason,
        },
        "n_layout_boxes": len(state.layout_boxes),
        "layout_boxes": [
            {
                "label": b.label,
                "score": b.score,
                "coordinate": [b.x1, b.y1, b.x2, b.y2],
            }
            for b in state.layout_boxes
        ],
        "n_chunks": len(state.chunks),
        "chunks": [
            {
                "index": c.index,
                "region_type": c.region_type,
                "box": [c.x1, c.y1, c.x2, c.y2],
                "path": str(c.path),
                "markdown_chars": len(c.markdown),
            }
            for c in state.chunks
        ],
        "stub_vlm_calls": stub_log.calls,
        "chunk_markdowns": [
            {"index": i, "chars": len(md), "preview": md[:120]}
            for i, md in enumerate(state.chunk_markdowns)
        ],
        "merged_markdown_chars": len(state.merged_markdown),
        "final_markdown_chars": len(state.final_markdown),
        "final_markdown_preview": state.final_markdown[:500],
        "timings": state.timings,
        "history": state.history,
    }


def run_pipeline(
    image_path: Path,
    cfg: AgentConfig,
    *,
    use_layout: bool = True,
    dry_run: bool = False,
    live_api: bool = False,
) -> tuple[AgentState, StubCallLog]:
    agent = Doc2MarkdownAgent(cfg)
    stub_log = StubCallLog()

    if live_api or dry_run:
        state = agent.run(image_path, use_layout=use_layout, dry_run=dry_run)
        return state, stub_log

    with patch(
        "agent.agent.recognize_with_finixdoc",
        side_effect=stub_log.recognize,
    ):
        state = agent.run(image_path, use_layout=use_layout, dry_run=False)
    return state, stub_log


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Full Doc2MarkdownAgent pipeline stub test",
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=str(DEFAULT_IMAGE),
        help="Image path (default: sample table image)",
    )
    parser.add_argument(
        "--no-layout",
        action="store_true",
        help="Skip PP-DocLayout, geometry-only chunking",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Perceive + layout + chunk only (no VLM / merge content)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call real FinixDoc API instead of stub responses",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_STUB_WORK_DIR,
        help="Output directory (markdown/logs written here)",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="JSON summary path (default: <work-dir>/summary/<stem>.json)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    image_path = Path(args.image)
    if not image_path.is_file():
        raise SystemExit(f"Image not found: {image_path}")

    cfg = AgentConfig(work_dir=args.work_dir)
    cfg.ensure_dirs()

    mode = "live" if args.live else ("dry-run" if args.dry_run else "stub")
    logger.info("Running pipeline mode=%s image=%s", mode, image_path.name)

    state, stub_log = run_pipeline(
        image_path,
        cfg,
        use_layout=not args.no_layout,
        dry_run=args.dry_run,
        live_api=args.live,
    )

    summary = build_summary(state, stub_log)
    summary["mode"] = mode
    out_path = args.summary or (cfg.work_dir / "summary" / f"{image_path.stem}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if state.error:
        logger.error("Pipeline failed: %s", state.error)
        logger.info("Summary written to %s", out_path)
        return 2

    logger.info("Summary written to %s", out_path)
    if state.final_markdown:
        md_path = cfg.work_dir / "markdown" / f"{image_path.stem}.md"
        logger.info(
            "OK -> %s (%s chars, chunks=%s, vlm_calls=%s, total=%ss)",
            md_path,
            len(state.final_markdown),
            len(state.chunks),
            len(stub_log.calls),
            state.timings.get("total", "?"),
        )
        print("\n--- final markdown preview ---")
        print(state.final_markdown[:800])
        if len(state.final_markdown) > 800:
            print("...")
    else:
        logger.warning("No final markdown produced (dry-run or empty result).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
