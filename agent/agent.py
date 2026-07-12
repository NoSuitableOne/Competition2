"""Document-to-Markdown Agent: perceive → decide → act."""

from __future__ import annotations

import json
import logging
import time
import traceback
from pathlib import Path
from typing import Optional

from agent.config import AgentConfig
from agent.state import ActionType, AgentState, ImageKind
from agent.tools.image_tools import (
    chunk_by_geometry,
    chunk_by_layout,
    estimate_chunk_count,
    perceive_image,
)
from agent.tools.layout_tools import analyze_layout
from agent.tools.merge_tools import merge_chunk_markdowns, merge_tables_if_split, postprocess_markdown
from agent.tools.vlm_tools import recognize_with_finixdoc

logger = logging.getLogger(__name__)


def _fmt_s(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f}s"
    m, s = divmod(seconds, 60)
    return f"{int(m)}m{s:04.1f}s"


class Doc2MarkdownAgent:
    """
    Goal-conditioned agent that converts one document image into Markdown.

    Traits:
      - Perceive: image geometry / kind / whether chunking is needed
      - Decide: direct VLM vs layout-guided chunking vs geometry chunking
      - Act: call image / layout / FinixDoc / merge-dedup tools
    """

    def __init__(self, cfg: Optional[AgentConfig] = None):
        self.cfg = cfg or AgentConfig()
        self.cfg.ensure_dirs()

    def decide(self, state: AgentState) -> ActionType:
        """Autonomous policy given current perception."""
        p = state.perception
        assert p is not None
        if not p.needs_chunk:
            return ActionType.DIRECT_RECOGNIZE
        return ActionType.CHUNK

    def run(
        self,
        image_path: str | Path,
        use_layout: bool = True,
        dry_run: bool = False,
    ) -> AgentState:
        image_path = Path(image_path)
        state = AgentState(image_path=image_path)
        t_total = time.perf_counter()
        api_times: list[float] = []
        try:
            # 1) Perceive
            t0 = time.perf_counter()
            state.perception = perceive_image(image_path, self.cfg)
            state.add_timing("perceive", time.perf_counter() - t0)
            p = state.perception
            state.log(
                ActionType.PERCEIVE,
                detail=p.reason,
                width=p.width,
                height=p.height,
                kind=p.kind.value,
                needs_chunk=p.needs_chunk,
                elapsed_s=state.timings["perceive"],
            )
            logger.info(
                "[TIMING] perceive %.2fs | %s: %sx%s kind=%s needs_chunk=%s (%s)",
                state.timings["perceive"],
                image_path.name,
                p.width,
                p.height,
                p.kind.value,
                p.needs_chunk,
                p.reason,
            )

            action = self.decide(state)

            # 2) Direct path
            if action == ActionType.DIRECT_RECOGNIZE:
                if dry_run:
                    state.final_markdown = f"<!-- dry-run direct recognize: {image_path.name} -->\n"
                    state.log(ActionType.DIRECT_RECOGNIZE, dry_run=True)
                    state.add_timing("total", time.perf_counter() - t_total)
                    state.log(ActionType.DONE)
                    self._persist(state)
                    self._log_timing_summary(state, api_times)
                    return state

                t0 = time.perf_counter()
                md, api_s = recognize_with_finixdoc(image_path, self.cfg)
                api_times.append(api_s)
                state.add_timing("api_direct", api_s)
                state.add_timing("recognize", time.perf_counter() - t0)

                t0 = time.perf_counter()
                state.final_markdown = postprocess_markdown(md)
                state.add_timing("postprocess", time.perf_counter() - t0)

                state.log(
                    ActionType.DIRECT_RECOGNIZE,
                    chars=len(state.final_markdown),
                    api_s=api_s,
                )
                state.add_timing("total", time.perf_counter() - t_total)
                state.add_timing("api_sum", sum(api_times))
                state.log(ActionType.DONE)
                self._persist(state)
                self._log_timing_summary(state, api_times)
                return state

            # 3) Chunk path
            chunk_dir = self.cfg.work_dir / "chunks" / image_path.stem
            chunk_dir.mkdir(parents=True, exist_ok=True)

            if use_layout and p.kind in (ImageKind.LONG, ImageKind.TABLE, ImageKind.NORMAL):
                try:
                    t0 = time.perf_counter()
                    layout_dir = self.cfg.work_dir / "layout" / image_path.stem
                    state.layout_boxes = analyze_layout(p, self.cfg, save_dir=layout_dir)
                    state.add_timing("layout", time.perf_counter() - t0)
                    state.log(
                        ActionType.LAYOUT,
                        boxes=len(state.layout_boxes),
                        labels=sorted({b.label for b in state.layout_boxes}),
                        elapsed_s=state.timings["layout"],
                    )
                    logger.info(
                        "[TIMING] layout %.2fs | boxes=%s labels=%s",
                        state.timings["layout"],
                        len(state.layout_boxes),
                        sorted({b.label for b in state.layout_boxes}),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Layout failed, fallback to geometry: %s", exc)
                    state.log(ActionType.LAYOUT, detail=f"failed: {exc}")
                    state.layout_boxes = []
                    state.add_timing("layout", 0.0)

            t0 = time.perf_counter()
            if state.layout_boxes:
                state.chunks = chunk_by_layout(p, state.layout_boxes, self.cfg, chunk_dir)
                strategy = "layout"
            else:
                state.chunks = chunk_by_geometry(p, self.cfg, chunk_dir)
                strategy = "geometry"
            state.add_timing("chunk", time.perf_counter() - t0)

            state.log(
                ActionType.CHUNK,
                strategy=strategy,
                n_chunks=len(state.chunks),
                estimated=estimate_chunk_count(p, self.cfg),
                elapsed_s=state.timings["chunk"],
            )
            logger.info(
                "[TIMING] chunk %.2fs | %s -> %s pieces (%s)",
                state.timings["chunk"],
                image_path.name,
                len(state.chunks),
                strategy,
            )

            if dry_run:
                state.final_markdown = (
                    f"<!-- dry-run: {len(state.chunks)} chunks via {strategy} -->\n"
                    + "\n".join(
                        f"- chunk{c.index:03d} {c.region_type} "
                        f"({c.x1},{c.y1})-({c.x2},{c.y2}) -> {c.path.name}"
                        for c in state.chunks
                    )
                    + "\n"
                )
                state.add_timing("total", time.perf_counter() - t_total)
                state.log(ActionType.DONE, dry_run=True)
                self._persist(state)
                self._log_timing_summary(state, api_times)
                return state

            # 4) Recognize each chunk
            t_recog = time.perf_counter()
            context = ""
            for chunk in state.chunks:
                ctx = (
                    f"这是文档的第 {chunk.index + 1}/{len(state.chunks)} 块，"
                    f"区域类型={chunk.region_type}，"
                    f"坐标=({chunk.x1},{chunk.y1})-({chunk.x2},{chunk.y2})。"
                    f"请输出与原文严格对应的 Markdown；不要臆造未出现的内容。"
                )
                if context:
                    ctx += f"\n前文末尾摘要：{context[-300:]}"

                t0 = time.perf_counter()
                md, api_s = recognize_with_finixdoc(chunk.path, self.cfg, context=ctx)
                wall_s = time.perf_counter() - t0
                api_times.append(api_s)
                state.add_timing(f"api_chunk_{chunk.index:03d}", api_s)

                chunk.markdown = md
                state.chunk_markdowns.append(md)
                context = md
                state.log(
                    ActionType.RECOGNIZE_CHUNKS,
                    chunk=chunk.index,
                    region=chunk.region_type,
                    chars=len(md),
                    api_s=round(api_s, 3),
                    wall_s=round(wall_s, 3),
                )
                logger.info(
                    "[TIMING] recognize chunk %s/%s api=%s wall=%s chars=%s",
                    chunk.index + 1,
                    len(state.chunks),
                    _fmt_s(api_s),
                    _fmt_s(wall_s),
                    len(md),
                )

            state.add_timing("recognize", time.perf_counter() - t_recog)
            state.add_timing("api_sum", sum(api_times))
            if api_times:
                state.add_timing("api_avg", sum(api_times) / len(api_times))
                state.add_timing("api_max", max(api_times))
                state.add_timing("api_min", min(api_times))

            # 5) Merge + dedup
            t0 = time.perf_counter()
            state.merged_markdown = merge_chunk_markdowns(state.chunks, self.cfg)
            state.add_timing("merge", time.perf_counter() - t0)
            state.log(
                ActionType.MERGE,
                chars=len(state.merged_markdown),
                elapsed_s=state.timings["merge"],
            )
            logger.info("[TIMING] merge %.2fs | chars=%s", state.timings["merge"], len(state.merged_markdown))

            t0 = time.perf_counter()
            state.final_markdown = merge_tables_if_split(state.merged_markdown)
            state.final_markdown = postprocess_markdown(state.final_markdown)
            state.add_timing("dedup_postprocess", time.perf_counter() - t0)
            state.log(
                ActionType.DEDUP,
                chars=len(state.final_markdown),
                elapsed_s=state.timings["dedup_postprocess"],
            )
            logger.info(
                "[TIMING] dedup/postprocess %.2fs | chars=%s",
                state.timings["dedup_postprocess"],
                len(state.final_markdown),
            )

            state.add_timing("total", time.perf_counter() - t_total)
            state.log(ActionType.DONE)
            self._persist(state)
            self._log_timing_summary(state, api_times)
            return state

        except Exception as exc:  # noqa: BLE001
            state.error = str(exc)
            state.add_timing("total", time.perf_counter() - t_total)
            if api_times:
                state.add_timing("api_sum", sum(api_times))
            state.log(ActionType.FAIL, detail=str(exc), traceback=traceback.format_exc())
            logger.exception("Agent failed on %s", image_path)
            self._persist(state)
            self._log_timing_summary(state, api_times)
            return state

    def _log_timing_summary(self, state: AgentState, api_times: list[float]) -> None:
        t = state.timings
        lines = [
            f"==== TIMING SUMMARY: {state.image_path.name} ====",
            f"  perceive          {_fmt_s(t.get('perceive', 0))}",
            f"  layout            {_fmt_s(t.get('layout', 0))}",
            f"  chunk             {_fmt_s(t.get('chunk', 0))}",
            f"  recognize(all)    {_fmt_s(t.get('recognize', 0))}",
        ]
        if api_times:
            lines.append(
                f"  API calls         n={len(api_times)}  "
                f"sum={_fmt_s(sum(api_times))}  "
                f"avg={_fmt_s(sum(api_times)/len(api_times))}  "
                f"min={_fmt_s(min(api_times))}  "
                f"max={_fmt_s(max(api_times))}"
            )
            for i, s in enumerate(api_times):
                lines.append(f"    - api[{i:03d}]     {_fmt_s(s)}")
        lines.extend(
            [
                f"  merge             {_fmt_s(t.get('merge', 0))}",
                f"  dedup/postprocess {_fmt_s(t.get('dedup_postprocess', t.get('postprocess', 0)))}",
                f"  TOTAL             {_fmt_s(t.get('total', 0))}",
                "==========================================",
            ]
        )
        logger.info("\n".join(lines))

    def _persist(self, state: AgentState) -> None:
        stem = state.image_path.stem
        md_path = self.cfg.work_dir / "markdown" / f"{stem}.md"
        log_path = self.cfg.work_dir / "logs" / f"{stem}.json"

        if state.final_markdown:
            md_path.write_text(state.final_markdown, encoding="utf-8")

        payload = {
            "image": str(state.image_path),
            "error": state.error,
            "perception": None
            if state.perception is None
            else {
                "width": state.perception.width,
                "height": state.perception.height,
                "file_size_mb": state.perception.file_size_mb,
                "aspect_ratio": state.perception.aspect_ratio,
                "kind": state.perception.kind.value,
                "needs_chunk": state.perception.needs_chunk,
                "reason": state.perception.reason,
            },
            "n_layout_boxes": len(state.layout_boxes),
            "n_chunks": len(state.chunks),
            "timings": state.timings,
            "history": state.history,
            "markdown_path": str(md_path) if state.final_markdown else None,
        }
        log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
