"""Image perception and chunking tools."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image

from agent.config import AgentConfig
from agent.state import Chunk, ImageKind, LayoutBox, Perception


def _apply_pil_limit(cfg: AgentConfig) -> None:
    Image.MAX_IMAGE_PIXELS = cfg.pil_max_image_pixels


def perceive_image(image_path: Path, cfg: AgentConfig) -> Perception:
    """Sense image geometry and decide whether chunking is required."""
    _apply_pil_limit(cfg)
    image_path = Path(image_path)
    with Image.open(image_path) as im:
        width, height = im.size

    file_size_mb = image_path.stat().st_size / 1e6
    aspect = max(height / max(width, 1), width / max(height, 1))
    pixels = width * height

    # Heuristic: noodle docs are tall and relatively narrow (~1500px wide).
    if height / max(width, 1) >= cfg.aspect_ratio_chunk_threshold:
        kind = ImageKind.LONG
    elif width >= 3000 and height >= 3000:
        kind = ImageKind.TABLE
    else:
        kind = ImageKind.NORMAL

    needs_chunk = False
    reasons: list[str] = []
    if aspect >= cfg.aspect_ratio_chunk_threshold:
        needs_chunk = True
        reasons.append(f"aspect={aspect:.1f}>={cfg.aspect_ratio_chunk_threshold}")
    if max(width, height) > cfg.max_side_direct:
        needs_chunk = True
        reasons.append(f"max_side={max(width, height)}>{cfg.max_side_direct}")
    if pixels > cfg.max_pixels_direct:
        needs_chunk = True
        reasons.append(f"pixels={pixels}>{cfg.max_pixels_direct}")

    if not needs_chunk:
        reasons.append("small_enough_for_direct_vlm")

    return Perception(
        image_path=image_path,
        width=width,
        height=height,
        file_size_mb=file_size_mb,
        aspect_ratio=aspect,
        kind=kind,
        needs_chunk=needs_chunk,
        reason="; ".join(reasons),
    )


def _clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))
    return x1, y1, x2, y2


def _crop_and_save(
    im: Image.Image,
    box: tuple[int, int, int, int],
    out_path: Path,
    index: int,
    region_type: str,
) -> Chunk:
    x1, y1, x2, y2 = box
    crop = im.crop((x1, y1, x2, y2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # JPEG keeps FinixDoc happy; convert if needed
    if crop.mode not in ("RGB", "L"):
        crop = crop.convert("RGB")
    elif crop.mode == "L":
        crop = crop.convert("RGB")
    crop.save(out_path, format="JPEG", quality=92, optimize=True)
    return Chunk(
        index=index,
        path=out_path,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        region_type=region_type,
    )


def _sliding_windows(
    length: int,
    window: int,
    overlap_ratio: float,
) -> list[tuple[int, int]]:
    if length <= window:
        return [(0, length)]
    overlap = int(window * overlap_ratio)
    step = max(1, window - overlap)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < length:
        end = min(start + window, length)
        spans.append((start, end))
        if end >= length:
            break
        start += step
        # Ensure last window covers the bottom/right edge fully
        if start < length < start + window:
            start = max(0, length - window)
    # Deduplicate adjacent identical spans
    uniq: list[tuple[int, int]] = []
    for s in spans:
        if not uniq or uniq[-1] != s:
            uniq.append(s)
    return uniq


def chunk_by_geometry(
    perception: Perception,
    cfg: AgentConfig,
    out_dir: Path,
) -> list[Chunk]:
    """Uniform sliding-window chunks when layout is unavailable or unnecessary."""
    _apply_pil_limit(cfg)
    with Image.open(perception.image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        chunks: list[Chunk] = []
        stem = perception.image_path.stem

        if perception.kind == ImageKind.LONG or h >= w:
            windows = _sliding_windows(h, cfg.chunk_max_height, cfg.chunk_overlap_ratio)
            for i, (y1, y2) in enumerate(windows):
                path = out_dir / f"{stem}_chunk_{i:03d}.jpg"
                chunks.append(_crop_and_save(im, (0, y1, w, y2), path, i, "mixed"))
        else:
            # Wide / table-like: 2D tiling with overlap
            y_wins = _sliding_windows(h, cfg.chunk_max_height, cfg.chunk_overlap_ratio)
            x_wins = _sliding_windows(w, cfg.chunk_max_width, cfg.chunk_overlap_ratio)
            i = 0
            for y1, y2 in y_wins:
                for x1, x2 in x_wins:
                    path = out_dir / f"{stem}_chunk_{i:03d}.jpg"
                    chunks.append(
                        _crop_and_save(im, (x1, y1, x2, y2), path, i, "table")
                    )
                    i += 1
        return chunks


def chunk_by_layout(
    perception: Perception,
    boxes: list[LayoutBox],
    cfg: AgentConfig,
    out_dir: Path,
) -> list[Chunk]:
    """
    Prefer keeping semantic regions intact.
    Oversized regions are secondarily split with sliding windows.
    """
    _apply_pil_limit(cfg)
    if not boxes:
        return chunk_by_geometry(perception, cfg, out_dir)

    with Image.open(perception.image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        stem = perception.image_path.stem

        # Sort reading order: top-to-bottom, then left-to-right
        ordered = sorted(boxes, key=lambda b: (b.y1, b.x1))
        table_like = {"table", "table_title", "chart", "figure_title"}
        title_like = {"doc_title", "paragraph_title", "title"}

        # Merge overlapping / nested boxes loosely into bands for long docs
        regions: list[tuple[str, tuple[int, int, int, int]]] = []
        for box in ordered:
            x1, y1, x2, y2 = box.as_xyxy()
            if box.label in table_like:
                pad = cfg.table_bbox_pad
                x1, y1, x2, y2 = _clamp_box(
                    x1 - pad, y1 - pad, x2 + pad, y2 + pad, w, h
                )
                rtype = "table"
            elif box.label in title_like:
                rtype = "title"
            elif box.label in {"footer", "header", "number", "seal"}:
                # Skip low-value chrome by default; keep seal optional
                if box.label == "seal":
                    rtype = "text"
                else:
                    continue
            else:
                rtype = "text"
            regions.append((rtype, (x1, y1, x2, y2)))

        if not regions:
            return chunk_by_geometry(perception, cfg, out_dir)

        # Cover gaps between regions for long documents so no text is lost
        if perception.kind == ImageKind.LONG:
            regions = _fill_vertical_gaps(regions, w, h)

        chunks: list[Chunk] = []
        idx = 0
        for rtype, (x1, y1, x2, y2) in regions:
            rh, rw = y2 - y1, x2 - x1
            max_h = cfg.chunk_max_height
            max_w = cfg.chunk_max_width
            if rh <= max_h and rw <= max_w:
                path = out_dir / f"{stem}_chunk_{idx:03d}.jpg"
                chunks.append(_crop_and_save(im, (x1, y1, x2, y2), path, idx, rtype))
                idx += 1
                continue

            # Secondary split for oversized semantic regions (usually huge tables)
            y_wins = _sliding_windows(rh, max_h, cfg.chunk_overlap_ratio)
            x_wins = _sliding_windows(rw, max_w, cfg.chunk_overlap_ratio)
            for yy1, yy2 in y_wins:
                for xx1, xx2 in x_wins:
                    box = (x1 + xx1, y1 + yy1, x1 + xx2, y1 + yy2)
                    path = out_dir / f"{stem}_chunk_{idx:03d}.jpg"
                    chunks.append(_crop_and_save(im, box, path, idx, rtype))
                    idx += 1
        return chunks


def _fill_vertical_gaps(
    regions: list[tuple[str, tuple[int, int, int, int]]],
    width: int,
    height: int,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Insert text bands for uncovered vertical ranges on noodle docs."""
    regions = sorted(regions, key=lambda r: r[1][1])
    filled: list[tuple[str, tuple[int, int, int, int]]] = []
    cursor = 0
    for rtype, (x1, y1, x2, y2) in regions:
        if y1 > cursor + 20:
            filled.append(("text", (0, cursor, width, y1)))
        filled.append((rtype, (x1, y1, x2, y2)))
        cursor = max(cursor, y2)
    if cursor < height - 20:
        filled.append(("text", (0, cursor, width, height)))
    return filled


def estimate_chunk_count(perception: Perception, cfg: AgentConfig) -> int:
    if not perception.needs_chunk:
        return 1
    if perception.kind == ImageKind.LONG or perception.height >= perception.width:
        step = cfg.chunk_max_height * (1 - cfg.chunk_overlap_ratio)
        return max(1, math.ceil(perception.height / max(step, 1)))
    ys = math.ceil(
        perception.height / max(cfg.chunk_max_height * (1 - cfg.chunk_overlap_ratio), 1)
    )
    xs = math.ceil(
        perception.width / max(cfg.chunk_max_width * (1 - cfg.chunk_overlap_ratio), 1)
    )
    return max(1, ys * xs)
