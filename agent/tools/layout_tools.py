"""PP-DocLayout-S layout analysis tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from PIL import Image

from agent.config import AgentConfig
from agent.state import LayoutBox, Perception
from agent.tools.image_tools import _apply_pil_limit, _sliding_windows


_layout_model = None


def get_layout_model(cfg: AgentConfig):
    global _layout_model
    if _layout_model is None:
        from paddleocr import LayoutDetection

        _layout_model = LayoutDetection(model_name=cfg.layout_model_name)
    return _layout_model


def _parse_boxes(
    raw: Any,
    cfg: AgentConfig,
    y_offset: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> list[LayoutBox]:
    boxes: list[LayoutBox] = []
    if raw is None:
        return boxes

    data = raw
    if hasattr(raw, "json"):
        data = raw.json if not callable(raw.json) else raw.json()

    if isinstance(data, dict) and "res" in data:
        data = data["res"]
    if isinstance(data, dict) and "boxes" in data:
        items = data["boxes"]
    elif isinstance(data, list):
        items = data
    else:
        items = getattr(raw, "boxes", None) or []

    for item in items:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "text"))
        score = float(item.get("score", 0.0))
        coord = item.get("coordinate") or item.get("bbox") or item.get("box")
        if coord is None:
            continue
        x1, y1, x2, y2 = [float(v) for v in coord[:4]]
        if score < cfg.layout_score_threshold:
            continue
        boxes.append(
            LayoutBox(
                label=label,
                score=score,
                x1=x1 * scale_x,
                y1=y1 * scale_y + y_offset,
                x2=x2 * scale_x,
                y2=y2 * scale_y + y_offset,
            )
        )
    return boxes


def _predict_path(model, path: Path, cfg: AgentConfig, **scale) -> list[LayoutBox]:
    outputs = model.predict(str(path), batch_size=1, layout_nms=True)
    boxes: list[LayoutBox] = []
    for res in outputs:
        boxes.extend(_parse_boxes(res, cfg, **scale))
    return boxes


def _downscale_for_layout(
    image_path: Path,
    cfg: AgentConfig,
    max_side: int = 2048,
) -> tuple[Path, float, float]:
    """
    Write a downscaled JPEG for layout detection.
    Returns (path, scale_x, scale_y) where scale maps layout→original.
    """
    _apply_pil_limit(cfg)
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        side = max(w, h)
        if side <= max_side:
            return image_path, 1.0, 1.0
        ratio = max_side / side
        nw, nh = max(1, int(w * ratio)), max(1, int(h * ratio))
        out = cfg.work_dir / "layout" / "scaled" / f"{image_path.stem}_{nw}x{nh}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        im.resize((nw, nh), Image.Resampling.BILINEAR).save(
            out, format="JPEG", quality=90
        )
        return out, w / nw, h / nh


def analyze_layout(
    perception: Perception,
    cfg: AgentConfig,
    save_dir: Optional[Path] = None,
) -> list[LayoutBox]:
    """
    Run layout detection.
    - Manageable images: optional downscale then detect
    - Extremely tall noodle images: strip-wise detection with coordinate remap
    """
    _apply_pil_limit(cfg)
    model = get_layout_model(cfg)
    image_path = perception.image_path

    # Noodle docs: strip-wise on downscaled strips
    if perception.height > cfg.layout_max_height:
        return _analyze_long_strips(perception, cfg, model)

    scaled_path, sx, sy = _downscale_for_layout(image_path, cfg, max_side=2048)
    boxes = _predict_path(model, scaled_path, cfg, scale_x=sx, scale_y=sy)

    # If empty, retry at a larger layout resolution once
    if not boxes:
        scaled_path, sx, sy = _downscale_for_layout(image_path, cfg, max_side=3200)
        boxes = _predict_path(model, scaled_path, cfg, scale_x=sx, scale_y=sy)

    if save_dir is not None and boxes:
        save_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "input_path": str(image_path),
            "boxes": [
                {
                    "label": b.label,
                    "score": b.score,
                    "coordinate": [b.x1, b.y1, b.x2, b.y2],
                }
                for b in boxes
            ],
        }
        import json

        (save_dir / f"{image_path.stem}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return _nms_boxes(boxes)


def _analyze_long_strips(perception: Perception, cfg: AgentConfig, model) -> list[LayoutBox]:
    all_boxes: list[LayoutBox] = []
    tmp_dir = cfg.work_dir / "layout" / "strips" / perception.image_path.stem
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(perception.image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        windows = _sliding_windows(h, cfg.layout_strip_height, overlap_ratio=0.05)
        for i, (y1, y2) in enumerate(windows):
            strip = im.crop((0, y1, w, y2))
            # Downscale strip width if needed
            sw, sh = strip.size
            side = max(sw, sh)
            if side > 2048:
                ratio = 2048 / side
                nw, nh = max(1, int(sw * ratio)), max(1, int(sh * ratio))
                strip_resized = strip.resize((nw, nh), Image.Resampling.BILINEAR)
                sx, sy = sw / nw, sh / nh
            else:
                strip_resized = strip
                sx = sy = 1.0
            strip_path = tmp_dir / f"strip_{i:03d}.jpg"
            strip_resized.save(strip_path, format="JPEG", quality=90)
            boxes = _predict_path(
                model,
                strip_path,
                cfg,
                y_offset=float(y1),
                scale_x=sx,
                scale_y=sy,
            )
            all_boxes.extend(boxes)

    return _nms_boxes(all_boxes)


def _nms_boxes(boxes: list[LayoutBox], iou_thresh: float = 0.5) -> list[LayoutBox]:
    """Simple class-agnostic NMS to merge strip overlaps."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: list[LayoutBox] = []

    def iou(a: LayoutBox, b: LayoutBox) -> float:
        ix1 = max(a.x1, b.x1)
        iy1 = max(a.y1, b.y1)
        ix2 = min(a.x2, b.x2)
        iy2 = min(a.y2, b.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        return inter / (a.area + b.area - inter + 1e-6)

    for box in boxes:
        if all(iou(box, k) < iou_thresh for k in kept):
            kept.append(box)
    return kept
