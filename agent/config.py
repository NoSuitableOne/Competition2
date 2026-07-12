"""Agent runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AgentConfig:
    # FinixDoc VLM API
    finixdoc_url: str = field(
        default_factory=lambda: os.getenv(
            "FINIXDOC_URL",
            "https://finixdocapi.alipay.com/api/finix_doc/call_with_file",
        )
    )
    finixdoc_cookie: str = field(
        default_factory=lambda: os.getenv(
            "FINIXDOC_COOKIE",
            "spanner=97FPw4JD1GOy8H47m4UlT2sdGDUQ18K+0cV1wxqJaYc=",
        )
    )
    finixdoc_user_id: str = field(
        default_factory=lambda: os.getenv("FINIXDOC_USER_ID", "finixB2002")
    )
    finixdoc_api_key: str = field(
        default_factory=lambda: os.getenv("FINIXDOC_API_KEY", "F935A5503983FB19F26FA3F00A94EBF9")
    )
    finixdoc_timeout: int = 300
    finixdoc_max_retries: int = 3

    # Decision thresholds
    aspect_ratio_chunk_threshold: float = 10.0  # max(h/w, w/h)
    max_side_direct: int = 4500  # FinixDoc-friendly; larger → chunk
    max_pixels_direct: int = 18_000_000  # ~18MP
    chunk_max_height: int = 6000  # vertical window for noodle images
    chunk_max_width: int = 4500  # horizontal window for wide tables
    chunk_overlap_ratio: float = 0.15  # 10%~20%
    table_bbox_pad: int = 40  # expand table boxes for captions

    # Dedup
    edit_distance_threshold: float = 0.25
    overlap_compare_chars: int = 500
    min_overlap_chars: int = 20

    # Layout
    layout_model_name: str = "PP-DocLayout-S"
    layout_score_threshold: float = 0.4
    # Avoid OOM: skip full-image layout when image is too tall
    layout_max_height: int = 20000
    layout_strip_height: int = 8000  # strip-wise layout for noodle docs

    # I/O
    work_dir: Path = field(
        default_factory=lambda: Path("/Users/chenlj/projects/Competition2/outputs")
    )
    dataset_root: Path = field(
        default_factory=lambda: Path(
            "/Users/chenlj/projects/Competition2/AFAC A榜评测数据集"
        )
    )

    # PIL safety for huge images
    pil_max_image_pixels: int = 300_000_000

    def ensure_dirs(self) -> None:
        for name in ("markdown", "chunks", "logs", "layout"):
            (self.work_dir / name).mkdir(parents=True, exist_ok=True)
