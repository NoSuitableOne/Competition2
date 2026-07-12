"""Agent runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# agent/config.py -> agent/ -> project root
_AGENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _AGENT_DIR.parent
DEFAULT_WORK_DIR = PROJECT_ROOT / "output"
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "AFAC A榜评测数据集(2)"

DEFAULT_FINIXDOC_USER_IDS: tuple[str, ...] = (
    "finixA1001",
    "finixB2002",
    "finixC3003",
    "finixD4004",
    "finixE5005",
)


def _default_user_ids() -> list[str]:
    env = os.getenv("FINIXDOC_USER_IDS")
    if env:
        return [u.strip() for u in env.split(",") if u.strip()]
    single = os.getenv("FINIXDOC_USER_ID")
    if single:
        return [single]
    return list(DEFAULT_FINIXDOC_USER_IDS)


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
    finixdoc_user_ids: list[str] = field(default_factory=_default_user_ids)
    _user_id_index: int = field(default=0, repr=False, compare=False)

    def next_user_id(self) -> str:
        """Round-robin across available FinixDoc user IDs."""
        if not self.finixdoc_user_ids:
            return ""
        uid = self.finixdoc_user_ids[self._user_id_index % len(self.finixdoc_user_ids)]
        self._user_id_index += 1
        return uid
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
    work_dir: Path = field(default_factory=lambda: DEFAULT_WORK_DIR)
    dataset_root: Path = field(default_factory=lambda: DEFAULT_DATASET_ROOT)

    # PIL safety for huge images
    pil_max_image_pixels: int = 300_000_000

    def ensure_dirs(self) -> None:
        for name in ("markdown", "chunks", "logs", "layout"):
            (self.work_dir / name).mkdir(parents=True, exist_ok=True)
