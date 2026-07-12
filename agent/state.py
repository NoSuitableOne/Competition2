"""Agent state and perception / action schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Optional


class ImageKind(str, Enum):
    LONG = "long"  # noodle / strip document
    TABLE = "table"  # large table / near-square
    NORMAL = "normal"


class ActionType(str, Enum):
    PERCEIVE = "perceive"
    LAYOUT = "layout"
    DIRECT_RECOGNIZE = "direct_recognize"
    CHUNK = "chunk"
    RECOGNIZE_CHUNKS = "recognize_chunks"
    MERGE = "merge"
    DEDUP = "dedup"
    DONE = "done"
    FAIL = "fail"


@dataclass
class LayoutBox:
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def as_xyxy(self) -> tuple[int, int, int, int]:
        return int(self.x1), int(self.y1), int(self.x2), int(self.y2)


@dataclass
class Chunk:
    index: int
    path: Path
    x1: int
    y1: int
    x2: int
    y2: int
    region_type: str = "text"  # text | table | title | mixed
    markdown: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Perception:
    image_path: Path
    width: int
    height: int
    file_size_mb: float
    aspect_ratio: float  # max(h/w, w/h)
    kind: ImageKind
    needs_chunk: bool
    reason: str


@dataclass
class AgentState:
    image_path: Path
    perception: Optional[Perception] = None
    layout_boxes: list[LayoutBox] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    chunk_markdowns: list[str] = field(default_factory=list)
    merged_markdown: str = ""
    final_markdown: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)  # seconds
    error: Optional[str] = None

    def log(self, action: ActionType, detail: str = "", **extra: Any) -> None:
        entry = {"action": action.value, "detail": detail, **extra}
        self.history.append(entry)

    def add_timing(self, name: str, seconds: float) -> None:
        self.timings[name] = round(seconds, 3)
