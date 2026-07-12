"""Merge, stitch, and deduplicate chunk markdowns."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Optional

from agent.config import AgentConfig
from agent.state import Chunk


def normalized_edit_distance(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    ratio = SequenceMatcher(None, a, b).ratio()
    return 1.0 - ratio


def _tail(text: str, n: int) -> str:
    text = text.strip()
    return text[-n:] if len(text) > n else text


def _head(text: str, n: int) -> str:
    text = text.strip()
    return text[:n] if len(text) > n else text


def find_overlap_cut(
    prev: str,
    curr: str,
    cfg: AgentConfig,
) -> int:
    """
    Return how many leading characters of `curr` should be dropped
    because they duplicate the end of `prev`.
    """
    if not prev or not curr:
        return 0

    prev = prev.rstrip()
    curr = curr.lstrip()
    n = cfg.overlap_compare_chars
    min_len = cfg.min_overlap_chars

    prev_tail = _tail(prev, n)
    max_check = min(len(prev_tail), len(curr), n)

    # 1) Exact suffix-prefix match (strongest geometric overlap signal)
    best = 0
    exact_min = min(8, min_len)
    for size in range(max_check, exact_min - 1, -1):
        if prev_tail.endswith(curr[:size]):
            best = size
            break
    if best:
        return best

    # 2) Near-duplicate windows via normalized edit distance
    step = max(8, min_len // 2)
    for size in range(max_check, min_len - 1, -step):
        ph = prev_tail[-size:]
        ch = curr[:size]
        if normalized_edit_distance(ph, ch) <= cfg.edit_distance_threshold:
            return size

    # 3) SequenceMatcher fallback around the junction
    curr_head = _head(curr, n)
    matcher = SequenceMatcher(None, prev_tail, curr_head, autojunk=False)
    best_cut = 0
    for block in matcher.get_matching_blocks():
        if block.size < min_len:
            continue
        near_prev_end = block.a + block.size >= len(prev_tail) - min_len
        near_curr_start = block.b <= min_len
        if near_prev_end and near_curr_start:
            best_cut = max(best_cut, block.b + block.size)
    return best_cut


def merge_chunk_markdowns(chunks: list[Chunk], cfg: AgentConfig) -> str:
    """Stitch chunk outputs in reading order with overlap dedup."""
    if not chunks:
        return ""

    ordered = sorted(chunks, key=lambda c: (c.y1, c.x1, c.index))
    parts: list[str] = []
    for chunk in ordered:
        text = (chunk.markdown or "").strip()
        if not text:
            continue
        if not parts:
            parts.append(text)
            continue

        cut = find_overlap_cut(parts[-1], text, cfg)
        if cut > 0:
            text = text[cut:].lstrip()
        if not text:
            continue

        parts.append("\n\n" + text)

    merged = "".join(parts)
    return postprocess_markdown(merged)


def postprocess_markdown(text: str) -> str:
    """Light global cleanup: collapse extreme blank runs, trim trailing spaces."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove duplicated consecutive identical lines (common overlap artifact)
    lines = text.split("\n")
    deduped: list[str] = []
    for ln in lines:
        if deduped and ln.strip() and ln.strip() == deduped[-1].strip():
            continue
        deduped.append(ln)
    return "\n".join(deduped).strip() + "\n"


def merge_tables_if_split(markdown: str) -> str:
    """
    Heuristic: if two markdown tables are adjacent with only blank lines,
    try to join them when header rows match.
    """
    blocks = re.split(r"\n{2,}", markdown.strip())
    if len(blocks) <= 1:
        return markdown

    merged_blocks: list[str] = []
    i = 0
    while i < len(blocks):
        cur = blocks[i]
        if (
            i + 1 < len(blocks)
            and _is_md_table(cur)
            and _is_md_table(blocks[i + 1])
            and _same_table_header(cur, blocks[i + 1])
        ):
            merged_blocks.append(_concat_tables(cur, blocks[i + 1]))
            i += 2
            continue
        merged_blocks.append(cur)
        i += 1
    return "\n\n".join(merged_blocks).strip() + "\n"


def _is_md_table(block: str) -> bool:
    lines = [ln for ln in block.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    return lines[0].count("|") >= 2 and re.search(r"\|?\s*:?-{3,}", lines[1]) is not None


def _table_header(block: str) -> Optional[str]:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    return lines[0] if lines else None


def _same_table_header(a: str, b: str) -> bool:
    ha, hb = _table_header(a), _table_header(b)
    if not ha or not hb:
        return False
    return normalized_edit_distance(ha, hb) <= 0.15


def _concat_tables(a: str, b: str) -> str:
    a_lines = [ln for ln in a.splitlines() if ln.strip()]
    b_lines = [ln for ln in b.splitlines() if ln.strip()]
    body_b = b_lines[2:] if len(b_lines) >= 2 else b_lines
    return "\n".join(a_lines + body_b)
