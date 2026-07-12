"""FinixDoc VLM recognition tool."""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Optional

import requests

from agent.config import AgentConfig

logger = logging.getLogger(__name__)


_FENCE_RE = re.compile(
    r"^```(?:markdown|md|text)?\s*\n?(.*?)\n?```\s*$",
    re.DOTALL | re.IGNORECASE,
)


def _strip_fence(text: str) -> str:
    text = text.strip()
    m = _FENCE_RE.match(text)
    if m:
        return m.group(1).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def _from_chat_completion(payload: dict) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message") or first.get("delta") or {}
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return _strip_fence(content)
    text = first.get("text")
    if isinstance(text, str) and text.strip():
        return _strip_fence(text)
    return ""


def _extract_markdown(payload: Any) -> str:
    """Best-effort parse of FinixDoc API response into markdown text."""
    if payload is None:
        return ""

    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            return ""
        if text.startswith("{") or text.startswith("["):
            try:
                return _extract_markdown(json.loads(text))
            except json.JSONDecodeError:
                return _strip_fence(text)
        return _strip_fence(text)

    if isinstance(payload, dict):
        if payload.get("success") is False:
            msg = payload.get("message") or payload.get("error") or str(payload)
            raise RuntimeError(f"FinixDoc API error: {msg}")

        chat_md = _from_chat_completion(payload)
        if chat_md:
            return chat_md

        for key in ("markdown", "md", "content", "text", "output", "answer"):
            if key in payload and payload[key] is not None:
                extracted = _extract_markdown(payload[key])
                if extracted:
                    return extracted

        for key in ("result", "data", "body", "response"):
            if key in payload and payload[key] is not None:
                extracted = _extract_markdown(payload[key])
                if extracted:
                    return extracted

        return ""

    if isinstance(payload, list):
        parts = [_extract_markdown(x) for x in payload]
        return "\n\n".join(p for p in parts if p)

    return str(payload)


def recognize_with_finixdoc(
    image_path: Path,
    cfg: AgentConfig,
    context: Optional[str] = None,
) -> tuple[str, float]:
    """
    Call FinixDoc multimodal API with a local image file.

    Returns:
        (markdown, elapsed_seconds)  — elapsed covers all retries.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    headers = {}
    if cfg.finixdoc_cookie:
        headers["Cookie"] = cfg.finixdoc_cookie

    t_all = time.perf_counter()
    last_error: Optional[Exception] = None
    for attempt in range(1, cfg.finixdoc_max_retries + 1):
        try:
            t0 = time.perf_counter()
            with open(image_path, "rb") as f:
                files = [
                    (
                        "file",
                        (image_path.name, f, "image/jpeg"),
                    )
                ]
                data = {}
                user_id = cfg.next_user_id()
                if user_id:
                    data["userId"] = user_id
                if cfg.finixdoc_api_key:
                    data["apiKey"] = cfg.finixdoc_api_key
                if context:
                    data["context"] = context[-2000:]

                resp = requests.post(
                    cfg.finixdoc_url,
                    headers=headers,
                    data=data,
                    files=files,
                    timeout=cfg.finixdoc_timeout,
                )
            http_s = time.perf_counter() - t0
            resp.raise_for_status()
            try:
                payload = resp.json()
            except ValueError:
                payload = resp.text
            md = _extract_markdown(payload).strip()
            if not md:
                raise RuntimeError(
                    f"Empty FinixDoc response for {image_path.name}: {str(payload)[:300]}"
                )
            total_s = time.perf_counter() - t_all
            size_mb = image_path.stat().st_size / 1e6
            logger.info(
                "[TIMING] FinixDoc API %s userId=%s attempt=%s/%s http=%.2fs total=%.2fs size=%.2fMB chars=%s",
                image_path.name,
                user_id,
                attempt,
                cfg.finixdoc_max_retries,
                http_s,
                total_s,
                size_mb,
                len(md),
            )
            return md, total_s
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning(
                "FinixDoc attempt %s/%s failed for %s (%.2fs): %s",
                attempt,
                cfg.finixdoc_max_retries,
                image_path.name,
                time.perf_counter() - t_all,
                exc,
            )
            time.sleep(min(2**attempt, 8))

    raise RuntimeError(f"FinixDoc failed for {image_path}: {last_error}")
