"""Tokenising, sentence splitting and chunking helpers (no external deps)."""
from __future__ import annotations

import re

_STOP = set(
    """a an and are as at be by can do does for from has have how i if in into is it its
    me my no not of on or our should so that the their then there this to was we what
    when where which who why will with you your after before during also any all""".split()
)
_WORD = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


def tokens(text: str, keep_stop: bool = False) -> list[str]:
    words = _WORD.findall(text.lower())
    return words if keep_stop else [w for w in words if w not in _STOP]


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    return [p.strip() for p in parts if len(p.strip()) > 2]


def chunk_markdown(body: str, max_words: int = 140, overlap: int = 25) -> list[tuple[str, str]]:
    """Split markdown into (section_heading, text) chunks.

    Chunks never cross a heading, so a citation always points at one section
    of a manual (e.g. "E42 - Inverter overtemperature").
    """
    out: list[tuple[str, str]] = []
    heading = ""
    buf: list[str] = []

    def flush() -> None:
        words = " ".join(buf).split()
        if not words:
            return
        step = max(max_words - overlap, 1)
        for start in range(0, len(words), step):
            piece = " ".join(words[start : start + max_words])
            out.append((heading, piece))
            if start + max_words >= len(words):
                break

    for line in body.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            flush()
            buf = []
            heading = m.group(1).strip()
        elif line.strip():
            item = re.sub(r"^\s*([-*]|\d+\.)\s+", "", line).strip()
            if item and item[-1] not in ".!?:":
                item += "."  # keep list items as separate sentences
            buf.append(item)
    flush()
    return out
