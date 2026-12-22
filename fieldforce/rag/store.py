"""Knowledge-base loading: manuals (markdown), video transcripts, web pages.

Every chunk carries ``allowed_roles`` so retrieval can security-trim results
per caller (technician-only procedures never reach the customer tier).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .text import chunk_markdown


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    section: str
    text: str
    media: str  # doc | video | web
    journey: str  # installation | maintenance | triage | safety | support
    product: str
    allowed_roles: list[str]
    url: str = ""
    timestamp: str = ""  # video only, e.g. "00:02:10"
    vector: list[float] = field(default_factory=list, repr=False)

    def citation(self) -> dict:
        d = asdict(self)
        d.pop("vector")
        d.pop("text")
        return d

    @property
    def label(self) -> str:
        where = f" @ {self.timestamp}" if self.timestamp else ""
        sec = f" > {self.section}" if self.section else ""
        return f"{self.title}{sec}{where}"


def _front_matter(raw: str) -> tuple[dict, str]:
    if not raw.startswith("---"):
        return {}, raw
    _, fm, body = raw.split("---", 2)
    meta = {}
    for line in fm.strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, body


def _roles(v) -> list[str]:
    if isinstance(v, list):
        return v
    return [r.strip() for r in str(v or "technician,supervisor").split(",") if r.strip()]


def load_manuals(folder: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.md")):
        meta, body = _front_matter(path.read_text(encoding="utf-8"))
        doc_id = path.stem
        # documents fetched from PDFs (they carry a sha256) are dense tables: use smaller chunks
        sizes = {"max_words": 70, "overlap": 20} if meta.get("sha256") else {}
        for i, (section, text) in enumerate(chunk_markdown(body, **sizes)):
            chunks.append(
                Chunk(
                    id=f"{doc_id}#{i}",
                    doc_id=doc_id,
                    title=meta.get("title", doc_id),
                    section=section,
                    text=f"{section}. {text}" if section else text,
                    media="doc",
                    journey=meta.get("journey", "general"),
                    product=meta.get("product", "all"),
                    allowed_roles=_roles(meta.get("allowed_roles")),
                    url=meta.get("url", f"kb://{doc_id}"),
                )
            )
    return chunks


def load_videos(folder: Path, window: int = 3) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.json")):
        v = json.loads(path.read_text(encoding="utf-8"))
        segs = v["segments"]
        for i in range(0, len(segs), window):
            group = segs[i : i + window]
            chunks.append(
                Chunk(
                    id=f"{v['id']}#{i // window}",
                    doc_id=v["id"],
                    title=v["title"],
                    section=group[0].get("chapter", ""),
                    text=" ".join(s["text"] for s in group),
                    media="video",
                    journey=v.get("journey", "general"),
                    product=v.get("product", "all"),
                    allowed_roles=_roles(v.get("allowed_roles")),
                    url=v.get("url", ""),
                    timestamp=group[0]["start"],
                )
            )
    return chunks


def load_web(folder: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.json")):
        p = json.loads(path.read_text(encoding="utf-8"))
        for i, (section, text) in enumerate(chunk_markdown(p["body"])):
            chunks.append(
                Chunk(
                    id=f"{p['id']}#{i}",
                    doc_id=p["id"],
                    title=p["title"],
                    section=section,
                    text=f"{section}. {text}" if section else text,
                    media="web",
                    journey=p.get("journey", "support"),
                    product=p.get("product", "all"),
                    allowed_roles=_roles(p.get("allowed_roles")),
                    url=p.get("url", ""),
                )
            )
    return chunks


def load_all(data_dir: Path) -> list[Chunk]:
    return load_manuals(data_dir / "kb") + load_videos(data_dir / "videos") + load_web(data_dir / "web")
