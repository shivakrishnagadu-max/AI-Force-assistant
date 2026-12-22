"""Hybrid (lexical + vector) retrieval with role-based security trimming.

``LocalHybridIndex`` runs in-process (and on-device for the offline pack).
``AzureSearchIndex`` queries Azure AI Search with a hybrid query and an OData
security filter on ``allowed_roles``.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from ..auth import Principal
from ..config import settings
from .embeddings import _stem, cosine, get_embedder
from .store import Chunk
from .text import tokens


@dataclass
class Hit:
    chunk: Chunk
    score: float  # 0..1, comparable across backends
    lexical: float = 0.0
    semantic: float = 0.0


# When results from several source types are ranked together, official manuals win a near tie
# against secondary articles (web pages). Videos are kept level: how-to videos are often the best answer.
SOURCE_AUTHORITY = {"doc": 1.0, "video": 1.0, "web": 0.9}


class LocalHybridIndex:
    """BM25 + cosine, fused with a saturating normaliser so scores are stable
    enough to drive escalation thresholds."""

    k1, b = 1.4, 0.75

    def __init__(self, chunks: list[Chunk], embedder=None, alpha: float = 0.55) -> None:
        self.embedder = embedder or get_embedder()
        self.alpha = alpha  # weight of the semantic score
        self.chunks = chunks
        self._tf = [Counter(_stem(t) for t in tokens(c.text + " " + c.title)) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if chunks else 1.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        # product lines named in the KB (e.g. "x15", "l9", "b6.7"); used to favour the model the user names
        self.products = sorted({c.product.lower() for c in chunks if c.product and c.product != "all"},
                               key=len, reverse=True)
        missing = [c for c in chunks if not c.vector]
        if missing:
            for c, v in zip(missing, self.embedder.embed([c.title + ". " + c.text for c in missing])):
                c.vector = v

    def _bm25(self, q: list[str], i: int) -> float:
        tf, dl, s = self._tf[i], self._len[i], 0.0
        for t in q:
            f = tf.get(t, 0)
            if f:
                s += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self._avg))
        return s

    def search(
        self,
        query: str,
        principal: Principal,
        top_k: int | None = None,
        media: set[str] | None = None,
        journey: str | None = None,
        query_vector: list[float] | None = None,
    ) -> list[Hit]:
        top_k = top_k or settings.top_k
        q = [_stem(t) for t in tokens(query)]
        qv = query_vector or self.embedder.embed([query])[0]
        ql = query.lower()
        named = {p for p in self.products if re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", ql)}
        mixed = media is None or len(media) > 1
        hits: list[Hit] = []
        for i, c in enumerate(self.chunks):
            if not principal.can_read(c.allowed_roles):
                continue  # security trimming happens before ranking
            if media and c.media not in media:
                continue
            if journey and c.journey != journey:
                continue
            lex = self._bm25(q, i)
            lex_n = lex / (lex + 6.0)  # saturating 0..1
            sem = max(cosine(qv, c.vector), 0.0)
            score = self.alpha * sem + (1 - self.alpha) * lex_n
            if named and c.product.lower() != "all":
                score *= 1.2 if c.product.lower() in named else 0.75  # "the L9" -> prefer L9 documents
            if mixed:
                score *= SOURCE_AUTHORITY.get(c.media, 1.0)  # manuals outrank articles on a near tie
            hits.append(Hit(c, min(score, 1.0), lex_n, sem))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]


class AzureSearchIndex:
    """Azure AI Search hybrid query. Index schema: see scripts/ingest.py."""

    API = "2024-07-01"

    def __init__(self, chunks_by_id: dict[str, Chunk] | None = None) -> None:
        import httpx

        self.embedder = get_embedder()
        self._http = httpx.Client(timeout=10)
        self._chunks_by_id = chunks_by_id or {}

    def search(self, query, principal, top_k=None, media=None, journey=None, query_vector=None) -> list[Hit]:
        top_k = top_k or settings.top_k
        roles = ",".join(sorted(principal.roles))
        filters = [] if "admin" in principal.roles else [f"allowed_roles/any(r: search.in(r, '{roles}'))"]
        if media:
            filters.append("search.in(media, '" + ",".join(sorted(media)) + "')")
        if journey:
            filters.append(f"journey eq '{journey}'")
        body = {
            "search": query,
            "top": top_k,
            "vectorQueries": [
                {"kind": "vector", "vector": query_vector or self.embedder.embed([query])[0], "fields": "vector", "k": top_k * 3}
            ],
            "select": "id,doc_id,title,section,text,media,journey,product,allowed_roles,url,timestamp",
        }
        if filters:
            body["filter"] = " and ".join(filters)
        url = f"{settings.search_endpoint.rstrip('/')}/indexes/{settings.search_index}/docs/search?api-version={self.API}"
        r = self._http.post(url, headers={"api-key": settings.search_api_key}, json=body)
        r.raise_for_status()
        hits = []
        for d in r.json()["value"]:
            score = min(d["@search.score"] / (2 / 61), 1.0)  # normalise RRF score to ~0..1
            fields = {k: d.get(k, "") for k in Chunk.__dataclass_fields__ if k != "vector"}
            fields["allowed_roles"] = d.get("allowed_roles") or []
            hits.append(Hit(Chunk(**fields), score))
        return hits


def build_index(chunks: list[Chunk]):
    if settings.search_mode == "azure":
        return AzureSearchIndex({c.id: c for c in chunks})
    return LocalHybridIndex(chunks)
