"""Semantic answer cache.

Technicians ask the same things in slightly different words ("E42 on the
inverter", "inverter showing error E42"). A cache hit skips retrieval and
generation entirely, which is the biggest single latency win.

Entries are partitioned by (role scope, channel) so an answer built from
technician-only sources can never be served to a customer, and a long web
answer is never read aloud on the voice channel.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

from .embeddings import cosine


@dataclass
class _Entry:
    vector: list[float]
    question: str
    value: dict
    created: float


class SemanticCache:
    def __init__(self, embedder, threshold: float = 0.92, ttl_s: float = 3600, max_size: int = 512) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.max_size = max_size
        self._data: dict[str, OrderedDict[str, _Entry]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def scope(roles, channel: str) -> str:
        return ",".join(sorted(roles)) + "|" + channel

    def get(self, question: str, scope: str, vector: list[float] | None = None) -> tuple[dict | None, list[float]]:
        vector = vector or self.embedder.embed([question])[0]
        bucket = self._data.get(scope)
        best, best_sim = None, 0.0
        if bucket:
            now = time.time()
            for key in list(bucket):
                e = bucket[key]
                if now - e.created > self.ttl_s:
                    del bucket[key]
                    continue
                sim = cosine(vector, e.vector)
                if sim > best_sim:
                    best, best_sim = key, sim
        if best is not None and best_sim >= self.threshold:
            bucket.move_to_end(best)
            self.hits += 1
            return {**bucket[best].value, "cache_similarity": round(best_sim, 3)}, vector
        self.misses += 1
        return None, vector

    def put(self, question: str, scope: str, value: dict, vector: list[float]) -> None:
        bucket = self._data.setdefault(scope, OrderedDict())
        bucket[question.strip().lower()] = _Entry(vector, question, value, time.time())
        bucket.move_to_end(question.strip().lower())
        while len(bucket) > self.max_size:
            bucket.popitem(last=False)

    def invalidate(self) -> None:
        """Call after re-ingesting documents."""
        self._data.clear()

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
