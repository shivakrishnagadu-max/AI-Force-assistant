"""Field-force assistant pipeline (web + voice channels).

    question
      -> pre-checks (safety / asked-for-human / repeated failure)   [escalation]
      -> semantic cache (scoped by role + channel)                   [latency]
      -> hybrid retrieval, security-trimmed by Entra roles          [RBAC]
      -> grounded generation (Azure OpenAI or extractive)
      -> grounding check, drop unsupported sentences                [quality bar]
      -> post-checks (not in KB / low grounding)                     [escalation]
      -> response with citations + per-stage latency
"""
from __future__ import annotations

import time
import uuid
from collections import defaultdict
from dataclasses import asdict

from .auth import Principal
from .config import settings
from .escalation import Decision, SessionState, TicketQueue, post_check, pre_check
from .metrics import Metrics
from .rag import grounding
from .rag.cache import SemanticCache
from .rag.llm import MockLLM, get_llm
from .rag.retriever import Hit, build_index
from .rag.store import Chunk, load_all
from .rag.text import sentences

CHANNEL_MEDIA = {
    "web": {"doc", "video", "web"},
    "voice": {"doc", "video"},  # web pages are useless read aloud
    "customer": {"doc", "video", "web"},
}


def _citations(hits: list[Hit], used: list[int]) -> list[dict]:
    out = []
    for n in used:
        h = hits[n - 1]
        c = h.chunk
        out.append({"n": n, "label": c.label, "url": c.url, "media": c.media, "timestamp": c.timestamp,
                    "doc_id": c.doc_id, "score": round(h.score, 3)})
    return out


class FieldAssistant:
    def __init__(self, chunks: list[Chunk] | None = None, llm=None, index=None, metrics: Metrics | None = None,
                 tickets: TicketQueue | None = None) -> None:
        self.chunks = chunks if chunks is not None else load_all(settings.data_dir)
        self.index = index or build_index(self.chunks)
        self.llm = llm or get_llm()
        self.fallback_llm = MockLLM()
        self.cache = SemanticCache(self.index.embedder, settings.cache_similarity, settings.cache_ttl_s, settings.cache_size)
        self.metrics = metrics or Metrics()
        self.tickets = tickets or TicketQueue()
        self.sessions: dict[str, SessionState] = defaultdict(SessionState)
        self.history: dict[str, list[dict]] = defaultdict(list)

    # ------------------------------------------------------------------
    def _escalate(self, p: Principal, session_id: str, question: str, d: Decision, channel: str,
                  t0: float, timings: dict, extra: dict | None = None) -> dict:
        audience = "internal" if p.is_internal else "external"
        ticket = self.tickets.open(p.user_id, audience, d, question, self.history[session_id])
        self.history[session_id].append({"role": "assistant", "content": d.message})
        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
        self.metrics.record(channel, timings["total"], True, d.reason)
        return {"session_id": session_id, "answer": d.message, "citations": [], "escalation": asdict(d),
                "ticket_id": ticket.id, "cached": False, "latency_ms": timings, **(extra or {})}

    def ask(self, principal: Principal, question: str, channel: str = "web", session_id: str | None = None) -> dict:
        t0 = time.perf_counter()
        session_id = session_id or uuid.uuid4().hex[:12]
        timings: dict[str, float] = {}
        audience = "internal" if principal.is_internal else "external"
        self.history[session_id].append({"role": "user", "content": question})

        # 1. rules that make answering pointless or unsafe
        d = pre_check(question, audience, self.sessions[session_id])
        if d.escalate:
            return self._escalate(principal, session_id, question, d, channel, t0, timings)

        # 2. semantic cache
        t = time.perf_counter()
        scope = SemanticCache.scope(principal.roles, channel)
        cached, qv = self.cache.get(question, scope)
        timings["cache"] = round((time.perf_counter() - t) * 1000, 1)
        if cached:
            timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
            self.metrics.record(channel, timings["total"], False, cached=True)
            self.history[session_id].append({"role": "assistant", "content": cached["answer"]})
            return {**cached, "session_id": session_id, "cached": True, "latency_ms": timings}

        # 3. retrieval (security-trimmed)
        t = time.perf_counter()
        hits = self.index.search(question, principal, media=CHANNEL_MEDIA.get(channel), query_vector=qv)
        timings["retrieve"] = round((time.perf_counter() - t) * 1000, 1)
        top = hits[0].score if hits else 0.0

        # 4. generation, with extractive fallback if the model endpoint fails
        t = time.perf_counter()
        try:
            raw = self.llm.answer(question, hits, channel, self.history[session_id][:-1])
        except Exception:
            raw = self.fallback_llm.answer(question, hits, channel)
        timings["generate"] = round((time.perf_counter() - t) * 1000, 1)

        # 5. grounding check; keep only supported sentences
        t = time.perf_counter()
        no_answer = raw.strip() == "NO_ANSWER"
        report = grounding.check(raw, hits) if not no_answer else grounding.GroundingReport(0.0, 0)
        answer = raw
        if report.unsupported and report.score >= settings.min_grounding:
            answer = " ".join(s for s in sentences(raw) if s not in report.unsupported)
        timings["ground"] = round((time.perf_counter() - t) * 1000, 1)

        quality = {"retrieval_top_score": round(top, 3), "grounding": round(report.score, 3),
                   "unsupported_sentences": len(report.unsupported)}

        # 6. quality bar
        d = post_check(top, report.score, no_answer, settings.min_retrieval_score, settings.min_grounding, audience)
        if d.escalate:
            return self._escalate(principal, session_id, question, d, channel, t0, timings, {"quality": quality})

        result = {"answer": answer, "citations": _citations(hits, report.cited), "escalation": None,
                  "ticket_id": None, "quality": quality, "model": getattr(self.llm, "name", "llm")}
        self.cache.put(question, scope, result, qv)
        self.history[session_id].append({"role": "assistant", "content": answer})
        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
        self.metrics.record(channel, timings["total"], False)
        return {**result, "session_id": session_id, "cached": False, "latency_ms": timings}
