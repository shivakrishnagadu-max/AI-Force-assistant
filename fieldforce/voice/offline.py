"""Offline pack for low-connectivity and offline sites.

Before a job the technician's device downloads a pack scoped to their role
(and optionally their product line). On-device the pack is served by the same
hybrid retriever and the extractive generator, so answers stay grounded with
no network. Escalations are queued in an outbox and synced as tickets when
connectivity returns.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict

from ..auth import Principal
from ..escalation import SessionState, post_check, pre_check
from ..rag import grounding
from ..rag.embeddings import MockEmbedder
from ..rag.llm import MockLLM
from ..rag.retriever import LocalHybridIndex
from ..rag.store import Chunk

PACK_VERSION = 1


def build_pack(chunks: list[Chunk], principal: Principal, products: set[str] | None = None,
               faq: list[str] | None = None) -> dict:
    """Text-only pack; vectors are recomputed on-device with the small embedder."""
    keep = [c for c in chunks
            if c.media == "doc" and principal.can_read(c.allowed_roles)
            and (not products or c.product in products or c.product == "all")]
    items = [{k: v for k, v in asdict(c).items() if k != "vector"} for c in keep]
    body = json.dumps(items, sort_keys=True)
    pack = {
        "version": PACK_VERSION,
        "built_at": int(time.time()),
        "roles": sorted(principal.roles),
        "products": sorted(products) if products else ["all"],
        "checksum": hashlib.sha256(body.encode()).hexdigest()[:16],
        "chunks": items,
        "faq": {},
    }
    if faq:  # pre-answer the most common questions so they are instant on-device
        device = OfflineAssistant(pack, principal)
        pack["faq"] = {q: device.ask(q)["answer"] for q in faq}
    return pack


class OfflineAssistant:
    def __init__(self, pack: dict, principal: Principal, min_retrieval: float = 0.12, min_grounding: float = 0.6) -> None:
        self.principal = principal
        self.pack = pack
        chunks = [Chunk(**c) for c in pack["chunks"]]
        self.index = LocalHybridIndex(chunks, MockEmbedder())
        self.llm = MockLLM()
        self.state = SessionState()
        self.outbox: list[dict] = []
        self.min_retrieval, self.min_grounding = min_retrieval, min_grounding

    def ask(self, question: str, channel: str = "voice") -> dict:
        t0 = time.perf_counter()
        faq = self.pack.get("faq", {})
        if question in faq:
            return {"answer": faq[question], "source": "faq", "queued": False,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
        d = pre_check(question, "internal", self.state)
        if not d.escalate:
            hits = self.index.search(question, self.principal, top_k=3)
            raw = self.llm.answer(question, hits, channel)
            rep = grounding.check(raw, hits) if raw != "NO_ANSWER" else grounding.GroundingReport(0.0, 0)
            d = post_check(hits[0].score if hits else 0.0, rep.score, raw == "NO_ANSWER",
                           self.min_retrieval, self.min_grounding, "internal")
            if not d.escalate:
                return {"answer": raw, "source": "offline_pack", "queued": False,
                        "citations": [hits[n - 1].chunk.label for n in rep.cited],
                        "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
        self.outbox.append({"question": question, "reason": d.reason, "route": d.route,
                            "priority": d.priority, "queued_at": int(time.time())})
        msg = d.message
        if d.reason == "safety_critical":
            msg += " No signal: use the site radio or the emergency number on your ID badge."
        else:
            msg += " You're offline, so I've queued it and it will be sent when you're back in coverage."
        return {"answer": msg, "source": "escalation", "queued": True, "reason": d.reason,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
