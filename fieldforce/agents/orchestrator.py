"""Tier-1 customer self-service orchestrator.

    customer question
      -> escalation pre-checks (safety, asked for human, refunds/complaints)
      -> router picks specialist(s): document / video / web
      -> specialists run, each returns a grounded answer + confidence
      -> verifier keeps the best answer that clears the quality bar
      -> otherwise hand off to a human with the full trace (ticket)

``AGENTS_MODE=builtin`` (default) runs this deterministic orchestrator.
``AGENTS_MODE=autogen`` runs the same specialists as tools inside an AutoGen
SelectorGroupChat (see autogen_team.py).
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import asdict

from ..assistant import FieldAssistant
from ..auth import Principal
from ..config import settings
from ..escalation import post_check, pre_check
from .specialists import AgentResult, DocumentAgent, VideoAgent, WebAgent

VIDEO_HINTS = r"\b(show me|video|watch|demonstrat\w*|how do i (replace|install|fit|change|reset|clean))\b"
WEB_HINTS = r"\b(outage|status|down|known issue|bulletin|recall|announcement|opening hours|store|service area|maintenance window|update released|firmware release)\b"


MEDIA_AGENT = {"doc": "document_agent", "video": "video_agent", "web": "web_agent"}


def route(question: str) -> list[str]:
    q = question.lower()
    order = []
    if re.search(WEB_HINTS, q):
        order.append("web_agent")
    if re.search(VIDEO_HINTS, q):
        order.append("video_agent")
    order.append("document_agent")
    for extra in ("video_agent", "web_agent"):  # fan-out fallback, cheapest first
        if extra not in order:
            order.append(extra)
    return order


class SupportOrchestrator:
    def __init__(self, assistant: FieldAssistant) -> None:
        self.a = assistant
        self.agents = {
            "document_agent": DocumentAgent(assistant.index, assistant.llm),
            "video_agent": VideoAgent(assistant.index, assistant.llm),
            "web_agent": WebAgent(assistant.index, assistant.llm),
        }
        self._autogen = None
        if settings.agents_mode == "autogen":
            from .autogen_team import AutoGenSupportTeam

            self._autogen = AutoGenSupportTeam(self.agents)

    def handle(self, principal: Principal, question: str, session_id: str | None = None) -> dict:
        t0 = time.perf_counter()
        session_id = session_id or uuid.uuid4().hex[:12]
        a = self.a
        a.history[session_id].append({"role": "user", "content": question})
        trace: list[dict] = []

        d = pre_check(question, "external", a.sessions[session_id])
        if d.escalate:
            trace.append({"step": "pre_check", "fired": d.reason})
            return self._handoff(principal, session_id, question, d, trace, t0)

        if self._autogen is not None:
            out = self._autogen.run(question, principal)
            trace.extend(out["trace"])
            best = out["result"]
        else:
            qv = a.index.embedder.embed([question])[0]
            plan = route(question)
            led_by = "keywords"
            if plan[0] == "document_agent":
                # no explicit hint ("show me", "bulletin"...): lead with the agent that owns the best match
                # across all media, so a video- or web-only answer isn't pre-empted by a weak manual hit
                top = a.index.search(question, principal, top_k=1, query_vector=qv)
                lead = MEDIA_AGENT.get(top[0].chunk.media) if top else None
                if lead and lead != plan[0]:
                    plan.remove(lead)
                    plan.insert(0, lead)
                led_by = "retrieval"
            trace.append({"step": "route", "plan": plan, "led_by": led_by})
            best: AgentResult | None = None
            for name in plan:
                r = self.agents[name].run(question, principal, qv)
                trace.append({"step": "agent", "agent": name, "confidence": r.confidence,
                              "grounding": round(r.grounding, 3), "top_score": round(r.top_score, 3)})
                if best is None or r.confidence > best.confidence:
                    best = r
                # stop fanning out once an agent is confident (saves latency + tokens)
                if r.confidence >= 0.75:
                    break

        top = best.top_score if best else 0.0
        g = best.grounding if best else 0.0
        d = post_check(top, g, best is None or best.answer == "NO_ANSWER", settings.min_retrieval_score,
                       settings.min_grounding, "external")
        trace.append({"step": "verify", "selected": best.agent if best else None, "passed": not d.escalate})
        if d.escalate:
            return self._handoff(principal, session_id, question, d, trace, t0)

        citations = [{"n": n, "label": best.hits[n - 1].chunk.label, "url": best.hits[n - 1].chunk.url,
                      "media": best.hits[n - 1].chunk.media, "timestamp": best.hits[n - 1].chunk.timestamp,
                      "doc_id": best.hits[n - 1].chunk.doc_id}
                     for n in best.cited]
        a.history[session_id].append({"role": "assistant", "content": best.answer})
        ms = round((time.perf_counter() - t0) * 1000, 1)
        a.metrics.record("customer", ms, False)
        return {"session_id": session_id, "answer": best.answer, "resolved_by": best.agent, "citations": citations,
                "confidence": best.confidence, "escalation": None, "ticket_id": None, "trace": trace,
                "latency_ms": {"total": ms}}

    def _handoff(self, principal, session_id, question, d, trace, t0) -> dict:
        ticket = self.a.tickets.open(principal.user_id, "external", d, question, self.a.history[session_id])
        self.a.history[session_id].append({"role": "assistant", "content": d.message})
        ms = round((time.perf_counter() - t0) * 1000, 1)
        self.a.metrics.record("customer", ms, True, d.reason)
        return {"session_id": session_id, "answer": d.message, "resolved_by": "human", "citations": [],
                "confidence": 0.0, "escalation": asdict(d), "ticket_id": ticket.id, "trace": trace,
                "latency_ms": {"total": ms}}
