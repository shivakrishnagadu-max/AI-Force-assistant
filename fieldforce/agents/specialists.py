"""Specialist agents for customer self-service.

Each agent owns one modality of the knowledge base and returns a grounded
answer with its own confidence. They are plain Python so they can be used
directly by the built-in orchestrator or wrapped as AutoGen tools.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..auth import Principal
from ..rag import grounding
from ..rag.retriever import Hit


@dataclass
class AgentResult:
    agent: str
    answer: str
    hits: list[Hit] = field(default_factory=list)
    grounding: float = 0.0
    top_score: float = 0.0
    cited: list[int] = field(default_factory=list)

    @property
    def confidence(self) -> float:
        if self.answer == "NO_ANSWER" or not self.hits:
            return 0.0
        # grounding only counts if retrieval actually found relevant material
        return round(self.grounding * min(self.top_score / 0.3, 1.0), 3)


class _Specialist:
    name = "specialist"
    media: set[str] = set()
    description = ""

    def __init__(self, index, llm) -> None:
        self.index, self.llm = index, llm

    def run(self, question: str, principal: Principal, query_vector=None) -> AgentResult:
        hits = self.index.search(question, principal, top_k=3, media=self.media, query_vector=query_vector)
        raw = self.llm.answer(question, hits, "customer")
        if raw == "NO_ANSWER" or not hits:
            return AgentResult(self.name, "NO_ANSWER", hits)
        rep = grounding.check(raw, hits)
        return AgentResult(self.name, self.decorate(raw, hits, rep.cited), hits, rep.score, hits[0].score, rep.cited)

    def decorate(self, answer: str, hits: list[Hit], cited: list[int]) -> str:
        return answer


class DocumentAgent(_Specialist):
    name = "document_agent"
    media = {"doc"}
    description = "Answers from product manuals, user guides and FAQs."


class VideoAgent(_Specialist):
    name = "video_agent"
    media = {"video"}
    description = "Finds the exact moment in how-to and troubleshooting videos."

    def decorate(self, answer, hits, cited):
        if not cited:
            return answer
        c = hits[cited[0] - 1].chunk
        h, m, s = (int(x) for x in (c.timestamp or "0:0:0").split(":"))
        shown = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
        # the source card links to the exact second; the text just says where to look
        return f"{answer} Watch from {shown} in \"{c.title}\"."


class WebAgent(_Specialist):
    """Allow-listed web content: service status, bulletins, recalls, store hours.

    In production this wraps Grounding with Bing restricted to the company's
    own domains; here it reads the mirrored pages under data/web.
    """

    name = "web_agent"
    media = {"web"}
    description = "Checks service status pages, bulletins and announcements."
