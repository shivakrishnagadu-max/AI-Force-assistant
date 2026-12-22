"""Answer generation.

``AzureChatLLM`` calls a chat deployment in Azure AI Foundry / Azure OpenAI with
a strict grounding prompt. ``MockLLM`` is extractive: it composes the answer
from source sentences, so it is grounded by construction and runs offline.
"""
from __future__ import annotations

import re

from ..config import settings
from .retriever import Hit
from .text import sentences, tokens

STYLES = {
    # channel -> (instructions, max sentences for the extractive generator)
    "web": ("Give numbered steps where a procedure applies. Include torque values, part numbers and warnings verbatim.", 5),
    "voice": ("The technician is listening hands-free mid-job. Answer in at most 3 short spoken sentences, no markdown, no lists. Say the most important action first.", 3),
    "customer": ("You are speaking to an end customer. Use plain language. Never give instructions that require opening equipment or a service login.", 4),
}

SYSTEM = """You are a field-service assistant for industrial equipment.
Answer ONLY from the numbered sources. Cite every sentence with [n].
If the sources do not contain the answer, reply exactly: NO_ANSWER.
Never invent part numbers, torque values, voltages or error codes.
Repeat any safety warning that appears in the sources you use.
{style}"""


def _sources_block(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] {h.chunk.label}\n{h.chunk.text}" for i, h in enumerate(hits, 1))


def _label(s: str) -> bool:
    """A short title-case line such as a table row name ("Flashing Red Stop Engine Lamp")."""
    words = re.findall(r"[A-Za-z][\w/'-]*", s)
    caps = sum(w[0].isupper() for w in words)
    return 2 <= len(words) <= 10 and caps / len(words) > 0.7 and not s.rstrip().endswith(("?", "!"))


def _readable(text: str, skip: str = "") -> list[str]:
    """Sentences fit to read out. PDF tables put a row's name on its own line: join it to the
    description that follows ("Name: Indicates ..."); drop stubs such as "It should"."""
    out: list[str] = []
    label = ""
    for s in sentences(text):
        if s.rstrip(".").lower() == skip:
            continue
        if _label(s):
            label = s.rstrip(". ")
            continue
        if len(re.findall(r"[A-Za-z][\w/'-]*", s)) < 3:
            continue
        out.append(f"{label}: {s}" if label else s)
        label = ""
    if out and not out[-1].rstrip().endswith((".", "!", "?", ":", ")")):
        out[-1] = out[-1].rstrip() + "…"  # the chunk window cut this sentence; say so
    return out


class MockLLM:
    name = "mock-extractive"

    def answer(self, question: str, hits: list[Hit], channel: str = "web", history: list[dict] | None = None) -> str:
        if not hits:
            return "NO_ANSWER"
        q = set(tokens(question))
        limit = STYLES.get(channel, STYLES["web"])[1]
        best = hits[0]
        picked: list[tuple[int, str]] = []
        heading = best.chunk.section.strip().rstrip(".").lower()
        sents = _readable(best.chunk.text, skip=heading)
        # start at the sentence that best matches the question (first one on ties), keep source order;
        # PDF pages hold many unrelated rows, so "first sentence with any overlap" is not enough
        overlaps = [len(q & set(tokens(s))) for s in sents]
        start = overlaps.index(max(overlaps)) if overlaps and max(overlaps) else 0
        for s in sents[start : start + limit]:
            picked.append((1, s))
        # add one strongly-matching sentence from the runner-up source, if any
        if len(picked) < limit and len(hits) > 1:
            cand = max(
                ((len(q & set(tokens(s))), s) for s in _readable(hits[1].chunk.text)), default=(0, "")
            )
            if cand[0] >= 2:
                picked.append((2, cand[1]))
        # safety lines are always surfaced, even if the limit is reached
        for h_i, h in enumerate(hits[:2], 1):
            for s in sentences(h.chunk.text):
                lone_marker = s.rstrip(".:! ").upper() in {"WARNING", "DANGER", "CAUTION"}
                if not lone_marker and s.upper().startswith(("WARNING", "DANGER", "CAUTION")) \
                        and all(s != p for _, p in picked):
                    picked.insert(0, (h_i, s))
                    break
        return " ".join(f"{s} [{i}]" for i, s in picked)


class AzureChatLLM:
    name = "azure-openai"

    def __init__(self) -> None:
        import httpx

        self._http = httpx.Client(timeout=30)

    def answer(self, question: str, hits: list[Hit], channel: str = "web", history: list[dict] | None = None) -> str:
        if not hits:
            return "NO_ANSWER"
        style = STYLES.get(channel, STYLES["web"])[0]
        messages = [{"role": "system", "content": SYSTEM.format(style=style)}]
        messages += (history or [])[-6:]
        messages.append({"role": "user", "content": f"Sources:\n{_sources_block(hits)}\n\nQuestion: {question}"})
        url = (
            f"{settings.azure_openai_endpoint.rstrip('/')}/openai/deployments/{settings.chat_deployment}"
            f"/chat/completions?api-version={settings.azure_openai_api_version}"
        )
        r = self._http.post(
            url,
            headers={"api-key": settings.azure_openai_api_key},
            json={"messages": messages, "temperature": 0, "max_tokens": 180 if channel == "voice" else 500},
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def get_llm():
    return AzureChatLLM() if settings.llm_mode == "azure" else MockLLM()
