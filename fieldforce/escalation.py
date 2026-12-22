"""Escalation-to-human rules.

Rules are evaluated in priority order; the first that fires wins. Each rule is
deliberately simple and explainable so support leads can audit why the
assistant handed off (or didn't).
"""
from __future__ import annotations

import itertools
import re
import time
from dataclasses import asdict, dataclass, field

SAFETY_PATTERNS = [
    r"\bgas (leak|smell)\b", r"\bsmell(s|ing)? (of )?(gas|burning)\b", r"\bburning smell\b", r"\bsmoke\b",
    r"\bfire\b(?!\s*(trucks?|department|apparatus|chiefs?|service|station|engines?|and emergency|market|fighters?))", r"\bsparks?\b", r"\barc(ing| flash)\b", r"\b(electric )?shock(ed)?\b", r"\binjur(y|ed)\b",
    r"\bbleeding\b", r"\bunconscious\b", r"\bexposed (live )?(wire|conductor)s?\b",
    # diesel engines
    r"\bfuel (leak|leaking|spray\w*)\b", r"\bleaking fuel\b", r"\bcarbon monoxide\b", r"\bco poisoning\b",
    r"\b(exhaust )?fumes in the (cab|cabin)\b", r"\b(hot|boiling|pressuri[sz]ed) coolant\b",
    r"\bcoolant (spray\w*|burn\w*)\b", r"\b(engine )?runaway\b",
    r"\bbatter(y|ies) (is |are )?(explo\w+|swell\w*|swollen|leaking acid)\b", r"\bswollen batter(y|ies)\b",
]
HUMAN_PATTERNS = [
    r"\b(talk|speak|chat) (to|with) (a |an )?(human|person|agent|someone|engineer|technician)\b",
    r"\b(human|real person|live agent)\b", r"\bescalate\b", r"\bcall me\b",
]
FAILED_FIX_PATTERNS = [r"\b(didn'?t|did not|doesn'?t|does not) (work|help|fix)\b", r"\bstill (not|showing|failing|broken|getting)\b", r"\bsame (error|fault|problem)\b"]
CUSTOMER_POLICY_PATTERNS = [r"\brefund\b", r"\bcompensation\b", r"\blegal\b", r"\bcomplain(t)?\b", r"\bcancel (my )?(contract|subscription)\b", r"\bwarranty claim\b"]


def _any(patterns: list[str], text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in patterns)


@dataclass
class Decision:
    escalate: bool
    reason: str = ""
    route: str = ""  # emergency | supervisor | tier2 | customer_care
    priority: str = "normal"  # p1 | high | normal
    message: str = ""


@dataclass
class SessionState:
    failed_attempts: int = 0
    turns: int = 0


def pre_check(question: str, audience: str, state: SessionState) -> Decision:
    """Rules that fire before retrieval (no point answering)."""
    state.turns += 1
    if _any(SAFETY_PATTERNS, question):
        msg = (
            "This sounds like a safety hazard. Stop work and keep clear. Shut the equipment down and isolate it only if it is safe to do so. "
            if audience == "internal"
            else "For your safety, keep away from the equipment and do not touch it. If there is fire, smoke or a smell of gas, leave the area and call your local emergency number. "
        )
        return Decision(True, "safety_critical", "emergency", "p1", msg + "I'm connecting you to a person now.")
    if _any(HUMAN_PATTERNS, question):
        return Decision(True, "user_requested", "supervisor" if audience == "internal" else "customer_care", "normal",
                        "Sure, I'm handing this to a person with the conversation so far.")
    if audience == "external" and _any(CUSTOMER_POLICY_PATTERNS, question):
        return Decision(True, "policy_topic", "customer_care", "normal",
                        "That needs our customer care team. I've passed on your request with this conversation.")
    if _any(FAILED_FIX_PATTERNS, question):
        state.failed_attempts += 1
        if state.failed_attempts >= 2:
            return Decision(True, "repeated_failure", "tier2" if audience == "internal" else "customer_care", "high",
                            "The documented fixes haven't resolved this, so I'm escalating to a specialist with what you've tried.")
    return Decision(False)


def post_check(top_score: float, grounding: float, no_answer: bool, min_retrieval: float, min_grounding: float, audience: str) -> Decision:
    """Rules that fire after retrieval + generation (quality bar)."""
    route = "tier2" if audience == "internal" else "customer_care"
    if no_answer or top_score < min_retrieval:
        return Decision(True, "not_in_knowledge_base", route, "normal",
                        "I couldn't find this in the approved documentation, so I won't guess. I've raised it with a specialist.")
    if grounding < min_grounding:
        return Decision(True, "low_grounding", route, "normal",
                        "I'm not confident my answer is fully supported by the documentation, so I've asked a specialist to confirm.")
    return Decision(False)


@dataclass
class Ticket:
    id: str
    created: float
    user_id: str
    audience: str
    reason: str
    route: str
    priority: str
    question: str
    transcript: list[dict] = field(default_factory=list)
    status: str = "open"


class TicketQueue:
    """In-memory stand-in for the service desk (Dynamics 365 / ServiceNow)."""

    def __init__(self) -> None:
        self._ids = itertools.count(1001)
        self.tickets: list[Ticket] = []

    def open(self, user_id: str, audience: str, decision: Decision, question: str, transcript: list[dict]) -> Ticket:
        t = Ticket(f"FS-{next(self._ids)}", time.time(), user_id, audience, decision.reason, decision.route,
                   decision.priority, question, transcript[-10:])
        self.tickets.append(t)
        return t

    def as_dicts(self) -> list[dict]:
        return [asdict(t) for t in self.tickets]
