"""Grounding check: is every answer sentence supported by a cited source?

A sentence counts as supported when enough of its content words appear in the
source it cites, and any numbers / codes it states (torque values, part
numbers, error codes, voltages) appear verbatim in that source. Unsupported
numbers are the most dangerous hallucination in field service, so a single
one fails the sentence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .retriever import Hit
from .text import sentences, tokens

_CITE = re.compile(r"\[(\d+)\]")
_NUMERIC = re.compile(r"\b(?=[A-Za-z\-]*\d)[A-Za-z0-9][A-Za-z0-9.\-/]*\b")


@dataclass
class GroundingReport:
    score: float  # fraction of sentences supported
    sentences: int
    unsupported: list[str] = field(default_factory=list)
    bad_citations: list[int] = field(default_factory=list)
    cited: list[int] = field(default_factory=list)


def check(answer: str, hits: list[Hit], min_overlap: float = 0.6) -> GroundingReport:
    sents = sentences(answer)
    if not sents:
        return GroundingReport(0.0, 0)
    unsupported, bad, cited_all = [], set(), set()
    ok = 0
    for s in sents:
        cites = [int(n) for n in _CITE.findall(s)]
        valid = [n for n in cites if 1 <= n <= len(hits)]
        bad.update(n for n in cites if n not in valid)
        cited_all.update(valid)
        if not valid:
            unsupported.append(s)
            continue
        src = " ".join(hits[n - 1].chunk.text for n in valid)
        src_tokens = set(tokens(src, keep_stop=True))
        words = [w for w in tokens(_CITE.sub("", s))]
        overlap = (sum(w in src_tokens for w in words) / len(words)) if words else 1.0
        nums = {n.rstrip(".").lower() for n in _NUMERIC.findall(_CITE.sub("", s))}
        nums_ok = all(n in src.lower() for n in nums)
        if overlap >= min_overlap and nums_ok:
            ok += 1
        else:
            unsupported.append(s)
    return GroundingReport(ok / len(sents), len(sents), unsupported, sorted(bad), sorted(cited_all))


def check_spoken(answer: str, hits: list[Hit], min_overlap: float = 0.6) -> GroundingReport:
    """Grounding for speech, where the model doesn't say citation markers.

    Each sentence is checked against all the sources the tool returned this
    turn; numbers must still appear verbatim in at least one source.
    """
    sents = sentences(answer)
    if not sents or not hits:
        return GroundingReport(0.0, len(sents))
    src = " ".join(h.chunk.text for h in hits)
    src_l = src.lower()
    src_tokens = set(tokens(src, keep_stop=True))
    ok, unsupported = 0, []
    for s in sents:
        words = tokens(s)
        overlap = (sum(w in src_tokens for w in words) / len(words)) if words else 1.0
        nums = {n.rstrip(".").lower() for n in _NUMERIC.findall(s)}
        if overlap >= min_overlap and all(n in src_l for n in nums):
            ok += 1
        else:
            unsupported.append(s)
    return GroundingReport(ok / len(sents), len(sents), unsupported, [], list(range(1, len(hits) + 1)))
