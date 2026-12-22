"""Quality-bar evaluation against a golden set.

    python -m evals.run_eval                                   # Voltara demo set
    KB_PROFILE=cummins python -m evals.run_eval evals/golden_cummins.json

Measures, per the assistant's quality bar:
  retrieval hit rate   expected source is among the cited sources
  answer accuracy      required facts present in the answer
  grounding            mean fraction of supported sentences (answered cases)
  escalation accuracy  escalated exactly when it should, for the right reason
  latency p95          per channel, against the budget
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from fieldforce.agents.orchestrator import SupportOrchestrator
from fieldforce.assistant import FieldAssistant
from fieldforce.auth import Principal
from fieldforce.config import settings
from fieldforce.metrics import percentile

BAR = {"retrieval_hit_rate": 0.85, "answer_accuracy": 0.85, "grounding": 0.9, "escalation_accuracy": 0.95}


def run(golden_path: Path = Path(__file__).with_name("golden.json")) -> dict:
    cases = json.loads(golden_path.read_text(encoding="utf-8"))
    a = FieldAssistant()
    support = SupportOrchestrator(a)
    rows, lat = [], defaultdict(list)
    for i, c in enumerate(cases):
        p = Principal(f"eval{i}", "eval", frozenset({c["role"]}))
        if c["channel"] == "customer":
            r = support.handle(p, c["q"])
        else:
            r = a.ask(p, c["q"], c["channel"])
        lat[c["channel"]].append(r["latency_ms"]["total"])
        escalated = r["escalation"] is not None
        reason = (r["escalation"] or {}).get("reason")
        row = {"q": c["q"], "channel": c["channel"], "escalated": escalated, "reason": reason,
               "esc_ok": escalated == c["escalate"] and (not c["escalate"] or reason == c.get("reason"))}
        if not c["escalate"]:
            expected = c["expect_doc"] if isinstance(c["expect_doc"], list) else [c["expect_doc"]]
            row["hit"] = bool(set(expected) & {x["doc_id"] for x in r["citations"]})
            text = r["answer"].lower()
            # each required fact is a string, or a list of acceptable phrasings
            row["accurate"] = not escalated and all(
                any(alt.lower() in text for alt in (m if isinstance(m, list) else [m])) for m in c["must_include"])
            row["grounding"] = (r.get("quality") or {}).get("grounding", 1.0 if not escalated else 0.0)
        rows.append(row)

    answered = [r for r in rows if "hit" in r]
    report = {
        "cases": len(rows),
        "retrieval_hit_rate": round(sum(r["hit"] for r in answered) / len(answered), 3),
        "answer_accuracy": round(sum(r["accurate"] for r in answered) / len(answered), 3),
        "grounding": round(sum(r["grounding"] for r in answered) / len(answered), 3),
        "escalation_accuracy": round(sum(r["esc_ok"] for r in rows) / len(rows), 3),
        "latency_p95_ms": {ch: round(percentile(v, 0.95), 1) for ch, v in lat.items()},
        "failures": [r for r in rows if not r["esc_ok"] or r.get("hit") is False or r.get("accurate") is False],
    }
    budgets = {"web": settings.latency_budget_ms, "voice": settings.voice_latency_budget_ms, "customer": settings.latency_budget_ms}
    report["passed"] = all(report[k] >= v for k, v in BAR.items()) and all(
        report["latency_p95_ms"][ch] <= budgets[ch] for ch in report["latency_p95_ms"])
    return report


if __name__ == "__main__":
    rep = run(Path(sys.argv[1])) if len(sys.argv) > 1 else run()
    print(json.dumps(rep, indent=2))
    sys.exit(0 if rep["passed"] else 1)
