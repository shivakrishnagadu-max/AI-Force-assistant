"""Operational metrics that map to service-excellence / customer-success KPIs.

* latency p50/p95 per channel vs. budget  -> "will technicians tolerate it mid-job?"
* escalation rate by reason               -> quality bar health
* self-service resolution (deflection)    -> Tier-1 queue converted to self-service
* helpful-feedback rate                   -> answer accuracy in the field
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from threading import Lock


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


class Metrics:
    def __init__(self, window: int = 2000) -> None:
        self._lock = Lock()
        self.latency: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self.requests: Counter = Counter()
        self.resolved: Counter = Counter()
        self.escalations: Counter = Counter()
        self.feedback: Counter = Counter()
        self.cache_hits: Counter = Counter()

    def record(self, channel: str, latency_ms: float, escalated: bool, reason: str = "", cached: bool = False) -> None:
        with self._lock:
            self.latency[channel].append(latency_ms)
            self.requests[channel] += 1
            if escalated:
                self.escalations[f"{channel}:{reason}"] += 1
            else:
                self.resolved[channel] += 1
            if cached:
                self.cache_hits[channel] += 1

    def record_feedback(self, helpful: bool) -> None:
        with self._lock:
            self.feedback["helpful" if helpful else "not_helpful"] += 1

    def snapshot(self, budgets: dict[str, float]) -> dict:
        with self._lock:
            out = {}
            for ch, n in self.requests.items():
                lat = list(self.latency[ch])
                p95 = percentile(lat, 0.95)
                out[ch] = {
                    "requests": n,
                    "self_resolved_rate": round(self.resolved[ch] / n, 3),
                    "cache_hit_rate": round(self.cache_hits[ch] / n, 3),
                    "latency_p50_ms": round(percentile(lat, 0.5), 1),
                    "latency_p95_ms": round(p95, 1),
                    "latency_budget_ms": budgets.get(ch),
                    "within_budget": p95 <= budgets.get(ch, float("inf")),
                }
            fb = sum(self.feedback.values())
            return {
                "channels": out,
                "escalations": dict(self.escalations),
                "helpful_rate": round(self.feedback["helpful"] / fb, 3) if fb else None,
            }
