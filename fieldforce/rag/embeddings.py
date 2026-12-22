"""Embedding providers.

* ``MockEmbedder`` – deterministic hashed bag of words + bigrams. Good enough to
  exercise the pipeline offline and on a technician's device.
* ``AzureEmbedder`` – Azure OpenAI / AI Foundry embeddings deployment.
"""
from __future__ import annotations

import hashlib
import math

from ..config import settings
from .text import tokens

DIM = 768


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


class MockEmbedder:
    dim = DIM

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * DIM
            toks = [_stem(w) for w in tokens(t)]
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for f in feats:
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                v[h % DIM] += 1.0 if "_" not in f else 0.5
            out.append(_norm(v))
        return out


class AzureEmbedder:
    def __init__(self) -> None:
        import httpx

        self._client = httpx.Client(timeout=20)
        self.dim = 1536

    def embed(self, texts: list[str]) -> list[list[float]]:
        url = (
            f"{settings.azure_openai_endpoint.rstrip('/')}/openai/deployments/"
            f"{settings.embedding_deployment}/embeddings?api-version={settings.azure_openai_api_version}"
        )
        r = self._client.post(url, headers={"api-key": settings.azure_openai_api_key}, json={"input": texts})
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]


def get_embedder():
    return AzureEmbedder() if settings.llm_mode == "azure" else MockEmbedder()
