"""Create the Azure AI Search index and upload the knowledge base.

    python -m scripts.ingest_azure_search

Needs AZURE_SEARCH_* and AZURE_OPENAI_* (embeddings) in .env. Not exercised
by the offline tests.
"""
from __future__ import annotations

import httpx

from fieldforce.config import settings
from fieldforce.rag.embeddings import AzureEmbedder
from fieldforce.rag.store import load_all

API = "2024-07-01"


def index_schema(dim: int) -> dict:
    s = lambda n, **kw: {"name": n, "type": "Edm.String", **kw}
    return {
        "name": settings.search_index,
        "fields": [
            s("id", key=True, filterable=True),
            s("doc_id", filterable=True),
            s("title", searchable=True),
            s("section", searchable=True),
            s("text", searchable=True, analyzer="en.microsoft"),
            s("media", filterable=True, facetable=True),
            s("journey", filterable=True, facetable=True),
            s("product", filterable=True),
            {"name": "allowed_roles", "type": "Collection(Edm.String)", "filterable": True},
            s("url"), s("timestamp"),
            {"name": "vector", "type": "Collection(Edm.Single)", "searchable": True,
             "dimensions": dim, "vectorSearchProfile": "default"},
        ],
        "vectorSearch": {
            "algorithms": [{"name": "hnsw", "kind": "hnsw"}],
            "profiles": [{"name": "default", "algorithm": "hnsw"}],
        },
    }


def main() -> None:
    base = settings.search_endpoint.rstrip("/")
    h = {"api-key": settings.search_api_key}
    chunks = load_all(settings.data_dir)
    emb = AzureEmbedder()
    vectors = []
    for i in range(0, len(chunks), 16):
        batch = chunks[i : i + 16]
        vectors += emb.embed([c.title + ". " + c.text for c in batch])
    with httpx.Client(timeout=60) as http:
        r = http.put(f"{base}/indexes/{settings.search_index}?api-version={API}", headers=h,
                     json=index_schema(len(vectors[0])))
        r.raise_for_status()
        docs = []
        for c, v in zip(chunks, vectors):
            d = c.citation() | {"text": c.text, "vector": v, "@search.action": "mergeOrUpload"}
            d["id"] = d["id"].replace("#", "_")  # keys allow letters, digits, _ - =
            docs.append(d)
        r = http.post(f"{base}/indexes/{settings.search_index}/docs/index?api-version={API}", headers=h,
                      json={"value": docs})
        r.raise_for_status()
    print(f"uploaded {len(docs)} chunks to {settings.search_index}")


if __name__ == "__main__":
    main()
