"""Cummins engines profile: ingestion format, diesel safety rules, and (when the
public documents have been fetched) real retrieval against them."""
from pathlib import Path

import pytest

from fieldforce.auth import Principal
from fieldforce.config import ROOT, load_profile
from fieldforce.escalation import SessionState, pre_check
from fieldforce.rag.store import load_manuals
from scripts.fetch_sources import clean, to_markdown

CUMMINS = ROOT / "data" / "cummins"
TECH = Principal("t", "t", frozenset({"technician"}))
CUST = Principal("c", "c", frozenset({"customer"}))


def test_pdf_text_cleanup_fixes_ligatures_and_bullets():
    assert clean("Eﬀiciency  and ﬁlter\n\u2022 Check   oil\n\n") == "Efficiency and filter\n- Check oil"


def test_markdown_keeps_source_url_roles_and_page_numbers(tmp_path):
    src = {"id": "doc1", "title": "Guide: L9", "url": "https://example.com/a.pdf", "product": "l9",
           "journey": "maintenance", "allowed_roles": ["technician", "supervisor"]}
    (tmp_path / "doc1.md").write_text(to_markdown(src, ["First page text here.", "", "Third page."], "ab" * 32),
                                      encoding="utf-8")
    chunks = load_manuals(tmp_path)
    assert {c.section for c in chunks} == {"Page 1", "Page 3"}
    assert all(c.url == "https://example.com/a.pdf" and c.title == "Guide: L9" for c in chunks)
    assert chunks[0].allowed_roles == ["technician", "supervisor"]


@pytest.mark.parametrize("q", ["There is a fuel leak near the injector line", "engine runaway, it won't stop",
                               "hot coolant sprayed on my arm", "smell exhaust fumes in the cab",
                               "the battery is swollen"])
def test_diesel_hazards_escalate(q):
    d = pre_check(q, "internal", SessionState())
    assert d.escalate and d.reason == "safety_critical"


def test_profile_file_is_valid():
    p = load_profile(CUMMINS)
    assert p["name"] == "cummins" and p["examples"]["web"] and p["offline_faq"]


fetched = pytest.mark.skipif(not (CUMMINS / "kb").exists() or not any((CUMMINS / "kb").glob("*.md")),
                             reason="run `python -m scripts.fetch_sources` first")


@pytest.fixture(scope="module")
def cummins_assistant():
    from fieldforce.assistant import FieldAssistant
    from fieldforce.rag.store import load_all

    return FieldAssistant(chunks=load_all(CUMMINS))


@fetched
def test_lamp_question_answered_from_cummins_lamp_guide(cummins_assistant):
    r = cummins_assistant.ask(TECH, "What does the flashing red stop engine lamp mean?")
    assert r["escalation"] is None
    assert r["quality"]["grounding"] >= 0.6
    lamp = [c for c in r["citations"] if c["doc_id"] == "lamp-guide"]
    assert lamp and lamp[0]["url"].startswith("https://mart.cummins.com/") and "Page" in lamp[0]["label"]


@fetched
def test_technician_only_cummins_docs_hidden_from_customers(cummins_assistant):
    hits = cummins_assistant.index.search("DEF filter interval hours", CUST, top_k=20)
    assert hits and all("customer" in h.chunk.allowed_roles for h in hits)


def test_mock_reader_joins_table_labels_and_drops_stubs():
    from fieldforce.rag.llm import _readable

    text = "Flashing Red Stop Engine Lamp. Indicates driver has 30 seconds to stop. It should. Vehicle must not be operated."
    out = _readable(text)
    assert out[0] == "Flashing Red Stop Engine Lamp: Indicates driver has 30 seconds to stop."
    assert "It should." not in out
    assert _readable("The lamp means stop the vehicle")[-1].endswith("…")  # cut by the chunk window


def test_brand_assets_are_served_safely():
    from fastapi.testclient import TestClient

    from fieldforce import api

    c = TestClient(api.app)
    assert "brand" in c.get("/v1/profile").json()
    assert c.get("/brand/..%2F..%2F.env").status_code == 404
    assert c.get("/brand/profile.json").status_code == 404  # only image types
