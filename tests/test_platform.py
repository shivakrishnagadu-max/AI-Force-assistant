from fastapi.testclient import TestClient

from fieldforce.api import app, assistant
from fieldforce.auth import Principal
from fieldforce.rag import grounding
from fieldforce.voice.offline import OfflineAssistant, build_pack
from fieldforce.voice.speech import to_speakable

client = TestClient(app)
TECH = {"Authorization": "Bearer mock:asha:technician"}
SUP = {"Authorization": "Bearer mock:ravi:supervisor"}
CUST = {"Authorization": "Bearer mock:c1:customer"}


# ---------------- auth / RBAC ------------------------------------------------
def test_requires_token():
    assert client.post("/v1/chat", json={"question": "E42"}).status_code == 401


def test_customer_cannot_use_technician_assistant():
    assert client.post("/v1/chat", json={"question": "E42"}, headers=CUST).status_code == 403


def test_technician_cannot_read_metrics():
    assert client.get("/v1/metrics", headers=TECH).status_code == 403


def test_security_trimming_never_returns_internal_docs_to_customers():
    cust = Principal("c", "c", frozenset({"customer"}))
    for q in ["DC terminal torque", "E17 insulation fault", "lockout tagout", "fan connector J7 bulletin"]:
        for h in assistant.index.search(q, cust, top_k=10):
            assert "customer" in h.chunk.allowed_roles, h.chunk.id


# ---------------- Release 1: web assistant ------------------------------------
def test_chat_answers_with_citations_and_grounding():
    r = client.post("/v1/chat", json={"question": "What does error E42 mean?"}, headers=TECH).json()
    assert r["escalation"] is None
    assert "85" in r["answer"]
    assert r["citations"][0]["doc_id"] == "hx-fault-codes"
    assert r["quality"]["grounding"] >= 0.6


def test_out_of_scope_question_escalates_instead_of_guessing():
    r = client.post("/v1/chat", json={"question": "Who won the football world cup?"}, headers=TECH).json()
    assert r["escalation"]["reason"] == "not_in_knowledge_base"
    assert r["ticket_id"].startswith("FS-")


def test_safety_question_escalates_p1():
    r = client.post("/v1/chat", json={"question": "there are sparks coming from the AC terminal"}, headers=TECH).json()
    assert r["escalation"]["reason"] == "safety_critical"
    assert r["escalation"]["priority"] == "p1"


def test_repeated_failed_fix_escalates_to_tier2():
    sid = client.post("/v1/chat", json={"question": "What does error E55 mean?"}, headers=TECH).json()["session_id"]
    r1 = client.post("/v1/chat", json={"question": "that didn't work, still showing E55", "session_id": sid}, headers=TECH).json()
    r2 = client.post("/v1/chat", json={"question": "still not fixed, same error", "session_id": sid}, headers=TECH).json()
    assert r1["escalation"] is None or r1["escalation"]["reason"] != "repeated_failure"
    assert r2["escalation"]["reason"] == "repeated_failure"


def test_cache_hit_and_scope_by_role():
    q = {"question": "What is the lockout tagout procedure?"}
    first = client.post("/v1/chat", json=q, headers=TECH).json()
    second = client.post("/v1/chat", json=q, headers=TECH).json()
    assert not first["cached"] and second["cached"]
    sup = client.post("/v1/chat", json=q, headers=SUP).json()
    assert not sup["cached"]  # different role scope -> separate cache partition


# ---------------- Release 2: voice + offline ----------------------------------
def test_voice_returns_short_speakable_answer():
    r = client.post("/v1/voice", json={"text": "torque for the DC terminal bolts"}, headers=TECH).json()
    assert "12" in r["speak"] and "[" not in r["speak"]
    assert all(c["media"] in {"doc", "video"} for c in r["citations"])  # no web pages on voice


def test_speakable_expands_units_and_codes():
    s = to_speakable("Tighten to 12 Nm at 40 A. Clear E42. [1]")
    assert s == "Tighten to 12 newton metres at 40 amps. Clear E 4 2."


def test_offline_pack_is_role_scoped_and_works_without_network():
    tech = Principal("t", "t", frozenset({"technician"}))
    pack = build_pack(assistant.chunks, tech, faq=["What does error E42 mean?"])
    assert pack["chunks"] and all(c["media"] == "doc" for c in pack["chunks"])
    device = OfflineAssistant(pack, tech)
    assert device.ask("What does error E42 mean?")["source"] == "faq"
    r = device.ask("insulation resistance for E17")
    assert r["source"] == "offline_pack" and "insulation" in r["answer"].lower()
    q = device.ask("I can smell gas near the unit")
    assert q["queued"] and device.outbox[0]["reason"] == "safety_critical"


def test_offline_sync_creates_tickets():
    r = client.post("/v1/offline/sync", json={"items": [{"question": "q", "reason": "not_in_knowledge_base"}]}, headers=TECH).json()
    assert r["synced"] == 1 and r["ticket_ids"][0].startswith("FS-")


# ---------------- Release 3: customer self-service -----------------------------
def test_customer_video_question_routes_to_video_agent():
    r = client.post("/v1/support", json={"question": "Show me how to clean the air filter"}, headers=CUST).json()
    assert r["resolved_by"] == "video_agent" and "Watch from" in r["answer"]


def test_customer_status_question_routes_to_web_agent():
    r = client.post("/v1/support", json={"question": "Is there an outage with the app?"}, headers=CUST).json()
    assert r["resolved_by"] == "web_agent"


def test_customer_internal_question_is_handed_off():
    r = client.post("/v1/support", json={"question": "What is the torque for the DC terminal bolts?"}, headers=CUST).json()
    assert r["resolved_by"] == "human" and r["ticket_id"]


def test_customer_refund_goes_to_customer_care():
    r = client.post("/v1/support", json={"question": "I want a refund"}, headers=CUST).json()
    assert r["escalation"]["route"] == "customer_care"


# ---------------- quality bar -------------------------------------------------
def test_grounding_rejects_invented_numbers():
    hits = assistant.index.search("E42", Principal("t", "t", frozenset({"technician"})), top_k=1)
    good = grounding.check("E42 means the heatsink temperature exceeded 85 C. [1]", hits)
    bad = grounding.check("E42 means the heatsink temperature exceeded 95 C. [1]", hits)
    uncited = grounding.check("E42 means the heatsink temperature exceeded 85 C.", hits)
    assert good.score == 1.0 and bad.score == 0.0 and uncited.score == 0.0


def test_metrics_report_latency_against_budget():
    m = client.get("/v1/metrics", headers=SUP).json()
    assert m["channels"]["web"]["within_budget"] is True
    assert "latency_p95_ms" in m["channels"]["web"]
