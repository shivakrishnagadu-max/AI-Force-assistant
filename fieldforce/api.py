"""HTTP API for the three releases.

Release 1  /v1/chat            secure web assistant for technicians (Entra RBAC)
Release 2  /v1/voice           voice-first assistant; /v1/offline/* packs + sync
           /v1/realtime        speech-to-speech over WebSocket (GPT-4o Realtime)
Release 3  /v1/support         customer self-service (multi-agent Tier-1)
Ops        /v1/metrics, /v1/tickets, /v1/feedback, /health

Run:  uvicorn fieldforce.api:app --reload
"""
from __future__ import annotations

import base64
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agents.orchestrator import SupportOrchestrator
from .assistant import FieldAssistant
from .auth import ADMIN, CUSTOMER, SUPERVISOR, TECHNICIAN, AuthError, Principal, authenticate
from .config import load_profile, settings
from .escalation import Decision
from .voice.offline import build_pack
from .voice.realtime import RealtimeSession, authenticate_ws, make_upstream
from .voice.speech import get_speech, to_speakable

PROFILE = load_profile()
app = FastAPI(title=PROFILE.get("app_title", "AI Field Force Assistant"), version="1.1.0")
assistant = FieldAssistant()
support = SupportOrchestrator(assistant)
speech = get_speech()
WEB = Path(__file__).resolve().parent.parent / "web"


def principal(authorization: str | None = Header(default=None)) -> Principal:
    try:
        return authenticate(authorization)
    except AuthError as e:
        raise HTTPException(401, str(e), headers={"WWW-Authenticate": "Bearer"})


def require(*roles: str):
    def dep(p: Principal = Depends(principal)) -> Principal:
        if not p.has_any(*roles, ADMIN):
            raise HTTPException(403, f"requires one of roles: {', '.join(roles)}")
        return p

    return dep


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    session_id: str | None = None


class VoiceAsk(BaseModel):
    text: str | None = None  # already-transcribed (device STT) ...
    audio_b64: str | None = None  # ... or 16 kHz WAV for server STT
    session_id: str | None = None
    want_audio: bool = False


class Feedback(BaseModel):
    session_id: str
    helpful: bool
    comment: str = ""


class Outbox(BaseModel):
    items: list[dict]


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})  # always pick up UI updates


@app.get("/v1/profile")
def profile():
    """Public: title, disclaimer and example questions for the active knowledge base."""
    return {k: PROFILE.get(k) for k in ("name", "app_title", "disclaimer", "examples", "brand")}


BRAND_TYPES = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}


@app.get("/brand/{name}")
def brand_asset(name: str):
    """Public: logo and other brand files from <data_dir>/brand (flat names only)."""
    path = (settings.data_dir / "brand" / name).resolve()
    if path.parent != (settings.data_dir / "brand").resolve() or path.suffix.lower() not in BRAND_TYPES or not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type=BRAND_TYPES[path.suffix.lower()],
                        headers={"Cache-Control": "public, max-age=3600", "Content-Security-Policy": "script-src 'none'"})


@app.get("/health")
def health():
    return {"status": "ok", "profile": PROFILE.get("name"), "chunks": len(assistant.chunks), "llm": settings.llm_mode,
            "search": settings.search_mode, "auth": settings.auth_mode, "agents": settings.agents_mode,
            "realtime": settings.realtime_mode}


# ---------------- Release 1: secure web assistant -------------------------
@app.post("/v1/chat")
def chat(body: Ask, p: Principal = Depends(require(TECHNICIAN, SUPERVISOR))):
    return assistant.ask(p, body.question, "web", body.session_id)


# ---------------- Release 2: voice-first + offline ---------------------------
@app.post("/v1/voice")
def voice(body: VoiceAsk, p: Principal = Depends(require(TECHNICIAN, SUPERVISOR))):
    if body.text:
        transcript = body.text
    elif body.audio_b64:
        transcript = speech.transcribe(base64.b64decode(body.audio_b64))
    else:
        raise HTTPException(422, "send text or audio_b64")
    if not transcript.strip():
        return {"transcript": "", "speak": "Sorry, I didn't catch that. Please say it again."}
    out = assistant.ask(p, transcript, "voice", body.session_id)
    out["transcript"] = transcript
    out["speak"] = to_speakable(out["answer"])
    if body.want_audio:
        out["audio_b64"] = base64.b64encode(speech.synthesize(out["speak"])).decode()
        out["audio_content_type"] = speech.content_type
    return out


@app.websocket("/v1/realtime")
async def realtime(ws: WebSocket):
    """Speech-to-speech with GPT-4o Realtime; RAG runs server-side as a tool."""
    await ws.accept()
    p = await authenticate_ws(ws)
    if p is None:
        return
    await RealtimeSession(assistant, p, ws, make_upstream()).run()
    try:
        await ws.close()
    except RuntimeError:
        pass  # already closed by the client


@app.get("/v1/offline/pack")
def offline_pack(products: str = "", p: Principal = Depends(require(TECHNICIAN, SUPERVISOR))):
    prods = {x.strip() for x in products.split(",") if x.strip()} or None
    return build_pack(assistant.chunks, p, prods, PROFILE.get("offline_faq") or None)


@app.post("/v1/offline/sync")
def offline_sync(body: Outbox, p: Principal = Depends(require(TECHNICIAN, SUPERVISOR))):
    ids = []
    for item in body.items[:100]:
        d = Decision(True, item.get("reason", "offline_queued"), item.get("route", "tier2"),
                     item.get("priority", "normal"), "")
        ids.append(assistant.tickets.open(p.user_id, "internal", d, item.get("question", ""), []).id)
    return {"synced": len(ids), "ticket_ids": ids}


# ---------------- Release 3: customer self-service -------------------------
@app.post("/v1/support")
def customer_support(body: Ask, p: Principal = Depends(require(CUSTOMER))):
    return support.handle(p, body.question, body.session_id)


# ---------------- Ops ---------------------------------------------------------
@app.post("/v1/feedback")
def feedback(body: Feedback, p: Principal = Depends(principal)):
    assistant.metrics.record_feedback(body.helpful)
    return {"ok": True}


@app.get("/v1/metrics")
def metrics(p: Principal = Depends(require(SUPERVISOR))):
    snap = assistant.metrics.snapshot({"web": settings.latency_budget_ms, "voice": settings.voice_latency_budget_ms,
                                       "customer": settings.latency_budget_ms,
                                       "realtime": settings.realtime_first_audio_budget_ms})
    snap["cache"] = {"hit_rate": round(assistant.cache.hit_rate, 3)}
    snap["open_tickets"] = sum(t.status == "open" for t in assistant.tickets.tickets)
    return snap


@app.get("/v1/tickets")
def tickets(p: Principal = Depends(require(SUPERVISOR))):
    return assistant.tickets.as_dicts()
