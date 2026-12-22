"""Realtime speech-to-speech voice channel (GPT-4o Realtime on Azure AI Foundry).

    browser mic --pcm16--> /v1/realtime (this relay) <--ws--> Azure OpenAI Realtime
                <--audio--                            tools run here, not in the browser

Why a server-side relay instead of the browser talking to Azure directly:
* the Azure key never reaches the device, and Entra roles are enforced per session;
* RAG runs as a tool *on the server*, so retrieval is security-trimmed exactly like
  the web and voice channels and the model only sees sources the caller may read;
* the client cannot change the instructions or tools (session.update is blocked),
  or inject fake tool results;
* safety phrases in the live transcript cancel whatever the model is saying and
  force the safety hand-off, the same rules as every other channel;
* each spoken answer is grounding-checked against the sources the tool returned,
  and the result is shown on screen and counted in metrics.

Targets the Azure OpenAI Realtime *preview* protocol (api-version 2024-10-01-preview,
deployment gpt-4o-realtime-preview / gpt-4o-mini-realtime-preview). The browser
also accepts the GA event names (response.output_audio.*).
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict

from ..auth import CUSTOMER, AuthError, Principal, authenticate
from ..config import settings
from ..escalation import Decision, SessionState, pre_check
from ..rag import grounding

INSTRUCTIONS = """You are a hands-free voice assistant for field technicians servicing Voltara equipment.
The technician is mid-job and listening, not reading.
For ANY technical question, call search_knowledge_base first and answer ONLY from the sources it returns.
Speak at most three short sentences. Say the most important action first.
If a source contains a WARNING, say the warning before anything else.
Say numbers, torque values, part numbers and error codes exactly as written in the sources. Never estimate them.
If the tool returns status not_found, say the message in its "say" field and nothing else.
If the technician asks for a person, or you cannot help, call escalate_to_human.
Do not read out source numbers, URLs or markdown."""

TOOLS = [
    {
        "type": "function",
        "name": "search_knowledge_base",
        "description": "Search approved manuals, fault-code references, safety procedures and video transcripts. "
                       "Call this before answering any technical question.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "The technician's question, self-contained."}},
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "escalate_to_human",
        "description": "Hand the conversation to a human specialist and open a ticket.",
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
]

# Client -> model events the relay lets through. Everything else is rejected.
ALLOWED_FROM_CLIENT = {
    "input_audio_buffer.append", "input_audio_buffer.commit", "input_audio_buffer.clear",
    "conversation.item.create", "conversation.item.truncate", "response.create", "response.cancel",
}
AUDIO_DELTAS = {"response.audio.delta", "response.output_audio.delta"}
TEXT_DELTAS = {"response.audio_transcript.delta", "response.output_audio_transcript.delta", "response.text.delta"}
TRANSCRIPT_DONE = {"response.audio_transcript.done", "response.output_audio_transcript.done"}


def session_config() -> dict:
    return {
        "type": "session.update",
        "session": {
            "modalities": ["text", "audio"],
            "instructions": INSTRUCTIONS,
            "voice": settings.realtime_voice,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "input_audio_transcription": {"model": "whisper-1"},
            # server VAD gives natural turn-taking and lets the technician interrupt (barge-in)
            "turn_detection": {"type": "server_vad", "threshold": 0.5, "prefix_padding_ms": 300,
                               "silence_duration_ms": 500},
            "tools": TOOLS,
            "tool_choice": "auto",
            "temperature": 0.6,  # the realtime API's minimum
            "max_response_output_tokens": 300,
        },
    }


class AzureRealtimeUpstream:
    """WebSocket connection to the Azure OpenAI Realtime API."""

    def __init__(self) -> None:
        self._ws = None

    async def connect(self) -> None:
        import websockets

        base = settings.azure_openai_endpoint.rstrip("/").replace("https://", "wss://", 1)
        url = (f"{base}/openai/realtime?api-version={settings.realtime_api_version}"
               f"&deployment={settings.realtime_deployment}")
        self._ws = await websockets.connect(url, additional_headers={"api-key": settings.azure_openai_api_key},
                                            max_size=None, ping_interval=20)

    async def send(self, event: dict) -> None:
        await self._ws.send(json.dumps(event))

    async def recv(self) -> dict | None:
        import websockets

        try:
            return json.loads(await self._ws.recv())
        except websockets.ConnectionClosed:
            return None

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()


def make_upstream():
    if settings.realtime_mode == "azure":
        return AzureRealtimeUpstream()
    from .realtime_mock import MockRealtimeUpstream

    return MockRealtimeUpstream()


class RealtimeSession:
    """One technician's realtime conversation, relayed between browser and model."""

    def __init__(self, assistant, principal: Principal, client, upstream) -> None:
        self.a = assistant
        self.p = principal
        self.client = client  # FastAPI WebSocket
        self.up = upstream
        self.state = SessionState()
        self.history: list[dict] = []
        self._send_lock = asyncio.Lock()
        self.active_response = False
        self.tool_outputs_pending = False
        self.forced_message: str | None = None
        self.suppress_next_response = False
        self.last_hits = []
        self.answer_after_tool = False
        self.turn_started: float | None = None

    # ------------------------------------------------------------------ io
    async def to_model(self, event: dict) -> None:
        async with self._send_lock:
            if event.get("type") == "response.create":
                self.active_response = True  # optimistic: avoids two responses at once
            await self.up.send(event)

    async def to_client(self, event: dict) -> None:
        await self.client.send_json(event)

    # ------------------------------------------------------------- safety
    async def _escalate(self, d: Decision, question: str) -> None:
        ticket = self.a.tickets.open(self.p.user_id, "internal", d, question, self.history)
        self.a.metrics.record("realtime", self._elapsed_ms(), True, d.reason)
        self.turn_started = None
        self.answer_after_tool = False  # the hand-off message is not a grounded answer
        await self.to_client({"type": "fieldforce.escalation", **asdict(d), "ticket_id": ticket.id})
        if self.active_response:
            # stop what the model is saying; say the hand-off once it has stopped
            self.forced_message = d.message
            self.tool_outputs_pending = False
            await self.up.send({"type": "response.cancel"})
        else:
            await self._say(d.message)

    async def _say(self, message: str) -> None:
        # Tells the browser that the next response is the hand-off it must play;
        # anything between the escalation and this marker is dropped.
        await self.to_client({"type": "fieldforce.forced_response", "message": message})
        await self.to_model({"type": "response.create", "response": {
            "instructions": f"Say exactly this to the technician, word for word, and nothing else: {message}",
            "tool_choice": "none",
        }})

    async def _check_user_turn(self, text: str) -> bool:
        """Run the escalation pre-checks on what the technician said. True = escalated."""
        self.history.append({"role": "user", "content": text})
        d = pre_check(text, "internal", self.state)
        if d.escalate:
            await self._escalate(d, text)
            return True
        return False

    # -------------------------------------------------------------- tools
    async def _run_tool(self, name: str, call_id: str, arguments: str) -> None:
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        if name == "search_knowledge_base":
            output = await self._search(str(args.get("query", "")))
        elif name == "escalate_to_human":
            d = Decision(True, "model_requested", "supervisor", "normal", "")
            ticket = self.a.tickets.open(self.p.user_id, "internal", d, str(args.get("reason", "")), self.history)
            await self.to_client({"type": "fieldforce.escalation", **asdict(d), "ticket_id": ticket.id})
            output = {"status": "ok", "ticket_id": ticket.id,
                      "say": f"I've handed this to a specialist, ticket {ticket.id}. They'll have this conversation."}
        else:
            output = {"status": "error", "message": f"unknown tool {name}"}
        await self.to_model({"type": "conversation.item.create", "item": {
            "type": "function_call_output", "call_id": call_id, "output": json.dumps(output)}})
        self.tool_outputs_pending = True

    async def _search(self, query: str) -> dict:
        t = time.perf_counter()
        hits = await asyncio.to_thread(self.a.index.search, query, self.p, 3, {"doc", "video"})
        ms = round((time.perf_counter() - t) * 1000, 1)
        top = hits[0].score if hits else 0.0
        if not hits or top < settings.min_retrieval_score:
            d = Decision(True, "not_in_knowledge_base", "tier2", "normal", "")
            ticket = self.a.tickets.open(self.p.user_id, "internal", d, query, self.history)
            await self.to_client({"type": "fieldforce.escalation", **asdict(d), "ticket_id": ticket.id})
            self.last_hits = []
            return {"status": "not_found", "ticket_id": ticket.id,
                    "say": "I couldn't find that in the approved documentation, so I won't guess. "
                           "I've raised it with a specialist."}
        self.last_hits = hits
        self.answer_after_tool = True
        await self.to_client({"type": "fieldforce.sources", "query": query, "retrieve_ms": ms, "citations": [
            {"n": i, "label": h.chunk.label, "url": h.chunk.url, "media": h.chunk.media,
             "timestamp": h.chunk.timestamp, "doc_id": h.chunk.doc_id, "score": round(h.score, 3)}
            for i, h in enumerate(hits, 1)]})
        return {"status": "ok", "sources": [
            {"n": i, "title": h.chunk.title, "section": h.chunk.section, "text": h.chunk.text}
            for i, h in enumerate(hits, 1)]}

    # ------------------------------------------------------------- pumps
    def _elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.turn_started) * 1000, 1) if self.turn_started else 0.0

    async def client_pump(self) -> None:
        while True:
            msg = await self.client.receive_json()
            t = msg.get("type")
            if t not in ALLOWED_FROM_CLIENT:
                await self.to_client({"type": "error", "error": {"code": "event_not_allowed", "message": f"{t} is not allowed"}})
                continue
            if t == "conversation.item.create":
                item = msg.get("item", {})
                content = item.get("content", [])
                if item.get("type") != "message" or item.get("role") != "user" or \
                        not content or any(c.get("type") != "input_text" for c in content):
                    await self.to_client({"type": "error", "error": {"code": "event_not_allowed",
                                                                      "message": "only user text messages may be added"}})
                    continue
                text = " ".join(c.get("text", "") for c in content)
                self.turn_started = time.perf_counter()
                if await self._check_user_turn(text):
                    self.suppress_next_response = True  # the client's response.create is not wanted
                    continue
                await self.to_model({"type": "conversation.item.create", "item": {
                    "type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}})
                continue
            if t == "response.create":
                if self.suppress_next_response:
                    self.suppress_next_response = False
                    continue
                await self.to_model({"type": "response.create"})  # no client overrides of instructions/tools
                continue
            await self.to_model(msg)

    async def model_pump(self) -> None:
        first_output_seen = False
        while True:
            ev = await self.up.recv()
            if ev is None:
                return
            t = ev.get("type", "")
            if t == "error" and ev.get("error", {}).get("code") == "response_cancel_not_active":
                continue  # benign race: the response finished before the cancel arrived
            if t == "input_audio_buffer.speech_stopped":
                self.turn_started = time.perf_counter()
                first_output_seen = False
            elif t == "input_audio_buffer.speech_started":
                self.answer_after_tool = False
            elif t == "conversation.item.input_audio_transcription.completed":
                await self.to_client(ev)
                await self._check_user_turn(ev.get("transcript", ""))
                continue
            elif t == "response.created":
                self.active_response = True
            elif t == "response.function_call_arguments.done":
                await self.to_client(ev)
                await self._run_tool(ev.get("name", ""), ev.get("call_id", ""), ev.get("arguments", ""))
                continue
            elif (t in AUDIO_DELTAS or t in TEXT_DELTAS) and not first_output_seen and self.turn_started:
                first_output_seen = True
                ttfa = self._elapsed_ms()
                self.a.metrics.record("realtime", ttfa, False)
                await self.to_client({"type": "fieldforce.latency", "first_output_ms": ttfa,
                                      "budget_ms": settings.realtime_first_audio_budget_ms})
            elif t in TRANSCRIPT_DONE:
                said = ev.get("transcript", "")
                self.history.append({"role": "assistant", "content": said})
                if self.answer_after_tool and self.last_hits:
                    rep = grounding.check_spoken(said, self.last_hits, min_overlap=0.5)
                    await self.to_client({"type": "fieldforce.grounding", "score": round(rep.score, 3),
                                          "unsupported": rep.unsupported,
                                          "passed": rep.score >= settings.min_grounding})
                    self.answer_after_tool = False
            elif t == "response.done":
                self.active_response = False
                await self.to_client(ev)
                if self.forced_message:
                    msg, self.forced_message = self.forced_message, None
                    await self._say(msg)
                elif self.tool_outputs_pending:
                    self.tool_outputs_pending = False
                    await self.to_model({"type": "response.create"})
                continue
            await self.to_client(ev)

    async def run(self) -> None:
        await self.up.connect()
        try:
            await self.to_model(session_config())
            await self.to_client({"type": "fieldforce.session", "mode": settings.realtime_mode,
                                  "audio_out": settings.realtime_mode == "azure", "sample_rate": 24000,
                                  "user": self.p.name, "roles": sorted(self.p.roles)})
            tasks = [asyncio.create_task(self.client_pump()), asyncio.create_task(self.model_pump())]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in done:
                exc = task.exception()
                if exc and exc.__class__.__name__ not in ("WebSocketDisconnect", "ClientDisconnected"):
                    raise exc
        finally:
            await self.up.close()


async def authenticate_ws(ws, timeout_s: float = 10.0) -> Principal | None:
    """Browsers can't set an Authorization header on a WebSocket, so the first
    message carries the bearer token: {"type": "fieldforce.auth", "token": "Bearer ..."}."""
    try:
        first = await asyncio.wait_for(ws.receive_json(), timeout_s)
    except Exception:
        await ws.close(code=4401, reason="auth required")
        return None
    try:
        if first.get("type") != "fieldforce.auth":
            raise AuthError("first message must be fieldforce.auth")
        p = authenticate(first.get("token"))
    except AuthError as e:
        await ws.close(code=4401, reason=str(e)[:120])
        return None
    if CUSTOMER in p.roles and not p.is_internal:
        await ws.close(code=4403, reason="realtime voice is for technicians and supervisors")
        return None
    return p
