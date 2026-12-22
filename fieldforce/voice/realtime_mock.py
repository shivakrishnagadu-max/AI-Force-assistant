"""Offline stand-in for the Azure OpenAI Realtime API.

Speaks the subset of the preview event protocol the relay uses, so the relay,
RAG tool calls, safety cancellation and grounding checks can be exercised
without Azure. It produces transcript text but no audio (the demo UI reads the
transcript aloud with the browser's speech synthesis).

Mock-only convention: the "audio" appended with input_audio_buffer.append is
treated as UTF-8 text and becomes the transcript when the buffer is committed.
"""
from __future__ import annotations

import asyncio
import base64
import itertools
import json
import re

from ..rag.text import sentences, tokens

_SAY = re.compile(r"word for word, and nothing else: (.*)$", re.S)


class MockRealtimeUpstream:
    def __init__(self) -> None:
        self.out: asyncio.Queue = asyncio.Queue()
        self.items: list[dict] = []
        self.audio = bytearray()
        self.active: str | None = None
        self._ids = itertools.count(1)
        self.sent: list[dict] = []  # for tests

    def _id(self, prefix: str) -> str:
        return f"{prefix}_{next(self._ids)}"

    async def connect(self) -> None:
        await self.out.put({"type": "session.created", "session": {"id": self._id("sess"), "model": "mock-realtime"}})

    async def close(self) -> None:
        await self.out.put(None)

    async def recv(self) -> dict | None:
        return await self.out.get()

    async def emit(self, ev: dict) -> None:
        await self.out.put(ev)

    # --------------------------------------------------------------------
    async def send(self, ev: dict) -> None:
        self.sent.append(ev)
        t = ev["type"]
        if t == "session.update":
            await self.emit({"type": "session.updated", "session": ev["session"]})
        elif t == "input_audio_buffer.append":
            self.audio += base64.b64decode(ev["audio"])
        elif t == "input_audio_buffer.clear":
            self.audio.clear()
        elif t == "input_audio_buffer.commit":
            await self._commit_audio()
        elif t == "conversation.item.create":
            item = {**ev["item"], "id": self._id("item")}
            self.items.append(item)
            await self.emit({"type": "conversation.item.created", "item": item})
        elif t == "conversation.item.truncate":
            await self.emit({"type": "conversation.item.truncated", "item_id": ev.get("item_id"),
                             "audio_end_ms": ev.get("audio_end_ms", 0)})
        elif t == "response.cancel":
            if self.active:
                rid, self.active = self.active, None
                await self.emit({"type": "response.done", "response": {"id": rid, "status": "cancelled", "output": []}})
            else:
                await self.emit({"type": "error", "error": {"code": "response_cancel_not_active",
                                                            "message": "no active response"}})
        elif t == "response.create":
            await self._respond(ev.get("response") or {})

    async def _commit_audio(self) -> None:
        transcript = self.audio.decode("utf-8", errors="ignore").strip()
        self.audio.clear()
        item_id = self._id("item")
        for e in ({"type": "input_audio_buffer.speech_started", "item_id": item_id, "audio_start_ms": 0},
                  {"type": "input_audio_buffer.speech_stopped", "item_id": item_id, "audio_end_ms": 900},
                  {"type": "input_audio_buffer.committed", "item_id": item_id}):
            await self.emit(e)
        item = {"id": item_id, "type": "message", "role": "user",
                "content": [{"type": "input_audio", "transcript": transcript}]}
        self.items.append(item)
        await self.emit({"type": "conversation.item.created", "item": {**item, "content": [{"type": "input_audio"}]}})
        # like server VAD: the response starts before the (asynchronous) transcription arrives
        await self._respond({})
        await self.emit({"type": "conversation.item.input_audio_transcription.completed",
                         "item_id": item_id, "content_index": 0, "transcript": transcript})

    def _last_user_text(self) -> str:
        for it in reversed(self.items):
            if it.get("type") == "message" and it.get("role") == "user":
                c = it["content"][0]
                return c.get("text") or c.get("transcript") or ""
        return ""

    async def _respond(self, cfg: dict) -> None:
        rid = self._id("resp")
        self.active = rid
        await self.emit({"type": "response.created", "response": {"id": rid, "status": "in_progress"}})
        forced = _SAY.search(cfg.get("instructions", ""))
        last = self.items[-1] if self.items else {}
        if forced:
            await self._speak(rid, forced.group(1).strip())
        elif last.get("type") == "function_call_output":
            await self._speak(rid, self._answer_from_tool(json.loads(last["output"])))
        else:
            await self._call_tool(rid, self._last_user_text())
        if self.active == rid:
            self.active = None
            await self.emit({"type": "response.done", "response": {"id": rid, "status": "completed"}})

    async def _call_tool(self, rid: str, query: str) -> None:
        name = "escalate_to_human" if re.search(r"\b(supervisor|specialist)\b", query.lower()) else "search_knowledge_base"
        args = {"reason": query} if name == "escalate_to_human" else {"query": query}
        iid, cid = self._id("item"), self._id("call")
        await self.emit({"type": "response.output_item.added", "response_id": rid,
                         "item": {"id": iid, "type": "function_call", "name": name, "call_id": cid}})
        await self.emit({"type": "response.function_call_arguments.done", "response_id": rid, "item_id": iid,
                         "call_id": cid, "name": name, "arguments": json.dumps(args)})

    def _answer_from_tool(self, out: dict) -> str:
        if out.get("status") != "ok":
            return out.get("say", "Sorry, I can't help with that.")
        if "sources" not in out:
            return out.get("say", "Done.")
        q = set(tokens(self._last_user_text()))
        src = out["sources"][0]
        heading = (src.get("section") or "").strip().rstrip(".").lower()
        sents = [s for s in sentences(src["text"]) if s.rstrip(".").lower() != heading]
        warnings = [s for s in sents if s.upper().startswith(("WARNING", "DANGER", "CAUTION"))]
        overlaps = [len(q & set(tokens(s))) for s in sents]
        start = overlaps.index(max(overlaps)) if overlaps and max(overlaps) else 0
        body = [s for s in sents[start:] if s not in warnings][: 3 - min(len(warnings), 1)]
        return " ".join(warnings[:1] + body)

    async def _speak(self, rid: str, text: str) -> None:
        iid = self._id("item")
        await self.emit({"type": "response.output_item.added", "response_id": rid,
                         "item": {"id": iid, "type": "message", "role": "assistant"}})
        for word in re.findall(r"\S+\s*", text):
            await self.emit({"type": "response.audio_transcript.delta", "response_id": rid, "item_id": iid,
                             "delta": word})
        await self.emit({"type": "response.audio_transcript.done", "response_id": rid, "item_id": iid,
                         "transcript": text})
