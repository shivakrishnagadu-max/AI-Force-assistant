"""Speech in/out for the voice-first technician channel.

``SPEECH_MODE=azure`` uses the Azure AI Speech REST endpoints (short-audio STT
and neural TTS). ``mock`` passes text through so the flow can be tested
without audio.
"""
from __future__ import annotations

import re
from xml.sax.saxutils import escape

from ..config import settings

_CITE = re.compile(r"\s*\[\d+\]")


def to_speakable(answer: str) -> str:
    """Strip citations/markdown and expand units so TTS reads them naturally."""
    s = _CITE.sub("", answer)
    s = re.sub(r"[*_#`>]", "", s)
    s = re.sub(r"(\d)\s?Nm\b", r"\1 newton metres", s)
    s = re.sub(r"(\d)\s?V\b", r"\1 volts", s)
    s = re.sub(r"(\d)\s?A\b", r"\1 amps", s)
    s = re.sub(r"(\d)\s?mm\b", r"\1 millimetres", s)
    s = re.sub(r"\bE(\d{2,3})\b", lambda m: "E " + " ".join(m.group(1)), s)  # "E42" -> "E 4 2"
    return re.sub(r"\s+", " ", s).strip()


class MockSpeech:
    def transcribe(self, audio: bytes, language: str = "en-US") -> str:
        return audio.decode("utf-8", errors="ignore")

    def synthesize(self, text: str, voice: str = "en-US-JennyNeural") -> bytes:
        return text.encode("utf-8")

    content_type = "text/plain"


class AzureSpeech:
    content_type = "audio/mpeg"

    def __init__(self) -> None:
        import httpx

        self._http = httpx.Client(timeout=15)
        self.region, self.key = settings.speech_region, settings.speech_key

    def transcribe(self, audio: bytes, language: str = "en-US") -> str:
        url = (f"https://{self.region}.stt.speech.microsoft.com/speech/recognition/conversation/"
               f"cognitiveservices/v1?language={language}&format=simple&profanity=raw")
        r = self._http.post(url, content=audio, headers={
            "Ocp-Apim-Subscription-Key": self.key,
            "Content-Type": "audio/wav; codecs=audio/pcm; samplerate=16000",
        })
        r.raise_for_status()
        return r.json().get("DisplayText", "")

    def synthesize(self, text: str, voice: str = "en-US-JennyNeural") -> bytes:
        ssml = (f"<speak version='1.0' xml:lang='en-US'><voice name='{voice}'>"
                f"<prosody rate='-5%'>{escape(text)}</prosody></voice></speak>")
        r = self._http.post(f"https://{self.region}.tts.speech.microsoft.com/cognitiveservices/v1",
                            content=ssml.encode("utf-8"), headers={
                                "Ocp-Apim-Subscription-Key": self.key,
                                "Content-Type": "application/ssml+xml",
                                "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3",
                            })
        r.raise_for_status()
        return r.content


def get_speech():
    return AzureSpeech() if settings.speech_mode == "azure" else MockSpeech()
