"""Download the public sources listed in a profile's sources.json and index them.

    python -m scripts.fetch_sources                 # defaults to data/cummins
    python -m scripts.fetch_sources data/cummins --force

sources.json has three lists:

* "sources" (PDF manuals): downloaded to <profile>/cache/<id>.pdf, text extracted
  page by page into <profile>/kb/<id>.md with one "# Page N" section per page, so
  every answer can cite the document *and* page.
* "videos" (YouTube): the public caption track is fetched with
  youtube-transcript-api, cleaned, merged into ~30-word segments with start
  times and written to <profile>/videos/<id>.json for the video agent. Answers
  cite the video and the timestamp, and link to that moment.
* "web" (articles and notices): the page's main text is extracted with
  trafilatura and written to <profile>/web/<id>.json for the web agent.

All outputs carry the source URL, a SHA-256 and the retrieval date. The cache,
kb, videos and web folders are git-ignored: the repository holds only the list
of URLs, never copies of the content. Sources that refuse automated access
(HTTP 403) or have no captions are reported and skipped, never worked around.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "FieldForceAssistant-Ingest/1.0 (prototype RAG indexer)"
MAX_BYTES = 30 * 1024 * 1024


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # ligatures: "ﬁ" -> "fi", "ﬀ" -> "ff"
    text = text.replace("\u2022", "-").replace("\u00ad", "")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    out: list[str] = []
    for ln in lines:
        if not ln or re.search(r"\.indd\b", ln):
            continue
        prev = out[-1] if out else ""
        # a PDF wraps sentences at the column edge: join a line onto the previous one when the
        # previous line is unfinished (no closing punctuation, or ends in , ( -) and this one
        # continues it (starts lower-case or with a bracket/number continuing a phrase)
        unfinished = prev and (prev[-1] in ",(-/&" or prev[-1] not in ".:;!?)")
        continues = ln[0].islower() or ln[0] in "(%"
        if prev and unfinished and continues and not ln.startswith("- "):
            out[-1] = (prev[:-1] if prev.endswith("-") and ln[0].islower() else prev + " ") + ln
        else:
            out.append(ln)
    return "\n".join(out)


def pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    return [clean(p.extract_text() or "") for p in PdfReader(str(path)).pages]


def download(client: httpx.Client, url: str, dest: Path) -> tuple[bool, str]:
    with client.stream("GET", url) as r:
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}"
        ctype = r.headers.get("content-type", "")
        if "pdf" not in ctype.lower():
            return False, f"not a PDF ({ctype})"
        data = bytearray()
        for chunk in r.iter_bytes():
            data += chunk
            if len(data) > MAX_BYTES:
                return False, "too large"
    if not bytes(data[:5]).startswith(b"%PDF"):
        return False, "not a PDF (bad header)"
    dest.write_bytes(bytes(data))
    return True, "ok"


def to_markdown(src: dict, pages: list[str], sha: str) -> str:
    fm = {
        "title": src["title"],
        "journey": src.get("journey", "general"),
        "product": src.get("product", "all"),
        "allowed_roles": ",".join(src.get("allowed_roles", ["technician", "supervisor"])),
        "url": src["url"],
        "publisher": src.get("publisher", "Cummins Inc."),
        "sha256": sha,
        "retrieved": dt.date.today().isoformat(),
    }
    head = "---\n" + "\n".join(f"{k}: {v}" for k, v in fm.items()) + "\n---\n"
    body = "\n\n".join(f"# Page {i}\n{text}" for i, text in enumerate(pages, 1) if text.strip())
    return head + body + "\n"


def _hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def transcript_segments(snippets: list[dict], words_per_segment: int = 30) -> list[dict]:
    """Merge caption snippets into readable segments. Auto-captions have no punctuation, so each
    segment becomes one sentence; noise tags such as [Music] are dropped."""
    segs: list[dict] = []
    cur: list[str] = []
    start = 0.0
    for sn in snippets:
        text = re.sub(r"\[[^\]]*\]|>>", " ", sn["text"].replace("\n", " "))
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        if not cur:
            start = sn["start"]
        cur.append(text)
        if sum(len(t.split()) for t in cur) >= words_per_segment and re.search(r"[.!?]$|\w$", text):
            segs.append({"start": _hms(start), "text": _sentence(" ".join(cur))})
            cur = []
    if cur:
        segs.append({"start": _hms(start), "text": _sentence(" ".join(cur))})
    return segs


def _sentence(text: str) -> str:
    text = text.strip()
    text = text[0].upper() + text[1:] if text else text
    return text if text.endswith((".", "!", "?")) else text + "."


def parse_pasted_transcript(text: str) -> list[dict]:
    """YouTube's transcript panel copies as alternating "1:23" and text lines."""
    snippets: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        m = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{2})", line)
        if m:
            h, mi, se = (int(x) if x else 0 for x in m.groups())
            snippets.append({"text": "", "start": h * 3600 + mi * 60 + se, "duration": 0})
        elif line and snippets:
            snippets[-1]["text"] = (snippets[-1]["text"] + " " + line).strip()
    return [s for s in snippets if s["text"]]


def fetch_video(src: dict, cache: Path, out_dir: Path, force: bool) -> dict:
    raw = cache / f"{src['id']}.transcript.json"
    pasted = cache / f"{src['id']}.transcript.txt"  # copied from YouTube's "Show transcript" panel
    status = "cached"
    if pasted.exists() and (force or not raw.exists()):
        raw.write_text(json.dumps({"generated": None, "snippets": parse_pasted_transcript(pasted.read_text(encoding="utf-8"))}),
                       encoding="utf-8")
        status = "ok (pasted transcript)"
    elif force or not raw.exists():
        from youtube_transcript_api import YouTubeTranscriptApi

        try:
            t = YouTubeTranscriptApi().fetch(src["youtube_id"], languages=["en", "en-US", "en-GB"])
        except Exception as e:  # no captions, disabled, removed, region-locked ...
            return {"id": src["id"], "status": f"no transcript ({e.__class__.__name__})"}
        raw.write_text(json.dumps({"generated": t.is_generated,
                                   "snippets": [{"text": x.text, "start": x.start, "duration": x.duration} for x in t.snippets]}),
                       encoding="utf-8")
        status = "ok"
    data = json.loads(raw.read_text(encoding="utf-8"))
    segs = transcript_segments(data["snippets"])
    video = {
        "id": src["id"], "title": src["title"], "url": f"https://www.youtube.com/watch?v={src['youtube_id']}",
        "channel": src.get("channel", ""), "journey": src.get("journey", "how-to"), "product": src.get("product", "all"),
        "allowed_roles": src.get("allowed_roles", ["customer", "technician", "supervisor"]),
        "captions": {True: "auto-generated", False: "uploaded", None: "pasted transcript"}[data.get("generated")],
        "sha256": hashlib.sha256(raw.read_bytes()).hexdigest(), "retrieved": dt.date.today().isoformat(),
        "segments": segs,
    }
    (out_dir / f"{src['id']}.json").write_text(json.dumps(video, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"id": src["id"], "status": status, "segments": len(segs), "words": sum(len(x["text"].split()) for x in segs)}


def fetch_web(client: httpx.Client, src: dict, cache: Path, out_dir: Path, force: bool) -> dict:
    import trafilatura

    raw = cache / f"{src['id']}.html"
    status = "cached"
    if force or not raw.exists():
        try:
            r = client.get(src["url"])
        except httpx.HTTPError as e:
            return {"id": src["id"], "status": f"error: {e.__class__.__name__}"}
        if r.status_code != 200 or "html" not in r.headers.get("content-type", ""):
            return {"id": src["id"], "status": f"HTTP {r.status_code} {r.headers.get('content-type', '')}"}
        raw.write_text(r.text, encoding="utf-8")
        status = "ok"
    html = raw.read_text(encoding="utf-8")
    body = trafilatura.extract(html, output_format="markdown", include_tables=True, include_links=False) or ""
    body = clean(re.sub(r"\*\*|__", "", body))
    if not re.match(r"^#", body.strip()):
        body = f"# {src['title']}\n\n{body}"
    page = {
        "id": src["id"], "title": src["title"], "url": src["url"], "publisher": src.get("publisher", ""),
        "journey": src.get("journey", "support"), "product": src.get("product", "all"),
        "allowed_roles": src.get("allowed_roles", ["customer", "technician", "supervisor"]),
        "sha256": hashlib.sha256(html.encode("utf-8")).hexdigest(), "retrieved": dt.date.today().isoformat(),
        "body": body,
    }
    (out_dir / f"{src['id']}.json").write_text(json.dumps(page, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"id": src["id"], "status": status, "words": len(body.split())}


def main(profile_dir: Path, force: bool = False) -> int:
    manifest = json.loads((profile_dir / "sources.json").read_text(encoding="utf-8"))
    cache, kb = profile_dir / "cache", profile_dir / "kb"
    cache.mkdir(parents=True, exist_ok=True)
    kb.mkdir(parents=True, exist_ok=True)
    report, failures = [], 0
    with httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        for src in manifest["sources"]:
            pdf = cache / f"{src['id']}.pdf"
            status = "cached"
            if force or not pdf.exists():
                ok, status = False, "not tried"
                for attempt in range(4):  # transient network errors: retry with backoff
                    try:
                        ok, status = download(client, src["url"], pdf)
                        break
                    except httpx.HTTPError as e:
                        ok, status = False, f"error: {e.__class__.__name__}"
                        time.sleep(2 ** attempt)
                if not ok:
                    failures += 1
                    report.append({"id": src["id"], "status": status})
                    print(f"  SKIP {src['id']}: {status}")
                    continue
            sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
            pages = pdf_pages(pdf)
            words = sum(len(p.split()) for p in pages)
            (kb / f"{src['id']}.md").write_text(to_markdown(src, pages, sha), encoding="utf-8")
            report.append({"id": src["id"], "status": status, "pages": len(pages), "words": words, "sha256": sha[:16]})
            print(f"  ok   {src['id']}: {len(pages)} pages, {words} words ({status})")
        for kind, items in (("videos", manifest.get("videos", [])), ("web", manifest.get("web", []))):
            out_dir = profile_dir / kind
            out_dir.mkdir(parents=True, exist_ok=True)
            for src in items:
                res = fetch_video(src, cache, out_dir, force) if kind == "videos" else fetch_web(client, src, cache, out_dir, force)
                if kind == "videos" and res["status"].startswith("ok"):
                    time.sleep(3)  # be gentle with YouTube between caption requests
                report.append(res)
                ok = res["status"].startswith(("ok", "cached"))
                failures += not ok
                print(f"  {'ok  ' if ok else 'SKIP'} {kind}/{src['id']}: " + ", ".join(f"{k} {v}" for k, v in res.items() if k != "id"))
    (cache / "fetch_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(report) - failures} indexed, {failures} skipped -> {kb}")
    return 1 if failures == len(report) else 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    target = Path(args[0]) if args else ROOT / "data" / "cummins"
    sys.exit(main(target if target.is_absolute() else ROOT / target, "--force" in sys.argv))
