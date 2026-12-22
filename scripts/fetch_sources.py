"""Download the public PDFs listed in a profile's sources.json and index them.

    python -m scripts.fetch_sources                 # defaults to data/cummins
    python -m scripts.fetch_sources data/cummins --force

For each source: download to <profile>/cache/<id>.pdf, extract text page by
page, and write <profile>/kb/<id>.md with front matter (title, url, roles,
sha256, retrieval date) and one "# Page N" section per page, so every answer
can cite the document *and* page. Both folders are git-ignored: the repository
holds only the list of URLs, never copies of the documents.

Only PDFs are supported. Publisher web pages that refuse automated access
(HTTP 403) are reported and skipped, never worked around.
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
    (cache / "fetch_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(report) - failures} indexed, {failures} skipped -> {kb}")
    return 1 if failures == len(report) else 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    target = Path(args[0]) if args else ROOT / "data" / "cummins"
    sys.exit(main(target if target.is_absolute() else ROOT / target, "--force" in sys.argv))
