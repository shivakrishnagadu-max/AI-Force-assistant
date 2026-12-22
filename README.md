# AI Field Force Assistant & Customer Self-Service Platform

A working prototype of a RAG-based field-force assistant for industrial equipment, delivered in three releases:

| Release | Who it's for | Endpoint | What it adds |
|---|---|---|---|
| 1 · Secure web assistant | Technicians and supervisors | `POST /v1/chat` | Grounded answers with citations, Microsoft Entra role-based access, escalation to a person |
| 2 · Voice-first and offline | Technicians mid-job, sites with poor or no signal | `POST /v1/voice`, `GET /v1/offline/pack`, `POST /v1/offline/sync` | Speech in and out, short spoken answers, an on-device pack that works with no network, queued hand-offs |
| 2+ · Realtime voice | Technicians mid-job | `WS /v1/realtime` | Live speech-to-speech with GPT-4o Realtime; you can interrupt it; retrieval runs on the server as a tool |
| 3 · Customer self-service | End customers | `POST /v1/support` | Document, video and web agents handle Tier-1 questions and hand off to a person when they can't answer |
| Ops | Supervisors | `GET /v1/metrics`, `GET /v1/tickets` | Latency against budget, self-resolution rate, cache hit rate, escalations |

Everything runs locally on mock backends. Set the variables in `.env` to switch each part to Azure (Azure OpenAI through AI Foundry, AI Search, Entra ID, AI Speech).

## Run it

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn fieldforce.api:app --port 8000
```

Open http://127.0.0.1:8000. Pick a role in the top-right corner. The **Voice** tab uses the browser's own speech recognition and speech output (Chrome or Edge), so you can talk to the assistant without Azure Speech. The **Realtime** tab holds a live, interruptible conversation.

```powershell
.venv\Scripts\python -m pytest -q
```

```powershell
.venv\Scripts\python -m evals.run_eval
```

When `AUTH_MODE=mock`, tokens look like `mock:<user>:<role>`, for example `Authorization: Bearer mock:asha:technician`.

## Knowledge-base profiles: Voltara demo and Cummins engines

| Profile | Content | How to use |
|---|---|---|
| `voltara` (default) | Fictional "Voltara HX" inverter manuals, videos and web pages, bundled in `data/` | Nothing to set up |
| `cummins` | 14 **public** Cummins engine PDFs: X15, B6.7 and L9 maintenance quick-reference guides; duty-cycle maintenance intervals; cooling-system recommendations; engine lamp guides (on-highway and Tier 4 Final off-highway); aftertreatment brochure; automotive and industrial warranties | Download once, then run with `KB_PROFILE=cummins` |

```powershell
.venv\Scripts\python -m scripts.fetch_sources
```

```powershell
$env:KB_PROFILE = "cummins"; .venv\Scripts\python -m uvicorn fieldforce.api:app --port 8000
```

**How the Cummins content gets in**
- `data/cummins/sources.json` lists the official PDF URLs on cummins.com and mart.cummins.com.
- `scripts/fetch_sources.py` downloads them and extracts the text page by page. It rejoins lines the PDF wrapped mid-sentence and drops print artifacts.
- The result is written to `data/cummins/kb/*.md`, with each file's source URL, SHA-256 and retrieval date in a header, and one section per page. Every answer cites the document and page, with a link to the PDF.

**Videos and web pages for the video and web agents**
- `sources.json` also lists 9 YouTube videos (Cummins, Fleetguard/Cummins Filtration, a dealer, a trade publication and independent technicians) and 6 web pages (5 Cummins articles and one trade-press explainer). Third-party videos are not Cummins guidance.
- Videos: the script fetches each video's public captions with `youtube-transcript-api`, merges them into ~30-word segments with start times, and writes `data/cummins/videos/<id>.json`. Answers cite the video and timestamp, and the source link opens the video at that moment.
- If YouTube refuses caption requests (it rate-limits by IP and answers "IpBlocked"), paste the transcript from YouTube's **Show transcript** panel into `data/cummins/cache/<id>.transcript.txt`, using the id from `sources.json` (for example `vid-parked-regen.transcript.txt`), and run the script again. It reads the pasted text instead.
- Web pages: the main text is extracted with `trafilatura` into `data/cummins/web/<id>.json`.
- Routing: with no hint in the question ("show me", "bulletin"…), customer support starts with the agent whose source type has the best match, so a video- or web-only answer isn't pre-empted by a weak manual hit. When different source types are ranked together, manuals win near ties against web pages (weight 0.9).
- Status: 7 of the 9 videos are indexed, from transcripts pasted in after YouTube blocked automated caption requests. Each transcript's opening and word count were checked against the real captions before use. The two Fleetguard coolant videos are still missing.
- Eval: `KB_PROFILE=cummins python -m evals.run_eval evals/golden_cummins_media.json` runs 9 web-only and 12 video-only questions on the technician and customer paths (41 cases). All pass.
- Known weak spot: for "What is the DEF filter replacement interval in hours?" a fuel-filter video passage ranks above the manual, because it says "filter" many times. The manual is still cited and the answer includes 6,750 hours.

**What is kept out of the repository**
- The downloaded PDFs, captions and pages (`data/*/cache/`) and the extracted text (`data/*/kb/`, `data/*/videos/`, `data/*/web/`) are git-ignored. The repository holds only the URL list, never copies of Cummins documents.
- cummins.com web pages refuse automated access (HTTP 403), so only the PDFs are used. The script doesn't try to get around that.

**Domain changes for engines**
- **Safety rules:** fuel leaks or spray, carbon monoxide or fumes in the cab, hot or pressurised coolant, engine runaway, and swollen or exploding batteries all trigger the safety hand-off.
- **Search:** keyword search matches word stems (oil/oils). When a question names an engine model ("the L9"), that model's documents are favoured.
- **Chunks:** PDF-derived documents are split into smaller passages, because quick-reference guides are dense tables.
- **Who sees what:** in `sources.json`, the duty-cycle intervals, cooling recommendations and aftertreatment brochure are set to technicians and supervisors only; everything else is visible to customers too. This is a demo setting, not a Cummins classification.

**Results** (`KB_PROFILE=cummins python -m evals.run_eval evals/golden_cummins.json`, 17 cases):

| Measure | Result |
|---|---|
| Right Cummins document cited | 100% |
| Grounding | 1.0 |
| Escalation accuracy | 100% |
| Answer accuracy | 58%: **below the bar**, see below |

The offline mock generator only quotes lines starting from the best-matching one, and it can't compose an answer from dense table rows. It does join a table row's name to its description ("Flashing Red Stop Engine Lamp: Indicates…"), drop broken half-sentences, and mark a sentence cut off at a passage boundary with "…". For example, it may return the fuel-filter priming procedure when asked for the fuel-filter interval, even though it cites the right L9 guide. With `LLM_MODE=azure` the model writes the answer from the same retrieved passages, so re-run this eval with Azure before drawing conclusions.

**Branding**
- Each profile's `profile.json` has a `brand` block: company, product name, tagline, primary colour and an optional logo file. The page picks these up from `/v1/profile`, so switching `KB_PROFILE` re-skins the whole app.
- Logos live in `data/<profile>/brand/` and are served from `/brand/<file>` (image types only). The Cummins logo is the official mark from Wikimedia Commons (public domain as a simple text logo, but a Cummins trademark), filled with Cummins red.
- The **Technical details** switch in the header shows grounding scores, retrieval scores and agent traces. It's off by default for client demos.

> This is a prototype built on public documents. It is not an official Cummins product. Confirm procedures against the Owner's or Operation and Maintenance Manual for the engine serial number.

## How a question is answered

```
question
  -> pre-checks: safety hazard / asked for a person / refund or complaint / fix failed twice  -> ticket
  -> semantic cache (kept separate per role and channel)
  -> hybrid search (keyword + vector), filtered to what the caller's role may see
  -> grounded answer (Azure OpenAI, or an extractive generator offline)
  -> grounding check: every sentence cited; every number must appear in the cited source
  -> quality bar: retrieval score and grounding thresholds, otherwise hand off  -> ticket
  -> answer + citations + time spent in each stage
```

### Voice RAG (Release 2)
`/v1/voice` runs the **same** retrieval pipeline with `channel="voice"`:
- Speech to text: Azure AI Speech, or text the device has already transcribed.
- Searches manuals and video transcripts only. Web pages are left out because they don't work read aloud.
- Answers are at most about 3 spoken sentences, most important action first. Safety warnings from the sources are always kept.
- Separate cache, and a tighter latency target (1.5 s against 2.5 s for web).
- Before speaking, `to_speakable()` removes citations and spells out units and codes ("12 Nm" becomes "12 newton metres", "E42" becomes "E 4 2"). Citations are still returned for the screen.

**Offline:** `/v1/offline/pack` returns a text-only pack limited to what the technician's role may see. On the device, `OfflineAssistant` runs the same hybrid search and extractive answers with no network, answers common questions instantly, and queues hand-offs in an outbox. `/v1/offline/sync` turns the outbox into tickets once the device is back in coverage.

Not built yet: on-device speech recognition for offline use.

### Realtime voice: GPT-4o Realtime (`WS /v1/realtime`)
A live, two-way conversation: the technician just talks, and can interrupt the assistant at any point.

```
browser mic --24 kHz PCM16--> /v1/realtime (relay) <--WebSocket--> Azure OpenAI Realtime (gpt-4o-realtime-preview)
            <--audio-------                           search_knowledge_base / escalate_to_human run HERE
```

- **The relay sits between the browser and Azure.** The API key stays on the server, and Entra roles are checked when the session opens; customers are refused. The browser can't send `session.update` (to change instructions or tools) or tool results of its own.
- **Retrieval runs as a tool on the server.** The model calls `search_knowledge_base`, and the relay runs the same role-filtered hybrid search as the other channels. The model sees only sources the technician may read. If nothing relevant is found, a ticket is opened and the model says it won't guess.
- **Interrupting:** server voice-activity detection decides when a turn ends. When the technician starts talking, the browser stops playback and sends `conversation.item.truncate`, so the model knows how much was actually heard.
- **Safety:** the same escalation rules run on every typed turn and every speech transcript.
  - Typed safety phrases never reach the model.
  - For speech, the model starts answering before the transcript arrives. So when the transcript trips a rule, the relay cancels the answer, the browser drops its audio, and the relay forces the safety hand-off message.
- **Grounding:** each spoken answer is checked against the sources the tool returned that turn, and the score is shown on screen. Speech can't be taken back, so this flags a bad answer rather than blocking it.
- **Latency:** time from the end of speech to the first audio is recorded as the `realtime` channel in `/v1/metrics`, against a 1 s budget.
- **Mock mode** (`REALTIME_MODE=mock`): a stand-in model that speaks the same event protocol, so the relay and tests run offline. The browser transcribes your speech, and the reply is read aloud with the browser's speech synthesis.

The relay targets the Realtime **preview** protocol (`2024-10-01-preview`). The browser also accepts the GA event names (`response.output_audio.*`). The Azure path has **not** been run against a live deployment.

### Multi-agent customer support (Release 3)
`SupportOrchestrator`:
1. Runs the escalation pre-checks.
2. Sends the question to `document_agent`, `video_agent` (returns a link to the exact moment in the video) or `web_agent` (status pages and bulletins).
3. Tries the other agents if the first one isn't confident.
4. Keeps the answer only if it clears the quality bar; otherwise opens a ticket with the full trace.

`AGENTS_MODE=autogen` runs the same specialists as tools inside an AutoGen `SelectorGroupChat` ([fieldforce/agents/autogen_team.py](fieldforce/agents/autogen_team.py)). Retrieval stays filtered by role and grounded whichever agent the model picks.

## Quality bar
[evals/run_eval.py](evals/run_eval.py) runs 20 golden cases and fails unless all of these hold:

| Measure | What it checks | Required |
|---|---|---|
| Retrieval hit rate | The expected source is among the cited sources | ≥ 85% |
| Answer accuracy | The required facts appear in the answer | ≥ 85% |
| Grounding | Mean fraction of answer sentences supported by their sources | ≥ 0.9 |
| Escalation accuracy | Handed off exactly when it should, for the right reason | ≥ 95% |
| Latency | p95 per channel | Within that channel's budget |

Current mock results: 93% / 93% / 1.0 / 100%, with all latencies within budget. The one miss is a retrieval error by the offline hashing embedder, left in on purpose.

## Layout
```
fieldforce/
  api.py            FastAPI app (the three releases + ops)
  assistant.py      RAG pipeline for web and voice
  auth.py           Entra JWT validation (JWKS) and App Roles; mock tokens
  escalation.py     escalation rules + ticket queue
  metrics.py        p50/p95 latency, self-resolution, cache hits, feedback
  rag/              text chunking, embeddings, hybrid retriever, LLM, grounding, semantic cache
  agents/           document / video / web specialists, orchestrator, AutoGen team
  voice/            speech in/out, offline pack + on-device assistant,
                    realtime.py (GPT-4o Realtime relay) + realtime_mock.py
data/               sample KB for a fictional "Voltara HX" inverter (manuals, video transcripts, web pages)
evals/              golden set + quality-bar runner
scripts/            Azure AI Search index creation + upload
web/index.html      demo UI (technician, voice, customer, ops)
```

## Moving to Azure
1. Create an Azure OpenAI deployment in AI Foundry for chat and one for embeddings. Set `LLM_MODE=azure`.
2. Create an Azure AI Search service, run `python -m scripts.ingest_azure_search`, then set `SEARCH_MODE=azure`.
3. Register an API app in Entra ID with the App Roles `technician`, `supervisor`, `customer` and `admin`, and assign users to them. Set `AUTH_MODE=azure`, `ENTRA_TENANT_ID` and `ENTRA_CLIENT_ID`.
4. Create an Azure AI Speech resource and set `SPEECH_MODE=azure`.
5. Deploy `gpt-4o-realtime-preview` (or `gpt-4o-mini-realtime-preview`) in AI Foundry and set `REALTIME_MODE=azure` and `AZURE_OPENAI_REALTIME_DEPLOYMENT`.

The Azure code paths are written against the public REST APIs but have **not** been run against live resources. Check them in a dev subscription first.
