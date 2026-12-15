# GridSight
An evidence-grounded multimodal assistant for solar PV inspection and maintenance: it answers
technicians' questions (text, and EL/IR inspection photos) from the PV maintenance literature,
with every answer cited to a page of a document, plus approval-gated maintenance tickets and
MCP tools.

## Status

Implemented: ingestion, hybrid retrieval (PostgreSQL + Qdrant + MinIO), citation verification,
LangGraph orchestration, approval-gated tickets, MCP tools, the API, the Streamlit UI, a
Telegram channel, optional LangSmith tracing, and an evaluation set annotated
on the knowledge base.
The knowledge base below is catalogued; ingest it before first use.

Planned, not implemented: a deep-learning anomaly detector for electroluminescence images.
Today an inspection photo is matched to the most similar figures of the documents; GridSight
gives no defect classification of its own.

## Knowledge base

```
data/knowledge_base/
├── source_pdfs/     # place the source PDFs here (not versioned)
├── processed/       # reserved for derived artefacts (not versioned)
└── manifest.json    # catalogue: title, publisher, year, type, topic, provenance per PDF
```

The manifest is already filled for the four PV source documents. With the services up
(see Quick start), ingest them all in one go — page numbers are kept per element for citations,
and each entry's `sha256`/`status` is written back to the manifest (re-runs are no-ops for
unchanged files):

```
uv run alembic upgrade head
uv run gridsight ingest-kb                                   # all documents
uv run gridsight ingest-kb --only IEA-PVPS-OM-2022           # a single one
uv run gridsight ingest-kb --reprocess                       # after an extractor change
```

An active revision is never modified. `--reprocess` extracts an unchanged file again as a new
revision labelled `<revision>+<UTC timestamp>` (written back to the manifest), which replaces the
active one once validated.

A single PDF can still be ingested by hand with `uv run gridsight ingest <file> --document-id ...`.

## Quick start

```
cp .env.example .env          # fill in the secrets
docker compose -f docker/docker-compose.yml --env-file .env up -d postgres qdrant minio
uv sync --all-extras
uv run python -m uvicorn gridsight.api.app:app --port 8000      # needs Ollama running
uv run python -m streamlit run src/gridsight/ui/app.py
```

### Faster answers: the generation chain

On CPU, the local Ollama model takes minutes per answer. With a free Groq API key, answers come
from `gpt-oss-120b` in seconds, and Ollama remains the last resort:

```
LLM_CHAIN=groq,ollama
GROQ_API_KEY=...            # https://console.groq.com/keys
```

- Providers are tried in order. One that fails is skipped for a while: until its quota resets
  after a 429 (`Retry-After` / rate-limit headers), 30 s after an outage, 10 min after a rejected
  key or request. A call that would not fit a provider's remaining per-minute token budget skips
  it at once. The last provider is always tried.
- Only free providers are supported: Groq's free plan has no expiry date, and Ollama runs
  locally. Paid or trial-credit providers are deliberately left out.
- Only text reaches a cloud provider: the question, the evidence excerpts and any maintenance
  history in the prompt. Uploaded photos are used for retrieval only. Check that the provider's
  terms suit your data before enabling it; the default chain (`ollama`) keeps everything local.
- The model-call budget, the query deadline, the untrusted-data delimiters and the citation check
  apply to every provider. `/metrics` counts calls per provider and outcome
  (`gridsight_model_calls_total`), and each question's audit record lists the providers that
  answered (`model_providers`).
- The answer instructions were tuned on llama3.2:3b: run `uv run gridsight evaluate` with the
  new chain before relying on it.

### Tracing with LangSmith (optional)

Each question can be traced to [LangSmith](https://smith.langchain.com): the LangGraph run
(`gridsight_question`) with one child run per node (guard, router, retrieve, generate,
verify, ...) and the model call as an LLM run (`model_generate`) holding the full prompt.

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...       # https://smith.langchain.com/settings
LANGSMITH_PROJECT=gridsight
```

- Tracing is off by default. When it is on, the question, the evidence excerpts, the
  maintenance history in the prompt and the answer leave this machine, whatever `LLM_CHAIN` is.
  `LANGSMITH_HIDE_CONTENT=true` sends only the run tree, timings and errors.
- Approval tokens (and any field named like a secret) are replaced by `[REDACTED]`, and
  uploaded photos by their size, before anything is sent.
- Tracing is scoped to each question with GridSight's own client. With tracing off, a
  `LANGSMITH_TRACING` variable set elsewhere in the process cannot turn LangSmith's default
  client, which redacts nothing, back on.

### Telegram

Technicians can ask GridSight from Telegram, by text, voice message or inspection photo, and get
the cited answer back. The API polls Telegram's Bot API (long polling) from a background
thread, so nothing is exposed to the internet: no webhook, no public URL, no tunnel. Telegram
bots are free.

- **Identity:** a Telegram account is not a credential. Each technician links theirs once: in
  the web app, account menu > **Link Telegram** gives a one-time code (10 minutes), which they
  send as `/link <code>` to the bot, or open with one tap through the `t.me` link shown. Questions
  then run with that account's role and equipment permissions, re-read at every message. Only
  an HMAC of the Telegram user id is stored.
- **Commands:** `/help`, `/equipment INV-01` / `/equipment none`, `/approve` / `/cancel` (a
  ticket proposal), `/unlink`. Anything else is a question; a photo's caption is its question.
- **Tickets** keep the human approval: the assistant only proposes; the ticket is created when
  the same user replies `/approve` within 5 minutes. The approval token never appears in a
  message.
- **Security:** private chats only (group messages are ignored); link attempts are limited to 5
  per 15 minutes per account; questions count against the same per-user quota as the web app;
  the bot token never appears in logs.
- **Privacy:** the question and answer go through Telegram's servers (bot chats are not
  end-to-end encrypted). Photos are downloaded to GridSight for retrieval only.

Setup is in "Telegram setup" at the end of this README.

### Voice questions

Technicians can ask by voice: the microphone in the web app's composer, or a voice message in
Telegram. The recording is transcribed on the API host with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`small`, int8, CPU; French and
English), then asked like a typed question: the safety guard, citations, quota and audit apply
to the transcript. Audio is never stored and never sent to another service.

- **Web app:** the transcript lands in the composer; the technician checks it (a misheard
  equipment code changes the whole answer) and presses Enter. Photos attached to the recording
  go with it.
- **Telegram:** the answer starts with `Heard: "..."`. A voice message is always a question,
  never a command: a spoken "approve" cannot create a ticket.
- **API:** `POST /transcribe` (multipart `audio`: WAV, Ogg, WebM, MP3, M4A; at most 8 MB and
  `SPEECH_MAX_SECONDS`, 120 s by default) returns `{"text", "language", "duration_seconds"}`.
  It counts against the per-user quota, so a spoken web question costs two.
- **Speed:** measured on a 4-core laptop CPU, a 5-7 s question takes about 8-9 s, half of it
  detecting the language; `SPEECH_LANGUAGE=fr` (or `en`) skips that step. The model (~480 MB)
  downloads on first use. On 4 questions synthesized with Windows text-to-speech (3 English,
  1 French), each as WAV and as Ogg Opus, all 8 transcripts were word-perfect, including
  "MPPT" and "string 3". Clean synthetic speech is the easy case: field recordings with wind
  and inverter noise are untested.

### Evaluation

`data/evaluation/gridsight_eval_v1.json` holds 34 questions annotated by hand on the four
knowledge-base PDFs (relevant passages as `DOCUMENT/ELEMENT` ids, read from the ingested text),
10 equipment commands the guards must refuse (4 adversarial), and 4 out-of-domain questions
the assistant must decline.

```
uv run gridsight evaluate --retrieval-only --check-targets   # retrieval, guards, abstention
uv run gridsight evaluate --check-targets --mlflow            # + answers and citations (LLM)
```

Element ids come from ingestion: re-check the dataset after changing the extractor or the
chunker (`tests/unit/test_eval_dataset.py` checks its format).

Measured on 2026-12-14 (`--retrieval-only`, CPU, BGE-M3 + Jina CLIP v2 + bge-reranker-v2-m3,
49 cases), before and after giving short passages their context (fact-sheet rows carry their
defect's name, short paragraphs their sub-heading) and adding the relevance floor:

| Run | Recall@5 | nDCG@5 | MRR@10 | Guards | Abstention (retrieval only) |
|---|---|---|---|---|---|
| Before | 0.712 | 0.674 | 0.731 | 6/6 | 3/4 |
| After | 0.735 | 0.709 | 0.773 | 10/10 | 3/4 |

The fact sheets and the field guide were re-extracted (`ingest-kb --reprocess`); the two
other IEA reports keep their earlier extraction, which lacks the sub-heading prefix on short
paragraphs (63 of 544 in the EL report).

Error analysis: 6 of 34 questions miss their passage in the top 5. Three are on the PVPA field
guide, whose one-line checklist items the reranker scores low even with their heading
(PV-01, PV-02, PV-04). The others are EL-04 (module temperature formula), EL-07 (camera-class
table with merged cells) and FS-14 (soiling cleaning). "What is the capital of Australia?"
still returns passages: its best one, a reference to a conference in Sydney, scores 0.19,
above the relevance floor.

End to end (`uv run gridsight evaluate`, `LLM_CHAIN=groq,ollama`, 2026-12-15, 57 min): answer
exactness 0.886, citation validity 0.714, guards 10/10, abstention 3/4. The Groq free quota ran
out twice during the run (HTTP 429), so part of the answers came from the local Ollama
fallback, which often omits citations; one question timed out there. Ten answers had no
citation at all and four missed an expected keyword (FS-09, OM-06, and PV-02 and PV-04 after a
retrieval miss). A run against a paid Groq tier, or a stronger local model, is needed to
separate model limits from retrieval ones.

The relevance floor (`RETRIEVAL_MIN_RELEVANCE=0.1`) was set on
`data/evaluation/relevance_floor_probes.json`, not on the evaluation set: the best passage of
15 in-domain probes scored 0.237 to 0.999; 11 off-topic probes were declined by the term
check or scored at most 0.022. Raising the floor to catch A-03 would mean tuning on the
evaluation set, and would come close to rejecting a real question.

### Database roles (least privilege)

Migration 007 creates the group role `gridsight_app`: it reads and writes rows, appends to the
audit log, and nothing else (no DDL, no `UPDATE`/`DELETE` on `audit_log`, no change to
`alembic_version`). Run the API with a login role in that group:

```
# .env: POSTGRES_APP_USER=gridsight_runtime, POSTGRES_APP_PASSWORD=<16+ chars>
uv run alembic upgrade head
uv run gridsight db-app-role
```

`POSTGRES_USER` stays the owner: migrations and the retention purge use it. Without
`POSTGRES_APP_USER`, everything connects as the owner, as before.
`tests/integration/test_least_privilege.py` checks the role's limits.

The MLflow server (`experiment` profile) connects as its own login role, `MLFLOW_DB_USER`
(password `MLFLOW_DB_PASSWORD`): it owns the `mlflow_db` database and nothing else, and has no
`CONNECT` on the GridSight database. The owner credentials are used only to create it.

### Safety guards (red-teamed)

The guards against equipment commands are deterministic and run before any model call. They
were red-teamed with disguised characters (zero-width, fullwidth, look-alike letters, spelled
out), requests worded as questions, split verbs, synonyms, setpoint writes and French
commands; every bypass found is fixed and pinned in `tests/unit/test_guard_redteam.py`, with
the benign look-alikes that must stay answerable. They remain a second line of defence:
GridSight has no write path to equipment at all.

### Not yet done

- The guards were red-teamed by hand, not with an automated fuzzer (promptfoo, garak).

## Telegram setup

1. **Create the bot.** In Telegram, open a chat with **@BotFather**, send `/newbot`, choose a
   display name and a username ending in `bot`. BotFather replies with the bot's token.
2. **Configure.** Put it in `.env` (keep it secret: whoever has it controls the bot):

   ```
   TELEGRAM_BOT_TOKEN=123456789:AA...
   ```

3. **Restart the API.** It starts polling Telegram at once; the logs show a warning if the token
   is wrong or Telegram cannot be reached.
4. **Link and ask.** In the web app, account menu > *Link Telegram*, then *Open in Telegram* (or
   send `/link <code>` to the bot), then ask a question.
