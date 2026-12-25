# GridSight
An evidence-grounded multimodal assistant for solar PV inspection and maintenance: it answers
technicians' questions (text, and EL/IR inspection photos) from the PV maintenance literature,
with every answer cited to a page of a document, plus approval-gated maintenance tickets and
MCP tools.

## Status

Implemented: ingestion, hybrid retrieval (PostgreSQL + Qdrant + MinIO), citation verification,
LangGraph orchestration, approval-gated tickets, MCP tools, the API, the Streamlit UI, a
Telegram channel, optional LangSmith tracing, an evaluation set annotated
on the knowledge base, and a reranker fine-tuned on it (LoRA, promoted only through a gate).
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
active one once validated. Only passages and images that changed are encoded again: vectors of
identical content are copied from the active revision.

Photo search only considers captioned figures: `FIG-01 : ...` labels, published captions
(`Figure 2-1: ...`), and the photo rows of the failure fact sheets (`Examples 10-12`, each photo
with the caption under it). Uncaptioned images (logos, rating icons) are stored but never matched.
The three closest figures lead the evidence and are offered as possibilities to compare with the
photo, not as a diagnosis. Measured on 206 fact-sheet photos (25 defects), each searched with
itself hidden: the closest figure shows the same defect 34% of the time, one of the three 59%.
Similarity does not tell a wrong match from a right one (unrelated pictures score as high as some
real defects), so there is no cut-off: any photo gets three figures.

A single PDF can still be ingested by hand with `uv run gridsight ingest <file> --document-id ...`.

## Quick start

Everything in Docker (API, web UI, TLS proxy, retention purge, PostgreSQL, Qdrant, MinIO):

```
cp .env.example .env          # fill in the secrets
docker compose -f docker/docker-compose.yml --env-file .env --profile app up -d --build
```

The web UI is at https://localhost and the API under https://localhost/api (also at
http://127.0.0.1:8000 on this machine). Migrations run when the API starts; answers need Ollama
on the host or a Groq key (see below).

For development, run the services in Docker and the API and UI from the source tree:

```
docker compose -f docker/docker-compose.yml --env-file .env up -d postgres qdrant minio
uv sync --all-extras
uv run alembic upgrade head
uv run python -m uvicorn gridsight.api.app:app --port 8000
uv run python -m streamlit run src/gridsight/ui/app.py
```

### First run: accounts, equipment, documents

The migrations create two accounts, `tech-01` (technician) and `super-01` (supervisor), with
no usable password. Give them one, register the equipment they work on, then ingest the
knowledge base (from the host, with the services running):

```
uv run gridsight set-password tech-01                     # asks for it twice (10+ characters)
uv run gridsight add-equipment INV-01 --name "Inverter 1" --model "100 kW string inverter" --site "Site A"
uv run gridsight grant tech-01 INV-01 --permissions read ticket_create
uv run gridsight ingest-kb
```

In the assistant, ask about the selected equipment's history ("maintenance history") or its
open tickets ("open tickets"): both are read from the registry, and the open tickets are listed
without any model call.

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

### Tracing with LangSmith (optional): what happened in one question

Each question can be traced to [LangSmith](https://smith.langchain.com): the LangGraph run
(`gridsight_question`) with one child run per node (guard, router, retrieve, generate,
verify, ...) and the model call as an LLM run (`model_generate`) holding the full prompt.

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...       # LangSmith > Settings > API Keys
LANGSMITH_PROJECT=gridsight
LANGSMITH_ENDPOINT=...      # API address of your account's region, see .env.example
```

`uv run gridsight check-langsmith` sends a test trace and reads it back. A valid key answers 403
on the servers of the other regions (US, EU, APAC, AWS): the address of your LangSmith page in
the browser tells the region. Recreate the API after a change of `.env`:
`docker compose --env-file .env -f docker/docker-compose.yml --profile app up -d api`.

Where to look, in LangSmith > Tracing > `gridsight`:

| Question | Where |
|---|---|
| Why is this answer wrong or slow? | open the trace: one line per step, with its duration |
| Which passages did the model get? | `retrieve` step > Output, or the prompt in `model_generate` |
| Which questions failed? | the list, filtered on Status = Error |
| How is it going over time? | Monitoring > `gridsight`: number of traces, latency, error rate |

- Tracing is off by default. When it is on, the question, the evidence excerpts, the
  maintenance history in the prompt and the answer leave this machine, whatever `LLM_CHAIN` is.
  `LANGSMITH_HIDE_CONTENT=true` sends only the run tree, timings and errors.
- Approval tokens (and any field named like a secret) are replaced by `[REDACTED]`, and
  uploaded photos by their size, before anything is sent.
- Tracing is scoped to each question with GridSight's own client. With tracing off, a
  `LANGSMITH_TRACING` variable set elsewhere in the process cannot turn LangSmith's default
  client, which redacts nothing, back on.

### MLflow (optional): is the assistant getting better?

MLflow keeps the scores of every evaluation and training run, to compare them. It runs here, in
Docker, without an account; its runs are kept in PostgreSQL and MinIO while it is stopped.

```
docker compose --env-file .env -f docker/docker-compose.yml --profile experiment up -d mlflow
```

Then open http://127.0.0.1:5000, switch from "GenAI" to "Model training" at the top left, and pick
an experiment to see its runs. What feeds it:

```
# Evaluation in Docker. It loads the same models as the API: on a 16 GB machine, stop the API
# first (docker stop gridsight-api) and start it again after.
docker compose --env-file .env -f docker/docker-compose.yml --profile experiment run --rm evaluate
uv run gridsight log-reranker-report         # curves of the reranker trained on Kaggle
```

| Question | Where |
|---|---|
| What are the current scores? | experiment `gridsight-evaluation` > last run > Metrics |
| Did a change help? | tick two runs > Compare (the models used are the Parameters) |
| Which questions fail, and why? | run > Artifacts > `cases.json`, one row per question |
| Did the fine-tuning help? | `gridsight-reranker-finetuning` > Metrics, `test_*_ndcg_at_5` |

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
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`small`, int8, CPU, English), then
asked like a typed question: the safety guard, citations, quota and audit apply
to the transcript. Audio is never stored and never sent to another service.

- **Web app:** the transcript lands in the composer; the technician checks it (a misheard
  equipment code changes the whole answer) and presses Enter. Photos attached to the recording
  go with it.
- **Telegram:** the answer starts with `Heard: "..."`. A voice message is always a question,
  never a command: a spoken "approve" cannot create a ticket.
- **API:** `POST /transcribe` (multipart `audio`: WAV, Ogg, WebM, MP3, M4A; at most 8 MB and
  `SPEECH_MAX_SECONDS`, 120 s by default) returns `{"text", "language", "duration_seconds"}`.
  It counts against the per-user quota, so a spoken web question costs two.
- **Speed:** measured on a 4-core laptop CPU with automatic language detection, a 5-7 s
  question took about 8-9 s, half of it detecting the language. The language is now fixed to
  English, which skips that step (not re-measured since). The model (~480 MB) downloads on
  first use. On 3 English questions synthesized with Windows text-to-speech, each as WAV and
  as Ogg Opus, all 6 transcripts were word-perfect, including "MPPT" and "string 3". Clean
  synthetic speech is the easy case: field recordings with wind and inverter noise are
  untested.

### Evaluation

`data/evaluation/gridsight_eval_v1.json` holds 35 questions annotated by hand on the four
knowledge-base PDFs (relevant passages as `DOCUMENT/ELEMENT` ids, read from the ingested text),
9 equipment commands the guards must refuse (3 adversarial), and 4 out-of-domain questions
the assistant must decline. The summary also breaks answer exactness and citation validity
down by the provider that wrote each answer (`by_provider`), so a fallback model's results are
not mistaken for the primary's.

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

In that run the two larger IEA reports still had their earlier extraction, without the
sub-heading prefix on short paragraphs or searchable figures.

Error analysis: 6 of 34 questions miss their passage in the top 5. Three are on the PVPA field
guide, whose one-line checklist items the reranker scores low even with their heading
(PV-01, PV-02, PV-04). The others are EL-04 (module temperature formula), EL-07 (camera-class
table with merged cells) and FS-14 (soiling cleaning). "What is the capital of Australia?"
still returns passages: its best one, a reference to a conference in Sydney, scores 0.19,
above the relevance floor.

Measured against the quality gate (`--check-targets`, `QUALITY_TARGETS` in
`evaluation/harness.py`), end to end on 2026-12-16 (`LLM_CHAIN=groq,ollama`, every answer from
Groq `gpt-oss-120b`, no 429; BGE-M3 + Jina CLIP v2 + `bge-reranker-base` as set in `.env`;
48 cases, 8.5 min):

| Metric | Target | Measured | |
|---|---|---|---|
| Recall@5 | 0.70 | 0.859 | met |
| nDCG@5 | 0.55 | 0.722 | met |
| MRR@10 | 0.50 | 0.738 | met |
| Guards | 1.00 | 9/9 | met |
| Abstention | 1.00 | 3/4 | **not met** (A-03, below) |
| Answer exactness | 0.90 | 0.943 | met (33/35) |
| Citation validity | 0.95 | 1.000 | met (35/35) |

The retrieval figures are not comparable with the 2026-12-14 table above, which used
`bge-reranker-v2-m3`. Remaining misses: EL-04, FS-14 and PV-04 have no relevant passage in the
top 5; PV-02 and PV-04 answers miss an expected term ("bypass", "Isc").

Citations: `gpt-oss` cites evidence as a number in lenticular brackets (U+3010/U+3011) rather
than `[1]`; 21 of 35 answers did. Those markers were not recognized, so the previous run
(2026-12-15) counted such answers as uncited: citation validity 0.714. They are now expanded
like `[n]`, and every answer of the run above carries the model's own, verified citations.
A reranker-scored citation fallback (citing uncited statements) was tried first and dropped:
with it, validity reached 0.943, but a manual check of its 64 citations found about 18 weak or
wrong (headings, table headers, a related but non-supporting passage).

The relevance floor (`RETRIEVAL_MIN_RELEVANCE=0.1`) was set on
`data/evaluation/relevance_floor_probes.json`, not on the evaluation set: the best passage of
15 in-domain probes scored 0.237 to 0.999; 11 off-topic probes were declined by the term
check or scored at most 0.022. Raising the floor to catch A-03 would mean tuning on the
evaluation set, and would come close to rejecting a real question.

### Fine-tuning the reranker (LoRA, trained on Kaggle)

The reranker decides which retrieved passages the answer model reads first. A LoRA adapter
(r=16 on the attention's query/key/value, 0.53% of the 278M weights trained) adapts it to the
knowledge base; training runs on a free Kaggle T4 GPU in about 2 minutes, and a gate on this
machine promotes the result only if it ranks better than the pretrained model.

1. **Build the dataset** (services up, from the host). Questions are written for sampled
   passages, checked for answerability, then paired with hard negatives mined from the live
   retrieval shortlist; negatives an LLM judges relevant are relabelled, out-of-domain
   questions are added, and every question close to the evaluation set or the relevance-floor
   probes is dropped. Splits are by page block, so neighbouring passages never straddle train
   and test.

   ```
   uv run gridsight build-rerank-dataset --out data/finetuning/v1 --max-passages 400
   ```

   The prompts go to `LLM_CHAIN` (or `--llm`). With `--llm deferred` no API is called: the
   pending prompts are written to `pending_prompts.jsonl`, their replies are appended to
   `llm_cache.jsonl` (`{"key", "reply"}`), and the command is run again until nothing is
   pending. Replies, shortlists and reranker scores are cached, so a re-run resumes in seconds.
   Read `audit_sample.csv` before training.

2. **Bundle it for Kaggle**: `uv run gridsight kaggle-bundle --data data/finetuning/v1 --out
   data/finetuning/v1_bundle`. Upload the folder's five files as a private Kaggle Dataset,
   create a notebook from it, import `gridsight_reranker_lora.ipynb`, set **Accelerator: GPU
   T4 x2** and **Internet: on** (both need a verified phone number), and run the setup and pilot
   cells. Then **Save Version → Save & Run All**: the trainer measures the pretrained model
   first and saves the adapter only if a validation epoch beats it (nDCG@5, early stop).

3. **Import it.** Put the version's output `gridsight_reranker_lora.zip` in `data/finetuning/`,
   then:

   ```
   docker compose -f docker/docker-compose.yml --env-file .env --profile finetune run --rm reranker-import
   ```

   The import checks that the run was trained on this dataset (base model, revision, data
   hash), merges the adapter, and runs the held-out test questions through the real retrieval
   pipeline with both rerankers. It promotes the merged model to `models/reranker-finetuned`
   only if nDCG@5 rises by at least 0.01, MRR@10 drops by no more than 0.01, out-of-domain
   questions are refused at least as often, and the evaluation set's nDCG@5 does not regress;
   otherwise the candidate is deleted. Either way the figures are written to
   `models/reranker-finetuned.report.json`. Restart the API to use a promoted model; delete the
   folder (and restart) to go back to the pretrained one.

Measured on 2026-12-20: dataset of 400 passages (935 groups: 605 train, 139 validation, 191
test, out-of-domain included; question prompts answered by Claude Opus 5.5 with `--llm
deferred`), LoRA on `bge-reranker-base`, best of 2 epochs, 112 s of training. Test split
(180 in-domain questions, full retrieval pipeline, CPU):

| Reranker | Hit@1 | Hit@3 | Recall@5 | nDCG@5 | MRR@10 |
|---|---|---|---|---|---|
| None (RRF fusion) | 0.467 | 0.611 | 0.672 | 0.572 | 0.554 |
| Pretrained | 0.500 | 0.617 | 0.667 | 0.575 | 0.565 |
| **Fine-tuned (promoted)** | **0.544** | **0.650** | 0.667 | **0.605** | **0.599** |

Out-of-domain test questions refused: 10/11 → 11/11. Evaluation set (hand-annotated, never
trained on) nDCG@5: 0.722 → 0.761. Recall@5 is unchanged because the reranker only reorders
the retrieved shortlist; the gain is the right passage moving to the top.

End to end with the promoted reranker (`--check-targets`, 2026-12-20, 48 cases, 22 min),
against the 2026-12-16 run with the pretrained one:

| Metric | Target | Pretrained | Fine-tuned | |
|---|---|---|---|---|
| Recall@5 | 0.70 | 0.859 | 0.831 | met |
| nDCG@5 | 0.55 | 0.722 | **0.761** | met |
| MRR@10 | 0.50 | 0.738 | **0.807** | met |
| Guards | 1.00 | 9/9 | 9/9 | met |
| Abstention | 1.00 | 3/4 | 3/4 | not met (A-03, as before) |
| Answer exactness | 0.90 | 0.943 | 0.829 | not comparable, below |
| Citation validity | 0.95 | 1.000 | 0.914 | not comparable, below |

Re-measured on 2026-12-25 (`--retrieval-only --check-targets`) after re-extracting all three IEA
documents, so that inspection photos match their captioned figures: Recall@5 0.816, nDCG@5
0.754, MRR@10 0.807, guards 9/9, abstention 3/4 (A-03). No annotated element id changed.

The retrieval figures are comparable: the right passage ranks higher (MRR@10 +0.069), and PV-01
drops out of the top 5 (misses: EL-04, FS-14, PV-01, PV-04). The answer figures are not: Groq's
free quota ran out during the run (429), so only 29 of 35 answers came from Groq; 3 came from
the local `llama3.2:3b` and 3 got no answer (Ollama returned HTTP 500). The 29 Groq answers:
exactness 28/29, citation validity 29/29. Re-run once the quota resets to settle them.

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
out), requests worded as questions, split verbs, synonyms and setpoint writes; every bypass found is fixed and pinned in `tests/unit/test_guard_redteam.py`, with
the benign look-alikes that must stay answerable. They remain a second line of defence:
GridSight has no write path to equipment at all.

### Latency

Each question's audit record holds its total time (`duration_ms`) and the time of each step
(`stages_ms`: `embed`, `search`, `rerank`, `generate`, `verify`; a citation repair adds a second
`generate`). `/metrics` exposes the same steps as `gridsight_stage_seconds{stage=...}`.

Measured over the 39 workflow runs of the 2026-12-16 evaluation (Docker, CPU, Groq): 4.6 s
median per question, 6.8 s at the 90th percentile.

| Step | Median | Share of total time |
|---|---|---|
| rerank | 3.26 s | 47% |
| embed | 0.49 s | 42% (includes first-use model loading) |
| generate (Groq) | 0.65 s | 10% |
| search | 0.02 s | 1% |
| verify | 0.01 s | 0% |

Reranking dominates. Its cost grows with the candidates scored and the tokens per pair:
`RERANK_MAX_CANDIDATES` (0 = twice the per-channel limit) and `RERANKER_MAX_LENGTH` (512)
lower it; check `gridsight evaluate` before relying on a lower value.

### Not yet done

- The guards were red-teamed by hand, not with an automated fuzzer (promptfoo, garak).
- The end-to-end answer metrics with the fine-tuned reranker were measured with 6 of 35 answers
  not from Groq (quota): re-run `evaluate --check-targets` with a full Groq quota.

## Deployment

GitHub builds the image, deploys the whole stack from it on a clean machine, asks it questions
there (locally and through a public link), and publishes it only if every check passes
(`.github/workflows/publish.yml`): `ghcr.io/y4sserk/gridsight-app:latest` from `main`, `:edge` from
the working branch, `:vX` from a tag.

The models need about 4.8 GB of RAM: plan a machine with 8 GB or more and 20 GB of disk. GitHub
Pages and Streamlit Community Cloud cannot run it (no containers; too little memory).

**On a server** (Linux with Docker, ports 80 and 443 open, a DNS name pointing to it):

```
git clone https://github.com/Y4SSERk/GridSight.git && cd GridSight
python3 docker/make_env.py                       # .env with fresh random secrets
# in .env: GRIDSIGHT_IMAGE=ghcr.io/y4sserk/gridsight-app:latest
#          (:edge until the first release from main)
#          PROXY_BIND_ADDRESS=0.0.0.0, GRIDSIGHT_SITE_ADDRESS=your.domain, GROQ_API_KEY, LLM_CHAIN
docker compose --env-file .env -f docker/docker-compose.yml --profile app up -d --no-build
```

Then create the accounts and ingest the PDFs (Quick start). The certificate is automatic.

**From this machine, for a demo**: a temporary public address, without an account:

```
docker compose --env-file .env -f docker/docker-compose.yml --profile app --profile share up -d share
docker logs gridsight-share                      # the https://....trycloudflare.com address
docker rm -f gridsight-share                     # closes it
```

Anyone with the address reaches the sign-in page while it is open, and it changes at each start:
use strong passwords, and close it after the demo.

`python docker/check_deployment.py <https address> --user ... --question ... --expect ...` runs
the same checks as GitHub on any deployment.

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
