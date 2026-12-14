# GridSight
An evidence-grounded multimodal assistant for solar PV inspection and maintenance: it answers
technicians' questions (text, and EL/IR inspection photos) from the PV maintenance literature,
with every answer cited to a page of a document, plus approval-gated maintenance tickets and
MCP tools.

## Status

Implemented: ingestion, hybrid retrieval (PostgreSQL + Qdrant + MinIO), citation verification,
LangGraph orchestration, approval-gated tickets, MCP tools, the API and the Streamlit UI.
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
```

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

## Security

What protects a deployment, and what the operator still has to do.

### Exposure and TLS

- Infrastructure ports (PostgreSQL, Qdrant REST, MinIO, MLflow) are published on `127.0.0.1`
  only. The Qdrant gRPC port is not published (GridSight uses REST).
- With `--profile app`, the `proxy` service (Caddy) terminates TLS in front of the API:

  ```
  docker compose -f docker/docker-compose.yml --env-file .env --profile app up -d
  ```

  With the default `GRIDSIGHT_SITE_ADDRESS=localhost`, Caddy signs the certificate with its own
  local CA. Trust that CA once on the client machine (`docker cp
  gridsight-proxy:/data/caddy/pki/authorities/local/root.crt .`, then import it). For the LAN, set
  `PROXY_BIND_ADDRESS=0.0.0.0` and `GRIDSIGHT_SITE_ADDRESS` to the server's DNS name. Keep
  `API_BIND_ADDRESS` at `127.0.0.1`, because the plain-HTTP API port would bypass TLS.
- The API trusts `X-Forwarded-For` only from the proxy's fixed address
  (`GRIDSIGHT_PROXY_IP`, default `172.30.57.250`; `FORWARDED_ALLOW_IPS` follows it unless set).
  If the subnet `GRIDSIGHT_SUBNET` clashes with a local network, change it and set
  `GRIDSIGHT_PROXY_IP` to an address inside the new subnet. An older `gridsight_default` network
  has no fixed subnet and must be recreated once with `docker compose down` (volumes are kept).
- **Ollama has no authentication.** Keep it on loopback, which is its default
  (`OLLAMA_HOST=127.0.0.1`). Docker Desktop still reaches it through `host.docker.internal`. On
  Linux, bind it to the Docker bridge (`OLLAMA_HOST=172.17.0.1`), never to `0.0.0.0`, and
  firewall port 11434 from other machines.

### Containers

- Every container runs with `no-new-privileges`.
- The API, purge and proxy containers also have:
  - every Linux capability dropped (the proxy keeps only `NET_BIND_SERVICE`);
  - a read-only root filesystem, with a size-capped `/tmp`;
  - a process limit.
- The API image runs as an unprivileged user (uid 10001) from base images pinned by digest.

### Application

- **Logins:** passwords are hashed with scrypt. Session tokens are opaque, and only their
  SHA-256 is stored. A source IP is locked out after `LOGIN_MAX_FAILURES` failures.
  `gridsight set-password` closes every open session of that user.
- **Access control:** access groups and equipment permissions are resolved from the session
  on the server, never from the request.
- **Query limits:** `QUERY_RATE_LIMIT_PER_MINUTE` questions per user per minute (HTTP 429), and
  `MAX_CONCURRENT_QUERIES` per process (HTTP 503).
- **Security headers on every response:**
  - `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`;
  - a deny-all Content-Security-Policy (except on `/docs`);
  - HSTS when the request arrived over HTTPS.
- **Request IDs:** a client-supplied `X-Request-ID` is kept only if it is a short plain token.
- **SQL:** every query is parameterized. Retrieved content reaches the model inside
  `[UNTRUSTED_DOCUMENT_DATA]` delimiters that a document cannot forge.
- **Tickets:** creating one requires a single-use human approval token.

### MCP server

The tools take no session token argument: tool arguments pass through the model's context
and the MCP client's logs. Give the server a session token from `POST /auth/login` in its
environment instead (it expires with the session, `SESSION_TTL_HOURS`):

```json
{
  "mcpServers": {
    "gridsight": {
      "command": "uv",
      "args": ["--directory", "C:/path/to/GridSight", "run", "gridsight", "mcp"],
      "env": { "MCP_SESSION_TOKEN": "<token from POST /auth/login>" }
    }
  }
}
```

To try the tools by hand with MCP Inspector:

```powershell
$env:MCP_SESSION_TOKEN = "<token>"; npx @modelcontextprotocol/inspector uv run gridsight mcp
```

### CI

On every push, CI runs these checks:

- ruff, mypy (strict) and the unit tests;
- the integration tests against real PostgreSQL, Qdrant and MinIO services, on a reference
  manual the suite generates (`tests/integration/reference_manual.py`), since the knowledge-base
  PDFs are not versioned;
- gitleaks secret scan over the full history;
- pip-audit on the dependencies;
- bandit static analysis (reviewed exceptions are marked `# nosec` with their reason);
- trivy misconfiguration scan of the Dockerfile.

### Not yet done

- The application and MLflow connect to PostgreSQL as the database owner. Separate
  least-privilege roles (application: DML only; migrations: DDL; MLflow: its own database)
  remain to be set up.
- The safety guards against equipment commands are deterministic regexes (English).
  They are a second line of defence, since GridSight has no write path to equipment, but they
  have not been red-teamed (e.g. with promptfoo or garak).
