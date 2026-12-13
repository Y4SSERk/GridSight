# GridSight
A multimodal AI platform for solar PV inspection and maintenance, combining deep learning-based anomaly detection in electroluminescence images with evidence-grounded RAG and agentic workflows for intelligent diagnosis.

## Status

Refitted from the MaintiDoc RAG platform: the ingestion, hybrid retrieval (PostgreSQL + Qdrant +
MinIO), citation verification, LangGraph orchestration, approval-gated tickets, MCP tools, API and
Streamlit UI are reused unchanged. No knowledge base is ingested yet.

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

- gitleaks secret scan over the full history;
- pip-audit on the dependencies;
- bandit static analysis (reviewed exceptions are marked `# nosec` with their reason);
- trivy misconfiguration scan of the Dockerfile.

### Not yet done

- The application and MLflow connect to PostgreSQL as the database owner. Separate
  least-privilege roles (application: DML only; migrations: DDL; MLflow: its own database)
  remain to be set up.
- The safety guards against equipment commands are deterministic regexes (French and English).
  They are a second line of defence, since GridSight has no write path to equipment, but they
  have not been red-teamed (e.g. with promptfoo or garak).
