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
