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

Fill each manifest entry from the PDF's title page, then ingest (a bare file name resolves in
`source_pdfs/`; page numbers are kept per element for citations):

```
uv run alembic upgrade head
uv run gridsight ingest iea_el_imaging_2018.pdf --document-id IEA-PVPS-EL-2018 --revision 1.0 \
    --title "<title>" --publisher "<publisher>" --publication-year <year> \
    --document-type <type> --topic "<topic>" --source-url "<url>"
```

## Quick start

```
cp .env.example .env          # fill in the secrets
docker compose -f docker/docker-compose.yml --env-file .env up -d postgres qdrant minio
uv sync --all-extras
uv run python -m uvicorn gridsight.api.app:app --port 8000      # needs Ollama running
uv run python -m streamlit run src/gridsight/ui/app.py
```
