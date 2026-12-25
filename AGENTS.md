# AGENTS.md — GridSight Coding Conventions

This file documents conventions for AI coding assistants working on this repository.

## Language & Stack

- **Python 3.14** — target runtime.
- **uv** — package manager. Use `uv run` to execute scripts within the virtual environment.
- **SQLAlchemy 2.x** — sync engine, one shared pool per process (`storage/db.get_engine`). All SQL is parameterized `text()`; no ORM models.
- **Alembic** — database migrations. Never modify the database schema outside of migrations.
- **FastAPI** — the single authenticated HTTP boundary (`api/app.py`, question routes in `api/queries.py`, shared dependencies in `api/deps.py`). Identity and access groups come from the session, never from the client; `test_every_route_requires_a_session_except_the_public_ones` enforces it for every route. The Telegram channel (`channels/telegram.py`) has no route of its own: the API polls Telegram, and Telegram users are mapped to accounts by one-time link codes.
- **LangGraph** — workflow orchestration. Bounded state graphs; every loop is capped by the model-call budget and the query deadline.
- **FastMCP** — MCP tool server (`uv run gridsight mcp`). 3 tools only: `get_equipment_history`, `get_open_tickets`, `create_ticket`; callers authenticate with a session token.
- **Dependencies** — the runtime includes the model stack (models load lazily, on first use); the web UI (`ui`) and MLflow (`experiment`) are extras.

## Code Style

- **Formatter/Linter**: Ruff (configured in `pyproject.toml`). Run `uv run ruff check . --fix` and `uv run ruff format .`.
- **Type Checking**: Mypy strict mode. All public functions must have type annotations.
- **Line Length**: 100 characters.
- **Imports**: Sorted by isort (via Ruff). Use `from __future__ import annotations` in all modules.

## Architecture Rules

1. **PostgreSQL is the sole authority** for active document revisions (`documents.active_revision_id`). Qdrant stores no mutable flags.
2. **No hardcoded secrets.** All secrets come from environment variables via `pydantic-settings`.
3. **No equipment write APIs.** The system physically lacks SSH, CLI, or write interfaces to PV plant equipment (inverters, trackers, SCADA).
4. **Human-in-the-loop for tickets.** Ticket creation requires a single-use approval token; only its HMAC-SHA256 digest is stored, and consumption + insert + audit share one transaction.
5. **Least privilege.** The runtime connects as `POSTGRES_APP_USER` (group `gridsight_app`, no DDL, append-only `audit_log`) when set; only migrations and the purge use the owner (`get_engine(settings, owner=True)`).
6. **All retrieved content is untrusted.** Wrap in `[UNTRUSTED_DOCUMENT_DATA]` delimiters (via `format_untrusted_context`, which defangs forged delimiters) before LLM context injection.
7. **No simulated results.** Never fabricate metrics, training curves or model outputs outside tests; unavailable conditions are reported as skipped.
8. **No document/equipment IDs hardcoded in `src/`.** Scope comes from the caller's session and the database.

## Testing

- `tests/unit/` — no external services; `tests/conftest.py` injects the model test doubles of
  `tests/doubles.py` (the application itself has a single runtime: the real models).
- `tests/integration/` — requires Docker services running (< 30s).
- Security tests (injection, tampering, auth bypass) live in `tests/unit/test_hardening.py` and `tests/integration/test_hardening_integration.py`; guard bypasses in `tests/unit/test_guard_redteam.py` (add each new one with its benign look-alike).
- `data/evaluation/gridsight_eval_v1.json` is hand-annotated on the knowledge base: never fill it from retrieval output.
- Tune thresholds (e.g. `RETRIEVAL_MIN_RELEVANCE`) on `data/evaluation/relevance_floor_probes.json`, never on the evaluation set; keep the two sets free of shared questions.
- `tests/smoke/` — end-to-end validation on the real models, Ollama and stores
  (`GRIDSIGHT_SMOKE_USE_ENV=1`).
- Run all: `uv run pytest`
- Run integration only: `uv run pytest tests/integration/ -v`

## Database Migrations

- All schema changes go through Alembic. There is no ORM metadata, so write migrations by hand: `uv run alembic revision -m "description"`
- Apply: `uv run alembic upgrade head`
- Never use raw DDL outside of migration files.

## Commit Messages

Use conventional commits: `feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`.
