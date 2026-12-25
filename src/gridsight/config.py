"""GridSight configuration management via pydantic-settings.

Loads settings from environment variables and the .env file. Secrets have no defaults: the
application refuses to start without them, or with placeholder / weak values.
"""

from __future__ import annotations

import re
from functools import cached_property

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    """GridSight application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- PostgreSQL ---
    # 127.0.0.1, not "localhost": services listen on IPv4 loopback only, and resolving
    # "localhost" to IPv6 ::1 first costs ~2 s per new connection on Windows.
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432
    postgres_user: str = "gridsight"
    postgres_password: str = Field(repr=False)
    postgres_db: str = "gridsight"
    # Least privilege (optional): when set, the API, UI jobs and MCP server connect as this
    # login role, a member of `gridsight_app` (data read/write only: no DDL, and the audit log
    # is append-only). POSTGRES_USER stays the schema owner, used by migrations and the purge.
    # Create the role once with `uv run gridsight db-app-role`.
    postgres_app_user: str = ""
    postgres_app_password: str = Field(default="", repr=False)

    # --- Qdrant ---
    qdrant_host: str = "127.0.0.1"
    qdrant_port: int = 6333
    qdrant_api_key: str = Field(repr=False)
    # Prefix for collection names; the test suite uses "test_" so it never touches real vectors.
    qdrant_collection_prefix: str = ""

    # --- MinIO ---
    minio_endpoint: str = "127.0.0.1:9000"
    minio_access_key: str = "gridsight"
    minio_secret_key: str = Field(repr=False)
    minio_secure: bool = False
    minio_bucket: str = "gridsight-documents"

    # --- MLflow ---
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"

    # --- Ollama (generation) ---
    ollama_base_url: str = "http://localhost:11434"
    # Override with a larger model on a GPU server, e.g. OLLAMA_MODEL=llama3.1:8b.
    ollama_model: str = "llama3.2"
    # How long Ollama keeps the model in memory after a call. Ollama's own default (5 min)
    # makes the next question after a pause reload the weights first.
    ollama_keep_alive: str = "30m"
    # Default context window (tokens). GridSight prompts are ~700-1300 tokens; a call whose
    # prompt would not fit gets a larger window automatically (never a truncated prompt).
    ollama_num_ctx: int = 2048
    # Maximum answer length (tokens). On CPU every token costs ~0.25 s, but the longest good
    # answers of the evaluation need ~300 tokens: lowering this cuts them.
    ollama_num_predict: int = 384
    # CPU threads Ollama generates with; 0 leaves the choice to Ollama. Set it to the number of
    # physical cores (performance cores on a hybrid CPU): Ollama's own guess can be far slower,
    # and the thread count changes only the speed, never the answer.
    ollama_num_thread: int = Field(default=0, ge=0)

    # --- Generation chain (cloud first, Ollama as the unlimited, private last resort) ---
    # Providers tried in order, comma-separated, from: groq, ollama. A cloud provider
    # without its API key is left out (with a warning). The default keeps everything local.
    llm_chain: str = "ollama"
    groq_api_key: str = Field(default="", repr=False)
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    # gpt-oss thinks before answering; "low" keeps that short (fast, and it leaves the token
    # allowance to the answer). Empty sends no reasoning_effort (for non-reasoning models).
    cloud_reasoning_effort: str = "low"
    # Reasoning and answer tokens together (reasoning counts toward this limit).
    cloud_max_completion_tokens: int = Field(default=2048, ge=256)
    # Longest wait for one cloud provider before moving on; keep it well under
    # QUERY_TIMEOUT_SECONDS so Ollama still has time to answer if every cloud provider fails.
    cloud_timeout_seconds: float = Field(default=30.0, gt=0)

    # --- Models (override to trade quality for RAM/latency; compare with `evaluate`) ---
    text_embedding_model: str = "BAAI/bge-m3"
    visual_embedding_model: str = "jinaai/jina-clip-v2"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    # Exact Hugging Face commits loaded for each model. Without a pin, an upstream update of the
    # model repository would silently change the query vectors against an existing index. The
    # embedding revisions are part of the index identity (`embedding_model_id`): changing one
    # requires re-ingesting. An empty value loads the repository's latest version (unpinned).
    # BGE-M3: the commit of its safetensors conversion (refs/pr/130), same weights as main
    # (verified: identical vectors). Main ships only pytorch_model.bin, a pickle that can run
    # code when loaded; safetensors cannot.
    text_embedding_revision: str = "9a0624b896d81da7492a910ffa53731274b6cf3d"
    visual_embedding_revision: str = "e10d47f5691d0454a0fb5d13f46f2199b74cb436"
    reranker_revision: str = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    # Fine-tuned reranker checkpoint (`gridsight finetune-reranker`); used when the directory
    # exists, otherwise the pretrained `reranker_model` is loaded.
    finetuned_reranker_path: str = "models/reranker-finetuned"
    # Speech-to-text for spoken questions (faster-whisper, local CPU, English).
    # Systran/faster-whisper-base is faster, -medium more accurate.
    speech_model: str = "Systran/faster-whisper-small"
    speech_model_revision: str = "536b0662742c02347bc0e980a01041f333bce120"
    speech_max_seconds: int = Field(default=120, ge=5, le=600)
    # Knowledge base: source PDFs in <dir>/source_pdfs, catalogue in <dir>/manifest.json.
    knowledge_base_dir: str = "data/knowledge_base"

    # Abstain when the cross-encoder gives every retrieved passage a relevance probability
    # below this (0 disables). Calibrated on data/evaluation/relevance_floor_probes.json (kept
    # apart from the evaluation set): in-domain best passages scored 0.237 to 0.999, off-topic
    # ones that passed the term check at most 0.022; 0.1 sits in that gap.
    retrieval_min_relevance: float = Field(default=0.1, ge=0.0, lt=1.0)
    # Reranking is the slowest step of a question on CPU (about half of it, measured): its cost
    # grows with the fused candidates scored (0 = twice the per-channel limit) and with the
    # tokens per (question, passage) pair.
    rerank_max_candidates: int = Field(default=0, ge=0, le=50)
    reranker_max_length: int = Field(default=512, ge=128, le=8192)

    # --- OCR of scanned pages (Tesseract + these language packs; see README) ---
    ocr_languages: str = "eng"

    # --- Security Secrets ---
    approval_secret_key: str = Field(repr=False)
    # Lifetime of API session tokens (hours).
    session_ttl_hours: int = 12
    # Bearer token for /metrics; when empty, /metrics is served to loopback clients only.
    metrics_token: str = Field(default="", repr=False)
    # Queries processed concurrently per API process; more are rejected with 503.
    max_concurrent_queries: int = 4
    # Questions one user may ask per minute (429 beyond); 0 disables the per-user limit.
    query_rate_limit_per_minute: int = Field(default=20, ge=0)
    # MCP stdio clients: the session token the server acts with (from POST /auth/login). Kept
    # in the server's environment so it never travels through tool arguments, i.e. through the
    # model's context and the MCP client's logs.
    mcp_session_token: str = Field(default="", repr=False)
    # --- Telegram ---
    # Token from @BotFather; when set, the API polls Telegram for messages and answers the
    # technicians who linked their Telegram account to GridSight (see README, "Telegram").
    telegram_bot_token: str = Field(default="", repr=False)
    # Telegram questions answered at once per process; more get a "busy, retry" reply.
    telegram_max_concurrent: int = Field(default=2, ge=1)

    login_max_failures: int = 5
    login_lockout_minutes: int = 15

    # --- Retention (uv run gridsight purge) ---
    audit_retention_days: int = 365
    superseded_revisions_kept: int = 1

    # --- Telemetry ---
    log_level: str = "INFO"
    log_json: bool = False
    # LangSmith tracing of the workflow (off by default). When on, every question's graph run,
    # with the question, the evidence excerpts and the answer, is sent to LANGSMITH_ENDPOINT.
    # Approval tokens and photo bytes are always redacted; LANGSMITH_HIDE_CONTENT=true also
    # hides every input and output (only the run tree, timings and errors are sent).
    langsmith_tracing: bool = False
    langsmith_api_key: str = Field(default="", repr=False)
    langsmith_project: str = "gridsight"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_hide_content: bool = False

    # --- Budget limits per query ---
    # Model calls (one answer + at most one citation repair, with headroom).
    max_model_calls: int = 6
    # Wall-clock deadline; measured ~80 s per model call on CPU (llama3.2:3b).
    query_timeout_seconds: int = 240

    @field_validator("ollama_base_url")
    @classmethod
    def _http_url_only(cls, value: str) -> str:
        """Ollama is called with urllib, which would also open file:// and ftp:// URLs."""
        if not value.startswith(("http://", "https://")):
            raise ValueError("must be an http:// or https:// URL")
        return value

    @field_validator("groq_base_url", "langsmith_endpoint")
    @classmethod
    def _https_only(cls, value: str) -> str:
        """Cloud APIs receive an API key: never over plain http (or file://, ftp://)."""
        if not value.startswith("https://"):
            raise ValueError("must be an https:// URL")
        return value

    @field_validator("cloud_reasoning_effort")
    @classmethod
    def _known_effort(cls, value: str) -> str:
        if value not in ("", "low", "medium", "high"):
            raise ValueError("must be low, medium, high or empty")
        return value

    @property
    def llm_providers(self) -> list[str]:
        """The configured generation chain, in order."""
        return [p.strip().lower() for p in self.llm_chain.split(",") if p.strip()]

    @property
    def usable_llm_providers(self) -> list[str]:
        """The chain without the cloud providers that have no API key."""
        return [p for p in self.llm_providers if p != "groq" or self.groq_api_key]

    @model_validator(mode="after")
    def _valid_chain(self) -> Settings:
        providers = self.llm_providers
        unknown = sorted(set(providers) - {"groq", "ollama"})
        if not providers or unknown or len(set(providers)) != len(providers):
            raise ValueError(
                "LLM_CHAIN must list groq and/or ollama, each at most once "
                f"(got {self.llm_chain!r})"
            )
        cloud_used = "groq" in providers and bool(self.groq_api_key)
        if cloud_used and self.cloud_timeout_seconds >= self.query_timeout_seconds:
            raise ValueError("CLOUD_TIMEOUT_SECONDS must be below QUERY_TIMEOUT_SECONDS")
        return self

    @model_validator(mode="after")
    def _tracing_needs_key(self) -> Settings:
        if self.langsmith_tracing and not self.langsmith_api_key:
            raise ValueError("LANGSMITH_TRACING=true requires LANGSMITH_API_KEY")
        return self

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.telegram_bot_token)

    @model_validator(mode="after")
    def _telegram_token_shape(self) -> Settings:
        if self.telegram_bot_token and not re.fullmatch(
            r"[0-9]{5,16}:[A-Za-z0-9_-]{30,64}", self.telegram_bot_token
        ):
            raise ValueError("TELEGRAM_BOT_TOKEN must look like <digits>:<secret> (@BotFather)")
        return self

    @model_validator(mode="after")
    def _app_role_complete(self) -> Settings:
        if bool(self.postgres_app_user) != bool(self.postgres_app_password):
            raise ValueError("POSTGRES_APP_USER and POSTGRES_APP_PASSWORD go together")
        if self.postgres_app_password and (
            len(self.postgres_app_password) < 16
            or self.postgres_app_password.startswith("changeme")
        ):
            raise ValueError("POSTGRES_APP_PASSWORD is too weak (min 16 chars)")
        if self.postgres_app_user and self.postgres_app_user == self.postgres_user:
            raise ValueError("POSTGRES_APP_USER must differ from the owner POSTGRES_USER")
        return self

    @model_validator(mode="after")
    def _reject_weak_secrets(self) -> Settings:
        """Refuse to start with placeholder or weak secrets."""
        weak = [
            name
            for name in (
                "postgres_password",
                "minio_secret_key",
                "approval_secret_key",
                "qdrant_api_key",
            )
            if not str(getattr(self, name)) or str(getattr(self, name)).startswith("changeme")
        ]
        if len(self.approval_secret_key) < 32 and "approval_secret_key" not in weak:
            weak.append("approval_secret_key (min 32 chars)")
        if weak:
            raise ValueError(
                "GridSight refuses missing, default or weak secrets: "
                + ", ".join(weak)
                + '. Generate with: python -c "import secrets; print(secrets.token_urlsafe(32))"'
            )
        return self

    # ---- Derived Properties ----

    @cached_property
    def postgres_dsn(self) -> str:
        """Synchronous PostgreSQL DSN (psycopg2) of the schema owner (migrations, purge).

        Uses ``URL.create`` to safely percent-encode credentials that
        may contain reserved URI characters (``@``, ``/``, ``:``, etc.).
        """
        return URL.create(
            drivername="postgresql+psycopg2",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        ).render_as_string(hide_password=False)

    @cached_property
    def runtime_dsn(self) -> str:
        """DSN of the application at runtime: the least-privilege role when configured."""
        if not self.postgres_app_user:
            return self.postgres_dsn
        return URL.create(
            drivername="postgresql+psycopg2",
            username=self.postgres_app_user,
            password=self.postgres_app_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        ).render_as_string(hide_password=False)


def get_settings() -> Settings:
    """Create and return a Settings instance. Not cached — call once at startup."""
    return Settings()
