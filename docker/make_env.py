"""Create .env from .env.example with fresh random secrets (never overwrites an existing .env).

python docker/make_env.py            # standard library only: runs on a bare server
"""

from __future__ import annotations

import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRETS = (
    "POSTGRES_PASSWORD",
    "QDRANT_API_KEY",
    "MINIO_SECRET_KEY",
    "APPROVAL_SECRET_KEY",
    "MLFLOW_DB_PASSWORD",
)


def fill_secrets(template: str) -> str:
    """Return the template with every required secret set to its own random value."""
    for name in SECRETS:
        template, count = re.subn(
            rf"(?m)^{name}=.*$", f"{name}={secrets.token_urlsafe(32)}", template
        )
        if count != 1:
            raise ValueError(f"{name} must appear exactly once in .env.example")
    return template


def main() -> int:
    target = ROOT / ".env"
    content = fill_secrets((ROOT / ".env.example").read_text(encoding="utf-8"))
    try:
        with target.open("x", encoding="utf-8", newline="\n") as f:
            target.chmod(0o600)
            f.write(content)
    except FileExistsError:
        print(f"{target} already exists: left unchanged.", file=sys.stderr)
        return 1
    print(f"{target} created. Add GROQ_API_KEY (and LLM_CHAIN=groq,ollama) for fast answers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
