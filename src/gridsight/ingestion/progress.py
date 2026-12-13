"""Human-readable ingestion progress, printed to stderr (one line per step, log-file friendly)."""

from __future__ import annotations

import sys
import time

_START = time.monotonic()


def report(stage: str, done: int, total: int, every: int = 1) -> None:
    """Print ``[progress] <stage> done/total (pct%) elapsed`` every ``every`` steps and at the end."""
    if total <= 0 or (done % every and done != total):
        return
    elapsed = int(time.monotonic() - _START)
    print(
        f"[progress] {stage}: {done}/{total} ({100 * done // total}%)"
        f" - {elapsed // 60}m{elapsed % 60:02d}s elapsed",
        file=sys.stderr,
        flush=True,
    )
