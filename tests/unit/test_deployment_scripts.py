"""Deployment helpers in docker/: .env generation and the outside check of a deployment."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

pytestmark = pytest.mark.unit
DOCKER = Path(__file__).resolve().parents[2] / "docker"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, DOCKER / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _values(env: str) -> dict[str, str]:
    lines = [line for line in env.splitlines() if line and not line.startswith("#")]
    return {k: v.split(" #")[0].strip() for k, v in (line.split("=", 1) for line in lines)}


def test_env_file_gets_distinct_secrets_accepted_by_the_settings() -> None:
    make_env = _load("make_env")
    template = (DOCKER.parent / ".env.example").read_text(encoding="utf-8")

    first, second = _values(make_env.fill_secrets(template)), _values(template)

    generated = [first[name] for name in make_env.SECRETS]
    assert len(set(generated)) == len(make_env.SECRETS)
    assert all(len(value) >= 32 and not value.startswith("changeme") for value in generated)
    changed = {name for name in first if first[name] != second[name]}
    assert changed == set(make_env.SECRETS)


def test_existing_env_file_is_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_env = _load("make_env")
    monkeypatch.setattr(make_env, "ROOT", tmp_path)
    (tmp_path / ".env.example").write_text(
        "".join(f"{name}=\n" for name in make_env.SECRETS), encoding="utf-8"
    )
    (tmp_path / ".env").write_text("mine", encoding="utf-8")

    assert make_env.main() == 1
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "mine"

    (tmp_path / ".env").unlink()
    assert make_env.main() == 0
    assert all(_values((tmp_path / ".env").read_text(encoding="utf-8")).values())


def test_deployment_check_sends_no_password_over_plain_http() -> None:
    with pytest.raises(SystemExit, match="https"):
        _load("check_deployment").Site("http://pv.example.com", insecure=False)
