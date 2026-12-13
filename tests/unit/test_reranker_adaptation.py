"""Reranker adaptation: layer freezing, promote-only-if-better, and checkpoint loading."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from gridsight.experiment.fine_tuning import FineTuningResult, _freeze_lower_layers
from gridsight.experiment.reranker_adaptation import run_reranker_adaptation
from gridsight.retrieval import reranker as reranker_mod

if TYPE_CHECKING:
    from collections.abc import Iterator


class _Param:
    def __init__(self, n: int) -> None:
        self.requires_grad = True
        self._n = n

    def numel(self) -> int:
        return self._n


class _Module:
    def __init__(self, *params: _Param) -> None:
        self._params = list(params)

    def parameters(self) -> list[_Param]:
        return self._params


def _fake_hf_model(n_layers: int = 6) -> SimpleNamespace:
    layers = [_Module(_Param(10)) for _ in range(n_layers)]
    embeddings = _Param(100)
    base = SimpleNamespace(
        encoder=SimpleNamespace(layer=layers),
        parameters=lambda: [embeddings, *(p for layer in layers for p in layer.parameters())],
    )
    head = _Param(5)
    return SimpleNamespace(
        base_model_prefix="roberta",
        roberta=base,
        layers=layers,
        parameters=lambda: [*base.parameters(), head],
    )


def test_freeze_keeps_only_top_layers_and_head_trainable() -> None:
    model = _fake_hf_model()
    trainable, total = _freeze_lower_layers(model, 2)
    assert (trainable, total) == (2 * 10 + 5, 100 + 6 * 10 + 5)
    assert [layer.parameters()[0].requires_grad for layer in model.layers] == [
        False, False, False, False, True, True,
    ]  # fmt: skip


def test_freeze_none_trains_everything_and_bad_counts_fail() -> None:
    model = _fake_hf_model()
    assert _freeze_lower_layers(model, None) == (165, 165)
    with pytest.raises(ValueError, match="trainable_layers"):
        _freeze_lower_layers(model, 7)


def _ablation(pretrained: float, finetuned: float) -> SimpleNamespace:
    def res(name: str, mrr: float) -> SimpleNamespace:
        return SimpleNamespace(
            condition=name, mrr_at_10=mrr, ndcg_at_5=mrr, recall_at_5=mrr, hit_at_1=mrr,
            num_queries=3,
        )  # fmt: skip

    return SimpleNamespace(
        results=[res("no_reranker", 0.1), res("pretrained_reranker", pretrained),
                 res("finetuned_reranker", finetuned)]
    )  # fmt: skip


@pytest.fixture
def adaptation_env(tmp_path: Path) -> Iterator[tuple[Any, Path]]:
    settings = MagicMock(
        reranker_model="base-model",
        finetuned_reranker_path=str(tmp_path / "models" / "reranker-finetuned"),
    )
    pg = MagicMock()
    pg.get_active_revision.return_value = {"id": uuid4(), "revision": "1.1"}
    dataset = SimpleNamespace(train=[1, 2], val=[3], test=[4])

    def fake_train(self: Any, *a: Any, **kw: Any) -> FineTuningResult:
        out = Path(self.output_dir)
        out.mkdir(parents=True)
        (out / "config.json").write_text("{}")
        return FineTuningResult("base-model", 2, 1, 1, 2e-5, 0.1, 0.0, 1.0, str(out))

    with (
        patch("gridsight.storage.postgres.PostgresStorageAdapter", return_value=pg),
        patch("gridsight.experiment.triplet_generator.TripletGenerator") as gen,
        patch("gridsight.experiment.fine_tuning.RerankerFineTuner.train", fake_train),
    ):
        gen.return_value.generate.return_value = dataset
        yield settings, Path(settings.finetuned_reranker_path)


@pytest.mark.parametrize(("finetuned", "promoted"), [(0.6, True), (0.5, False), (0.4, False)])
def test_checkpoint_is_promoted_only_if_it_ranks_better(
    adaptation_env: tuple[Any, Path], finetuned: float, promoted: bool
) -> None:
    settings, final_dir = adaptation_env
    with patch("gridsight.experiment.ablation.AblationRunner") as runner:
        runner.return_value.run.return_value = _ablation(0.5, finetuned)
        report = run_reranker_adaptation("DOC-1", settings=settings)

    assert report["promoted"] is promoted
    assert (final_dir / "config.json").is_file() is promoted
    assert not final_dir.with_name("reranker-finetuned.candidate").exists()  # never left behind
    saved = json.loads(final_dir.with_name("reranker-finetuned.report.json").read_text())
    assert saved["ablation"]["finetuned_reranker"]["mrr_at_10"] == finetuned
    assert saved["promoted"] is promoted


def test_promoted_checkpoint_replaces_the_pretrained_reranker(tmp_path: Path) -> None:
    settings = MagicMock(
        reranker_model="base-model",
        finetuned_reranker_path=str(tmp_path / "ckpt"),
    )
    reranker_mod._shared_reranker.cache_clear()
    try:
        assert reranker_mod.get_reranker_service(settings).model_name_or_path == "base-model"  # type: ignore[attr-defined]
        (tmp_path / "ckpt").mkdir()
        (tmp_path / "ckpt" / "config.json").write_text("{}")
        svc = reranker_mod.get_reranker_service(settings)
        assert svc.model_name_or_path == str(tmp_path / "ckpt")  # type: ignore[attr-defined]
    finally:
        reranker_mod._shared_reranker.cache_clear()


def test_promotion_needs_a_clear_top5_gain_without_mrr_regression() -> None:
    from gridsight.experiment.reranker_adaptation import promotion_decision

    def m(ndcg: float, mrr: float) -> SimpleNamespace:
        return SimpleNamespace(ndcg_at_5=ndcg, mrr_at_10=mrr)

    assert promotion_decision(m(0.567, 0.536), m(0.603, 0.537))[0] is True
    assert promotion_decision(m(0.567, 0.536), m(0.572, 0.540))[0] is False  # noise-level gain
    assert promotion_decision(m(0.567, 0.536), m(0.650, 0.500))[0] is False  # MRR regression


def test_promotion_is_refused_when_searches_failed() -> None:
    from gridsight.experiment.reranker_adaptation import promotion_decision

    pretrained = SimpleNamespace(ndcg_at_5=0.40, mrr_at_10=0.40, failed_queries=3)
    finetuned = SimpleNamespace(ndcg_at_5=0.70, mrr_at_10=0.70, failed_queries=0)
    promoted, decision = promotion_decision(pretrained, finetuned)
    assert promoted is False and "failed searches (pretrained 3, fine-tuned 0)" in decision


def test_reference_regression_blocks_promotion(adaptation_env: tuple[Any, Path]) -> None:
    settings, final_dir = adaptation_env
    with (
        patch("gridsight.experiment.ablation.AblationRunner") as runner,
        patch(
            "gridsight.experiment.reranker_adaptation.reference_ndcg",
            return_value={"pretrained": 0.54, "finetuned": 0.50},
        ),
    ):
        runner.return_value.run.return_value = _ablation(0.5, 0.6)  # wins on triplets
        report = run_reranker_adaptation("DOC-1", settings=settings, reference_dataset={})
    assert report["promoted"] is False
    assert "regression" in report["decision"]
    assert not final_dir.exists()
