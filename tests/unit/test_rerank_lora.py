"""Grouped reranker dataset, LoRA trainer, Kaggle bundle and adapter import (no network)."""

from __future__ import annotations

import json
import re
import zipfile
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pytest

from gridsight.domain.models import ElementType, MatchType, RetrievedElement
from gridsight.experiment import adapter_import, lora_trainer
from gridsight.experiment.kaggle_bundle import NOTEBOOK, build_bundle
from gridsight.experiment.lora_trainer import TrainConfig, group_loss, ranking_metrics
from gridsight.experiment.rerank_dataset import (
    JUDGE_SYSTEM,
    OOD_SYSTEM,
    QUESTION_SYSTEM,
    BuildConfig,
    LLMQuotaExhaustedError,
    RerankDatasetBuilder,
    close_to_any,
    copied_ratio,
    is_boilerplate,
    load_records,
    near_duplicates,
    negative_counts,
    ood_split,
    parse_json_reply,
    write_dataset,
)
from gridsight.retrieval.service import RetrievalScope, RetrievalService
from tests.doubles import HashEmbedder

if TYPE_CHECKING:
    from pathlib import Path

FILLER = (
    "Technicians inspect the inverter strings and the module junction boxes, record the "
    "measured values and compare them with the commissioning report before any action. "
    "Each value is logged with the date, the weather and the irradiance."
)
REV = uuid4()


# --------------------------------------------------------------------------- pure helpers


def test_boilerplate_detection_keeps_real_text_and_tables() -> None:
    toc = "Contents ....... 3\nScope ....... 5\nMethods ....... 9\nResults ....... 12"
    refs = "[1] Smith et al. 2019, doi 10.1/x. [2] Lee et al., vol. 3, pp. 4-9. [3] https://x.y"
    assert is_boilerplate(toc)
    assert is_boilerplate(refs)
    assert is_boilerplate("Copyright 2022 IEA PVPS. All rights reserved.")
    entry = "[66] T. Potthoff, K. Bothe et al., Prog. Photovoltaics, vol. 18, pp. 100-106."
    assert is_boilerplate(entry)
    cited = (
        "Hot spots and isolation faults follow UV damage [50], [51], [52], [53]; the severity "
        "of the hot spots depends on the shading and the bypass diode state."
    )
    assert not is_boilerplate(cited)
    assert not is_boilerplate(FILLER)
    assert not is_boilerplate("12.5 | 600 | 0.98 | 1.02", ElementType.TABLE_ROW.value)
    assert is_boilerplate("12.5 | 600 | 0.98 | 1.02", ElementType.TEXT_PARA.value)


def test_copied_ratio_flags_copied_wording_only() -> None:
    assert copied_ratio("inspect the inverter strings and the module junction boxes", FILLER) > 0.5
    assert copied_ratio("Why does one string produce less power after hail?", FILLER) == 0.0
    assert copied_ratio("two words", FILLER) == 0.0


def test_near_duplicates_and_holdout_closeness() -> None:
    vectors = [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]]
    assert near_duplicates(vectors, 0.95) == {1}
    assert close_to_any(vectors, [[0.0, 2.0]], 0.9) == {2}
    assert close_to_any(vectors, [], 0.9) == set()


def test_parse_json_reply_ignores_reasoning_and_fences() -> None:
    reply = '<think>{"no": 1}</think>```json\n{"questions": ["a"]}\n```'
    assert parse_json_reply(reply) == {"questions": ["a"]}
    with pytest.raises(ValueError):
        parse_json_reply("no json here")


def test_negative_counts_and_ood_split() -> None:
    assert negative_counts(7) == (5, 1, 1)
    assert sum(negative_counts(4)) == 4
    assert negative_counts(0) == (0, 0, 0)
    assert ood_split("How do I bake bread?") == ood_split("How do I bake bread?")


# --------------------------------------------------------------------------- builder fakes


def _passages() -> list[dict[str, Any]]:
    elements = [
        {
            "element_id": f"DOC-A/P{i:02d}-PARA-01",
            "element_type": ElementType.TEXT_PARA.value,
            "page_number": i,
            "content_text": f"Section on tag{i} faults. {FILLER}",
        }
        for i in range(1, 21)
    ]
    # Page 21 repeats page 5's topic: a negative for tag5 questions that also answers them.
    elements.append(
        {
            "element_id": "DOC-A/P21-PARA-01",
            "element_type": ElementType.TEXT_PARA.value,
            "page_number": 21,
            "content_text": f"Again about tag5 faults, second description. {FILLER}",
        }
    )
    elements.append(
        {
            "element_id": "DOC-A/P22-PARA-01",
            "element_type": ElementType.TEXT_PARA.value,
            "page_number": 22,
            "content_text": "Contents ....... 3\nScope ....... 5\nMethods ....... 9\nEnd ....... 12",
        }
    )
    return elements


class _Postgres:
    def __init__(self) -> None:
        self.elements = _passages()

    def get_active_revisions(
        self, document_ids: list[str] | None = None, access_groups: list[str] | None = None
    ) -> dict[UUID, dict[str, Any]]:
        return {REV: {"document_id": "DOC-A", "revision": "1"}}

    def get_elements_by_revision(self, revision_id: UUID) -> list[dict[str, Any]]:
        return self.elements


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class _Retrieval:
    def __init__(self, elements: list[dict[str, Any]]) -> None:
        self.elements = elements

    def resolve_scope(
        self, access_groups: list[str] | None = None, document_ids: list[str] | None = None
    ) -> RetrievalScope:
        return RetrievalScope(revision_ids=[REV])

    def fused_candidates(
        self, query: str, access_groups: list[str], scope: RetrievalScope, limit: int = 10
    ) -> list[RetrievedElement]:
        q = _words(query)
        ranked = sorted(
            self.elements,
            key=lambda e: (-len(q & _words(e["content_text"])), e["page_number"]),
        )
        return [
            RetrievedElement(
                element_id=e["element_id"],
                revision_id=REV,
                document_id="DOC-A",
                page_number=e["page_number"],
                content_text=e["content_text"],
                element_type=ElementType(e["element_type"]),
                score=1.0,
                match_type=MatchType.HYBRID,
                content_hash_sha256="0" * 64,
            )
            for e in ranked[: 2 * limit]
        ]


class _LLM:
    """Writes tagged questions, judges by tag, and lists off-topic questions."""

    def __init__(self, texts: dict[str, str]) -> None:
        self.texts = texts
        self.calls: dict[str, int] = {}

    def generate(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        timeout: float | None = None,
        stop: list[str] | None = None,
    ) -> str:
        prompt = messages[0]["content"]
        self.calls[system_prompt or ""] = self.calls.get(system_prompt or "", 0) + 1
        if system_prompt == QUESTION_SYSTEM:
            eid = re.search(r"ELEMENT_ID: (\S+)", prompt).group(1)  # type: ignore[union-attr]
            tag = re.search(r"tag\d+", self.texts[eid]).group(0)  # type: ignore[union-attr]
            return json.dumps(
                {
                    "questions": [
                        {"style": "symptom", "question": f"What should I check for {tag} on site?"},
                        {"style": "short", "question": f"{tag} fault meaning"},
                        # Copies the passage: dropped before judging.
                        {"style": "why_how", "question": "inspect the inverter strings and the "
                         "module junction boxes, record the measured values?"},
                    ]
                }
            )  # fmt: skip
        if system_prompt == JUDGE_SYSTEM:
            evidence = re.findall(r"ELEMENT_ID: (\S+)", prompt)
            questions = dict(re.findall(r"QUESTION #(\d+): (.*)", prompt))
            pairs = re.findall(r"PAIR (\d+): does EVIDENCE #(\d+) answer QUESTION #(\d+)", prompt)
            out = []
            for n, e, q in pairs:
                tag = re.search(r"tag\d+\b", questions[q])
                text = self.texts[evidence[int(e) - 1]]
                out.append({"pair": int(n), "answers": bool(tag) and f"{tag.group(0)} " in text})  # type: ignore[union-attr]
            return json.dumps({"pairs": out})
        if system_prompt == OOD_SYSTEM:
            return json.dumps(
                {
                    "questions": [
                        "Who won the football world cup in 1998?",
                        "How do I bake sourdough bread at home?",
                        "What is the share price of a solar panel maker today?",
                        "Quelle est la capitale de l'Australie ?",
                    ]
                }
            )
        raise AssertionError(f"unexpected system prompt {system_prompt!r}")


class _Scorer:
    """Word overlap: the duplicate tag5 page scores like the positive (a suspicious negative)."""

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        q = _words(query)
        return [len(q & _words(p)) / (len(q) or 1) for p in passages]


def _cache(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "llm_cache.jsonl"


def _builder(tmp_path: Path, **cfg: Any) -> tuple[RerankDatasetBuilder, _LLM]:
    pg = _Postgres()
    llm = _LLM({e["element_id"]: e["content_text"] for e in pg.elements})
    builder = RerankDatasetBuilder(
        postgres=pg,
        retrieval=_Retrieval(pg.elements),
        llm=llm,
        embedder=HashEmbedder(),
        scorer=_Scorer(),
        config=BuildConfig(negatives_per_group=5, ood_fraction=0.2, **cfg),
        cache_path=_cache(tmp_path),
        holdout_questions=["What should I check for tag3 on site?"],
        scorer_name="lexical-test",
    )
    builder._sleep = lambda _s: None  # no real waiting between calls in tests
    return builder, llm


def test_builder_produces_checked_groups(tmp_path: Path) -> None:
    builder, _ = _builder(tmp_path)
    built = builder.build()
    stats = built.card["stats"]
    in_domain = [r for r in built.records if r["kind"] == "in_domain"]
    ood = [r for r in built.records if r["kind"] == "out_of_domain"]

    assert in_domain and ood
    assert stats["passages_boilerplate"] == 1
    assert stats["dropped_copied"] > 0  # the copied why_how question of every passage
    assert stats["dropped_holdout"] >= 1  # look-alikes of the evaluation-set question
    assert stats["false_negatives_relabelled"] >= 1  # page 21 answers tag5 questions too
    tag5 = [r for r in in_domain if "tag5 " in r["query"] + " "]
    assert any(p["origin"] == "judged_relevant" for r in tag5 for p in r["positives"])

    # Elements on test pages: the source passages of test questions.
    test_ids = {
        p["element_id"]
        for r in in_domain
        if r["split"] == "test"
        for p in r["positives"]
        if p["origin"] == "source"
    }
    for r in built.records:
        assert len(r["negatives"]) >= 2
        assert not {p["element_id"] for p in r["positives"]} & {
            n["element_id"] for n in r["negatives"]
        }
        if r["split"] != "test":
            assert not {n["element_id"] for n in r["negatives"]} & test_ids
    types = {n["type"] for r in in_domain for n in r["negatives"]}
    assert {"hard", "boilerplate"} <= types
    assert all(not r["positives"] for r in ood)
    assert built.card["synthetic"] is True


def test_builder_resumes_from_its_llm_cache(tmp_path: Path) -> None:
    first, llm1 = _builder(tmp_path)
    records = first.build().records
    second, llm2 = _builder(tmp_path)
    assert second.build().records == records
    assert sum(llm1.calls.values()) > 0
    assert sum(llm2.calls.values()) == 0


def test_write_dataset_files_and_hash(tmp_path: Path) -> None:
    builder, _ = _builder(tmp_path)
    card = write_dataset(builder.build(), tmp_path / "out", audit_size=5)
    out = tmp_path / "out"
    assert (out / "audit_sample.csv").read_text(encoding="utf-8").count("\n") == 6
    assert card["sha256"] == lora_trainer.file_sha256(out)
    assert len(load_records(out)) == card["groups"]


def test_fused_candidates_skip_rerank_and_abstention() -> None:
    fused = [MagicMock(element_id="A")]
    reranker = MagicMock()
    svc = RetrievalService(
        settings=MagicMock(),
        postgres=MagicMock(),
        qdrant=MagicMock(),
        embedder=MagicMock(),
        reranker=reranker,
        citation_verifier=MagicMock(),
    )
    scope = RetrievalScope(revision_ids=[REV])
    with patch.object(RetrievalService, "_fuse", return_value=(fused, [], [])) as fuse:
        assert svc.fused_candidates("why is it hot?", ["default"], scope, 15) == fused
    fuse.assert_called_once()
    reranker.rerank.assert_not_called()
    assert svc.fused_candidates("", ["default"], scope) == []
    assert svc.fused_candidates("q", [], scope) == []


# --------------------------------------------------------------------------- trainer

WORDS = [
    "why",
    "is",
    "the",
    "string",
    "hot",
    "what",
    "does",
    "code",
    "mean",
    "check",
    "cable",
    "fuse",
    "inverter",
    "module",
    "crack",
    "bake",
    "bread",
    "football",
    "cup",
]


def _tiny_model_and_tokenizer() -> tuple[Any, Any]:
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import (
        PreTrainedTokenizerFast,
        XLMRobertaConfig,
        XLMRobertaForSequenceClassification,
    )

    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    vocab.update({w: i + 4 for i, w in enumerate(sorted(set(WORDS)))})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_input_names=["input_ids", "attention_mask"],
    )
    config = XLMRobertaConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=80,
        num_labels=1,
        pad_token_id=0,
        type_vocab_size=1,
    )
    import torch

    torch.manual_seed(0)
    return XLMRobertaForSequenceClassification(config), tokenizer


def _group(i: int, split: str, ood: bool = False) -> dict[str, Any]:
    neg = [{"element_id": f"N{i}-{k}", "page": k, "text": t, "type": "hard"}
           for k, t in enumerate(["bake bread", "football cup", "cable fuse"])]  # fmt: skip
    return {
        "id": f"g{i}",
        "split": split,
        "kind": "out_of_domain" if ood else "in_domain",
        "query": "bake football" if ood else "why is the string hot",
        "positives": [] if ood else [{"element_id": f"P{i}", "page": 1, "text": "string hot"}],
        "negatives": neg,
    }


def _write_groups(path: Path, records: list[dict[str, Any]]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "dataset.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    return path


def test_ranking_metrics_and_loss() -> None:
    import torch

    assert ranking_metrics([0.9, 0.1, 0.2], [1.0, 0.0, 0.0]) == (1.0, 1.0)
    ndcg, mrr = ranking_metrics([0.1, 0.9, 0.2], [1.0, 0.0, 0.0])
    assert mrr == pytest.approx(1 / 3) and 0 < ndcg < 1
    logits = torch.tensor([3.0, -3.0, -3.0, -1.0, -1.0], requires_grad=True)
    labels = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    good = group_loss(logits, labels, [3, 2], [True, False], 0.5)
    flipped = torch.tensor([-3.0, 3.0, -3.0, -1.0, -1.0])
    assert float(good.detach()) < float(group_loss(flipped, labels, [3, 2], [True, False], 0.5))
    good.backward()
    assert logits.grad is not None


def test_lora_training_saves_an_adapter_and_report(tmp_path: Path) -> None:
    model, tokenizer = _tiny_model_and_tokenizer()
    data = _write_groups(
        tmp_path / "data",
        [_group(i, "train") for i in range(6)] + [_group(9, "train", ood=True)],
    )
    cfg = TrainConfig(epochs=2, groups_per_step=2, max_length=32, lora_r=4, log_every=1)
    report = lora_trainer.train(data, tmp_path / "run", cfg, model=model, tokenizer=tokenizer)
    assert report["adapter_saved"] is True  # no validation split: the last epoch is kept
    assert (tmp_path / "run" / "adapter" / "adapter_config.json").is_file()
    assert report["trainable_parameters"] < report["total_parameters"]
    assert report["data_sha256"] == lora_trainer.file_sha256(data)
    saved = json.loads((tmp_path / "run" / "train_report.json").read_text(encoding="utf-8"))
    assert saved["projected_full_run_minutes"] >= 0


def test_lora_training_reports_validation_baseline(tmp_path: Path) -> None:
    model, tokenizer = _tiny_model_and_tokenizer()
    records = [_group(i, "train") for i in range(4)]
    records += [_group(10, "val"), _group(11, "val", ood=True)]
    data = _write_groups(tmp_path / "data", records)
    cfg = TrainConfig(epochs=1, groups_per_step=2, max_length=32, lora_r=4, limit_groups=2)
    report = lora_trainer.train(data, tmp_path / "run", cfg, model=model, tokenizer=tokenizer)
    assert report["baseline_val"]["in_domain_groups"] == 1
    assert report["baseline_val"]["ood_groups"] == 1
    assert report["train_groups_used"] == 2 and report["train_groups_available"] == 4
    assert (tmp_path / "run" / "adapter").is_dir() == report["adapter_saved"]


# --------------------------------------------------------------------------- bundle & import


def test_kaggle_bundle_contents(tmp_path: Path) -> None:
    data = _write_groups(tmp_path / "data", [_group(0, "train"), _group(1, "val")])
    cfg = TrainConfig(base_model="BAAI/bge-reranker-base", revision="abc")
    summary = build_bundle(data, tmp_path / "bundle", cfg)
    bundle = tmp_path / "bundle"
    assert set(summary["files"]) == {
        "dataset.jsonl",
        "lora_trainer.py",
        "train_config.json",
        NOTEBOOK,
    }
    assert json.loads((bundle / "train_config.json").read_text())["revision"] == "abc"
    nb = json.loads((bundle / NOTEBOOK).read_text(encoding="utf-8"))
    sources = "\n".join(c["source"] for c in nb["cells"])
    assert "--limit-groups 100" in sources and "peft==" in sources
    with pytest.raises(ValueError):
        build_bundle(_write_groups(tmp_path / "d2", [_group(0, "train")]), tmp_path / "b2", cfg)


def _trained_run(tmp_path: Path) -> tuple[Path, Path, Path, Any]:
    model, tokenizer = _tiny_model_and_tokenizer()
    base = tmp_path / "base"
    model.save_pretrained(base)
    tokenizer.save_pretrained(base)
    data = _write_groups(tmp_path / "data", [_group(i, "train") for i in range(4)])
    cfg = TrainConfig(base_model=str(base), revision=None, epochs=1, groups_per_step=2,
                      max_length=32, lora_r=4)  # fmt: skip
    lora_trainer.train(data, tmp_path / "run", cfg, model=model, tokenizer=tokenizer)
    return base, data, tmp_path / "run", tokenizer


def test_adapter_merge_matches_the_trained_adapter(tmp_path: Path, settings: Any) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification

    base, data, run, tokenizer = _trained_run(tmp_path)
    cfg = settings.model_copy(update={"reranker_model": str(base), "reranker_revision": ""})
    assert adapter_import.check_run(run, data, cfg)["best_epoch"] == 1
    adapter_import.merge_adapter(run, cfg, tmp_path / "merged")

    batch = tokenizer(["why is the string hot"], ["string hot"], return_tensors="pt")
    with torch.no_grad():
        peft = PeftModel.from_pretrained(
            AutoModelForSequenceClassification.from_pretrained(base), str(run / "adapter")
        ).eval()
        merged = AutoModelForSequenceClassification.from_pretrained(tmp_path / "merged").eval()
        assert torch.allclose(peft(**batch).logits, merged(**batch).logits, atol=1e-5)


def test_check_run_refuses_other_base_or_dataset(tmp_path: Path, settings: Any) -> None:
    base, data, run, _ = _trained_run(tmp_path)
    other_model = settings.model_copy(update={"reranker_model": "other/model"})
    with pytest.raises(ValueError, match="trained on"):
        adapter_import.check_run(run, data, other_model)
    other = _write_groups(tmp_path / "other", [_group(0, "train")])
    same = settings.model_copy(update={"reranker_model": str(base), "reranker_revision": ""})
    with pytest.raises(ValueError, match="another dataset"):
        adapter_import.check_run(run, other, same)


def test_extract_run_from_zip_and_unsafe_zip(tmp_path: Path) -> None:
    _, _, run, _ = _trained_run(tmp_path)
    archive = tmp_path / "out.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for f in run.rglob("*"):
            zf.write(f, f.relative_to(run))
    found = adapter_import.extract_run(archive, tmp_path / "x")
    assert (found / "adapter" / "adapter_config.json").is_file()
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="Unsafe path"):
        adapter_import.extract_run(evil, tmp_path / "y")


def _record(split: str, kind: str = "in_domain") -> dict[str, Any]:
    pos = [] if kind != "in_domain" else [
        {"element_id": "P1", "page": 1, "text": "a"},
        {"element_id": "P2", "page": 2, "text": "b"},
    ]  # fmt: skip
    return {
        "id": "x", "split": split, "kind": kind, "query": "q", "style": "short", "source": "llm",
        "positives": pos, "negatives": [{"element_id": "N1", "page": 3, "text": "c"}],
    }  # fmt: skip


def test_test_triplets_keep_every_positive() -> None:
    ds = adapter_import.test_triplets(
        [_record("test"), _record("train"), _record("test", "out_of_domain")]
    )
    assert len(ds.test) == 1
    assert ds.test[0].positive_element_id == "P1"
    assert ds.test[0].also_relevant == ("P2",)


@pytest.mark.parametrize(
    ("ndcg", "ood_after", "promoted"),
    [(0.80, 0.9, True), (0.80, 0.5, False), (0.705, 0.9, False)],
)
def test_promotion_needs_ranking_gain_and_no_ood_regression(
    tmp_path: Path, settings: Any, ndcg: float, ood_after: float, promoted: bool
) -> None:
    final = tmp_path / "models" / "reranker-finetuned"
    cfg = settings.model_copy(update={"finetuned_reranker_path": str(final)})
    data = _write_groups(tmp_path / "data", [_record("test"), _record("test", "out_of_domain")])

    def result(condition: str, value: float) -> SimpleNamespace:
        return SimpleNamespace(
            condition=condition, ndcg_at_5=value, mrr_at_10=value, failed_queries=0,
            to_dict=lambda: {"ndcg_at_5": value},
        )  # fmt: skip

    def fake_merge(run: Path, s: Any, out: Path) -> None:
        out.mkdir(parents=True)
        (out / "config.json").write_text("{}")

    runner = MagicMock()
    runner.return_value.run.return_value = SimpleNamespace(
        results=[result("pretrained_reranker", 0.70), result("finetuned_reranker", ndcg)]
    )
    with (
        patch.object(adapter_import, "extract_run", return_value=tmp_path),
        patch.object(adapter_import, "check_run", return_value={"data_sha256": "h"}),
        patch.object(adapter_import, "merge_adapter", side_effect=fake_merge),
        patch.object(
            adapter_import,
            "ood_refusals",
            return_value={"measured": True, "pretrained": 0.8, "finetuned": ood_after},
        ),
        patch("gridsight.experiment.ablation.AblationRunner", runner),
    ):
        report = adapter_import.run_adapter_promotion(tmp_path / "a.zip", data, cfg)
    assert report["promoted"] is promoted
    assert (final / "config.json").is_file() is promoted
    assert not final.with_name("reranker-finetuned.candidate").exists()
    assert final.with_name("reranker-finetuned.report.json").is_file()


class _RateLimited:
    """Fails with a 429 `failures` times, then answers."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def generate(self, messages: Any, system_prompt: Any = None, **_: Any) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("No model provider could answer: groq: groq quota exhausted (429)")
        return '{"questions": []}'


def test_rate_limited_calls_wait_and_retry(tmp_path: Path) -> None:
    builder, _ = _builder(tmp_path)
    waits: list[float] = []
    builder._sleep = waits.append
    builder.llm = _RateLimited(failures=2)
    assert builder._ask("sys", "prompt") == {"questions": []}
    assert [w for w in waits if w >= 15] == [15.0, 30.0]
    assert builder.stats.llm_failures == 0


def test_persistent_rate_limit_stops_the_build(tmp_path: Path) -> None:
    builder, _ = _builder(tmp_path)
    builder.llm = _RateLimited(failures=100)
    with pytest.raises(LLMQuotaExhaustedError, match="resume"):
        builder._ask("sys", "prompt")


def test_other_llm_failures_skip_the_item(tmp_path: Path) -> None:
    builder, _ = _builder(tmp_path)
    builder.llm = MagicMock(generate=MagicMock(side_effect=RuntimeError("server error (500)")))
    assert builder._ask("sys", "prompt") is None
    assert builder.stats.llm_failures == 1


def test_same_element_ids_in_two_documents_stay_distinct(tmp_path: Path) -> None:
    builder, _ = _builder(tmp_path)
    pg = builder.postgres
    assert isinstance(pg, _Postgres)
    second = uuid4()
    pg.get_active_revisions = lambda *_a, **_k: {  # type: ignore[method-assign]
        REV: {"document_id": "DOC-A", "revision": "1"},
        second: {"document_id": "DOC-B", "revision": "1"},
    }
    eligible, _, splits = builder._load_passages(None)
    keys = {p.key for p in eligible}
    assert len(keys) == len(eligible) == 2 * 21
    assert "DOC-A/DOC-A/P01-PARA-01" in keys and "DOC-B/DOC-A/P01-PARA-01" in keys
    assert set(splits) >= keys


def test_deferred_rounds_reach_the_same_dataset_as_a_direct_build(tmp_path: Path) -> None:
    direct, _ = _builder(tmp_path / "direct")
    expected = direct.build().records

    rounds = 0
    while True:
        builder, answerer = _builder(tmp_path / "deferred")
        builder.llm = None  # deferred: prompts are collected, not sent
        built = builder.build()
        if not built.pending:
            break
        rounds += 1
        assert rounds < 10
        assert not built.records or rounds > 1
        for item in built.pending:
            reply = answerer.generate(
                [{"role": "user", "content": item["prompt"]}], system_prompt=item["system"]
            )
            builder.cache.put(item["key"], reply)
    assert rounds >= 3  # questions, then answerability, then false negatives / OOD
    assert built.records == expected


def test_resumed_build_reuses_cached_shortlists_and_scores(tmp_path: Path) -> None:
    first, _ = _builder(tmp_path)
    expected = first.build().records
    assert (tmp_path / "mining_cache.jsonl").is_file()

    resumed, _ = _builder(tmp_path)

    def no_search(*_a: Any, **_k: Any) -> list[RetrievedElement]:
        raise AssertionError("searched again")

    def no_scoring(*_a: Any, **_k: Any) -> list[float]:
        raise AssertionError("scored again")

    resumed.retrieval.fused_candidates = no_search  # type: ignore[method-assign]
    resumed.scorer.score_pairs = no_scoring  # type: ignore[method-assign]
    assert resumed.build().records == expected


def test_reranker_import_service_pins_the_locked_peft_and_accelerate() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    compose = (root / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
    lock = (root / "uv.lock").read_text(encoding="utf-8")
    for package in ("peft", "accelerate"):
        locked = re.search(rf'name = "{package}"\nversion = "([^"]+)"', lock)
        assert locked, package
        assert f"{package}=={locked.group(1)}" in compose, package
