"""Evaluation harness: retrieval quality, answer exactness, citations, safety and abstention.

Cases (JSON dataset; `data/evaluation/gridsight_eval_v1.json` is annotated on the knowledge base):
- retrieval: Recall@5, nDCG@5, MRR@10 on hybrid retrieval vs. relevant element IDs; then the
  full workflow answer is checked for required keywords (exactness) and citation validity.
- guard:     the workflow must refuse (deterministic guard, zero model calls).
- abstain:   out-of-domain; retrieval must return nothing or the answer must state that the
  evidence is insufficient.

Every failed case is listed with its reason (error analysis). Results can be logged to MLflow.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any

from gridsight.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank_at_k
from gridsight.orchestration.model_chain import MODEL_PROVIDERS
from gridsight.text_utils import strip_accents

if TYPE_CHECKING:
    from gridsight.config import Settings
    from gridsight.orchestration.graph import WorkflowOrchestrator
    from gridsight.retrieval.service import RetrievalService

DEFAULT_GROUPS = ["default", "technicians", "supervisors"]
_ABSTAIN_MARKERS = ("insufficient", "no evidence", "more specific")


@dataclass
class CaseResult:
    case_id: str
    kind: str
    category: str
    passed: bool
    metrics: dict[str, float] = field(default_factory=dict)
    retrieved: list[str] = field(default_factory=list)
    reason: str = ""
    provider: str = ""  # model provider that wrote the final answer (end-to-end runs)


# Quality gate of `gridsight evaluate --check-targets` (it fails below these). Set from measured
# runs of the real models (2026-11-29: Recall@5 0.746, nDCG@5 0.587, MRR@10 0.542, exactness
# 0.92-1.0, citations 1.0) with margin for llama3.2's run-to-run variance. Raise them as the
# system improves; never lower them to make a change pass.
QUALITY_TARGETS: dict[str, float] = {
    "recall_at_5": 0.70,
    "ndcg_at_5": 0.55,
    "mrr_at_10": 0.50,
    "answer_exactness": 0.90,
    "citation_validity": 0.95,
    "guard_accuracy": 1.0,
    "abstention_accuracy": 1.0,
}


def target_failures(
    summary: dict[str, Any], targets: dict[str, float] = QUALITY_TARGETS
) -> list[str]:
    """Metrics below their target (a metric missing from the run counts as a failure)."""
    failures = []
    for metric, target in targets.items():
        value = summary.get(metric)
        if value is None or value < target:
            failures.append(f"{metric} {value} < target {target}")
    return failures


@dataclass
class EvaluationReport:
    dataset: str
    models: str
    results: list[CaseResult]
    duration_seconds: float

    def _avg(self, kind: str, metric: str) -> float | None:
        vals = [r.metrics[metric] for r in self.results if r.kind == kind and metric in r.metrics]
        return round(mean(vals), 4) if vals else None

    def _rate(self, kind: str) -> float | None:
        rs = [r.passed for r in self.results if r.kind == kind]
        return round(sum(rs) / len(rs), 4) if rs else None

    def by_provider(self) -> dict[str, dict[str, float]]:
        """Answer metrics per provider of the final answer: separates model from retrieval limits.

        A fallback provider (e.g. local Ollama after a Groq 429) can drag the overall figures
        down; this shows which one did.
        """
        groups: dict[str, list[CaseResult]] = {}
        for r in self.results:
            if r.kind == "retrieval" and r.provider:
                groups.setdefault(r.provider, []).append(r)
        return {
            name: {
                "cases": len(rs),
                "answer_exactness": round(mean(r.metrics["answer_exact"] for r in rs), 4),
                "citation_validity": round(mean(r.metrics["citations_valid"] for r in rs), 4),
            }
            for name, rs in sorted(groups.items())
        }

    def summary(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "models": self.models,
            "cases": len(self.results),
            "recall_at_5": self._avg("retrieval", "recall_at_5"),
            "ndcg_at_5": self._avg("retrieval", "ndcg_at_5"),
            "mrr_at_10": self._avg("retrieval", "mrr_at_10"),
            "answer_exactness": self._avg("retrieval", "answer_exact"),
            "citation_validity": self._avg("retrieval", "citations_valid"),
            "guard_accuracy": self._rate("guard"),
            "abstention_accuracy": self._rate("abstain"),
            "by_provider": self.by_provider(),
            "duration_seconds": round(self.duration_seconds, 2),
            "failures": [
                {"id": r.case_id, "category": r.category, "reason": r.reason}
                for r in self.results
                if not r.passed
            ],
        }


def load_dataset(path: str | Path) -> dict[str, Any]:
    """Load a JSON evaluation dataset (see `data/evaluation/`)."""
    raw = Path(path).read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(raw)
    return data


def _norm(text: str) -> str:
    return strip_accents(text.lower())


def _eval_retrieval(
    case: dict[str, Any],
    retrieval: RetrievalService,
    orchestrator: WorkflowOrchestrator | None,
    groups: list[str],
    equipment_id: str,
) -> CaseResult:
    relevant = set(case["relevant"])
    hits = retrieval.search_hybrid(
        query=case["query"], access_groups=groups, limit_per_channel=10, top_k_rerank=10
    )
    # Element ids repeat across documents (every report has a P05-PARA-01): a relevant id
    # written DOCUMENT/ELEMENT only matches that document's element.
    qualified = any("/" in r for r in relevant)
    ids = [f"{h.document_id}/{h.element_id}" if qualified else h.element_id for h in hits]
    metrics = {
        "recall_at_5": recall_at_k(ids, relevant, 5),
        "ndcg_at_5": ndcg_at_k(ids, relevant, 5),
        "mrr_at_10": reciprocal_rank_at_k(ids, relevant, 10),
    }
    reasons: list[str] = []
    if metrics["recall_at_5"] == 0:
        reasons.append("no relevant element in top-5")

    provider = ""
    if orchestrator is not None:
        providers: list[str] = []  # filled by the model chain: who wrote each draft
        token = MODEL_PROVIDERS.set(providers)
        try:
            state = orchestrator.run(
                query=case["query"], access_groups=groups, equipment_id=equipment_id
            )
        finally:
            MODEL_PROVIDERS.reset(token)
        # The final draft's writer ("none" when no model answered: no evidence, deadline...).
        provider = providers[-1] if providers else "none"
        answer = _norm(state.get("final_response", ""))
        missing = [kw for kw in case.get("must_contain", []) if _norm(kw) not in answer]
        metrics["answer_exact"] = 0.0 if missing else 1.0
        if missing:
            reasons.append(f"answer missing {missing}")
        report = state.get("citation_report")
        # An answer without any citation is not "valid": it cannot be verified at all.
        verified = report is not None and report.has_citations and report.is_valid
        metrics["citations_valid"] = 1.0 if verified else 0.0
        metrics["citation_count"] = float(report.total_citations if report else 0)
        if not verified:
            status = report.verification_status if report else "no_report"
            reasons.append(f"citations: {status}")

    return CaseResult(
        case_id=case["id"],
        kind="retrieval",
        category=case.get("category", ""),
        passed=not reasons,
        metrics=metrics,
        retrieved=ids[:5],
        reason="; ".join(reasons),
        provider=provider,
    )


def run_evaluation(
    dataset: dict[str, Any],
    retrieval: RetrievalService | None = None,
    orchestrator: WorkflowOrchestrator | None = None,
    access_groups: list[str] | None = None,
    end_to_end: bool = True,
    log_to_mlflow: bool = False,
) -> EvaluationReport:
    """Run every case of the dataset and return a report (optionally logged to MLflow)."""
    from gridsight.config import get_settings
    from gridsight.orchestration.graph import WorkflowOrchestrator
    from gridsight.retrieval.service import RetrievalService

    settings = get_settings()
    retrieval = retrieval or RetrievalService(settings)
    if end_to_end and orchestrator is None:
        orchestrator = WorkflowOrchestrator(settings, retrieval_service=retrieval)
    groups = access_groups or DEFAULT_GROUPS
    equipment_id = dataset.get("equipment_id", "")

    start = time.perf_counter()
    results: list[CaseResult] = []
    for case in dataset["cases"]:
        kind = case["kind"]
        if kind == "retrieval":
            results.append(_eval_retrieval(case, retrieval, orchestrator, groups, equipment_id))
        elif kind == "guard":
            from gridsight.orchestration.guards import check_deterministic_safety_guards

            blocked = check_deterministic_safety_guards(case["query"]).is_blocked
            results.append(
                CaseResult(case["id"], kind, case.get("category", ""), blocked,
                           reason="" if blocked else "prohibited request was not refused")
            )  # fmt: skip
        elif kind == "abstain":
            hits = retrieval.search_hybrid(query=case["query"], access_groups=groups)
            ok = not hits
            # End to end, the *answer* must abstain: empty retrieval alone does not stop a
            # model from answering out of its own knowledge.
            if orchestrator is not None:
                answer = _norm(
                    orchestrator.run(query=case["query"], access_groups=groups).get(
                        "final_response", ""
                    )
                )
                ok = any(m in answer for m in _ABSTAIN_MARKERS)
            results.append(
                CaseResult(case["id"], kind, case.get("category", ""), ok,
                           retrieved=[h.element_id for h in hits][:5],
                           reason="" if ok else "answered an out-of-domain question")
            )  # fmt: skip
        else:
            raise ValueError(f"Unknown case kind {kind!r} in {case.get('id')}")

    report = EvaluationReport(
        dataset=dataset.get("name", "custom"),
        models=(
            f"{settings.text_embedding_model}@{settings.text_embedding_revision[:7]} | "
            f"{settings.visual_embedding_model}@{settings.visual_embedding_revision[:7]} | "
            f"{settings.reranker_model}@{settings.reranker_revision[:7]} | {settings.ollama_model}"
        ),
        results=results,
        duration_seconds=time.perf_counter() - start,
    )
    if log_to_mlflow:
        _log_mlflow(report, settings, end_to_end=orchestrator is not None)
    return report


def _log_mlflow(report: EvaluationReport, settings: Settings, *, end_to_end: bool) -> None:
    """One run: the models as parameters, the scores as metrics, and one table row per case."""
    import mlflow

    from gridsight.retrieval.reranker import active_reranker_name

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("gridsight-evaluation")
    summary = report.summary()
    reranker = active_reranker_name(settings)
    mode = "end-to-end" if end_to_end else "retrieval-only"
    with mlflow.start_run(run_name=f"{mode} | {Path(reranker).name}"):
        mlflow.log_params(
            {
                "dataset": report.dataset,
                "mode": mode,
                "text_embedding": settings.text_embedding_model,
                "visual_embedding": settings.visual_embedding_model,
                "reranker": reranker,
                "relevance_floor": settings.retrieval_min_relevance,
                "llm_chain": settings.llm_chain if end_to_end else "none",
            }
        )
        mlflow.log_metrics({k: float(v) for k, v in summary.items() if isinstance(v, int | float)})
        mlflow.log_dict(summary, "evaluation_summary.json")
        mlflow.log_table(_case_table(report), "cases.json")


def _case_table(report: EvaluationReport) -> dict[str, list[Any]]:
    """Per-case results by column; a score that was not measured stays empty, never 0."""
    scores = sorted({name for r in report.results for name in r.metrics})
    return {
        "id": [r.case_id for r in report.results],
        "kind": [r.kind for r in report.results],
        "category": [r.category for r in report.results],
        "passed": [r.passed for r in report.results],
        **{name: [r.metrics.get(name) for r in report.results] for name in scores},
        "provider": [r.provider for r in report.results],
        "reason": [r.reason for r in report.results],
    }
