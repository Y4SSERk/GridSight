"""GridSight administration CLI.

    uv run gridsight set-password tech-01            # prompts for the password
    uv run gridsight add-equipment INV-01 --name "Inverter 1" --model "..." --site "..."
    uv run gridsight grant tech-01 INV-01 --permissions read ticket_create
    uv run gridsight revoke tech-01 INV-01
    uv run gridsight ingest iea_el_imaging_2018.pdf --document-id IEA-PVPS-EL-2018 --revision 1.0 \\
        --title "..." --publisher "IEA PVPS" --publication-year 2018 --document-type report \\
        --topic "electroluminescence imaging"   # bare names resolve in the knowledge base
    uv run gridsight ingest-kb [--only <DOCUMENT_ID> ...] [--reprocess]  # the KB manifest
    uv run gridsight evaluate [--dataset path.json] [--retrieval-only] [--mlflow]
    uv run gridsight finetune-reranker --document-id <DOCUMENT_ID> [--epochs 2] [--mlflow]
    uv run gridsight build-rerank-dataset --out data/finetuning/rerank_v1 [--max-passages 50]
    uv run gridsight kaggle-bundle --data data/finetuning/rerank_v1    # LoRA training on Kaggle
    uv run gridsight train-reranker-lora --data data/finetuning/rerank_v1 [--limit-groups 100]
    uv run gridsight import-reranker-adapter --adapter run.zip --data data/finetuning/rerank_v1
    uv run gridsight log-reranker-report              # Kaggle training curves into MLflow
    uv run gridsight check-langsmith                  # test trace, sent and read back
    uv run gridsight db-app-role                      # least-privilege role POSTGRES_APP_USER
    uv run gridsight purge                            # retention policy (schedule nightly)
    uv run gridsight mcp                              # MCP server over stdio
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gridsight.experiment.lora_trainer import TrainConfig


def _cmd_set_password(args: argparse.Namespace) -> int:
    from gridsight.security.auth import MIN_PASSWORD_LENGTH, AuthService

    for attempt in range(3):
        if attempt:
            print("Try again.", file=sys.stderr)
        pwd = getpass.getpass(f"New password for {args.username}: ")
        if len(pwd) < MIN_PASSWORD_LENGTH:
            print(
                f"Too short: use at least {MIN_PASSWORD_LENGTH} characters ({len(pwd)} entered).",
                file=sys.stderr,
            )
            continue
        if pwd != getpass.getpass("Repeat: "):
            print("The two passwords differ.", file=sys.stderr)
            continue
        closed = AuthService().set_password(args.username, pwd)
        print(f"Password updated for {args.username} ({closed} open session(s) closed).")
        return 0
    print("Password not changed.", file=sys.stderr)
    return 1


def _cmd_db_app_role(_args: argparse.Namespace) -> int:
    from gridsight.config import get_settings
    from gridsight.storage.roles import ensure_app_login_role

    name = ensure_app_login_role(get_settings())
    print(f"Role {name} ready (member of gridsight_app): the API now connects with it.")
    return 0


def _cmd_add_equipment(args: argparse.Namespace) -> int:
    from gridsight.security.auth import AuthService

    eq_id = AuthService().register_equipment(args.equipment_id, args.name, args.model, args.site)
    print(f"Equipment {eq_id} registered.")
    return 0


def _cmd_grant(args: argparse.Namespace) -> int:
    from gridsight.security.auth import AuthService

    eq_id = AuthService().grant_equipment(args.username, args.equipment_id, args.permissions)
    print(f"{args.username} now has {', '.join(sorted(set(args.permissions)))} on {eq_id}.")
    return 0


def _cmd_revoke(args: argparse.Namespace) -> int:
    from gridsight.security.auth import AuthService

    if AuthService().revoke_equipment(args.username, args.equipment_id):
        print(f"Access of {args.username} to {args.equipment_id.strip().upper()} revoked.")
        return 0
    print(f"{args.username} had no access to {args.equipment_id.strip().upper()}.", file=sys.stderr)
    return 1


def _cmd_ingest(args: argparse.Namespace) -> int:
    from gridsight.config import get_settings
    from gridsight.ingestion.pipeline import DocumentIngestionPipeline

    pdf = Path(args.pdf)
    if not pdf.exists() and pdf.parent == Path():
        pdf = Path(get_settings().knowledge_base_dir) / "source_pdfs" / pdf
    result = DocumentIngestionPipeline().ingest(
        pdf,
        document_id=args.document_id,
        revision=args.revision,
        title=args.title,
        equipment_family=args.equipment_family,
        access_groups=args.access_groups,
        document_type=args.document_type,
        publisher=args.publisher,
        publication_year=args.publication_year,
        topic=args.topic,
        source_url=args.source_url,
    )
    print(result.model_dump_json(indent=2))
    return 0 if result.status in {"active", "unchanged"} else 1


def _cmd_ingest_kb(args: argparse.Namespace) -> int:
    """Ingest every document listed in the knowledge-base manifest; record hash/status back."""
    from gridsight.config import get_settings
    from gridsight.ingestion.pipeline import DocumentIngestionPipeline

    kb_dir = Path(get_settings().knowledge_base_dir)
    manifest_path = kb_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_dir = kb_dir / manifest.get("source_dir", "source_pdfs")
    wanted = set(args.only or [])
    unknown = sorted(wanted - {doc["document_id"] for doc in manifest["documents"]})
    if unknown:
        print(
            f"Unknown document ID(s) for --only: {', '.join(unknown)} (not in {manifest_path})",
            file=sys.stderr,
        )
        return 2

    def save_manifest() -> None:
        # Only the entries of documents processed here are written, onto the manifest as it is
        # on disk now: another ingest-kb run may have updated other entries meanwhile.
        ours = {d["document_id"]: d for d in manifest["documents"] if d["document_id"] in done}
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        current["documents"] = [ours.get(d["document_id"], d) for d in current["documents"]]
        # Written to a temporary file then swapped in, so an interrupted save never leaves a
        # truncated manifest behind.
        tmp = manifest_path.with_name(manifest_path.name + ".tmp")
        tmp.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(manifest_path)

    pipeline = DocumentIngestionPipeline()
    failures = 0
    done: set[str] = set()
    for doc in manifest["documents"]:
        if wanted and doc["document_id"] not in wanted:
            continue
        done.add(doc["document_id"])
        pdf = source_dir / doc["filename"]
        if not pdf.exists():
            print(f"[skipped] {doc['document_id']}: {pdf} not found", file=sys.stderr)
            doc["status"] = "missing"
            doc.pop("sha256", None)  # a hash is kept only for an ingested file
            failures += 1
            save_manifest()
            continue
        revision = doc["revision"]
        if args.reprocess:
            # An active revision is immutable: the same file, processed again, becomes a new
            # revision whose label says so ("1.0+202612141530"), and replaces the active one.
            revision = f"{revision.split('+')[0]}+{datetime.now(UTC):%Y%m%d%H%M}"
        print(f"[ingest] {doc['document_id']} <- {pdf.name} (revision {revision})", flush=True)
        try:
            result = pipeline.ingest(
                pdf,
                document_id=doc["document_id"],
                revision=revision,
                title=doc.get("title"),
                access_groups=args.access_groups,
                document_type=doc.get("document_type"),
                publisher=doc.get("publisher"),
                publication_year=doc.get("publication_year"),
                topic=doc.get("topic"),
                source_url=doc.get("source_url"),
            )
        # One broken document must not stop the others: it is recorded as failed and the
        # run goes on (the exit code is still non-zero).
        except Exception as exc:  # noqa: BLE001
            print(f"[failed] {doc['document_id']}: {type(exc).__name__}: {exc}", file=sys.stderr)
            doc["status"] = "failed"
            doc.pop("sha256", None)
            failures += 1
            save_manifest()
            continue
        print(result.model_dump_json(indent=2))
        doc["status"] = result.status
        if result.status in {"active", "unchanged"}:
            doc["revision"] = revision
            doc["sha256"] = hashlib.sha256(pdf.read_bytes()).hexdigest()
        else:
            doc.pop("sha256", None)
            failures += 1
        save_manifest()
    return 1 if failures else 0


def _require_mlflow() -> None:
    """Check MLflow before a long run, not after it (MLflow is started on demand)."""
    from gridsight.config import get_settings
    from gridsight.experiment.tracking import require_mlflow

    try:
        require_mlflow(get_settings().mlflow_tracking_uri)
    except RuntimeError as exc:
        raise SystemExit(f"error: {exc}") from None


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from gridsight.evaluation.harness import load_dataset, run_evaluation

    if args.mlflow:
        _require_mlflow()
    report = run_evaluation(
        load_dataset(args.dataset),
        end_to_end=not args.retrieval_only,
        log_to_mlflow=args.mlflow,
    )
    summary = report.summary()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.check_targets:
        from gridsight.evaluation.harness import QUALITY_TARGETS, target_failures

        targets = dict(QUALITY_TARGETS)
        if args.retrieval_only:  # no answers were generated: gate retrieval and safety only
            targets.pop("answer_exactness")
            targets.pop("citation_validity")
        failures = target_failures(summary, targets)
        for failure in failures:
            print(f"QUALITY GATE FAILED: {failure}", file=sys.stderr)
        if failures:
            return 1
        print("Quality gate passed: every metric meets its target.", file=sys.stderr)
    return 0


def _cmd_log_reranker_report(args: argparse.Namespace) -> int:
    from gridsight.config import get_settings
    from gridsight.experiment.tracking import log_adapter_report

    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    _require_mlflow()
    print(f"Logged as MLflow run {log_adapter_report(report, get_settings().mlflow_tracking_uri)}")
    return 0


def _cmd_check_langsmith(_: argparse.Namespace) -> int:
    from gridsight.config import get_settings
    from gridsight.tracing import LangSmithCheckError, check_connection

    settings = get_settings()
    try:
        url = check_connection(settings)
    except LangSmithCheckError as exc:
        raise SystemExit(f"error: {exc}") from None
    print(f"LangSmith works: test trace received in project '{settings.langsmith_project}'.\n{url}")
    if not settings.langsmith_tracing:
        print("Questions are not traced yet: set LANGSMITH_TRACING=true and recreate the API.")
    return 0


def _cmd_finetune_reranker(args: argparse.Namespace) -> int:
    from gridsight.experiment.reranker_adaptation import run_reranker_adaptation

    if args.mlflow:
        _require_mlflow()
    reference = None
    if args.reference_dataset != "none":
        from gridsight.evaluation.harness import load_dataset

        reference = load_dataset(args.reference_dataset)
    report = run_reranker_adaptation(
        args.document_id,
        reference_dataset=reference,
        epochs=args.epochs,
        batch_size=args.batch_size,
        trainable_layers=args.trainable_layers or None,
        log_to_mlflow=args.mlflow,
    )
    print(json.dumps({k: report[k] for k in ("ablation", "promoted", "decision")}, indent=2))
    return 0


def _train_config(args: argparse.Namespace) -> TrainConfig:
    from gridsight.config import get_settings
    from gridsight.experiment.lora_trainer import TrainConfig

    cfg = get_settings()
    return TrainConfig(
        base_model=cfg.reranker_model,
        revision=cfg.reranker_revision or None,
        epochs=args.epochs,
        lora_r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        max_negatives=args.negatives,
        max_length=args.max_length,
        limit_groups=getattr(args, "limit_groups", None),
    )


def _cmd_build_rerank_dataset(args: argparse.Namespace) -> int:
    import logging

    from gridsight.config import get_settings
    from gridsight.evaluation.harness import DEFAULT_GROUPS
    from gridsight.experiment.rerank_dataset import (
        BuildConfig,
        RerankDatasetBuilder,
        holdout_questions,
        write_dataset,
    )
    from gridsight.ingestion.embedder import get_embedding_service
    from gridsight.orchestration.model_client import get_model_client
    from gridsight.retrieval.reranker import SentenceTransformerRerankerService
    from gridsight.retrieval.service import RetrievalService
    from gridsight.storage.postgres import PostgresStorageAdapter

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = get_settings()
    deferred = args.llm == "deferred"
    llm_cfg = cfg.model_copy(update={"llm_chain": args.llm}) if args.llm and not deferred else cfg
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    postgres = PostgresStorageAdapter(cfg)
    scorer = SentenceTransformerRerankerService(
        cfg.reranker_model, max_length=cfg.reranker_max_length, revision=cfg.reranker_revision
    )
    builder = RerankDatasetBuilder(
        postgres=postgres,
        retrieval=RetrievalService(settings=cfg, postgres=postgres, reranker=scorer),
        llm=None if deferred else get_model_client(llm_cfg),
        embedder=get_embedding_service(cfg),
        scorer=scorer,
        config=BuildConfig(
            questions_per_passage=args.questions_per_passage,
            negatives_per_group=args.negatives,
            max_passages=args.max_passages or None,
            ood_fraction=args.ood_fraction,
            seed=args.seed,
            access_groups=list(DEFAULT_GROUPS),
        ),
        cache_path=out / "llm_cache.jsonl",
        holdout_questions=holdout_questions(
            [
                Path("data/evaluation/gridsight_eval_v1.json"),
                Path("data/evaluation/relevance_floor_probes.json"),
            ]
        ),
        scorer_name=f"{cfg.reranker_model}@{cfg.reranker_revision}",
        llm_name=args.llm_name or ("deferred" if deferred else llm_cfg.llm_chain),
    )
    built = builder.build(args.documents or None)
    pending_file = out / "pending_prompts.jsonl"
    if built.pending:
        pending_file.write_bytes(
            "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in built.pending).encode()
        )
        print(
            f"{len(built.pending)} prompts need an answer: {pending_file}. Append "
            f'{{"key": ..., "reply": ...}} lines to {out / "llm_cache.jsonl"}, then run the '
            "same command again."
        )
        return 0
    pending_file.unlink(missing_ok=True)
    card = write_dataset(built, out)
    print(json.dumps({k: card[k] for k in ("groups", "splits", "stats", "sha256")}, indent=2))
    print(f"Review {out / 'audit_sample.csv'} before training (target: >90% correct labels).")
    return 0


def _cmd_kaggle_bundle(args: argparse.Namespace) -> int:
    from gridsight.experiment.kaggle_bundle import build_bundle

    cfg = _train_config(args)
    summary = build_bundle(Path(args.data), Path(args.out), cfg)
    print(json.dumps(summary, indent=2))
    print(
        f"Upload the folder {args.out} as a private Kaggle Dataset, add it to a notebook made "
        f"from {args.out}/gridsight_reranker_lora.ipynb, then Save & Run All on a GPU."
    )
    return 0


def _cmd_train_reranker_lora(args: argparse.Namespace) -> int:
    from gridsight.experiment.lora_trainer import train

    cfg = _train_config(args)
    report = train(Path(args.data), Path(args.out), cfg)
    keys = ("best_epoch", "adapter_saved", "seconds_per_step", "projected_full_run_minutes")
    print(json.dumps({k: report[k] for k in keys}, indent=2))
    return 0


def _cmd_import_reranker_adapter(args: argparse.Namespace) -> int:
    from gridsight.experiment.adapter_import import run_adapter_promotion

    reference = None
    if args.reference_dataset != "none":
        from gridsight.evaluation.harness import load_dataset

        reference = load_dataset(args.reference_dataset)
    report = run_adapter_promotion(Path(args.adapter), Path(args.data), reference_dataset=reference)
    print(json.dumps({k: report[k] for k in ("promoted", "decision")}, indent=2))
    return 0


def _cmd_purge(_: argparse.Namespace) -> int:
    from gridsight.maintenance import purge

    print(json.dumps(purge(), indent=2))
    return 0


def _cmd_mcp(_: argparse.Namespace) -> int:
    from gridsight.mcp.server import main

    main()
    return 0


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to cp1252; libraries printing emoji (MLflow) must not crash.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(prog="gridsight")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("set-password", help="Set a user's password (scrypt)")
    p.add_argument("username")
    p.set_defaults(func=_cmd_set_password)

    p = sub.add_parser(
        "db-app-role",
        help="Create the least-privilege login role POSTGRES_APP_USER (run as the owner)",
    )
    p.set_defaults(func=_cmd_db_app_role)

    p = sub.add_parser("add-equipment", help="Register (or update) a piece of PV equipment")
    p.add_argument("equipment_id")
    p.add_argument("--name", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--site", required=True)
    p.set_defaults(func=_cmd_add_equipment)

    p = sub.add_parser("grant", help="Give a user permissions on one equipment")
    p.add_argument("username")
    p.add_argument("equipment_id")
    p.add_argument(
        "--permissions",
        nargs="+",
        default=["read"],
        help="read and/or ticket_create (default: read)",
    )
    p.set_defaults(func=_cmd_grant)

    p = sub.add_parser("revoke", help="Remove a user's access to one equipment")
    p.add_argument("username")
    p.add_argument("equipment_id")
    p.set_defaults(func=_cmd_revoke)

    p = sub.add_parser("ingest", help="Ingest a PDF as a new document revision")
    p.add_argument("pdf")
    p.add_argument("--document-id", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--title", default=None)
    p.add_argument("--equipment-family", default=None)
    p.add_argument("--document-type", default=None, help="e.g. report, guideline, fact_sheet")
    p.add_argument("--publisher", default=None)
    p.add_argument("--publication-year", type=int, default=None)
    p.add_argument("--topic", default=None)
    p.add_argument("--source-url", default=None, help="Where the PDF was obtained (provenance)")
    p.add_argument("--access-groups", nargs="+", default=None)
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("ingest-kb", help="Ingest every PDF listed in the knowledge-base manifest")
    p.add_argument("--only", nargs="+", default=None, help="Restrict to these document IDs")
    p.add_argument(
        "--reprocess",
        action="store_true",
        help="Re-extract unchanged files (after an extractor change) as a new revision "
        "labelled <revision>+<UTC timestamp>, which replaces the active one",
    )
    p.add_argument("--access-groups", nargs="+", default=None)
    p.set_defaults(func=_cmd_ingest_kb)

    p = sub.add_parser("evaluate", help="Run the retrieval/answer evaluation harness")
    p.add_argument(
        "--dataset",
        default="data/evaluation/gridsight_eval_v1.json",
        help="JSON evaluation dataset (default: the annotated knowledge-base set)",
    )
    p.add_argument("--mlflow", action="store_true", help="Log metrics to MLflow")
    p.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Score retrieval, guards and abstention without generating answers (no LLM)",
    )
    p.add_argument(
        "--check-targets",
        action="store_true",
        help="Exit with status 1 if a metric is below its target (quality gate)",
    )
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser(
        "finetune-reranker", help="Fine-tune the reranker; promote it only if it ranks better"
    )
    p.add_argument("--document-id", required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument(
        "--trainable-layers",
        type=int,
        default=4,
        help="Top encoder layers to train (0 = all; small values fit CPU-only hosts)",
    )
    p.add_argument(
        "--reference-dataset",
        default="none",
        help="Human-written questions the checkpoint must not regress on: a dataset "
        "JSON path, or 'none'",
    )
    p.add_argument("--mlflow", action="store_true", help="Log the run to MLflow")
    p.set_defaults(func=_cmd_finetune_reranker)

    p = sub.add_parser(
        "build-rerank-dataset",
        help="Build grouped reranker training data (LLM questions, mined hard negatives)",
    )
    p.add_argument("--out", required=True, help="Output folder (dataset.jsonl, card, audit)")
    p.add_argument("--documents", nargs="*", help="Document ids (default: every active one)")
    p.add_argument("--max-passages", type=int, default=0, help="0 = every eligible passage")
    p.add_argument("--questions-per-passage", type=int, default=3)
    p.add_argument("--negatives", type=int, default=7, help="Negatives per question")
    p.add_argument("--ood-fraction", type=float, default=0.1, help="Out-of-domain share")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--llm",
        default="groq",
        help="Providers for question writing (LLM_CHAIN syntax); '' uses LLM_CHAIN; "
        "'deferred' calls no API and writes the prompts to answer",
    )
    p.add_argument("--llm-name", default="", help="Who answered the prompts (dataset card)")
    p.set_defaults(func=_cmd_build_rerank_dataset)

    for name, func, helptext in (
        ("kaggle-bundle", _cmd_kaggle_bundle, "Write a Kaggle Dataset folder for LoRA training"),
        ("train-reranker-lora", _cmd_train_reranker_lora, "Train the LoRA adapter here"),
    ):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--data", required=True, help="Folder holding dataset.jsonl")
        p.add_argument("--out", required=True)
        p.add_argument("--epochs", type=int, default=2)
        p.add_argument("--lora-r", type=int, default=16)
        p.add_argument("--negatives", type=int, default=7, help="Negatives per training group")
        p.add_argument("--max-length", type=int, default=256, help="Tokens per pair")
        if name == "train-reranker-lora":
            p.add_argument("--limit-groups", type=int, help="Pilot: train on N groups only")
        p.set_defaults(func=func)

    p = sub.add_parser(
        "import-reranker-adapter",
        help="Merge a LoRA adapter, gate it on the live retrieval, promote only if better",
    )
    p.add_argument("--adapter", required=True, help="The Kaggle output zip, or its run folder")
    p.add_argument("--data", required=True, help="The dataset folder it was trained on")
    p.add_argument(
        "--reference-dataset",
        default="data/evaluation/gridsight_eval_v1.json",
        help="Human-written questions it must not regress on, or 'none'",
    )
    p.set_defaults(func=_cmd_import_reranker_adapter)

    p = sub.add_parser(
        "log-reranker-report", help="Log an imported adapter's training report to MLflow"
    )
    p.add_argument("--report", default="models/reranker-finetuned.report.json")
    p.set_defaults(func=_cmd_log_reranker_report)

    p = sub.add_parser("check-langsmith", help="Send a test trace to LangSmith and read it back")
    p.set_defaults(func=_cmd_check_langsmith)

    p = sub.add_parser("purge", help="Apply the retention policy (run periodically)")
    p.set_defaults(func=_cmd_purge)

    p = sub.add_parser("mcp", help="Run the MCP tool server over stdio")
    p.set_defaults(func=_cmd_mcp)

    args = parser.parse_args(argv)
    from gridsight.security.auth import AuthError

    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    except (AuthError, ValueError, FileNotFoundError, RuntimeError) as exc:
        # Expected, user-facing failures (bad input, unknown user, missing file, service
        # down, missing settings): one readable line. GRIDSIGHT_DEBUG=1 shows the traceback.
        if os.environ.get("GRIDSIGHT_DEBUG") == "1":
            raise
        print(f"error: {_first_line(exc)}", file=sys.stderr)
        return 1


def _first_line(exc: BaseException) -> str:
    """A one-line message; settings validation errors list each problem by field."""
    from pydantic import ValidationError

    if isinstance(exc, ValidationError):
        parts = []
        for err in exc.errors():
            field = ".".join(str(p) for p in err["loc"])
            msg = str(err["msg"]).removeprefix("Value error, ")
            parts.append(f"{field.upper()}: {msg}" if field else msg)
        return "invalid settings (.env): " + "; ".join(parts)
    return str(exc).strip() or type(exc).__name__


if __name__ == "__main__":
    raise SystemExit(main())
