from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import configure_logging


def emit(value: Any) -> None:
    print(json.dumps(value, indent=2, default=str))


def stream_check(settings: Settings, limit: int = 1) -> dict[str, dict[str, Any]]:
    from backend.app.services.dataset_streams import StreamingDatasetRepository

    repository = StreamingDatasetRepository(settings)
    checks: dict[str, dict[str, Any]] = {}
    sources = {
        "cuad": lambda: repository.cuad_clauses(limit=limit),
        "contractnli": lambda: repository.contractnli_pairs(limit=limit),
        "snli": lambda: repository.snli_pairs(limit=limit),
        "cfpb": lambda: repository.cfpb_narratives(limit=limit),
        "edgar": lambda: repository.edgar_texts(limit=limit),
        "financebench": lambda: repository.financebench(limit=limit),
    }
    try:
        for name, factory in sources.items():
            try:
                rows_read = len(list(factory()))
                checks[name] = {
                    "status": "ok" if rows_read else "error",
                    "rows_read": rows_read,
                    "error": None if rows_read else "stream returned no usable rows",
                    "mode": "streaming",
                }
            except Exception as exc:  # each source is reported independently
                checks[name] = {"status": "error", "error": str(exc), "mode": "streaming"}
    finally:
        repository.close()
    return checks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FinLingo++ seven-stage thesis pipeline")
    subparsers = parser.add_subparsers(dest="command")

    serve = subparsers.add_parser("serve", help="Start FastAPI and the built React application")
    serve.add_argument("--reload", action="store_true")

    analyse = subparsers.add_parser("analyse", help="Run S1-S7 for one PDF, DOCX, or TXT document")
    analyse.add_argument("file", type=Path)
    analyse.add_argument("--output", type=Path)

    subparsers.add_parser("stream-check", help="Read one live row from every configured dataset stream")

    preflight = subparsers.add_parser("preflight", help="Validate proposal compliance and runtime prerequisites")
    preflight.add_argument("--final", action="store_true", help="Treat missing adapters, revisions, and calibration as blocking")

    calibration = subparsers.add_parser("calibrate-verifier", help="Fit verifier temperature on a held-out NLI validation stream")
    calibration.add_argument("--max-examples", type=int, default=2_000)
    calibration.add_argument("--dataset", choices=["contractnli", "snli"], default="contractnli")
    calibration.add_argument("--output", type=Path, default=Path("models/stage6_calibration.json"))

    leakage = subparsers.add_parser("leakage-check", help="Audit train/validation/test document overlap without persisting source text")
    leakage.add_argument("--sample-size", type=int, default=5_000)
    leakage.add_argument("--output", type=Path, default=Path("reports/leakage_check.json"))

    parser_eval = subparsers.add_parser("parser-eval", help="Evaluate S1 clause boundaries against a manually labelled manifest")
    parser_eval.add_argument("manifest", type=Path)
    parser_eval.add_argument("--threshold", type=float, default=0.85)
    parser_eval.add_argument("--output", type=Path, default=Path("reports/parser_evaluation.json"))

    eda = subparsers.add_parser("eda", help="Run aggregate EDA without saving source records")
    eda.add_argument("--sample-size", type=int, default=2_000)
    eda.add_argument("--output", type=Path, default=Path("reports/streaming_eda.json"))

    subparsers.add_parser("train-domain-warmup", help="QLoRA EDGAR domain warm-up for S2")
    subparsers.add_parser("train-simplifier", help="Quality-aware Mistral QLoRA training for S2")

    verifier = subparsers.add_parser("train-verifier", help="QLoRA fine-tune the S6 DeBERTa verifier")
    verifier.add_argument("--model")
    verifier.add_argument("--output", type=Path)

    modernbert = subparsers.add_parser("train-modernbert", help="QLoRA fine-tune the ModernBERT comparator")
    modernbert.add_argument("--output", type=Path, default=Path("models/modernbert_nli_adapter"))

    evaluate = subparsers.add_parser("evaluate", help="Build FLB in memory and evaluate RQ1-RQ3")
    evaluate.add_argument("--max-examples", type=int, help="Number of unique FLB source clauses (two NLI rows per clause)")
    evaluate.add_argument("--output", type=Path, default=Path("reports/evaluation.json"))
    evaluate.add_argument("--export-flb", type=Path)
    evaluate.add_argument("--review-template", type=Path, default=Path("reports/flb_human_review.csv"))
    evaluate.add_argument("--review-file", type=Path, help="Completed adjudication CSV to apply before scoring")
    evaluate.add_argument("--review-all", action="store_true", help="Export every FLB row for independent human adjudication")
    evaluate.add_argument("--final", action="store_true", help="Enforce final-evaluation safeguards and human-only labels")

    for name, default in [
        ("ablations", "ablations.json"),
        ("multiverifier", "multiverifier.json"),
        ("tau-sweep", "tau_sweep.json"),
    ]:
        command = subparsers.add_parser(name)
        command.add_argument("--max-examples", type=int, help="Number of unique FLB source clauses")
        command.add_argument("--output", type=Path, default=Path("reports") / default)
        if name == "multiverifier":
            command.add_argument("--skip-gpt", action="store_true", help="Run only open-weight verifiers")

    reranker = subparsers.add_parser("reranker-comparison", help="Compare MiniLM L-6 and L-12 on shared FLB queries")
    reranker.add_argument("--max-examples", type=int, help="Number of unique FLB source clauses")
    reranker.add_argument("--output", type=Path, default=Path("reports/reranker_comparison.json"))

    retrieval_query = subparsers.add_parser("retrieval-query-ablation", help="Compare original, simplified, and combined retrieval queries")
    retrieval_query.add_argument("--max-examples", type=int, help="Number of unique FLB source clauses")
    retrieval_query.add_argument("--output", type=Path, default=Path("reports/retrieval_query_ablation.json"))

    failure = subparsers.add_parser("failure-analysis", help="Run RQ4 controlled failure-mode evaluation")
    failure.add_argument("--max-examples", type=int, help="Defaults to FLB_SIZE; use an explicit smaller value only for smoke testing")
    failure.add_argument("--manifest", type=Path, help="CSV/JSON manifest of real documents; runs each file through S1-S7")
    failure.add_argument("--output", type=Path, default=Path("reports/failure_analysis.json"))

    financebench = subparsers.add_parser("financebench", help="Run the external FinanceBench RAG evaluation")
    financebench.add_argument("--max-examples", type=int)
    financebench.add_argument("--output", type=Path, default=Path("reports/financebench.json"))
    financebench.add_argument("--retrieval-only", action="store_true")
    financebench.add_argument("--gpt-judge", action="store_true")

    review = subparsers.add_parser("score-review", help="Calculate agreement from a completed FLB review CSV")
    review.add_argument("file", type=Path)

    research = subparsers.add_parser("research-run", help="Single-command training, calibration, evaluation, ablations, and optional document analysis")
    research.add_argument("--file", type=Path)
    research.add_argument("--max-examples", type=int, help="Defaults to FLB_SIZE; use an explicit smaller value only for smoke testing")
    research.add_argument("--output-dir", type=Path, default=Path("reports"))
    research.add_argument("--train", action="store_true", help="Train missing S2/S6/ModernBERT adapters before evaluation")
    research.add_argument("--skip-domain-warmup", action="store_true")
    research.add_argument("--skip-modernbert-training", action="store_true")
    research.add_argument("--skip-calibration", action="store_true")
    research.add_argument("--include-gpt-judge", action="store_true")
    research.add_argument("--skip-multiverifier", action="store_true")
    research.add_argument("--skip-financebench", action="store_true")
    research.add_argument("--financebench-generation", action="store_true")
    research.add_argument("--review-file", type=Path)
    research.add_argument("--review-all", action="store_true")
    research.add_argument("--final", action="store_true")

    compare = subparsers.add_parser(
        "compare-models",
        help="Evaluate and compare four system configurations (base_qwen, finetuned_qwen, qwen_rag_no_verifier, full_finlingo)",
    )
    compare.add_argument("--max-examples", type=int, help="Number of unique FLB source clauses (default: FLB_SIZE)")
    compare.add_argument("--seed", type=int, help="Random seed (default: RANDOM_SEED from .env)")
    compare.add_argument("--output-dir", type=Path, default=Path("reports/comparison"))
    compare.add_argument("--review-file", type=Path, help="Completed FLB human-review CSV for final faithfulness metrics")
    compare.add_argument("--skip-statistical-tests", action="store_true", help="Skip bootstrap CIs for a faster run")
    compare.add_argument(
        "--profiles",
        default="base_qwen,finetuned_qwen,qwen_rag_no_verifier,full_finlingo",
        help="Comma-separated list of profiles to run",
    )

    for command_name in ("evaluate-trained", "full"):
        help_text = (
            "Evaluate an already-trained pipeline; does not train missing adapters"
            if command_name == "evaluate-trained"
            else "Deprecated alias for evaluate-trained"
        )
        full = subparsers.add_parser(command_name, help=help_text)
        full.add_argument("--file", type=Path)
        full.add_argument("--max-examples", type=int, help="Defaults to FLB_SIZE")
        full.add_argument("--output-dir", type=Path, default=Path("reports"))
        full.add_argument("--include-gpt-judge", action="store_true")
        full.add_argument("--skip-multiverifier", action="store_true")
        full.add_argument("--skip-financebench", action="store_true")
        full.add_argument("--financebench-generation", action="store_true")
        full.add_argument("--review-file", type=Path, help="Completed FLB adjudication CSV")
        full.add_argument("--review-all", action="store_true", help="Export all FLB rows for review")
        full.add_argument("--final", action="store_true", help="Run strict final preflight and require human labels")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    command = args.command or "serve"
    settings = get_settings()
    configure_logging(settings.log_level)

    if command == "serve":
        import uvicorn

        uvicorn.run(
            "backend.app.api_sse:app",
            host=settings.host,
            port=settings.port,
            reload=getattr(args, "reload", False),
        )
        return 0

    if command == "stream-check":
        emit(stream_check(settings))
        return 0

    if command == "preflight":
        from backend.app.core.preflight import run_preflight

        emit(run_preflight(settings, final=args.final))
        return 0

    if command == "calibrate-verifier":
        from backend.evaluation.calibration import calibrate_verifier

        emit(calibrate_verifier(
            settings,
            max_examples=args.max_examples or settings.flb_size,
            output_path=args.output,
            dataset=args.dataset,
        ))
        return 0

    if command == "leakage-check":
        from backend.evaluation.leakage import audit_split_contamination

        emit(audit_split_contamination(
            settings,
            sample_per_split=args.sample_size,
            output_path=args.output,
        ))
        return 0

    if command == "parser-eval":
        from backend.evaluation.parser_eval import evaluate_parser_boundaries

        emit(evaluate_parser_boundaries(
            settings,
            args.manifest,
            output_path=args.output,
            match_threshold=args.threshold,
        ))
        return 0

    if command == "analyse":
        from backend.app.pipeline import FinLingoPipeline

        if not args.file.exists():
            parser.error(f"File not found: {args.file}")
        result = FinLingoPipeline(settings).run(args.file).model_dump(mode="json")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        emit(result)
        return 0

    if command == "eda":
        from backend.evaluation.eda import run_streaming_eda

        emit(run_streaming_eda(settings, args.sample_size, args.output))
        return 0

    if command == "train-domain-warmup":
        from backend.training.train_domain_warmup import train_domain_warmup

        print(train_domain_warmup(settings))
        return 0

    if command == "train-simplifier":
        from backend.training.train_simplifier import train_simplifier

        print(train_simplifier(settings))
        return 0

    if command in {"train-verifier", "train-modernbert"}:
        from backend.training.train_verifier import train_verifier

        if command == "train-modernbert":
            print(train_verifier(
                settings,
                model_id=settings.modernbert_training_base_model,
                output_dir=args.output,
            ))
        else:
            print(train_verifier(settings, model_id=args.model, output_dir=args.output))
        return 0

    if command == "evaluate":
        from backend.evaluation.evaluator import evaluate_finlingo

        emit(evaluate_finlingo(
            settings,
            max_examples=args.max_examples or settings.flb_size,
            output_path=args.output,
            export_flb_path=args.export_flb,
            review_template_path=args.review_template,
            review_file_path=args.review_file,
            review_all=args.review_all,
            final_evaluation=args.final,
        ))
        return 0

    if command == "ablations":
        from backend.experiments.ablation_studies import run_ablations

        emit(run_ablations(settings, args.max_examples or settings.flb_size, args.output))
        return 0

    if command == "multiverifier":
        from backend.experiments.multiverifier_comparison import run_multiverifier

        emit(run_multiverifier(
            settings,
            args.max_examples,
            args.output,
            include_gpt=not args.skip_gpt,
        ))
        return 0

    if command == "tau-sweep":
        from backend.experiments.tau_sweep import run_tau_sweep

        emit(run_tau_sweep(settings, args.max_examples or settings.flb_size, args.output))
        return 0

    if command == "reranker-comparison":
        from backend.experiments.reranker_comparison import run_reranker_comparison

        emit(run_reranker_comparison(settings, args.max_examples or settings.flb_size, args.output))
        return 0

    if command == "retrieval-query-ablation":
        from backend.experiments.retrieval_query_ablation import run_retrieval_query_ablation

        emit(run_retrieval_query_ablation(settings, args.max_examples or settings.flb_size, args.output))
        return 0

    if command == "failure-analysis":
        from backend.experiments.failure_analysis import run_document_failure_analysis, run_failure_analysis

        if args.manifest:
            emit(run_document_failure_analysis(settings, args.manifest, args.output))
        else:
            emit(run_failure_analysis(settings, args.max_examples or settings.flb_size, args.output))
        return 0

    if command == "financebench":
        from backend.evaluation.financebench_eval import evaluate_financebench

        emit(evaluate_financebench(
            settings,
            max_examples=args.max_examples or settings.flb_size,
            output_path=args.output,
            include_generation=not args.retrieval_only,
            include_gpt_judge=args.gpt_judge,
        ))
        return 0

    if command == "score-review":
        from backend.evaluation.human_review import score_review_file

        emit(score_review_file(args.file))
        return 0

    if command == "compare-models":
        from backend.experiments.model_comparison import run_model_comparison

        profile_names = [p.strip() for p in args.profiles.split(",") if p.strip()]
        emit(run_model_comparison(
            settings,
            max_examples=args.max_examples,
            seed=args.seed,
            output_dir=args.output_dir,
            review_file=args.review_file,
            skip_statistical_tests=args.skip_statistical_tests,
            profile_names=profile_names,
        ))
        return 0

    if command == "research-run":
        emit(_run_research(settings, args))
        return 0

    if command in {"evaluate-trained", "full"}:
        if command == "full":
            print("WARNING: 'full' is deprecated; use 'evaluate-trained'.", file=sys.stderr)
        emit(_run_full(settings, args))
        return 0

    parser.error(f"Unknown command: {command}")
    return 2


def _run_research(settings: Settings, args: argparse.Namespace) -> dict[str, Any]:
    """Execute the thesis workflow from one command.

    Training is optional because it is expensive. GPU is recommended but CPU fallback is supported.
    When --train is supplied, adapters and calibration are produced before the
    shared-benchmark evaluation. The workflow never invents completed metrics:
    any failed phase raises and leaves a phase-status manifest on disk.
    """
    import traceback
    from datetime import datetime, timezone

    args.output_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.output_dir / "research_run_status.json"
    status: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "train_requested": bool(args.train),
        "phases": {},
    }

    def phase(name: str, fn):
        started = datetime.now(timezone.utc).isoformat()
        try:
            value = fn()
            status["phases"][name] = {"status": "ok", "started_at": started}
            status_path.write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
            return value
        except Exception as exc:
            status["phases"][name] = {
                "status": "error",
                "started_at": started,
                "error": str(exc),
                "traceback": traceback.format_exc(limit=12),
            }
            status["finished_at"] = datetime.now(timezone.utc).isoformat()
            status_path.write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
            raise

    outputs: dict[str, Any] = {}
    if args.train:
        if not args.skip_domain_warmup:
            from backend.training.train_domain_warmup import train_domain_warmup
            outputs["domain_warmup"] = phase("domain_warmup", lambda: train_domain_warmup(settings))
            settings.domain_warmup_adapter = str(outputs["domain_warmup"])
        from backend.training.train_simplifier import train_simplifier
        outputs["simplifier_training"] = phase("simplifier_training", lambda: train_simplifier(settings))
        settings.simplifier_adapter = str(outputs["simplifier_training"])
        from backend.training.train_verifier import train_verifier
        outputs["verifier_training"] = phase("verifier_training", lambda: train_verifier(settings))
        settings.verifier_adapter = str(outputs["verifier_training"])
        if not args.skip_modernbert_training:
            outputs["modernbert_training"] = phase(
                "modernbert_training",
                lambda: train_verifier(
                    settings,
                    model_id=settings.modernbert_training_base_model,
                    output_dir=Path("models/modernbert_nli_adapter"),
                ),
            )
            settings.modernbert_adapter = str(outputs["modernbert_training"])
        if not args.skip_calibration:
            from backend.evaluation.calibration import calibrate_verifier
            calibration_path = Path("models/stage6_calibration.json")
            outputs["calibration"] = phase(
                "calibration",
                lambda: calibrate_verifier(
                    settings,
                    max_examples=2_000,
                    output_path=calibration_path,
                    dataset="contractnli",
                ),
            )
            settings.verifier_calibration_path = calibration_path

    outputs["research"] = phase("research", lambda: _run_full(settings, args))
    status["finished_at"] = datetime.now(timezone.utc).isoformat()
    status["status"] = "ok"
    status_path.write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
    outputs["status_manifest"] = str(status_path)
    return outputs


def _run_full(settings: Settings, args: argparse.Namespace) -> dict[str, Any]:
    from backend.app.pipeline import FinLingoPipeline
    from backend.evaluation.eda import run_streaming_eda
    from backend.evaluation.evaluator import evaluate_records
    from backend.evaluation.flb_builder import FLBBuilder
    from backend.app.services.model_registry import ModelRegistry
    from backend.experiments.ablation_studies import run_ablations
    from backend.experiments.failure_analysis import run_failure_analysis
    from backend.app.core.preflight import run_preflight

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "preflight": run_preflight(settings, final=args.final),
        "stream_check": stream_check(settings),
        "eda": run_streaming_eda(settings, 1_000, args.output_dir / "streaming_eda.json"),
    }
    if args.file:
        payload["document"] = FinLingoPipeline(settings).run(args.file).model_dump(mode="json")

    # Build FLB exactly once so every experiment uses the same clauses,
    # generated references, NLI items, and provisional/human evidence labels.
    builder = FLBBuilder(settings, ModelRegistry(settings))
    shared_records = builder.build(args.max_examples)
    review_status = None
    if args.review_file:
        from backend.evaluation.human_review import apply_adjudicated_reviews

        review_status = apply_adjudicated_reviews(shared_records, args.review_file)
    payload["evaluation"] = evaluate_records(
        settings,
        shared_records,
        adjudicate_evidence=not args.final,
        final_evaluation=args.final,
    )
    payload["evaluation"]["human_review"] = {
        "review_file": str(args.review_file) if args.review_file else None,
        "status": review_status,
        "human_reviewed_records": sum(record.human_reviewed for record in shared_records),
    }
    payload["evaluation"]["shared_benchmark"] = {
        "unique_clauses": len({record.source_id for record in shared_records}),
        "verifier_rows": len(shared_records),
        "reused_across_full_workflow": True,
    }
    (args.output_dir / "evaluation.json").write_text(
        json.dumps(payload["evaluation"], indent=2, default=str),
        encoding="utf-8",
    )
    builder.export_review_template(
        shared_records,
        args.output_dir / "flb_human_review.csv",
        len(shared_records) if args.review_all else settings.flb_human_review_size,
        settings.random_seed,
    )
    payload["ablations"] = run_ablations(
        settings,
        args.max_examples,
        args.output_dir / "ablations.json",
        records=shared_records,
    )
    from backend.experiments.reranker_comparison import run_reranker_comparison

    payload["reranker_comparison"] = run_reranker_comparison(
        settings,
        args.max_examples,
        args.output_dir / "reranker_comparison.json",
        records=shared_records,
    )
    from backend.experiments.retrieval_query_ablation import run_retrieval_query_ablation

    payload["retrieval_query_ablation"] = run_retrieval_query_ablation(
        settings,
        args.max_examples,
        args.output_dir / "retrieval_query_ablation.json",
        records=shared_records,
    )
    payload["rq4"] = run_failure_analysis(
        settings,
        min(args.max_examples, 100),
        args.output_dir / "failure_analysis.json",
        records=shared_records,
    )
    if not args.skip_multiverifier:
        from backend.experiments.multiverifier_comparison import run_multiverifier

        payload["multiverifier"] = run_multiverifier(
            settings,
            args.max_examples,
            args.output_dir / "multiverifier.json",
            include_gpt=args.include_gpt_judge,
            flb_records=shared_records,
        )
    if not args.skip_financebench:
        from backend.evaluation.financebench_eval import evaluate_financebench

        payload["financebench"] = evaluate_financebench(
            settings,
            max_examples=min(args.max_examples, settings.financebench_max_examples),
            output_path=args.output_dir / "financebench.json",
            include_generation=args.financebench_generation,
            include_gpt_judge=args.include_gpt_judge and args.financebench_generation,
        )
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
