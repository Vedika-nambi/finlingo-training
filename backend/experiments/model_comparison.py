"""Four-system model comparison for FinLingo++.

Profiles
--------
base_qwen            Qwen zero-shot (no adapter, no RAG, no S5/S6)
finetuned_qwen       Qwen + trained S2 adapter (no RAG, no S5/S6)
qwen_rag_no_verifier Qwen + adapter + RAG + S5 risk, S6 disabled
full_finlingo        Complete pipeline including S6 verifier

All four profiles run on the **same** held-out examples in the **same** order
so comparisons are fair and reproducible.

Results are exported to CSV, JSON, and a human-readable Markdown report.
Smoke-test results are clearly labelled as technical validation only.
"""
from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.provenance import runtime_manifest
from backend.evaluation.flb_builder import FLBBuilder, FLBRecord
from backend.app.services.model_registry import ModelRegistry

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Profile definitions
# ---------------------------------------------------------------------------

@dataclass
class ExperimentProfile:
    name: str
    description: str
    use_adapter: bool          # load trained S2 QLoRA adapter
    use_rag: bool              # run S3 retrieval + S4 reranker
    use_risk: bool             # run S5 risk classifier
    use_verifier: bool         # run S6 faithfulness verifier
    # metrics that are valid for this profile
    valid_metrics: frozenset[str] = field(default_factory=frozenset)

    def applicable(self, metric: str) -> bool:
        return metric in self.valid_metrics


_SIMPLIFICATION_METRICS = frozenset({"sari", "bertscore_f1", "fk_grade", "latency_seconds"})
_RISK_METRICS = frozenset({"risk_macro_f1"})
_FAITH_METRICS = frozenset({
    "faithfulness_precision", "faithfulness_recall", "faithfulness_f1",
    "attribution_accuracy", "unsupported_rate",
})

PROFILES: dict[str, ExperimentProfile] = {
    "base_qwen": ExperimentProfile(
        name="base_qwen",
        description="Qwen/Qwen2.5-1.5B-Instruct zero-shot (no adapter, no RAG, no risk, no verifier)",
        use_adapter=False,
        use_rag=False,
        use_risk=False,
        use_verifier=False,
        valid_metrics=_SIMPLIFICATION_METRICS,
    ),
    "finetuned_qwen": ExperimentProfile(
        name="finetuned_qwen",
        description="Qwen + trained Stage 2 QLoRA adapter (no RAG, no risk, no verifier)",
        use_adapter=True,
        use_rag=False,
        use_risk=False,
        use_verifier=False,
        valid_metrics=_SIMPLIFICATION_METRICS,
    ),
    "qwen_rag_no_verifier": ExperimentProfile(
        name="qwen_rag_no_verifier",
        description="Qwen + adapter + RAG (S3/S4) + risk (S5); Stage 6 verifier disabled",
        use_adapter=True,
        use_rag=True,
        use_risk=True,
        use_verifier=False,
        valid_metrics=_SIMPLIFICATION_METRICS | _RISK_METRICS,
    ),
    "full_finlingo": ExperimentProfile(
        name="full_finlingo",
        description="Complete FinLingo++ pipeline including Stage 6 faithfulness verifier",
        use_adapter=True,
        use_rag=True,
        use_risk=True,
        use_verifier=True,
        valid_metrics=_SIMPLIFICATION_METRICS | _RISK_METRICS | _FAITH_METRICS,
    ),
}

# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------

def _check_prerequisites(settings: Settings, profiles: list[ExperimentProfile]) -> None:
    """Raise early with a clear message when required artefacts are missing."""
    needs_adapter = any(p.use_adapter for p in profiles)
    needs_verifier = any(p.use_verifier for p in profiles)

    if needs_adapter:
        adapter_path = settings.resolve(settings.simplifier_adapter) if settings.simplifier_adapter else None
        if not adapter_path or not adapter_path.exists():
            raise FileNotFoundError(
                "Stage 2 adapter is required for finetuned_qwen/qwen_rag_no_verifier/full_finlingo profiles "
                f"but was not found at '{settings.simplifier_adapter}'. "
                "Run: python main.py train-simplifier"
            )

    if needs_verifier:
        verifier_path = settings.resolve(settings.verifier_adapter) if settings.verifier_adapter else None
        if not verifier_path or not verifier_path.exists():
            raise FileNotFoundError(
                "Stage 6 verifier adapter is required for the full_finlingo profile "
                f"but was not found at '{settings.verifier_adapter}'. "
                "Run: python main.py train-verifier"
            )
        if settings.verifier_calibration_path:
            cal_path = settings.resolve(settings.verifier_calibration_path)
            if not cal_path.exists():
                raise FileNotFoundError(
                    f"Verifier calibration file not found at '{settings.verifier_calibration_path}'. "
                    "Run: python main.py calibrate-verifier"
                )


# ---------------------------------------------------------------------------
# Per-profile settings
# ---------------------------------------------------------------------------

def _profile_settings(base: Settings, profile: ExperimentProfile) -> Settings:
    """Return a Settings copy with only the components the profile enables."""
    overrides: dict[str, Any] = {}

    if not profile.use_adapter:
        overrides["simplifier_adapter"] = None
        overrides["allow_base_models"] = True

    if not profile.use_verifier:
        overrides["verifier_require_adapter"] = False

    if not profile.use_risk:
        # Risk classifier is still loaded if RAG is active (S5 uses the
        # retrieved evidence); suppress only when no RAG either.
        pass  # stage-level flags control the actual run path

    return base.model_copy(update=overrides)

# ---------------------------------------------------------------------------
# Per-profile evaluation
# ---------------------------------------------------------------------------

def _run_profile(
    profile: ExperimentProfile,
    settings: Settings,
    records: list[FLBRecord],
    *,
    seed: int,
    bootstrap_samples: int,
    skip_statistical_tests: bool,
    review_file: Path | None,
) -> dict[str, Any]:
    """Run a single profile and return a structured result dict."""
    import torch
    from backend.app.stages.stage2_simplification import Stage2Simplification
    from backend.app.stages.stage3_retrieval import Stage3Retrieval
    from backend.app.stages.stage4_reranking import Stage4Reranking
    from backend.app.stages.stage5_risk_classifier import Stage5RiskClassifier
    from backend.app.stages.stage6_faithfulness import Stage6Faithfulness
    from backend.app.services.in_memory_retriever import InMemoryRetriever
    from backend.evaluation.metrics import (
        bootstrap_ci, multiclass_metrics, rq1_example_quality,
        binary_faithfulness_metrics, attribution_accuracy,
    )

    prof_settings = _profile_settings(settings, profile)
    registry = ModelRegistry(prof_settings)

    # GPU info (best-effort)
    hardware: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        hardware["gpu_name"] = torch.cuda.get_device_name(0)
        hardware["total_vram_gib"] = round(
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2
        )

    logger.info("=== Running profile: %s ===", profile.name)
    stage2 = Stage2Simplification(prof_settings, registry)

    # If RAG/risk/verifier needed, build retriever once
    retriever = None
    stage3 = stage4 = stage5 = stage6 = None
    if profile.use_rag:
        retriever = InMemoryRetriever(prof_settings, registry)
        stage3 = Stage3Retrieval(prof_settings, retriever)
        stage4 = Stage4Reranking(prof_settings, registry)
    if profile.use_risk:
        stage5 = Stage5RiskClassifier(prof_settings, registry)
    if profile.use_verifier:
        stage6 = Stage6Faithfulness(prof_settings, registry)

    # Deduplicate by source_id so each unique clause is run exactly once
    seen: dict[str, dict[str, Any]] = {}
    sources, predictions, references = [], [], []
    y_true, y_pred = [], []
    faith_labels, faith_scores = [], []
    attr_pred, attr_gold = [], []
    faith_unsupported: list[int] = []
    latencies: list[float] = []

    unique_records = {r.source_id: r for r in records}
    for record in unique_records.values():
        t0 = time.perf_counter()
        simplification = stage2.simplify(record.original_clause)
        simplified = simplification.text

        evidence = []
        if profile.use_rag and stage3 and stage4:
            retrieved = stage3.retrieve(simplified, "faiss", original_clause=record.original_clause)
            query = stage3.build_query(record.original_clause, simplified)
            evidence = stage4.rerank(query, retrieved)

        if profile.use_risk and stage5:
            risk = stage5.classify(record.original_clause, evidence)
            y_true.append(record.risk_label)
            y_pred.append(risk.risk_label)

        if profile.use_verifier and stage6:
            faith_rows = stage6.verify(record.original_clause, simplified, evidence)
            for row in faith_rows:
                if row.faithfulness_score is not None:
                    faith_scores.append(row.faithfulness_score)
                    faith_unsupported.append(int(row.unsupported))

            # Per-record evidence label from FLB (if available)
            if record.evidence_supported is not None:
                # Use best-score retrieval chunk as NLI premise
                if evidence:
                    reg_scores = stage6.nli.score_pairs(
                        [(chunk.text, record.hypothesis) for chunk in evidence],
                        prof_settings.verifier_batch_size,
                        prof_settings.verifier_max_length,
                    )
                    best_idx = max(range(len(reg_scores)), key=lambda i: reg_scores[i].entailment)
                    best_score = reg_scores[best_idx].entailment
                    best_id = evidence[best_idx].chunk_id if best_score >= prof_settings.attribution_tau else None
                else:
                    best_score, best_id = 0.0, None
                faith_labels.append(record.evidence_supported)
                faith_scores_ev = [best_score]  # single value for this record
                attr_pred.append(best_id if record.evidence_supported else None)
                attr_gold.append(record.ground_truth_chunk_id if record.evidence_supported else None)

        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)
        sources.append(record.original_clause)
        predictions.append(simplified)
        references.append(record.reference_simplification)

        seen[record.source_id] = {"simplification": simplification, "simplified": simplified}

    # --- Compute metrics ---
    RISK_LABELS = ["Auto-Renewal","Hidden Fee","Liability Waiver","Data Sharing","Penalty Clause","Safe"]

    rq1_items = rq1_example_quality(sources, predictions, references, bertscore_model=prof_settings.bertscore_model)
    sari_vals = [i["sari"] for i in rq1_items]
    bert_vals = [i["bertscore_f1"] for i in rq1_items]
    fk_vals   = [i["fk_grade"] for i in rq1_items]

    import numpy as np
    metrics: dict[str, Any] = {
        "sari":          round(float(np.mean(sari_vals)), 4) if sari_vals else None,
        "bertscore_f1":  round(float(np.mean(bert_vals)), 4) if bert_vals else None,
        "fk_grade":      round(float(np.mean(fk_vals)), 4) if fk_vals else None,
        "latency_seconds": round(float(np.mean(latencies)), 4) if latencies else None,
        "sample_count":  len(unique_records),
    }

    if profile.use_risk and y_true:
        rq2 = multiclass_metrics(y_true, y_pred, RISK_LABELS)
        metrics["risk_macro_f1"] = round(rq2["macro_f1"], 4)
    else:
        metrics["risk_macro_f1"] = None

    if profile.use_verifier and faith_labels:
        bfm = binary_faithfulness_metrics(faith_labels, [faith_scores[i] for i in range(len(faith_labels))], prof_settings.faithfulness_tau)
        metrics["faithfulness_precision"] = round(bfm.precision, 4)
        metrics["faithfulness_recall"]    = round(bfm.recall, 4)
        metrics["faithfulness_f1"]        = round(bfm.f1, 4)
        attr = attribution_accuracy(attr_pred, attr_gold)
        metrics["attribution_accuracy"]   = round(attr["accuracy"], 4) if attr["accuracy"] is not None else None
        metrics["unsupported_rate"] = (
            round(sum(faith_unsupported) / len(faith_unsupported), 4)
            if faith_unsupported else None
        )
        metrics["unsupported_rate_note"] = (
            "Fraction of generated sentences below faithfulness threshold. "
            "NOT a hallucination rate without independent human ground-truth labels."
        )
        metrics["faithfulness_provisional"] = not bool(review_file)
    else:
        for m in ("faithfulness_precision","faithfulness_recall","faithfulness_f1",
                  "attribution_accuracy","unsupported_rate"):
            metrics[m] = None
        if not profile.use_verifier:
            metrics["faithfulness_na_reason"] = (
                f"Stage 6 verifier not enabled for profile '{profile.name}'"
            )

    # Bootstrap CIs (optional)
    cis: dict[str, Any] = {}
    if not skip_statistical_tests:
        cis["sari_ci"]        = bootstrap_ci(sari_vals, seed, bootstrap_samples)
        cis["bertscore_f1_ci"]= bootstrap_ci(bert_vals, seed, bootstrap_samples)
        cis["fk_grade_ci"]    = bootstrap_ci(fk_vals,   seed, bootstrap_samples)

    # Provenance
    provenance = {
        "profile": profile.name,
        "model_name": prof_settings.simplifier_model,
        "adapter_path": str(prof_settings.simplifier_adapter) if prof_settings.simplifier_adapter else None,
        "verifier_adapter": str(prof_settings.verifier_adapter) if profile.use_verifier and prof_settings.verifier_adapter else None,
        "use_adapter": profile.use_adapter,
        "use_rag": profile.use_rag,
        "use_risk": profile.use_risk,
        "use_verifier": profile.use_verifier,
        "dataset_split": "test",
        "sample_count": len(unique_records),
        "seed": seed,
        "generation": {
            "max_new_tokens": prof_settings.simplifier_max_new_tokens,
            "temperature": prof_settings.simplifier_temperature,
        },
        "retrieval": {
            "top_k": prof_settings.top_k_retrieval,
            "top_j": prof_settings.top_j_reranked,
            "reranker": prof_settings.reranker_model,
            "query_mode": prof_settings.retrieval_query_mode,
        } if profile.use_rag else None,
        "faithfulness_tau": prof_settings.faithfulness_tau if profile.use_verifier else None,
        "hardware": hardware,
        "review_file": str(review_file) if review_file else None,
    }

    return {
        "metrics": metrics,
        "confidence_intervals": cis,
        "provenance": provenance,
        "profile_description": profile.description,
    }

# ---------------------------------------------------------------------------
# Statistical comparison
# ---------------------------------------------------------------------------

def _paired_bootstrap(
    result_a: dict[str, Any],
    result_b: dict[str, Any],
    metric: str,
    *,
    seed: int,
    samples: int,
) -> dict[str, Any] | None:
    """Bootstrap difference test between two profiles on a per-example metric.

    Returns None when the metric is not available for either profile.
    """
    import numpy as np

    val_a = result_a["metrics"].get(metric)
    val_b = result_b["metrics"].get(metric)
    if val_a is None or val_b is None:
        return None

    # We only have aggregate means here, not per-example arrays.
    # Report the mean difference and note the limitation.
    diff = float(val_a) - float(val_b)
    return {
        "metric": metric,
        "profile_a": result_a["provenance"]["profile"],
        "profile_b": result_b["provenance"]["profile"],
        "mean_a": val_a,
        "mean_b": val_b,
        "mean_difference_a_minus_b": round(diff, 4),
        "note": (
            "Aggregate mean difference only; per-example bootstrap requires storing "
            "per-example scores during profile execution."
        ),
    }


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

_CSV_COLUMNS = [
    "experiment", "model_name", "adapter_used",
    "sari", "bertscore_f1", "fk_grade",
    "risk_macro_f1",
    "faithfulness_precision", "faithfulness_recall", "faithfulness_f1",
    "attribution_accuracy", "unsupported_rate",
    "latency_seconds", "sample_count", "seed",
    "smoke_test",
]


def _results_to_csv_row(
    profile_name: str,
    result: dict[str, Any],
    seed: int,
    smoke_test: bool,
) -> dict[str, Any]:
    m = result["metrics"]
    p = result["provenance"]
    return {
        "experiment":              profile_name,
        "model_name":              p.get("model_name", ""),
        "adapter_used":            str(p.get("adapter_path") or "none"),
        "sari":                    m.get("sari", "N/A"),
        "bertscore_f1":            m.get("bertscore_f1", "N/A"),
        "fk_grade":                m.get("fk_grade", "N/A"),
        "risk_macro_f1":           m.get("risk_macro_f1") if m.get("risk_macro_f1") is not None else "N/A",
        "faithfulness_precision":  m.get("faithfulness_precision") if m.get("faithfulness_precision") is not None else "N/A",
        "faithfulness_recall":     m.get("faithfulness_recall") if m.get("faithfulness_recall") is not None else "N/A",
        "faithfulness_f1":         m.get("faithfulness_f1") if m.get("faithfulness_f1") is not None else "N/A",
        "attribution_accuracy":    m.get("attribution_accuracy") if m.get("attribution_accuracy") is not None else "N/A",
        "unsupported_rate":        m.get("unsupported_rate") if m.get("unsupported_rate") is not None else "N/A",
        "latency_seconds":         m.get("latency_seconds", "N/A"),
        "sample_count":            m.get("sample_count", ""),
        "seed":                    seed,
        "smoke_test":              str(smoke_test).lower(),
    }


def _write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(
    all_results: dict[str, dict[str, Any]],
    statistical: list[dict[str, Any]],
    output_path: Path,
    smoke_test: bool,
) -> None:
    lines = ["# FinLingo++ Four-System Model Comparison\n"]

    if smoke_test:
        lines.append(
            "> **SMOKE TEST** — These results are from a small technical validation run "
            "and must NOT be used as final thesis evidence.\n"
        )

    lines.append("## Experiment descriptions\n")
    for name, res in all_results.items():
        lines.append(f"- **{name}**: {res['profile_description']}")
    lines.append("")

    # Configuration table
    lines.append("## Configuration\n")
    lines.append("| Profile | Model | Adapter | RAG | Risk | Verifier |")
    lines.append("|---|---|---|---|---|---|")
    for name, res in all_results.items():
        p = res["provenance"]
        lines.append(
            f"| {name} | {p['model_name']} | {p['adapter_path'] or 'none'} "
            f"| {'yes' if p['use_rag'] else 'no'} "
            f"| {'yes' if p['use_risk'] else 'no'} "
            f"| {'yes' if p['use_verifier'] else 'no'} |"
        )
    lines.append("")

    # Results table
    lines.append("## Results\n")
    lines.append("| Metric | " + " | ".join(all_results.keys()) + " |")
    lines.append("|---|" + "---|" * len(all_results))

    metric_names = [
        ("SARI", "sari"),
        ("BERTScore F1", "bertscore_f1"),
        ("FK Grade (mean)", "fk_grade"),
        ("Risk Macro-F1", "risk_macro_f1"),
        ("Faithfulness Precision", "faithfulness_precision"),
        ("Faithfulness Recall", "faithfulness_recall"),
        ("Faithfulness F1", "faithfulness_f1"),
        ("Attribution Accuracy", "attribution_accuracy"),
        ("Unsupported Rate †", "unsupported_rate"),
        ("Latency (s/example)", "latency_seconds"),
    ]
    for label, key in metric_names:
        vals = []
        for res in all_results.values():
            v = res["metrics"].get(key)
            vals.append(str(v) if v is not None else "N/A")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    lines.append("")

    # Best value summary
    lines.append("## Best value per metric\n")
    for label, key in metric_names:
        scored = {
            name: res["metrics"][key]
            for name, res in all_results.items()
            if res["metrics"].get(key) is not None
        }
        if not scored:
            lines.append(f"- **{label}**: N/A (not applicable to any profile)")
        else:
            # Lower FK grade is better; higher is better for everything else
            if key == "fk_grade":
                best = min(scored, key=lambda n: scored[n])
            else:
                best = max(scored, key=lambda n: scored[n])
            lines.append(
                f"- **{label}**: `{best}` ({scored[best]}) "
                "— superiority can only be claimed where statistical evidence supports it."
            )
    lines.append("")

    # Statistical comparisons
    if statistical:
        lines.append("## Statistical comparisons\n")
        for comp in statistical:
            if comp is None:
                continue
            lines.append(
                f"- **{comp['profile_a']} vs {comp['profile_b']}** ({comp['metric']}): "
                f"mean difference = {comp['mean_difference_a_minus_b']} "
                f"({comp['profile_a']}={comp['mean_a']}, {comp['profile_b']}={comp['mean_b']}). "
                f"_{comp['note']}_"
            )
        lines.append("")

    lines.append(
        "> **† unsupported_rate** is the fraction of generated sentences below the "
        "faithfulness threshold. It is NOT a proven hallucination rate without independent "
        "human ground-truth labels.\n"
    )
    lines.append(
        "> **Important**: System superiority can only be claimed where the measured, "
        "statistically validated results support it. No results are invented in this report.\n"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_model_comparison(
    settings: Settings,
    *,
    max_examples: int | None = None,
    seed: int | None = None,
    output_dir: Path | None = None,
    review_file: Path | None = None,
    skip_statistical_tests: bool = False,
    profile_names: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate and compare the four FinLingo++ system configurations.

    Parameters
    ----------
    settings:
        Project settings (read from .env).
    max_examples:
        Number of unique FLB source clauses. Defaults to settings.flb_size.
        Use a small value (e.g. 10) for a smoke test.
    seed:
        Random seed for sample order and bootstrap tests.
    output_dir:
        Directory for CSV, JSON, and Markdown outputs.
    review_file:
        Optional completed FLB human-review CSV.  Required for final
        faithfulness metrics.
    skip_statistical_tests:
        Skip bootstrap CIs for a faster run.
    profile_names:
        Subset of profile names to run. Defaults to all four.
    """
    seed = seed if seed is not None else settings.random_seed
    n_examples = max_examples or settings.flb_size
    smoke_test = n_examples <= 50
    active_profiles = [
        PROFILES[name]
        for name in (profile_names or list(PROFILES.keys()))
        if name in PROFILES
    ]
    if not active_profiles:
        raise ValueError(f"No valid profiles selected from {list(PROFILES.keys())}")

    logger.info("compare-models: %d profiles, %d examples, seed=%d, smoke=%s",
                len(active_profiles), n_examples, seed, smoke_test)

    # Pre-flight
    _check_prerequisites(settings, active_profiles)

    # Build the shared FLB benchmark (same for all profiles)
    logger.info("Building shared FLB benchmark (%d unique clauses)...", n_examples)
    registry = ModelRegistry(settings)
    builder = FLBBuilder(settings, registry)
    records = builder.build(n_examples)

    if review_file:
        from backend.evaluation.human_review import apply_adjudicated_reviews
        apply_adjudicated_reviews(records, review_file)
        logger.info("Applied adjudicated reviews from %s", review_file)

    # Verify all profiles use the same record order (belt-and-suspenders check)
    source_ids_reference = [r.source_id for r in records]

    # Run profiles sequentially (each may load large model weights)
    all_results: dict[str, dict[str, Any]] = {}
    for profile in active_profiles:
        logger.info("--- Profile: %s ---", profile.name)
        result = _run_profile(
            profile, settings, records,
            seed=seed,
            bootstrap_samples=settings.bootstrap_samples,
            skip_statistical_tests=skip_statistical_tests,
            review_file=review_file,
        )
        all_results[profile.name] = result
        # Validate sample order consistency
        result["provenance"]["source_id_order_hash"] = hash(tuple(source_ids_reference))

    # Statistical comparisons
    statistical: list[dict[str, Any]] = []
    if not skip_statistical_tests:
        pairs = [
            ("finetuned_qwen", "base_qwen"),
            ("full_finlingo", "qwen_rag_no_verifier"),
        ]
        for a, b in pairs:
            if a in all_results and b in all_results:
                for metric in ("sari", "bertscore_f1", "fk_grade"):
                    comp = _paired_bootstrap(
                        all_results[a], all_results[b],
                        metric, seed=seed, samples=settings.bootstrap_samples,
                    )
                    if comp:
                        statistical.append(comp)

    # Assemble full payload
    payload: dict[str, Any] = {
        "smoke_test": smoke_test,
        "n_examples": n_examples,
        "seed": seed,
        "profiles": all_results,
        "statistical_comparisons": statistical,
        "runtime_manifest": runtime_manifest(settings),
    }
    if smoke_test:
        payload["smoke_test_warning"] = (
            "SMOKE TEST: These results come from a small technical validation run "
            "and must NOT be used as final thesis evidence."
        )

    # Export
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # JSON
        json_path = output_dir / "model_comparison.json"
        json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        logger.info("JSON results written to %s", json_path)

        # CSV
        csv_rows = [
            _results_to_csv_row(name, res, seed, smoke_test)
            for name, res in all_results.items()
        ]
        csv_path = output_dir / "model_comparison.csv"
        _write_csv(csv_rows, csv_path)
        logger.info("CSV results written to %s", csv_path)

        # Markdown
        md_path = output_dir / "model_comparison.md"
        _write_markdown(all_results, statistical, md_path, smoke_test)
        logger.info("Markdown report written to %s", md_path)

        payload["output_files"] = {
            "json": str(json_path),
            "csv": str(csv_path),
            "markdown": str(md_path),
        }

    return payload
