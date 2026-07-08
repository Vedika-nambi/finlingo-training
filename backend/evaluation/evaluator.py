from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

from pydantic import BaseModel, Field

from backend.app.core.config import Settings
from backend.app.core.provenance import runtime_manifest
from backend.app.pipeline import FinLingoPipeline
from backend.app.services.model_registry import ModelRegistry
from backend.evaluation.flb_builder import FLBBuilder, FLBRecord
from backend.evaluation.metrics import (
    attribution_accuracy,
    binary_faithfulness_metrics,
    bootstrap_ci,
    confidence_calibration,
    multiclass_metrics,
    ordinal_score_metrics,
    retrieval_metrics,
    rq1_metrics,
)

logger = logging.getLogger(__name__)
RISK_LABELS = ["Auto-Renewal", "Hidden Fee", "Liability Waiver", "Data Sharing", "Penalty Clause", "Safe"]


class EvidenceDecision(BaseModel):
    chunk_id: str | None = None
    supported: bool
    confidence: float = Field(ge=0, le=1)
    rationale: str


def _provisional_evidence(
    settings: Settings,
    registry: ModelRegistry,
    record: FLBRecord,
    chunks,
) -> EvidenceDecision:
    """LLM-adjudicated provisional evidence, never final human ground truth."""
    if not chunks:
        return EvidenceDecision(
            chunk_id=None,
            supported=False,
            confidence=1.0,
            rationale="No regulatory candidates were retrieved.",
        )
    allowed = {chunk.chunk_id for chunk in chunks}
    evidence = "\n\n".join(
        f"[{chunk.chunk_id}] {chunk.source} {chunk.section or ''}\n{chunk.text}" for chunk in chunks
    )
    response = registry.openai().responses.create(
        model=settings.judge_model,
        instructions=(
            "Select the single regulatory chunk that fully entails or directly supports the hypothesis sentence. "
            "Topical similarity alone is insufficient. Return JSON only. If no chunk supports the sentence, set "
            "supported=false and chunk_id=null."
        ),
        input=(
            'Return {"chunk_id":"id or null","supported":true,"confidence":0.0,"rationale":"..."}.\n'
            f"RISK LABEL (context only): {record.risk_label}\n"
            f"SOURCE CLAUSE:\n{record.original_clause}\n\n"
            f"HYPOTHESIS SENTENCE:\n{record.hypothesis}\n\nCANDIDATES:\n{evidence}"
        ),
    )
    decision = EvidenceDecision.model_validate_json(response.output_text)
    if decision.chunk_id not in allowed:
        decision.chunk_id = None
        decision.supported = False
    if not decision.supported:
        decision.chunk_id = None
    return decision


def validate_final_evaluation_records(settings: Settings, records: list[FLBRecord]) -> dict:
    reviewed = sum(record.human_reviewed for record in records)
    fraction = reviewed / len(records) if records else 0.0
    missing_evidence_labels = sum(record.evidence_supported is None for record in records)
    provisional = sum(
        record.evidence_label_source != "human_adjudicated"
        or record.risk_label_source != "human_adjudicated"
        for record in records
    )
    status = {
        "records": len(records),
        "human_reviewed": reviewed,
        "human_review_fraction": fraction,
        "missing_evidence_labels": missing_evidence_labels,
        "non_human_or_provisional": provisional,
        "human_risk_labels": sum(record.risk_label_source == "human_adjudicated" for record in records),
        "human_risk_scores": sum(record.human_risk_score is not None for record in records),
    }
    if settings.final_evaluation_require_all_human_review:
        if fraction < settings.final_evaluation_min_review_fraction:
            raise RuntimeError(
                "Final evaluation requires human adjudication for at least "
                f"{settings.final_evaluation_min_review_fraction:.0%} of FLB rows; found {fraction:.1%}."
            )
        if missing_evidence_labels:
            raise RuntimeError(f"Final evaluation has {missing_evidence_labels} rows without evidence-support labels")
        if not settings.final_evaluation_allow_provisional_evidence and provisional:
            raise RuntimeError(f"Final evaluation has {provisional} non-human/provisional evidence labels")
        if settings.final_evaluation_require_risk_scores:
            missing_scores = sum(record.human_risk_score is None for record in records)
            if missing_scores:
                raise RuntimeError(f"Final evaluation has {missing_scores} rows without adjudicated risk scores")
    return status


def evaluate_records(
    settings: Settings,
    records: list[FLBRecord],
    *,
    retrieval_method: str = "faiss",
    use_reranker: bool = True,
    use_verifier: bool = True,
    adjudicate_evidence: bool = True,
    final_evaluation: bool = False,
) -> dict:
    if final_evaluation:
        final_status = validate_final_evaluation_records(settings, records)
    else:
        final_status = None

    pipeline = FinLingoPipeline(settings)
    sources: list[str] = []
    predictions: list[str] = []
    references: list[str] = []
    y_true: list[str] = []
    y_pred: list[str] = []
    risk_confidences: list[float] = []
    human_risk_scores: list[int] = []
    predicted_risk_scores: list[int] = []
    evidence_labels: list[int] = []
    evidence_scores: list[float] = []
    source_labels: list[int] = []
    source_scores: list[float] = []
    attribution_pred: list[str | None] = []
    attribution_gold: list[str | None] = []
    latencies: list[float] = []
    generated_output_scores: list[float] = []
    generated_output_unsupported: list[int] = []
    risk_item_scores: list[float] = []
    evidence_item_scores: list[float] = []
    unique_cache: dict[str, dict] = {}

    for index, record in enumerate(records, 1):
        key = record.source_id
        if key not in unique_cache:
            simplification = pipeline.stage2.simplify(record.original_clause)
            simplified = simplification.text
            query = pipeline.stage3.build_query(record.original_clause, simplified)
            retrieved = pipeline.stage3.retrieve(
                simplified,
                retrieval_method,
                original_clause=record.original_clause,
            )
            evidence = (
                pipeline.stage4.rerank(query, retrieved)
                if use_reranker
                else retrieved[: settings.top_j_reranked]
            )
            risk = pipeline.stage5.classify(record.original_clause, evidence)
            if use_verifier:
                generated = pipeline.stage6.verify(record.original_clause, simplified, evidence)
                generated_output_scores.extend(
                    item.faithfulness_score for item in generated if item.faithfulness_score is not None
                )
                generated_output_unsupported.extend(int(item.unsupported) for item in generated)
            unique_cache[key] = {
                "simplification": simplification,
                "retrieved": retrieved,
                "evidence": evidence,
                "risk": risk,
                "query": query,
            }
            sources.append(record.original_clause)
            predictions.append(simplified)
            references.append(record.reference_simplification)
            y_true.append(record.risk_label)
            y_pred.append(risk.risk_label)
            risk_confidences.append(risk.confidence)
            risk_item_scores.append(float(record.risk_label == risk.risk_label))
            if record.human_risk_score is not None:
                human_risk_scores.append(record.human_risk_score)
                predicted_risk_scores.append(risk.risk_score)

        cached = unique_cache[key]
        evidence = cached["evidence"]
        retrieved = cached["retrieved"]

        if adjudicate_evidence and record.evidence_supported is None:
            broad = {chunk.chunk_id: chunk for chunk in retrieved}
            try:
                for chunk in pipeline.stage3.retrieve(
                    cached["simplification"].text,
                    "bm25",
                    original_clause=record.original_clause,
                ):
                    broad.setdefault(chunk.chunk_id, chunk)
                candidate_chunks = list(broad.values())
                record.evidence_candidates_json = json.dumps([
                    {
                        "chunk_id": chunk.chunk_id,
                        "source": chunk.source,
                        "section": chunk.section,
                        "source_url": chunk.source_url,
                        "text": chunk.text,
                    }
                    for chunk in candidate_chunks
                ], ensure_ascii=False)
                decision = _provisional_evidence(settings, pipeline.registry, record, candidate_chunks)
                record.evidence_supported = int(decision.supported)
                record.ground_truth_chunk_id = decision.chunk_id
                if decision.chunk_id:
                    selected = next((chunk for chunk in candidate_chunks if chunk.chunk_id == decision.chunk_id), None)
                    if selected is not None:
                        record.provisional_evidence_text = selected.text
                        record.provisional_evidence_source = selected.source
                        record.provisional_evidence_url = selected.source_url
                record.evidence_label_source = "gpt_provisional"
            except Exception as exc:
                logger.warning("Evidence adjudication failed for %s: %s", record.record_id, exc)

        if use_verifier:
            started = time.perf_counter()
            source_nli = pipeline.stage6.nli.score_pairs(
                [(record.original_clause, record.hypothesis)],
                settings.verifier_batch_size,
                settings.verifier_max_length,
            )[0]
            best_id: str | None = None
            best_score = 0.0
            if evidence:
                reg_scores = pipeline.stage6.nli.score_pairs(
                    [(chunk.text, record.hypothesis) for chunk in evidence],
                    settings.verifier_batch_size,
                    settings.verifier_max_length,
                )
                best_index = max(range(len(reg_scores)), key=lambda item: reg_scores[item].entailment)
                best_score = reg_scores[best_index].entailment
                if best_score >= settings.attribution_tau:
                    best_id = evidence[best_index].chunk_id
            latencies.append((time.perf_counter() - started) * 1000)
            source_labels.append(record.supported)
            source_scores.append(source_nli.entailment)
            if record.evidence_supported is not None:
                evidence_labels.append(record.evidence_supported)
                evidence_scores.append(best_score)
                evidence_item_scores.append(
                    float((best_score >= settings.faithfulness_tau) == bool(record.evidence_supported))
                )
                attribution_pred.append(best_id if record.evidence_supported else None)
                attribution_gold.append(record.ground_truth_chunk_id if record.evidence_supported else None)

        if index % 25 == 0:
            logger.info("Evaluated %d/%d FLB rows", index, len(records))

    # Retrieval quality is defined only for evidence-positive rows with an
    # adjudicated gold chunk. Pair members remain grouped by source_id.
    pre_rankings: list[list[str]] = []
    post_rankings: list[list[str]] = []
    retrieval_gold: list[str | None] = []
    for record in records:
        if record.evidence_supported == 1 and record.ground_truth_chunk_id:
            cached = unique_cache[record.source_id]
            pre_rankings.append([chunk.chunk_id for chunk in cached["retrieved"]])
            post_rankings.append([chunk.chunk_id for chunk in cached["evidence"]])
            retrieval_gold.append(record.ground_truth_chunk_id)

    evidence_sources = {record.evidence_label_source or "unlabelled" for record in records}
    results = {
        "rq1": asdict(
            rq1_metrics(
                sources,
                predictions,
                references,
                bertscore_model=settings.bertscore_model,
            )
        )
        if sources
        else {},
        "rq2": multiclass_metrics(y_true, y_pred, RISK_LABELS) if y_true else {},
        "risk_confidence_calibration": confidence_calibration(y_true, y_pred, risk_confidences),
        "risk_score_validation": ordinal_score_metrics(human_risk_scores, predicted_risk_scores),
        "retrieval": {
            "before_reranking": retrieval_metrics(
                pre_rankings, retrieval_gold, settings.top_k_retrieval
            ),
            "after_reranking": retrieval_metrics(
                post_rankings, retrieval_gold, settings.top_j_reranked
            ),
        },
        "paired_items": {
            "risk_correct": risk_item_scores,
            "evidence_classification_correct": evidence_item_scores,
        },
        "configuration": {
            "retrieval_method": retrieval_method,
            "retrieval_query_mode": settings.retrieval_query_mode,
            "use_reranker": use_reranker,
            "use_verifier": use_verifier,
            "tau": settings.faithfulness_tau,
            "attribution_tau": settings.attribution_tau,
            "primary_premise": settings.faithfulness_primary_premise,
            "n_records": len(records),
            "n_unique_clauses": len({record.source_id for record in records}),
            "human_reviewed_records": sum(record.human_reviewed for record in records),
            "dataset_revisions": settings.dataset_revisions,
            "model_revisions": settings.model_revisions,
            "evidence_label_sources": sorted(evidence_sources),
            "final_evaluation": final_evaluation,
            "final_validation": final_status,
        },
    }

    if use_verifier and evidence_scores:
        primary = binary_faithfulness_metrics(
            evidence_labels, evidence_scores, settings.faithfulness_tau
        )
        source_secondary = binary_faithfulness_metrics(
            source_labels, source_scores, settings.faithfulness_tau
        )
        results["rq3"] = {
            "primary_definition": "P(entailment | generated sentence, retrieved regulatory chunk)",
            "primary_tau": asdict(primary),
            "tau_sweep": {
                str(tau): asdict(binary_faithfulness_metrics(evidence_labels, evidence_scores, tau))
                for tau in settings.tau_values
            },
            "source_clause_preservation_secondary": asdict(source_secondary),
            "attribution": attribution_accuracy(attribution_pred, attribution_gold),
            "generated_output": {
                "mean_primary_faithfulness": (
                    sum(generated_output_scores) / len(generated_output_scores)
                    if generated_output_scores
                    else None
                ),
                "unsupported_flag_rate": (
                    sum(generated_output_unsupported) / len(generated_output_unsupported)
                    if generated_output_unsupported
                    else None
                ),
                "sentence_count": len(generated_output_scores),
                "definition": (
                    "Operational fraction of generated sentences below tau. This is not labelled as a true "
                    "hallucination rate without independent human ground truth."
                ),
            },
            "validated_missed_unsupported_rate": primary.missed_unsupported_rate,
            "mean_latency_ms": sum(latencies) / len(latencies) if latencies else None,
            "entailment_score_ci": bootstrap_ci(
                evidence_scores, settings.random_seed, settings.bootstrap_samples
            ),
        }

    rq1 = results.get("rq1", {})
    rq2 = results.get("rq2", {})
    rq3 = results.get("rq3", {})
    primary = rq3.get("primary_tau", {}) if isinstance(rq3, dict) else {}
    attribution = rq3.get("attribution", {}) if isinstance(rq3, dict) else {}
    results["target_checks"] = {
        "sari_gt_40": _target(rq1.get("sari"), 40.0, "gt"),
        "bertscore_f1_gt_0_88": _target(rq1.get("bertscore_f1"), 0.88, "gt"),
        "mean_fk_grade_le_9": _target(
            rq1.get("mean_fk_grade"), settings.fk_acceptance_target, "le"
        ),
        "risk_macro_f1_gt_target": _target(
            rq2.get("macro_f1"), settings.target_risk_macro_f1, "gt"
        ),
        "faithfulness_precision_gt_target": _target(
            primary.get("precision"), settings.target_faithfulness_precision, "gt"
        ),
        "faithfulness_recall_gt_target": _target(
            primary.get("recall"), settings.target_faithfulness_recall, "gt"
        ),
        "attribution_accuracy_gt_target": _target(
            attribution.get("accuracy"), settings.target_attribution_accuracy, "gt"
        ),
        "validated_missed_unsupported_rate_lt_target": _target(
            rq3.get("validated_missed_unsupported_rate") if isinstance(rq3, dict) else None,
            settings.target_hallucination_rate,
            "lt",
        ),
    }
    results["runtime_manifest"] = runtime_manifest(settings)
    return results


def _target(value: float | None, threshold: float, operator: str) -> dict:
    if value is None:
        return {"value": None, "threshold": threshold, "operator": operator, "passed": None}
    comparisons = {
        "gt": value > threshold,
        "lt": value < threshold,
        "le": value <= threshold,
        "ge": value >= threshold,
    }
    return {"value": value, "threshold": threshold, "operator": operator, "passed": comparisons[operator]}


def evaluate_finlingo(
    settings: Settings,
    *,
    max_examples: int | None = None,
    output_path: Path | None = None,
    export_flb_path: Path | None = None,
    review_template_path: Path | None = None,
    review_file_path: Path | None = None,
    review_all: bool = False,
    final_evaluation: bool = False,
) -> dict:
    registry = ModelRegistry(settings)
    builder = FLBBuilder(settings, registry)
    records = builder.build(max_examples or settings.flb_size)
    review_status = None
    if review_file_path is not None:
        from backend.evaluation.human_review import apply_adjudicated_reviews

        review_status = apply_adjudicated_reviews(records, review_file_path)
    if final_evaluation:
        validate_final_evaluation_records(settings, records)
    result = evaluate_records(
        settings,
        records,
        adjudicate_evidence=not final_evaluation,
        final_evaluation=final_evaluation,
    )
    result["human_review"] = {
        "review_file": str(review_file_path) if review_file_path else None,
        "status": review_status,
        "human_reviewed_records": sum(record.human_reviewed for record in records),
        "provisional_records": sum(record.evidence_label_source != "human_adjudicated" for record in records),
    }
    if export_flb_path:
        builder.export(records, export_flb_path)
    if review_template_path:
        builder.export_review_template(
            records,
            review_template_path,
            len(records) if review_all else settings.flb_human_review_size,
            settings.random_seed,
        )
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
