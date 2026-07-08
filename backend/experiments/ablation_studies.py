from __future__ import annotations
import json
from dataclasses import asdict
from pathlib import Path
from backend.app.core.config import Settings
from backend.app.pipeline import FinLingoPipeline
from backend.app.services.model_registry import ModelRegistry
from backend.evaluation.evaluator import evaluate_records
from backend.evaluation.flb_builder import FLBBuilder, FLBRecord
from backend.evaluation.metrics import paired_bootstrap_difference, rq1_metrics
from backend.experiments.baselines import (
    finbert_domain_baseline,
    gpt_zero_shot_baseline,
    ragas_style_paragraph_baseline,
    rule_based_baseline,
    selfcheckgpt_nli_baseline,
)


def run_ablations(
    settings: Settings,
    max_examples: int | None = None,
    output_path: Path | None = None,
    *,
    records: list[FLBRecord] | None = None,
) -> dict:
    records = records or FLBBuilder(settings, ModelRegistry(settings)).build(max_examples or settings.flb_size)
    results = {"full": evaluate_records(settings, records),
               "no_s6": evaluate_records(settings, records, use_verifier=False, adjudicate_evidence=False),
               "no_s4_reranking": evaluate_records(settings, records, use_reranker=False, adjudicate_evidence=False),
               "bm25": evaluate_records(settings, records, retrieval_method="bm25", adjudicate_evidence=False)}
    zero = settings.model_copy(update={
        "simplifier_adapter": None,
        "risk_adapter": None,
        "verifier_adapter": None,
        "allow_base_models": True,
        "verifier_require_adapter": False,
    })
    results["zero_shot"] = evaluate_records(zero, records, adjudicate_evidence=False)
    pipeline = FinLingoPipeline(settings); unique = {r.source_id:r for r in records}
    sources=[]; pred=[]; refs=[]
    for r in unique.values():
        simplification = pipeline.stage2.simplify(r.original_clause)
        sources.append(r.original_clause)
        pred.append(simplification.text)
        refs.append(r.reference_simplification)
    results["simplification_only"] = {"rq1": asdict(rq1_metrics(
        sources,
        pred,
        refs,
        bertscore_model=settings.bertscore_model,
    ))}
    baseline_registry = ModelRegistry(settings)
    baselines = {
        "rule_based": rule_based_baseline(records),
        "gpt4_zero_shot": gpt_zero_shot_baseline(settings, baseline_registry, records),
        "plain_rag": results["no_s6"],
        "finbert": finbert_domain_baseline(settings, records),
        "ragas_style": ragas_style_paragraph_baseline(settings, baseline_registry, records),
        "selfcheckgpt_style": selfcheckgpt_nli_baseline(settings, baseline_registry, records),
    }
    significance = {}
    full_items = results["full"].get("paired_items", {})
    for name in ("no_s4_reranking", "bm25", "zero_shot"):
        other_items = results[name].get("paired_items", {})
        significance[name] = {
            "risk_accuracy_difference": paired_bootstrap_difference(
                full_items.get("risk_correct", []),
                other_items.get("risk_correct", []),
                seed=settings.random_seed,
                samples=settings.bootstrap_samples,
            ),
            "evidence_accuracy_difference": paired_bootstrap_difference(
                full_items.get("evidence_classification_correct", []),
                other_items.get("evidence_classification_correct", []),
                seed=settings.random_seed,
                samples=settings.bootstrap_samples,
            ),
        }
    payload = {
        "shared_benchmark_size": len(records),
        "experiments": results,
        "baselines": baselines,
        "paired_significance": significance,
        "definitions": {
            "no_s6": "verifier omitted",
            "no_s4_reranking": "FAISS without cross-encoder",
            "zero_shot": "no FinLingo task adapters; general pretrained checkpoints are identified explicitly",
            "simplification_only": "S1-S2 only",
            "bm25": "BM25 replaces FAISS; downstream unchanged",
        },
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True); output_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload
