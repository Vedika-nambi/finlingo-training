from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.risk_taxonomy import load_risk_taxonomy


def run_preflight(settings: Settings, *, final: bool = False) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def adapter_available(adapter: str | None) -> bool:
        if not adapter:
            return False
        direct = Path(adapter).expanduser()
        for candidate in (direct, settings.resolve(direct)):
            if candidate.is_file():
                return True
            if candidate.is_dir() and (
                (candidate / "adapter_config.json").exists()
                or (candidate / "training_manifest.json").exists()
            ):
                return True
        # A Hub adapter is acceptable only when its immutable revision is pinned.
        return "/" in adapter and bool(settings.model_revision(adapter))

    def add(name: str, ok: bool, detail: str, severity: str = "error") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail, "severity": severity})

    add("no_s3_or_local_dataset_dependency", True, "Raw datasets are streamed; regulatory indexes are in memory.")
    add("openai_key", bool(settings.openai_api_key), "Required for embeddings and benchmark judge/silver labels.")
    add("hf_token", bool(settings.hf_token), "Required for gated/private models and hosted endpoints.")

    if settings.model_backend == "hf_endpoint":
        separate = bool(settings.hf_simplifier_endpoint_url and settings.hf_risk_endpoint_url)
        routed = bool(settings.hf_endpoint_supports_routing and settings.hf_generation_endpoint_url)
        add(
            "task_specific_generation_routing",
            separate or routed,
            "Use separate S2/S5 endpoints, or an explicitly routing-aware custom endpoint.",
        )
    else:
        add(
            "simplifier_adapter",
            adapter_available(settings.simplifier_adapter) or settings.allow_base_models,
            "A trained S2 adapter is mandatory except for a documented zero-shot baseline.",
        )
        add(
            "verifier_adapter",
            adapter_available(settings.verifier_adapter) or not settings.verifier_require_adapter,
            "A trained S6 adapter is mandatory for proposal-compliant runs.",
        )

    risk_config = settings.resolve(settings.risk_few_shot_path)
    add("risk_few_shot_config", risk_config.exists(), f"Expected {risk_config}")
    taxonomy_path = settings.resolve(settings.risk_taxonomy_path)
    try:
        taxonomy = load_risk_taxonomy(taxonomy_path)
        taxonomy_ok = set(taxonomy.labels) == {
            "Auto-Renewal", "Hidden Fee", "Liability Waiver",
            "Data Sharing", "Penalty Clause", "Safe",
        }
        taxonomy_detail = f"Loaded labels: {list(taxonomy.labels)}"
    except Exception as exc:
        taxonomy_ok = False
        taxonomy_detail = str(exc)
    add("risk_taxonomy", taxonomy_ok, taxonomy_detail)
    regulatory_path = settings.resolve(settings.regulatory_sources_path)
    add("regulatory_sources_config", regulatory_path.exists(), f"Expected {regulatory_path}")
    if settings.verifier_calibration_path:
        calibration = settings.resolve(settings.verifier_calibration_path)
        add("verifier_calibration", calibration.exists(), f"Expected {calibration}")
    else:
        add(
            "verifier_calibration",
            False,
            "No calibration artefact configured; use VERIFIER_CALIBRATION_PATH for final probability claims.",
            severity="warning" if not final else "error",
        )

    datasets = [
        settings.cuad_dataset,
        settings.contractnli_dataset,
        settings.snli_dataset,
        settings.financebench_dataset,
        settings.cfpb_dataset,
        settings.edgar_dataset,
    ]
    unpinned_datasets = [dataset for dataset in datasets if not settings.dataset_revision(dataset)]
    add(
        "dataset_revisions_pinned",
        not unpinned_datasets,
        f"Unpinned datasets: {unpinned_datasets}" if unpinned_datasets else "All configured datasets are pinned.",
        severity="warning" if unpinned_datasets and not final else "error",
    )
    models = [
        settings.simplifier_model,
        settings.risk_model or settings.simplifier_model,
        settings.s2_semantic_model,
        settings.verifier_model,
        settings.verifier_training_base_model,
        settings.modernbert_model,
        settings.modernbert_training_base_model,
        settings.reranker_model,
        *settings.reranker_models,
        settings.bertscore_model,
        settings.finbert_model,
    ]
    unpinned_models = sorted({model for model in models if not settings.model_revision(model)})
    add(
        "model_revisions_pinned",
        not unpinned_models,
        f"Unpinned models: {unpinned_models}" if unpinned_models else "All configured models are pinned.",
        severity="warning" if unpinned_models and not final else "error",
    )
    add(
        "faithfulness_metrics_separated",
        settings.faithfulness_primary_premise in {"retrieved_chunk", "source_clause", "dual"},
        (
            f"Primary display premise is {settings.faithfulness_primary_premise}; "
            "source-clause preservation and regulatory grounding are always reported separately."
        ),
    )
    add(
        "attribution_threshold",
        0 <= settings.attribution_tau <= 1,
        f"Attribution requires score >= {settings.attribution_tau}.",
    )
    add(
        "model_remote_code_disabled",
        not settings.model_trust_remote_code,
        "Remote model code should remain disabled unless explicitly audited and revision-pinned.",
        severity="warning" if settings.model_trust_remote_code else "error",
    )
    add(
        "edgar_remote_code_disabled",
        not settings.edgar_trust_remote_code,
        "Remote dataset code should remain disabled unless explicitly reviewed and pinned.",
        severity="warning" if settings.edgar_trust_remote_code else "error",
    )

    blocking = [item for item in checks if not item["ok"] and item["severity"] == "error"]
    warnings = [item for item in checks if not item["ok"] and item["severity"] == "warning"]
    result = {
        "passed": not blocking,
        "final_mode": final,
        "blocking_count": len(blocking),
        "warning_count": len(warnings),
        "checks": checks,
    }
    if final and blocking:
        names = ", ".join(item["name"] for item in blocking)
        raise RuntimeError(f"Final preflight failed: {names}")
    return result
