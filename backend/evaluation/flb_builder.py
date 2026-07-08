from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.services.dataset_streams import StreamingDatasetRepository
from backend.app.services.model_registry import ModelRegistry
from backend.app.services.text_utils import normalise_text
from backend.evaluation.metrics import rq1_example_quality
from backend.evaluation.risk_taxonomy import RiskTaxonomy
from backend.training.silver_labels import SilverLabelGenerator

logger = logging.getLogger(__name__)


@dataclass
class FLBRecord:
    record_id: str
    source_id: str
    document_id: str
    original_clause: str
    reference_simplification: str
    risk_label: str
    hypothesis: str
    supported: int
    source_dataset: str
    nli_label: str | None = None
    dataset_split: str = "test"
    ground_truth_chunk_id: str | None = None
    evidence_candidates_json: str | None = None
    provisional_evidence_text: str | None = None
    provisional_evidence_source: str | None = None
    provisional_evidence_url: str | None = None
    # ``supported`` is source-clause entailment. ``evidence_supported`` is the
    # proposal-aligned retrieved-chunk label used for primary RQ3 evaluation.
    evidence_supported: int | None = None
    evidence_label_source: str | None = None
    risk_label_source: str = "gpt_provisional"
    human_risk_label: str | None = None
    human_risk_score: int | None = None
    human_reviewed: bool = False
    alternate_reference: str | None = None
    sari: float | None = None
    bertscore_f1: float | None = None
    fk_grade: float | None = None
    judge_semantic_accuracy: int | None = None
    judge_readability: int | None = None
    judge_rationale: str | None = None
    judge_risk_label: str | None = None
    judge_risk_confidence: int | None = None
    judge_risk_rationale: str | None = None
    generation_model: str | None = None
    quality_filter_passed: bool = False


class FLBBuilder:
    """Construct FLB in RAM from a leakage-safe CUAD test partition.

    Candidate simplifications are independently rewritten twice, filtered by
    SARI/BERTScore/FK, and scored by the configured GPT judge. Raw CUAD and the
    intermediate candidate pool are never persisted.
    """

    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self.settings = settings
        self.repo = StreamingDatasetRepository(settings)
        self.taxonomy = RiskTaxonomy(settings.project_root / "configs" / "risk_taxonomy.yaml")
        self.silver = SilverLabelGenerator(settings, registry)

    def build(self, size: int | None = None) -> list[FLBRecord]:
        # The proposal defines FLB as 500 *unique source clauses*. Each clause
        # is represented by one supported and one controlled unsupported NLI
        # item, so the returned verifier table contains 2 x ``target`` rows.
        source_target = size or self.settings.flb_size
        labels = [*self.taxonomy.labels, "Safe"]
        quotas = _balanced_quotas(labels, source_target)
        pool_quotas = {
            label: max(quota * self.settings.flb_candidate_multiplier, quota)
            for label, quota in quotas.items()
        }
        try:
            candidates = self._candidate_pool(pool_quotas)
        finally:
            self.repo.close()
        if len(candidates) < source_target:
            raise RuntimeError(
                f"Only {len(candidates)} balanced CUAD candidates were available; need at least {source_target}"
            )

        primary_pairs = self.silver.simplification_pairs(iter(candidates), len(candidates), alternate=False)
        alternate_pairs = self.silver.simplification_pairs(iter(candidates), len(candidates), alternate=True)
        primary = {pair.source_id: pair for pair in primary_pairs}
        alternate = {pair.source_id: pair for pair in alternate_pairs}
        aligned = [row for row in candidates if row["source_id"] in primary and row["source_id"] in alternate]
        if not aligned:
            raise RuntimeError("No independently generated FLB simplification pairs passed critical-token validation")

        sources = [row["text"] for row in aligned]
        predictions = [primary[row["source_id"]].target for row in aligned]
        references = [alternate[row["source_id"]].target for row in aligned]
        automatic = rq1_example_quality(
            sources,
            predictions,
            references,
            bertscore_model=self.settings.bertscore_model,
        )
        judge_rows = [
            {"source_id": row["source_id"], "source": row["text"], "candidate": primary[row["source_id"]].target}
            for row in aligned
        ]
        judged = self.silver.assess_simplifications(judge_rows, len(judge_rows))
        risk_judged = self.silver.assess_risk_labels(aligned, len(aligned))

        accepted: list[dict] = []
        accepted_counts = {label: 0 for label in labels}
        for row, metrics in zip(aligned, automatic):
            assessment = judged.get(row["source_id"])
            risk_assessment = risk_judged.get(row["source_id"])
            passed = bool(
                assessment
                and risk_assessment
                and assessment.faithful
                and assessment.semantic_accuracy >= self.settings.flb_judge_min_score
                and assessment.readability >= self.settings.flb_judge_min_score
                and risk_assessment.correct_label == row["risk_label"]
                and risk_assessment.confidence >= self.settings.flb_judge_min_score
                and metrics["sari"] >= self.settings.flb_min_sari
                and metrics["bertscore_f1"] >= self.settings.flb_min_bertscore
                and metrics["fk_grade"] <= self.settings.fk_acceptance_target
            )
            if not passed or accepted_counts[row["risk_label"]] >= quotas[row["risk_label"]]:
                continue
            row = dict(row)
            row.update({
                "reference": primary[row["source_id"]].target,
                "alternate_reference": alternate[row["source_id"]].target,
                "sari": metrics["sari"],
                "bertscore_f1": metrics["bertscore_f1"],
                "fk_grade": metrics["fk_grade"],
                "judge": assessment,
                "risk_judge": risk_assessment,
            })
            accepted.append(row)
            accepted_counts[row["risk_label"]] += 1
            if len(accepted) >= source_target and all(
                accepted_counts[label] >= quotas[label] for label in labels
            ):
                break
        if len(accepted) < source_target:
            raise RuntimeError(
                f"FLB quality/risk filters accepted {len(accepted)}/{source_target} required clauses "
                f"with class counts={accepted_counts}, required={quotas}. "
                "Increase FLB_CANDIDATE_MULTIPLIER or inspect the generated-label quality report; thresholds are not bypassed."
            )

        synthetic = self.silver.synthetic_nli(iter(accepted), len(accepted) * 3)
        negatives: dict[str, dict[str, dict]] = {}
        for item in synthetic:
            if item["label"] in {"neutral", "contradiction"}:
                negatives.setdefault(item["source_id"], {})[item["label"]] = item
        records: list[FLBRecord] = []
        for row_index, row in enumerate(accepted):
            judge = row["judge"]
            risk_judge = row["risk_judge"]
            common = dict(
                source_id=row["source_id"], document_id=row["document_id"], original_clause=row["text"],
                reference_simplification=row["reference"], alternate_reference=row["alternate_reference"],
                risk_label=row["risk_label"], source_dataset=row["dataset"], dataset_split="test",
                sari=row["sari"], bertscore_f1=row["bertscore_f1"], fk_grade=row["fk_grade"],
                judge_semantic_accuracy=judge.semantic_accuracy, judge_readability=judge.readability,
                judge_rationale=judge.rationale, generation_model=self.settings.silver_label_model,
                judge_risk_label=risk_judge.correct_label,
                judge_risk_confidence=risk_judge.confidence,
                judge_risk_rationale=risk_judge.rationale,
                quality_filter_passed=True,
            )
            records.append(FLBRecord(
                record_id=f"{row['source_id']}::supported", hypothesis=row["reference"], supported=1,
                nli_label="entailment", **common
            ))
            negative_options = negatives.get(row["source_id"], {})
            preferred = "neutral" if row_index % 2 == 0 else "contradiction"
            negative = negative_options.get(preferred) or next(iter(negative_options.values()), None)
            if negative is None:
                raise RuntimeError(f"No controlled unsupported NLI item was generated for {row['source_id']}")
            records.append(FLBRecord(
                record_id=f"{row['source_id']}::unsupported", hypothesis=negative["hypothesis"], supported=0,
                nli_label=negative["label"], **common
            ))
        expected_records = source_target * 2
        if len(records) != expected_records:
            raise RuntimeError(
                f"FLB has {len(records)} verifier rows after NLI generation; expected exactly {expected_records} "
                f"from {source_target} unique clauses"
            )
        return records

    def _candidate_pool(self, target_counts: dict[str, int]) -> list[dict]:
        labels = [*self.taxonomy.labels, "Safe"]
        counts = {label: 0 for label in labels}
        candidates: list[dict] = []
        rows = self.repo.stream_partitioned(
            self.settings.cuad_dataset, requested_split="test", config=self.settings.cuad_config,
            key_fields=("title", "document_id", "id"), shuffle=True,
        )
        for row in rows:
            question = str(row.get("question") or "")
            mapped = self.taxonomy.map_question(question)
            answers = (row.get("answers") or {}).get("text", [])
            label = None
            text = None
            if mapped and answers and counts[mapped] < target_counts[mapped]:
                label, text = mapped, normalise_text(str(answers[0]))
            elif mapped is None and answers and counts["Safe"] < target_counts["Safe"]:
                # Answer spans from categories outside the five mapped risks
                # are only provisional Safe candidates. The independent risk
                # judge below must explicitly confirm that none of the five
                # target risks is materially present.
                label = "Safe"
                text = normalise_text(str(answers[0]))
            if not label or not text or len(text.split()) < 8:
                continue
            source_id = str(row.get("id") or f"cuad-{len(candidates)}")
            candidates.append({
                "source_id": source_id,
                "document_id": str(row.get("title") or source_id),
                "text": text,
                "question": question,
                "risk_label": label,
                "dataset": self.settings.cuad_dataset,
                "split": "test",
            })
            counts[label] += 1
            if all(counts[name] >= target_counts[name] for name in labels):
                break
        logger.info("FLB candidate pool=%d class_counts=%s", len(candidates), counts)
        return candidates

    @staticmethod
    def export(records: list[FLBRecord], path: Path) -> None:
        """Explicit release export only; normal evaluation does not read from it."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(asdict(record), ensure_ascii=False) for record in records), encoding="utf-8")

    @staticmethod
    def export_review_template(records: list[FLBRecord], path: Path, sample_size: int, seed: int = 42) -> None:
        import random
        rng = random.Random(seed)
        sample = rng.sample(records, min(sample_size, len(records)))
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "record_id", "risk_label", "original_clause", "hypothesis", "system_supported",
            "system_source_supported", "system_evidence_supported",
            "nli_label", "reviewer_1_risk_label", "reviewer_2_risk_label", "adjudicated_risk_label",
            "reviewer_1_risk_score", "reviewer_2_risk_score", "adjudicated_risk_score",
            "reviewer_1_source_supported", "reviewer_2_source_supported", "adjudicated_source_supported",
            "reviewer_1_evidence_supported", "reviewer_2_evidence_supported", "adjudicated_evidence_supported",
            "ground_truth_chunk_id", "provisional_evidence_source", "provisional_evidence_url",
            "provisional_evidence_text", "evidence_candidates_json",
            "reviewer_1_chunk_id", "reviewer_2_chunk_id", "adjudicated_chunk_id",
            "review_notes",
        ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in sample:
                writer.writerow({
                    "record_id": record.record_id, "risk_label": record.risk_label,
                    "original_clause": record.original_clause, "hypothesis": record.hypothesis,
                    "system_supported": record.supported,
                    "system_source_supported": record.supported,
                    "system_evidence_supported": record.evidence_supported if record.evidence_supported is not None else "",
                    "nli_label": record.nli_label or "",
                    "ground_truth_chunk_id": record.ground_truth_chunk_id or "",
                    "provisional_evidence_source": record.provisional_evidence_source or "",
                    "provisional_evidence_url": record.provisional_evidence_url or "",
                    "provisional_evidence_text": record.provisional_evidence_text or "",
                    "evidence_candidates_json": record.evidence_candidates_json or "",
                })


def _balanced_quotas(labels: list[str], total: int) -> dict[str, int]:
    if total < len(labels):
        raise ValueError(f"FLB size must be at least {len(labels)} to represent every risk class")
    base, remainder = divmod(total, len(labels))
    return {
        label: base + (1 if index < remainder else 0)
        for index, label in enumerate(labels)
    }
