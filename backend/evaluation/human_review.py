from __future__ import annotations

import csv
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

from backend.evaluation.flb_builder import FLBRecord


def _binary(row: dict[str, str], *names: str) -> int | None:
    for name in names:
        value = str(row.get(name) or "").strip()
        if value in {"0", "1"}:
            return int(value)
    return None


def load_adjudicated_reviews(path: Path) -> dict[str, dict[str, object]]:
    """Load completed dual-grounding adjudications.

    New templates distinguish source-clause support from retrieved-evidence
    support. The legacy ``adjudicated_supported`` column is accepted and mapped
    to both labels so previously completed review files remain usable.
    """
    output: dict[str, dict[str, object]] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            record_id = str(row.get("record_id") or "").strip()
            source_supported = _binary(row, "adjudicated_source_supported", "adjudicated_supported")
            evidence_supported = _binary(row, "adjudicated_evidence_supported", "adjudicated_supported")
            if not record_id or source_supported is None or evidence_supported is None:
                continue
            risk_label = str(row.get("adjudicated_risk_label") or "").strip() or None
            risk_score_raw = str(row.get("adjudicated_risk_score") or "").strip()
            risk_score = int(risk_score_raw) if risk_score_raw.isdigit() and 1 <= int(risk_score_raw) <= 5 else None
            allowed_risks = {"Auto-Renewal", "Hidden Fee", "Liability Waiver", "Data Sharing", "Penalty Clause", "Safe"}
            if risk_label is not None and risk_label not in allowed_risks:
                continue
            chunk_id = str(row.get("adjudicated_chunk_id") or "").strip() or None
            if evidence_supported == 1 and not chunk_id:
                # A positive evidence label without a gold chunk cannot support
                # attribution accuracy and is therefore incomplete.
                continue
            if evidence_supported == 0:
                chunk_id = None
            output[record_id] = {
                "source_supported": source_supported,
                "evidence_supported": evidence_supported,
                "chunk_id": chunk_id,
                "risk_label": risk_label,
                "risk_score": risk_score,
            }
    return output


def apply_adjudicated_reviews(records: list[FLBRecord], path: Path) -> dict[str, int]:
    """Replace provisional FLB labels with reviewer-adjudicated labels in RAM."""
    reviews = load_adjudicated_reviews(path)
    applied = 0
    for record in records:
        review = reviews.get(record.record_id)
        if review is None:
            continue
        record.supported = int(review["source_supported"])
        record.evidence_supported = int(review["evidence_supported"])
        record.ground_truth_chunk_id = str(review["chunk_id"]) if review["chunk_id"] else None
        record.evidence_label_source = "human_adjudicated"
        if review.get("risk_label"):
            record.risk_label = str(review["risk_label"])
            record.human_risk_label = str(review["risk_label"])
            record.risk_label_source = "human_adjudicated"
        if review.get("risk_score") is not None:
            record.human_risk_score = int(review["risk_score"])
        record.human_reviewed = True
        applied += 1
    return {"available": len(reviews), "applied": applied, "unmatched": len(reviews) - applied}


def score_review_file(path: Path) -> dict:
    source_r1: list[int] = []
    source_r2: list[int] = []
    evidence_r1: list[int] = []
    evidence_r2: list[int] = []
    risk_r1: list[str] = []
    risk_r2: list[str] = []
    risk_score_r1: list[int] = []
    risk_score_r2: list[int] = []
    adjudicated = 0
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            s1 = _binary(row, "reviewer_1_source_supported", "reviewer_1_supported")
            s2 = _binary(row, "reviewer_2_source_supported", "reviewer_2_supported")
            e1 = _binary(row, "reviewer_1_evidence_supported", "reviewer_1_supported")
            e2 = _binary(row, "reviewer_2_evidence_supported", "reviewer_2_supported")
            r1_label = str(row.get("reviewer_1_risk_label") or "").strip()
            r2_label = str(row.get("reviewer_2_risk_label") or "").strip()
            if r1_label and r2_label:
                risk_r1.append(r1_label)
                risk_r2.append(r2_label)
            r1_score = str(row.get("reviewer_1_risk_score") or "").strip()
            r2_score = str(row.get("reviewer_2_risk_score") or "").strip()
            if r1_score.isdigit() and r2_score.isdigit() and 1 <= int(r1_score) <= 5 and 1 <= int(r2_score) <= 5:
                risk_score_r1.append(int(r1_score))
                risk_score_r2.append(int(r2_score))
            if s1 is not None and s2 is not None:
                source_r1.append(s1)
                source_r2.append(s2)
            if e1 is not None and e2 is not None:
                evidence_r1.append(e1)
                evidence_r2.append(e2)
            if (
                _binary(row, "adjudicated_source_supported", "adjudicated_supported") is not None
                and _binary(row, "adjudicated_evidence_supported", "adjudicated_supported") is not None
            ):
                adjudicated += 1
    return {
        "source_double_reviewed": len(source_r1),
        "source_cohen_kappa": float(cohen_kappa_score(source_r1, source_r2)) if source_r1 else None,
        "evidence_double_reviewed": len(evidence_r1),
        "evidence_cohen_kappa": float(cohen_kappa_score(evidence_r1, evidence_r2)) if evidence_r1 else None,
        "risk_double_reviewed": len(risk_r1),
        "risk_cohen_kappa": float(cohen_kappa_score(risk_r1, risk_r2)) if risk_r1 else None,
        "risk_score_double_reviewed": len(risk_score_r1),
        "risk_score_quadratic_kappa": (
            float(cohen_kappa_score(risk_score_r1, risk_score_r2, weights="quadratic"))
            if risk_score_r1 else None
        ),
        "adjudicated": adjudicated,
        "complete": bool(source_r1 and evidence_r1 and adjudicated >= max(len(source_r1), len(evidence_r1))),
    }
