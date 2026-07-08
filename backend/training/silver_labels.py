from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Iterable, Literal, TypeVar

from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from backend.app.core.config import Settings
from backend.app.services.model_registry import ModelRegistry
from backend.app.services.text_utils import flesch_kincaid_grade, normalise_text

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class SimplificationItem(BaseModel):
    id: str
    simplified: str


class SimplificationBatch(BaseModel):
    items: list[SimplificationItem]


class SyntheticNLIItem(BaseModel):
    source_id: str
    hypothesis: str
    label: str = Field(pattern="^(entailment|neutral|contradiction)$")


class SyntheticNLIBatch(BaseModel):
    items: list[SyntheticNLIItem]


class SimplificationQualityItem(BaseModel):
    id: str
    semantic_accuracy: int = Field(ge=1, le=5)
    readability: int = Field(ge=1, le=5)
    faithful: bool
    rationale: str


class SimplificationQualityBatch(BaseModel):
    items: list[SimplificationQualityItem]


RiskClass = Literal[
    "Auto-Renewal",
    "Hidden Fee",
    "Liability Waiver",
    "Data Sharing",
    "Penalty Clause",
    "Safe",
]


class RiskLabelReviewItem(BaseModel):
    id: str
    correct_label: RiskClass
    confidence: int = Field(ge=1, le=5)
    rationale: str


class RiskLabelReviewBatch(BaseModel):
    items: list[RiskLabelReviewItem]


@dataclass
class SimplificationPair:
    source_id: str
    document_id: str
    source: str
    target: str
    source_dataset: str
    fk_grade: float
    quality_weight: float = 1.0
    sari_score: float | None = None
    semantic_entailment: float | None = None


class SilverLabelGenerator:
    """Generate silver references through Groq's OpenAI-compatible Responses API.

    Generated labels are kept only in RAM. The API key is read from the
    GROQ_API_KEY environment variable (for example, from Kaggle Secrets).
    """

    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        del registry  # The Groq client is created directly; Azure/OpenAI registry is not used.
        self.settings = settings

        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is missing. Add it to Kaggle Secrets and load it "
                "into os.environ before running training."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=os.getenv(
                "GROQ_BASE_URL",
                "https://api.groq.com/openai/v1",
            ).strip().rstrip("/"),
        )
        self.silver_model = os.getenv(
            "GROQ_MODEL",
            "llama-3.3-70b-versatile",
        ).strip()
        self.judge_model = os.getenv(
            "GROQ_JUDGE_MODEL",
            self.silver_model,
        ).strip()

    def simplification_pairs(self, rows: Iterable[dict[str, str]], limit: int, *, alternate: bool = False) -> list[SimplificationPair]:
        output, batch = [], []
        for row in rows:
            batch.append(row)
            if len(batch) >= self.settings.silver_label_batch_size:
                output.extend(self._simplify_batch(batch, alternate=alternate)); batch = []
                logger.info("Generated %d/%d silver pairs", len(output), limit)
                if len(output) >= limit:
                    return output[:limit]
        if batch and len(output) < limit:
            output.extend(self._simplify_batch(batch, alternate=alternate))
        return output[:limit]

    def synthetic_nli(self, rows: Iterable[dict[str, str]], limit: int) -> list[dict[str, str]]:
        output, batch = [], []
        for row in rows:
            batch.append(row)
            if len(batch) >= self.settings.synthetic_nli_batch_size:
                output.extend(self._nli_batch(batch)); batch = []
                if len(output) >= limit:
                    return output[:limit]
        if batch and len(output) < limit:
            output.extend(self._nli_batch(batch))
        return output[:limit]

    def assess_simplifications(self, rows: Iterable[dict[str, str]], limit: int) -> dict[str, SimplificationQualityItem]:
        output: dict[str, SimplificationQualityItem] = {}
        batch: list[dict[str, str]] = []
        for row in rows:
            batch.append(row)
            if len(batch) >= self.settings.silver_label_batch_size:
                for item in self._quality_batch(batch):
                    output[item.id] = item
                batch = []
                if len(output) >= limit:
                    break
        if batch and len(output) < limit:
            for item in self._quality_batch(batch):
                output[item.id] = item
        return output

    def assess_risk_labels(self, rows: Iterable[dict[str, str]], limit: int) -> dict[str, RiskLabelReviewItem]:
        """Independently validate FLB's provisional six-class CUAD mapping.

        In particular, an answered CUAD category outside the five mapped risk
        groups is only a *candidate* Safe clause. It is accepted as Safe only
        when this independent judge finds none of the five target risks.
        """
        output: dict[str, RiskLabelReviewItem] = {}
        batch: list[dict[str, str]] = []
        for row in rows:
            batch.append(row)
            if len(batch) >= self.settings.silver_label_batch_size:
                for item in self._risk_batch(batch):
                    output[item.id] = item
                batch = []
                if len(output) >= limit:
                    break
        if batch and len(output) < limit:
            for item in self._risk_batch(batch):
                output[item.id] = item
        return output

    def _validated_response(self, schema: type[T], *, model: str, instructions: str, input_text: str) -> T:
        last_error: Exception | None = None
        for attempt in range(1, self.settings.openai_max_retries + 1):
            response = self.client.responses.create(model=model, instructions=instructions, input=input_text)
            try:
                return schema.model_validate(json.loads(response.output_text))
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                logger.warning("Invalid structured response attempt %d/%d: %s", attempt, self.settings.openai_max_retries, exc)
        raise RuntimeError(f"Invalid structured response after retries: {last_error}")

    def _simplify_batch(self, batch, *, alternate: bool):
        payload = [{"id": row["source_id"], "clause": row["text"]} for row in batch]
        variation = (
            "Use a different sentence structure from a literal rewrite while preserving every legal fact. "
            if alternate else
            "Prefer direct consumer wording and short sentences. "
        )
        parsed = self._validated_response(
            SimplificationBatch,
            model=self.silver_model,
            instructions=(
                "Create faithful plain-English legal/financial references. " + variation +
                "Preserve all numbers, dates, conditions, exceptions, parties, obligations and negations. Return JSON only."
            ),
            input_text=(
                'Return exactly {"items":[{"id":"...","simplified":"..."}]}. '
                "Target Flesch-Kincaid grade 8 or lower.\n\n" + json.dumps(payload, ensure_ascii=False)
            ),
        )
        by_id = {item.id: normalise_text(item.simplified) for item in parsed.items}
        output = []
        for row in batch:
            target = by_id.get(row["source_id"], "")
            if not target or not _critical_tokens_preserved(row["text"], target):
                logger.warning("Rejected silver label %s because critical numbers/negations changed", row["source_id"])
                continue
            grade = flesch_kincaid_grade(target)
            output.append(SimplificationPair(
                row["source_id"], row.get("document_id", row["source_id"]), row["text"], target,
                row.get("dataset", "unknown"), grade,
            ))
        return output

    def _quality_batch(self, batch: list[dict[str, str]]) -> list[SimplificationQualityItem]:
        payload = [
            {"id": row["source_id"], "source": row["source"], "candidate": row["candidate"]}
            for row in batch
        ]
        parsed = self._validated_response(
            SimplificationQualityBatch,
            model=self.judge_model,
            instructions=(
                "Act as a strict legal-financial simplification reviewer. Check every amount, date, party, obligation, "
                "condition, exception and negation. Semantic accuracy 5 means no material change or omission. "
                "Readability 5 means clear consumer language. Return JSON only."
            ),
            input_text=(
                'Return exactly {"items":[{"id":"...","semantic_accuracy":1,"readability":1,'
                '"faithful":true,"rationale":"brief"}]}.\n\n' + json.dumps(payload, ensure_ascii=False)
            ),
        )
        return parsed.items

    def _risk_batch(self, batch: list[dict[str, str]]) -> list[RiskLabelReviewItem]:
        payload = [
            {
                "id": row["source_id"],
                "clause": row["text"],
                "proposed_label": row["risk_label"],
            }
            for row in batch
        ]
        parsed = self._validated_response(
            RiskLabelReviewBatch,
            model=self.judge_model,
            instructions=(
                "Classify each contract clause into exactly one FinLingo++ consumer-risk class: Auto-Renewal, "
                "Hidden Fee, Liability Waiver, Data Sharing, Penalty Clause, or Safe. Safe means none of the "
                "other five is materially present. Judge the clause itself, not the proposed label. Return JSON only."
            ),
            input_text=(
                'Return exactly {"items":[{"id":"...","correct_label":"Safe",'
                '"confidence":1,"rationale":"brief"}]} .\n\n' + json.dumps(payload, ensure_ascii=False)
            ),
        )
        return parsed.items

    def _nli_batch(self, batch):
        payload = [{"source_id": row["source_id"], "premise": row["text"]} for row in batch]
        parsed = self._validated_response(
            SyntheticNLIBatch,
            model=self.silver_model,
            instructions=(
                "Generate controlled financial/legal NLI hypotheses. Per premise: one entailment, one neutral, one "
                "contradiction. Contradictions must materially change amount, date, party, condition, exception, "
                "obligation, or negation. Return JSON only."
            ),
            input_text=(
                'Return exactly {"items":[{"source_id":"...","hypothesis":"...",'
                '"label":"entailment|neutral|contradiction"}]}.\n\n' + json.dumps(payload, ensure_ascii=False)
            ),
        )
        premise = {row["source_id"]: row["text"] for row in batch}
        return [
            {"source_id": item.source_id, "premise": premise[item.source_id],
             "hypothesis": normalise_text(item.hypothesis), "label": item.label,
             "evidence_chunk_id": None, "dataset": "finlingo-synthetic"}
            for item in parsed.items if item.source_id in premise
        ]


def _critical_tokens_preserved(source: str, target: str) -> bool:
    source_numbers = set(re.findall(r"(?:€|£|\$)?\d[\d,.%]*", source))
    target_numbers = set(re.findall(r"(?:€|£|\$)?\d[\d,.%]*", target))
    if source_numbers != target_numbers:
        return False
    source_neg = bool(re.search(r"\b(no|not|never|without|unless)\b", source, re.I))
    target_neg = bool(re.search(r"\b(no|not|never|without|unless)\b", target, re.I))
    return source_neg == target_neg
