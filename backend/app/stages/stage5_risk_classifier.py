from __future__ import annotations

import json
from functools import lru_cache

import yaml
from pydantic import ValidationError

from backend.app.core.config import Settings
from backend.app.core.schemas import EvidenceChunk, RiskPrediction
from backend.app.core.risk_taxonomy import load_risk_taxonomy
from backend.app.services.model_registry import ModelRegistry
from backend.app.services.text_generation import TextGenerator, parse_json_object


class Stage5RiskClassifier:
    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self.settings = settings
        self.generator = TextGenerator(settings, registry)
        self.taxonomy = load_risk_taxonomy(settings.resolve(settings.risk_taxonomy_path))

    def classify(self, original_clause: str, chunks: list[EvidenceChunk]) -> RiskPrediction:
        evidence = "\n\n".join(
            f"[{chunk.chunk_id}] {chunk.source} {chunk.section or ''}\n{chunk.text}" for chunk in chunks
        )
        few_shot = self._few_shot_prompt()
        labels_text = ", ".join(self.taxonomy.labels)
        prompt = f'''Classify the clause into exactly one PRIMARY label: {labels_text}. "Needs Review" is an abstention, not a seventh research class, and is
mandatory when the clause is ambiguous, evidence is insufficient, or the requested JSON cannot be supported.
You may list additional applicable proposal labels in secondary_risk_labels. Apply the risk-score rubric consistently.
Cite only chunk IDs that appear in EVIDENCE. A non-Safe decision must cite evidence when evidence is available.

RISK-SCORE RUBRIC AND TAXONOMY EXAMPLES:
{few_shot}

Return only this JSON shape:
{{"risk_label":"...","risk_score":1,"confidence":0.0,"explanation":"...",\
"evidence_chunk_ids":["..."],"secondary_risk_labels":[]}}

CLAUSE:\n{original_clause}\n\nEVIDENCE:\n{evidence or "No evidence retrieved."}'''
        model_id = self.settings.risk_model or self.settings.simplifier_model
        adapter = self.settings.risk_adapter
        last_error: Exception | None = None
        for attempt in range(1, self.settings.risk_parse_retries + 2):
            raw = self.generator.generate(
                instructions=(
                    "Be a conservative consumer-finance risk classifier. Use only supplied clause and evidence. "
                    "Do not infer unstated facts. Return valid JSON."
                ),
                user_input=prompt,
                model_id=model_id,
                adapter_id=adapter,
                purpose="S5 risk classifier",
                max_new_tokens=self.settings.risk_max_new_tokens,
                temperature=self.settings.risk_temperature,
                require_adapter=self.settings.risk_require_adapter,
                max_input_tokens=self.settings.risk_max_input_tokens,
            )
            try:
                value = parse_json_object(raw)
                value["parse_attempts"] = attempt
                prediction = RiskPrediction.model_validate(value)
                self._validate_prediction(prediction, chunks)
                return prediction
            except (ValueError, ValidationError) as exc:
                last_error = exc
                prompt += f"\nPrevious output invalid: {exc}. Correct it and return only JSON."
        return RiskPrediction(
            risk_label="Needs Review",
            risk_score=3,
            confidence=0.0,
            explanation=f"Output could not be validated: {last_error}",
            evidence_chunk_ids=[],
            secondary_risk_labels=[],
            parse_attempts=self.settings.risk_parse_retries + 1,
        )

    def _validate_prediction(self, prediction: RiskPrediction, chunks: list[EvidenceChunk]) -> None:
        allowed = {chunk.chunk_id for chunk in chunks}
        if any(chunk_id not in allowed for chunk_id in prediction.evidence_chunk_ids):
            raise ValueError("Cited chunk was not retrieved")
        if prediction.risk_label in prediction.secondary_risk_labels:
            raise ValueError("Primary risk label cannot also appear as a secondary label")
        if len(prediction.secondary_risk_labels) > self.settings.risk_max_secondary_labels:
            raise ValueError("Too many secondary risk labels")
        if prediction.risk_label == "Safe" and prediction.risk_score > 2:
            raise ValueError("Safe predictions must have risk_score 1 or 2")
        if prediction.risk_label == "Needs Review" and prediction.confidence > 0.5:
            raise ValueError("Needs Review must not claim high confidence")
        if (
            self.settings.risk_require_evidence_for_risk
            and chunks
            and prediction.risk_label not in {"Safe", "Needs Review"}
            and not prediction.evidence_chunk_ids
        ):
            raise ValueError("A non-Safe risk prediction must cite at least one retrieved evidence chunk")

    @lru_cache(maxsize=1)
    def _few_shot_prompt(self) -> str:
        path = self.settings.resolve(self.settings.risk_few_shot_path)
        if not path.exists():
            raise RuntimeError(f"Risk few-shot configuration not found: {path}")
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        rubric = payload.get("risk_score_rubric") or {}
        examples = payload.get("examples") or []
        if not rubric or not examples:
            raise RuntimeError("Risk few-shot configuration must contain a rubric and examples")
        rubric_text = "\n".join(f"{score}: {description}" for score, description in sorted(rubric.items()))
        example_text = []
        for example in examples:
            label = str(example.get("risk_label") or "")
            if label not in self.taxonomy.labels:
                raise RuntimeError(f"Invalid few-shot risk label: {label}")
            output = {
                "risk_label": label,
                "risk_score": int(example["risk_score"]),
                "confidence": 0.90,
                "explanation": str(example["explanation"]),
                "evidence_chunk_ids": [],
                "secondary_risk_labels": list(example.get("secondary_risk_labels") or []),
            }
            example_text.append(
                f"EXAMPLE CLAUSE: {example['clause']}\nEXAMPLE OUTPUT: {json.dumps(output, ensure_ascii=False)}"
            )
        return f"RUBRIC:\n{rubric_text}\n\n" + "\n\n".join(example_text)
