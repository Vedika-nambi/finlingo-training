from backend.app.core.config import Settings
from backend.app.core.schemas import SimplificationCandidate, SimplificationResult
from backend.app.services.model_registry import ModelRegistry
from backend.app.services.nli_service import NLIService
from backend.app.services.text_generation import TextGenerator
from backend.app.services.text_utils import flesch_kincaid_grade, normalise_text


class Stage2Simplification:
    """Proposal-aligned simplification with an explicit acceptance decision.

    The generator is never allowed to silently turn a failed readability or
    semantic-preservation attempt into an accepted result. All attempts and NLI
    probabilities are retained for the report and thesis error analysis.
    """

    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self.settings = settings
        self.generator = TextGenerator(settings, registry)
        self.nli = NLIService(
            registry,
            model_id=settings.s2_semantic_model,
            adapter_id=settings.s2_semantic_adapter,
            require_adapter=settings.s2_semantic_require_adapter,
        )

    def simplify(self, text: str) -> SimplificationResult:
        instructions = (
            "Simplify consumer financial/legal clauses into accurate plain English. Preserve every amount, date, "
            "condition, exception, obligation, party, negation and legal effect. Add no facts or advice. Return only text."
        )
        prompt = f"Rewrite at Flesch-Kincaid grade {self.settings.fk_generation_target:g} or lower.\n\nCLAUSE:\n{text}"
        candidates: list[SimplificationCandidate] = []

        for attempt in range(1, self.settings.simplifier_retries + 2):
            candidate = normalise_text(
                self.generator.generate(
                    instructions=instructions,
                    user_input=prompt,
                    model_id=self.settings.simplifier_model,
                    adapter_id=self.settings.simplifier_adapter,
                    purpose="S2 simplifier",
                    max_new_tokens=self.settings.simplifier_max_new_tokens,
                    temperature=self.settings.simplifier_temperature,
                    max_input_tokens=self.settings.simplifier_max_input_tokens,
                ).strip().strip('"')
            )
            if not candidate:
                raise RuntimeError("S2 returned empty text")

            grade = flesch_kincaid_grade(candidate)
            nli = self.nli.score_pairs(
                [(text, candidate)],
                self.settings.verifier_batch_size,
                self.settings.verifier_max_length,
            )[0]
            row = SimplificationCandidate(
                text=candidate,
                fk_grade=grade,
                semantic_preservation_score=nli.entailment,
                semantic_entailment=nli.entailment,
                semantic_neutral=nli.neutral,
                semantic_contradiction=nli.contradiction,
                attempt=attempt,
            )
            candidates.append(row)

            if self._accepted(row):
                return self._result(row, candidates, accepted=True)

            prompt = (
                f"The previous rewrite had FK grade {grade:.2f} and semantic-entailment score {nli.entailment:.3f}. "
                "Rewrite again with shorter sentences and common words, but restore every legal fact, amount, "
                f"condition, exception, and negation.\n\nORIGINAL:\n{text}\n\nPREVIOUS:\n{candidate}"
            )

        # Constrained fallback: first choose only semantically acceptable
        # candidates, then the lowest grade. If none preserve semantics, choose
        # the highest entailment and mark it Needs Review.
        semantically_valid = [
            item
            for item in candidates
            if item.semantic_preservation_score >= self.settings.simplifier_min_semantic_entailment
        ]
        if semantically_valid:
            best = min(semantically_valid, key=lambda item: (item.fk_grade, -item.semantic_preservation_score))
        else:
            best = max(candidates, key=lambda item: (item.semantic_preservation_score, -item.fk_grade))

        result = self._result(best, candidates, accepted=False)
        if self.settings.simplifier_fail_on_unaccepted:
            raise RuntimeError(
                "S2 could not meet both semantic and readability constraints after "
                f"{result.attempts} attempts (best FK={result.fk_grade:.2f}, "
                f"entailment={result.semantic_preservation_score:.3f})."
            )
        return result

    def _accepted(self, item: SimplificationCandidate) -> bool:
        return (
            item.fk_grade <= self.settings.fk_generation_target
            and item.semantic_preservation_score >= self.settings.simplifier_min_semantic_entailment
        )

    def _result(
        self,
        selected: SimplificationCandidate,
        candidates: list[SimplificationCandidate],
        *,
        accepted: bool,
    ) -> SimplificationResult:
        semantic_met = selected.semantic_preservation_score >= self.settings.simplifier_min_semantic_entailment
        generation_met = selected.fk_grade <= self.settings.fk_generation_target
        acceptance_met = selected.fk_grade <= self.settings.fk_acceptance_target
        final_accepted = bool(accepted and semantic_met and generation_met)
        return SimplificationResult(
            text=selected.text,
            fk_grade=selected.fk_grade,
            semantic_preservation_score=selected.semantic_preservation_score,
            semantic_target_met=semantic_met,
            readability_target_met=generation_met,
            acceptance_target_met=acceptance_met,
            accepted=final_accepted,
            attempts=len(candidates),
            status="accepted" if final_accepted else "needs_review",
            candidates=candidates,
        )
