from backend.app.core.config import Settings
from backend.app.core.schemas import EvidenceChunk
from backend.app.stages.stage5_risk_classifier import Stage5RiskClassifier


class FakeGenerator:
    def generate(self, **kwargs):
        return '{"risk_label":"Hidden Fee","risk_score":4,"confidence":0.9,"explanation":"A fee is disclosed.","evidence_chunk_ids":["e1"]}'


class DummyRegistry: pass


def test_structured_risk_output_is_validated():
    stage = Stage5RiskClassifier(Settings(_env_file=None), DummyRegistry())
    stage.generator = FakeGenerator()
    evidence = [EvidenceChunk(chunk_id="e1", source="FCA", jurisdiction="UK", source_url="https://example", text="fee rule")]
    result = stage.classify("A fee applies", evidence)
    assert result.risk_label == "Hidden Fee"
    assert result.evidence_chunk_ids == ["e1"]


def test_few_shot_prompt_contains_rubric_and_all_proposal_examples():
    stage = Stage5RiskClassifier(Settings(_env_file=None), DummyRegistry())
    prompt = stage._few_shot_prompt()
    assert "RUBRIC:" in prompt
    assert "EXAMPLE CLAUSE:" in prompt
    for label in ["Auto-Renewal", "Hidden Fee", "Liability Waiver", "Data Sharing", "Penalty Clause", "Safe"]:
        assert label in prompt
