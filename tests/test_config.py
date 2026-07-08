from backend.app.core.config import Settings


def test_canonical_proposal_values_and_no_aws():
    settings = Settings(_env_file=None)
    assert settings.qlora_rank == 16
    assert settings.qlora_alpha == 32
    assert settings.qlora_quant_type == "nf4"
    assert settings.chunk_size_tokens == 512
    assert settings.chunk_overlap_tokens == 64
    assert settings.top_k_retrieval == 8
    assert settings.top_j_reranked == 5
    assert settings.faithfulness_tau == .75
    assert settings.tau_values == (.65, .70, .75, .80)
    assert not hasattr(settings, "aws_access_key_id")
    assert not hasattr(settings, "s3_bucket")


def test_task_specific_endpoint_routing_and_primary_premise():
    settings = Settings(
        _env_file=None,
        model_backend="hf_endpoint",
        hf_generation_endpoint_url="https://legacy",
        hf_simplifier_endpoint_url="https://simplifier",
        hf_risk_endpoint_url="https://risk",
    )
    assert settings.endpoint_for("S2 simplifier") == "https://simplifier"
    assert settings.endpoint_for("S5 risk classifier") == "https://risk"
    assert settings.faithfulness_primary_premise == "retrieved_chunk"
    assert settings.attribution_tau == .75
