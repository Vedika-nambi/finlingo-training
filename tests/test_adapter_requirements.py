import pytest

from backend.app.core.config import Settings
from backend.app.services.model_registry import ModelRegistry


def test_causal_adapter_requirement_fails_before_model_download():
    registry = ModelRegistry(Settings(_env_file=None, allow_base_models=False))
    with pytest.raises(RuntimeError, match="No trained adapter"):
        registry.causal_lm("example/model", None, "S2 simplifier", require_adapter=True)


def test_verifier_adapter_requirement_fails_before_model_download():
    registry = ModelRegistry(Settings(_env_file=None, verifier_adapter=None, verifier_require_adapter=True))
    with pytest.raises(RuntimeError, match="No trained verifier adapter"):
        registry.nli()
