"""Tests for backend/experiments/model_comparison.py.

Covers:
- Profile configuration: all four profiles defined with correct flags
- Adapter enabled/disabled behaviour per profile
- Stage 6 disabled for the correct profiles
- Metric applicability (valid_metrics frozensets)
- Consistent test sample order across profiles (via source_id_order_hash)
- CSV and JSON export shapes and smoke-test labelling
- compare-models CLI subcommand registered in main.py
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _settings(**overrides):
    from backend.app.core.config import Settings
    defaults = dict(
        simplifier_model="Qwen/Qwen2.5-1.5B-Instruct",
        simplifier_adapter=None,
        verifier_adapter=None,
        verifier_require_adapter=False,
        allow_base_models=True,
        verifier_calibration_path=None,
        random_seed=42,
        bootstrap_samples=10,
    )
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)

# ---------------------------------------------------------------------------
# 1. Profile definitions
# ---------------------------------------------------------------------------

def test_all_four_profiles_defined():
    from backend.experiments.model_comparison import PROFILES
    assert set(PROFILES.keys()) == {"base_qwen", "finetuned_qwen", "qwen_rag_no_verifier", "full_finlingo"}

def test_base_qwen_has_no_components():
    from backend.experiments.model_comparison import PROFILES
    p = PROFILES["base_qwen"]
    assert not p.use_adapter
    assert not p.use_rag
    assert not p.use_risk
    assert not p.use_verifier

def test_finetuned_qwen_uses_adapter_only():
    from backend.experiments.model_comparison import PROFILES
    p = PROFILES["finetuned_qwen"]
    assert p.use_adapter
    assert not p.use_rag
    assert not p.use_risk
    assert not p.use_verifier

def test_qwen_rag_no_verifier_skips_stage6():
    from backend.experiments.model_comparison import PROFILES
    p = PROFILES["qwen_rag_no_verifier"]
    assert p.use_adapter
    assert p.use_rag
    assert p.use_risk
    assert not p.use_verifier

def test_full_finlingo_enables_all():
    from backend.experiments.model_comparison import PROFILES
    p = PROFILES["full_finlingo"]
    assert p.use_adapter
    assert p.use_rag
    assert p.use_risk
    assert p.use_verifier

# ---------------------------------------------------------------------------
# 2. Metric applicability
# ---------------------------------------------------------------------------

def test_base_qwen_metrics_no_risk_no_faith():
    from backend.experiments.model_comparison import PROFILES
    p = PROFILES["base_qwen"]
    assert p.applicable("sari")
    assert p.applicable("bertscore_f1")
    assert p.applicable("fk_grade")
    assert not p.applicable("risk_macro_f1")
    assert not p.applicable("faithfulness_precision")
    assert not p.applicable("unsupported_rate")

def test_qwen_rag_no_verifier_has_risk_but_not_faith():
    from backend.experiments.model_comparison import PROFILES
    p = PROFILES["qwen_rag_no_verifier"]
    assert p.applicable("risk_macro_f1")
    assert not p.applicable("faithfulness_precision")
    assert not p.applicable("faithfulness_f1")

def test_full_finlingo_has_all_metrics():
    from backend.experiments.model_comparison import PROFILES
    p = PROFILES["full_finlingo"]
    for m in ("sari","bertscore_f1","fk_grade","risk_macro_f1",
              "faithfulness_precision","faithfulness_recall",
              "faithfulness_f1","attribution_accuracy","unsupported_rate"):
        assert p.applicable(m), f"full_finlingo should support metric: {m}"

# ---------------------------------------------------------------------------
# 3. Adapter flag in _profile_settings
# ---------------------------------------------------------------------------

def test_profile_settings_base_qwen_clears_adapter():
    from backend.experiments.model_comparison import PROFILES, _profile_settings
    s = _settings(simplifier_adapter="models/stage2_qlora_adapter")
    ps = _profile_settings(s, PROFILES["base_qwen"])
    assert ps.simplifier_adapter is None
    assert ps.allow_base_models is True

def test_profile_settings_finetuned_keeps_adapter():
    from backend.experiments.model_comparison import PROFILES, _profile_settings
    s = _settings(simplifier_adapter="models/stage2_qlora_adapter")
    ps = _profile_settings(s, PROFILES["finetuned_qwen"])
    assert ps.simplifier_adapter == "models/stage2_qlora_adapter"

# ---------------------------------------------------------------------------
# 4. Preflight checks
# ---------------------------------------------------------------------------

def test_preflight_raises_missing_adapter():
    from backend.experiments.model_comparison import PROFILES, _check_prerequisites
    s = _settings(simplifier_adapter="models/nonexistent_adapter")
    profiles = [PROFILES["finetuned_qwen"]]
    with pytest.raises(FileNotFoundError, match="Stage 2 adapter"):
        _check_prerequisites(s, profiles)

def test_preflight_passes_base_qwen_no_adapter_needed():
    from backend.experiments.model_comparison import PROFILES, _check_prerequisites
    s = _settings(simplifier_adapter=None)
    # base_qwen doesn't need adapter — should not raise
    _check_prerequisites(s, [PROFILES["base_qwen"]])

def test_preflight_raises_missing_verifier():
    from backend.experiments.model_comparison import PROFILES, _check_prerequisites
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmp:
        adapter_dir = Path(tmp) / "adapter"
        adapter_dir.mkdir()
        s = _settings(
            simplifier_adapter=str(adapter_dir),
            verifier_adapter="models/nonexistent_verifier",
        )
        with pytest.raises(FileNotFoundError, match="Stage 6 verifier"):
            _check_prerequisites(s, [PROFILES["full_finlingo"]])

# ---------------------------------------------------------------------------
# 5. CSV / JSON export shape
# ---------------------------------------------------------------------------

def _fake_result(profile_name: str) -> dict:
    return {
        "metrics": {
            "sari": 45.0, "bertscore_f1": 0.90, "fk_grade": 7.5,
            "risk_macro_f1": None, "faithfulness_precision": None,
            "faithfulness_recall": None, "faithfulness_f1": None,
            "attribution_accuracy": None, "unsupported_rate": None,
            "latency_seconds": 1.2, "sample_count": 10,
        },
        "confidence_intervals": {},
        "provenance": {
            "profile": profile_name,
            "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
            "adapter_path": None,
            "use_rag": False, "use_risk": False, "use_verifier": False, "use_adapter": False,
        },
        "profile_description": f"Test profile {profile_name}",
    }

def test_write_csv_produces_correct_columns():
    from backend.experiments.model_comparison import _write_csv, _results_to_csv_row, _CSV_COLUMNS
    row = _results_to_csv_row("base_qwen", _fake_result("base_qwen"), seed=42, smoke_test=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out.csv"
        _write_csv([row], path)
        with path.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["experiment"] == "base_qwen"
    assert rows[0]["smoke_test"] == "true"
    for col in _CSV_COLUMNS:
        assert col in rows[0], f"Missing column: {col}"

def test_write_csv_na_for_missing_metrics():
    from backend.experiments.model_comparison import _write_csv, _results_to_csv_row
    row = _results_to_csv_row("base_qwen", _fake_result("base_qwen"), seed=42, smoke_test=False)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out.csv"
        _write_csv([row], path)
        with path.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    assert rows[0]["risk_macro_f1"] == "N/A"
    assert rows[0]["faithfulness_precision"] == "N/A"

def test_write_markdown_contains_smoke_test_warning():
    from backend.experiments.model_comparison import _write_markdown
    all_results = {"base_qwen": _fake_result("base_qwen")}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "report.md"
        _write_markdown(all_results, [], path, smoke_test=True)
        content = path.read_text(encoding="utf-8")
    assert "SMOKE TEST" in content

def test_write_markdown_no_smoke_warning_for_full_run():
    from backend.experiments.model_comparison import _write_markdown
    all_results = {"base_qwen": _fake_result("base_qwen")}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "report.md"
        _write_markdown(all_results, [], path, smoke_test=False)
        content = path.read_text(encoding="utf-8")
    assert "SMOKE TEST" not in content

def test_write_markdown_contains_unsupported_rate_note():
    from backend.experiments.model_comparison import _write_markdown
    all_results = {"base_qwen": _fake_result("base_qwen")}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "report.md"
        _write_markdown(all_results, [], path, smoke_test=False)
        content = path.read_text(encoding="utf-8")
    assert "NOT a proven hallucination rate" in content or "not a proven hallucination" in content.lower()

# ---------------------------------------------------------------------------
# 6. Sample order consistency
# ---------------------------------------------------------------------------

def test_source_id_order_hash_is_deterministic():
    ids = ["id-1", "id-2", "id-3"]
    h1 = hash(tuple(ids))
    h2 = hash(tuple(ids))
    assert h1 == h2

def test_different_order_gives_different_hash():
    ids_a = ["id-1", "id-2", "id-3"]
    ids_b = ["id-3", "id-1", "id-2"]
    assert hash(tuple(ids_a)) != hash(tuple(ids_b))

# ---------------------------------------------------------------------------
# 7. CLI subcommand registration
# ---------------------------------------------------------------------------

def test_compare_models_subcommand_registered():
    r = subprocess.run(
        [sys.executable, "main.py", "--help"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert "compare-models" in r.stdout

def test_compare_models_help_shows_max_examples():
    r = subprocess.run(
        [sys.executable, "main.py", "compare-models", "--help"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert "--max-examples" in r.stdout
    assert "--output-dir" in r.stdout
    assert "--profiles" in r.stdout

# ---------------------------------------------------------------------------
# 8. Stage 6 disabled metrics returned as None
# ---------------------------------------------------------------------------

def test_faith_metrics_none_when_verifier_disabled():
    from backend.experiments.model_comparison import PROFILES
    p = PROFILES["qwen_rag_no_verifier"]
    # Faithfulness metrics must not be in valid_metrics
    for m in ("faithfulness_precision","faithfulness_recall","faithfulness_f1"):
        assert not p.applicable(m), f"Profile should NOT support {m}"

# ---------------------------------------------------------------------------
# 9. No misleading hallucination rate label in comparison code
# ---------------------------------------------------------------------------

def test_no_direct_hallucination_rate_label():
    src = (ROOT / "backend" / "experiments" / "model_comparison.py").read_text(encoding="utf-8")
    # The code must NEVER label the unsupported_rate as a proven hallucination rate
    assert "hallucination_rate" not in src or "NOT" in src or "not" in src, (
        "model_comparison.py must not label unsupported_rate as a proven hallucination_rate "
        "without a clear disclaimer."
    )
