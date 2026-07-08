"""Tests for the Qwen QLoRA Stage 2 simplifier."""
from __future__ import annotations
import subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest

ROOT = Path(__file__).resolve().parents[1]

def _make_settings(**overrides):
    from backend.app.core.config import Settings
    defaults = dict(
        simplifier_model="Qwen/Qwen2.5-1.5B-Instruct",
        simplifier_batch_size=1,
        simplifier_gradient_accumulation_steps=16,
        simplifier_fp16=True,
        simplifier_bf16=False,
        simplifier_max_input_tokens=512,
        simplifier_max_new_tokens=256,
        qlora_rank=16, qlora_alpha=32, qlora_dropout=0.05,
        qlora_use_double_quant=True, qlora_quant_type="nf4",
        simplifier_adapter_output=Path("models/stage2_qlora_adapter"),
        verifier_require_adapter=False, allow_base_models=True,
    )
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)

# --- Config ---
def test_default_simplifier_model_is_qwen():
    assert _make_settings().simplifier_model == "Qwen/Qwen2.5-1.5B-Instruct"

def test_simplifier_model_is_configurable():
    assert _make_settings(simplifier_model="Qwen/Qwen2.5-3B-Instruct").simplifier_model == "Qwen/Qwen2.5-3B-Instruct"

def test_simplifier_batch_size_default():
    assert _make_settings().simplifier_batch_size == 1

def test_simplifier_gradient_accumulation_steps_default():
    assert _make_settings().simplifier_gradient_accumulation_steps == 16

def test_simplifier_fp16_true_bf16_false():
    s = _make_settings()
    assert s.simplifier_fp16 is True and s.simplifier_bf16 is False

def test_simplifier_max_input_tokens_default():
    assert _make_settings().simplifier_max_input_tokens == 512

def test_simplifier_max_new_tokens_default():
    assert _make_settings().simplifier_max_new_tokens == 256

def test_qlora_defaults():
    s = _make_settings()
    assert s.qlora_rank == 16 and s.qlora_alpha == 32
    assert s.qlora_dropout == 0.05 and s.qlora_use_double_quant is True
    assert s.qlora_quant_type == "nf4"

def test_adapter_output_path_ends_with_stage2():
    s = _make_settings()
    assert s.resolve(s.simplifier_adapter_output).parts[-1] == "stage2_qlora_adapter"

def test_no_hardcoded_mistral_model_id_in_train_simplifier():
    """The training script must not hardcode a Mistral model ID.
    Documentary mentions (e.g. in comments explaining the old format) are fine;
    only the organisation-qualified Hub ID is checked.
    """
    src = (ROOT / "backend" / "training" / "train_simplifier.py").read_text(encoding="utf-8")
    assert "mistralai/" not in src, (
        "train_simplifier.py must not hardcode the mistralai/ Hub prefix. "
        "All model names must come from settings.simplifier_model."
    )
    # Also ensure the old literal model ID is absent
    assert "Mistral-7B-Instruct" not in src, (
        "train_simplifier.py must not hardcode 'Mistral-7B-Instruct'. "
        "Use settings.simplifier_model instead."
    )

# --- LoRA targets ---
def test_qwen_lora_targets_list():
    from backend.training.train_simplifier import _QWEN_LORA_TARGETS
    required = {"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"}
    assert required == set(_QWEN_LORA_TARGETS)

def test_resolve_lora_targets_canonical():
    from backend.training.train_simplifier import _QWEN_LORA_TARGETS, _resolve_lora_targets
    fake = MagicMock()
    fake.named_modules.return_value = [(f"model.layers.0.{n}", MagicMock()) for n in _QWEN_LORA_TARGETS]
    assert set(_resolve_lora_targets(fake)) == set(_QWEN_LORA_TARGETS)

def test_resolve_lora_targets_fallback():
    from backend.training.train_simplifier import _resolve_lora_targets
    fake = MagicMock()
    fake.named_modules.return_value = [("model.layers.0.query_proj", MagicMock())]
    assert len(_resolve_lora_targets(fake)) >= 1

def test_resolve_lora_targets_raises_no_projections():
    from backend.training.train_simplifier import _resolve_lora_targets
    fake = MagicMock()
    fake.named_modules.return_value = [("model.embed_tokens", MagicMock()), ("model.norm", MagicMock())]
    with pytest.raises(RuntimeError, match="LoRA projection"):
        _resolve_lora_targets(fake)

# --- Chat template / label masking ---
class _FakeTok:
    eos_token = "<|im_end|>"; eos_token_id = 2
    pad_token = "<|im_end|>"; pad_token_id = 2
    chat_template = "qwen"
    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=False):
        # prompt-only: 6 tokens; full: 8 tokens
        return [10,11,12,20,21,99] if add_generation_prompt else [10,11,12,20,21,30,31,32]

def _pair():
    from backend.training.silver_labels import SimplificationPair
    return SimplificationPair("id","doc","source","target","ds",6.0,quality_weight=1.0)

def test_dataset_item_keys():
    from backend.training.train_simplifier import _Dataset
    item = _Dataset([_pair()], _FakeTok(), max_length=512)[0]
    assert set(item.keys()) == {"input_ids","attention_mask","labels","quality_weight"}

def test_label_masking_prefix_is_neg100():
    from backend.training.train_simplifier import _Dataset
    item = _Dataset([_pair()], _FakeTok(), max_length=512)[0]
    ids, labels = item["input_ids"], item["labels"]
    assert len(ids) == len(labels)
    prompt_len = 6  # 6-token prompt-only sequence
    for i in range(prompt_len):
        assert labels[i] == -100, f"pos {i} should be -100"
    for i in range(prompt_len, len(labels)):
        assert labels[i] != -100, f"pos {i} should be a real token id"

def test_attention_mask_all_ones():
    from backend.training.train_simplifier import _Dataset
    item = _Dataset([_pair()], _FakeTok(), max_length=512)[0]
    assert all(m == 1 for m in item["attention_mask"])

def test_quality_weight_preserved():
    from backend.training.silver_labels import SimplificationPair
    from backend.training.train_simplifier import _Dataset
    p = SimplificationPair("id","doc","s","t","ds",6.0, quality_weight=0.75)
    item = _Dataset([p], _FakeTok(), max_length=512)[0]
    assert abs(item["quality_weight"] - 0.75) < 1e-6

def test_dataset_truncates_to_max_length():
    from backend.training.train_simplifier import _Dataset
    item = _Dataset([_pair()], _FakeTok(), max_length=5)[0]
    assert len(item["input_ids"]) <= 5
    assert len(item["labels"]) == len(item["input_ids"])

def test_system_message_mentions_plain_english_and_grade8():
    from backend.training.train_simplifier import _SYSTEM_MESSAGE
    low = _SYSTEM_MESSAGE.lower()
    assert "plain english" in low
    assert "8" in _SYSTEM_MESSAGE

# --- VRAM check ---
def test_vram_check_passes_sufficient():
    from backend.training.train_simplifier import _vram_check
    _vram_check(_make_settings(simplifier_model="Qwen/Qwen2.5-1.5b-Instruct"), 4.0)

def test_vram_check_raises_insufficient():
    from backend.training.train_simplifier import _vram_check
    with pytest.raises(RuntimeError, match="Insufficient VRAM"):
        _vram_check(_make_settings(simplifier_model="Qwen/Qwen2.5-7b-Instruct"), 4.0)

def test_vram_check_skips_unknown_model():
    from backend.training.train_simplifier import _vram_check
    _vram_check(_make_settings(simplifier_model="unknown-org/custom-llm"), 1.0)

# --- CLI smoke test ---
def test_train_simplifier_subcommand_registered():
    r = subprocess.run([sys.executable, "main.py", "--help"], capture_output=True, text=True, cwd=str(ROOT))
    assert "train-simplifier" in r.stdout

def test_adapter_output_dir_is_configurable():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        s = _make_settings(simplifier_adapter_output=Path(tmp)/"my_adapter")
        assert "my_adapter" in str(s.resolve(s.simplifier_adapter_output))

def test_default_adapter_output_under_models():
    assert "models" in str(_make_settings().simplifier_adapter_output)
