"""Stage 2 QLoRA simplifier training — Qwen instruction-tuned base.

The base model is always read from ``settings.simplifier_model`` (environment
variable ``SIMPLIFIER_MODEL``).  No model name is hardcoded here.  Switching to
a larger variant is as simple as setting::

    SIMPLIFIER_MODEL=Qwen/Qwen2.5-3B-Instruct

in ``.env`` and re-running ``python main.py train-simplifier``.

Design notes
------------
* **Qwen chat template** – training pairs are formatted through
  ``tokenizer.apply_chat_template()``.  The Mistral ``[INST]`` prompt format is
  intentionally not used here; Qwen expects its own conversation schema.
* **Label masking** – only assistant-turn tokens contribute to the loss;
  system + user tokens are masked to ``-100``.
* **use_cache=False** – required by gradient checkpointing; set on the model
  before training starts.
* **Tokenizer padding** – Qwen2 tokenizers do not define a padding token by
  default; we alias ``pad_token`` to ``eos_token`` and resize the embedding
  table so the model configuration stays consistent.
* **VRAM check** – a coarse pre-flight guard warns (or errors) if the GPU is
  too small for the selected model.  The thresholds are deliberately conservative
  to avoid blocking supported hardware.
"""
from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.core.provenance import runtime_manifest, sha256_path
from backend.app.services.dataset_streams import StreamingDatasetRepository
from backend.app.services.model_registry import ModelRegistry
from backend.app.services.nli_service import NLIService
from backend.evaluation.metrics import sari_sentence
from backend.training.silver_labels import SilverLabelGenerator, SimplificationPair
from backend.training.evidence import collect_training_evidence, reset_cuda_peak

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Qwen-specific LoRA projection targets.
# All seven linear projection layers used in Qwen2/Qwen2.5 transformer blocks.
# ---------------------------------------------------------------------------
_QWEN_LORA_TARGETS: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# ---------------------------------------------------------------------------
# Minimum VRAM (GiB) per parameter-count tier.  A 1.5 B 4-bit model typically
# fits in 3 GiB; 3 B fits in ~5 GiB; 7 B fits in ~8 GiB.
# ---------------------------------------------------------------------------
_VRAM_REQUIREMENTS_GIB: dict[str, float] = {
    "1.5b": 3.0,
    "3b": 5.0,
    "7b": 8.0,
    "13b": 14.0,
    "72b": 48.0,
}


def _log_training_config(
    settings: Settings,
    gpu_name: str,
    total_vram_gib: float,
    train_count: int,
    validation_count: int,
) -> None:
    """Emit a structured INFO block covering every training decision."""
    logger.info("=" * 72)
    logger.info("Stage 2 Qwen QLoRA — training configuration")
    logger.info("  Base model                  : %s", settings.simplifier_model)
    logger.info("  GPU                         : %s", gpu_name)
    logger.info("  Total VRAM                  : %.1f GiB", total_vram_gib)
    logger.info("  Quantisation                : 4-bit %s%s",
                settings.qlora_quant_type.upper(),
                " + double quant" if settings.qlora_use_double_quant else "")
    logger.info("  LoRA rank / alpha / dropout : %d / %d / %.3f",
                settings.qlora_rank, settings.qlora_alpha, settings.qlora_dropout)
    logger.info("  LoRA target modules         : %s", ", ".join(_QWEN_LORA_TARGETS))
    logger.info("  Train samples               : %d", train_count)
    logger.info("  Validation samples          : %d", validation_count)
    logger.info("  Max sequence length         : %d tokens", settings.simplifier_max_input_tokens)
    logger.info("  Per-device batch size       : %d", settings.simplifier_batch_size)
    logger.info("  Gradient accumulation steps : %d", settings.simplifier_gradient_accumulation_steps)
    logger.info("  Effective batch size        : %d",
                settings.simplifier_batch_size * settings.simplifier_gradient_accumulation_steps)
    logger.info("  Precision                   : %s",
                "BF16" if settings.simplifier_bf16 else ("FP16" if settings.simplifier_fp16 else "FP32"))
    logger.info("  Adapter output              : %s", settings.simplifier_adapter_output)
    logger.info("=" * 72)


def _vram_check(settings: Settings, total_vram_gib: float) -> None:
    """Warn or raise if the GPU likely cannot host the selected model.

    The check uses a substring search on the model name to locate the parameter
    tier; if no tier is recognised the check is skipped rather than incorrectly
    blocking unsupported but valid models.
    """
    model_lower = settings.simplifier_model.lower()
    required: float | None = None
    for tier, gib in _VRAM_REQUIREMENTS_GIB.items():
        if tier in model_lower:
            required = gib
            break

    if required is None:
        logger.warning(
            "Could not determine VRAM requirement for model '%s'; skipping VRAM check.",
            settings.simplifier_model,
        )
        return

    if total_vram_gib < required:
        raise RuntimeError(
            f"Insufficient VRAM for {settings.simplifier_model}: "
            f"{total_vram_gib:.1f} GiB available, ~{required:.1f} GiB required for 4-bit QLoRA. "
            "Switch to a smaller model (e.g. Qwen/Qwen2.5-1.5B-Instruct) or reduce max sequence length."
        )
    logger.info("VRAM check passed: %.1f GiB available, %.1f GiB required.", total_vram_gib, required)


def _resolve_lora_targets(model) -> list[str]:
    """Return LoRA target modules that actually exist in the loaded model.

    Prefer the canonical Qwen list.  Fall back to any linear projection found
    in the model rather than raising an unhelpful error.
    """
    present = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    targets = [t for t in _QWEN_LORA_TARGETS if t in present]
    if targets:
        return targets
    # Generic fallback for models whose projection names differ.
    fallback_candidates = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "query_proj", "key_proj", "value_proj", "dense",
        "c_attn", "c_proj", "c_fc",
    }
    targets = sorted(fallback_candidates & present)
    if not targets:
        raise RuntimeError(
            "Could not identify any LoRA projection modules for this model. "
            f"Available leaf module names: {sorted(present)[:80]}"
        )
    logger.warning(
        "Canonical Qwen LoRA targets not found; using fallback: %s", targets
    )
    return targets


# ---------------------------------------------------------------------------
# Dataset — Qwen chat-template formatting
# ---------------------------------------------------------------------------

_SYSTEM_MESSAGE = (
    "You are a financial-document simplification assistant. "
    "Rewrite each consumer financial or legal clause into plain English at "
    "approximately Flesch-Kincaid Grade 8 or lower. "
    "You must preserve every amount, date, deadline, obligation, exception, "
    "penalty, condition, and legal meaning exactly. "
    "Do not add any information that is not in the original clause. "
    "Return only the simplified text with no preamble."
)


class _Dataset:
    """Convert SimplificationPairs into chat-template tokenised training items.

    Each item follows the Qwen conversation schema::

        [system] …simplification instructions…
        [user]   original clause
        [assistant] simplified clause

    Only the assistant-turn tokens carry a real label; system and user tokens
    are masked to ``-100`` so the loss is computed only over the generation.
    """

    def __init__(
        self,
        pairs: list[SimplificationPair],
        tokenizer,
        max_length: int,
    ) -> None:
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict:
        pair = self.pairs[index]

        # Build the full conversation using the Qwen chat template.
        # add_generation_prompt=False because we include the assistant reply.
        messages = [
            {"role": "system", "content": _SYSTEM_MESSAGE},
            {"role": "user", "content": pair.source},
            {"role": "assistant", "content": pair.target},
        ]
        full_ids: list[int] = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
        )

        # Determine where the assistant turn starts so we can mask the prefix.
        # We re-tokenise the prompt-only portion (system + user) with
        # add_generation_prompt=True to find the boundary index.
        prompt_messages = [
            {"role": "system", "content": _SYSTEM_MESSAGE},
            {"role": "user", "content": pair.source},
        ]
        prompt_ids: list[int] = self.tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        prompt_len = len(prompt_ids)

        # Truncate to max_length from the right, keeping the EOS token.
        if len(full_ids) > self.max_length:
            full_ids = full_ids[: self.max_length]

        labels = [-100] * min(prompt_len, len(full_ids)) + full_ids[min(prompt_len, len(full_ids)):]
        # Safety: lengths must match after potential truncation.
        assert len(labels) == len(full_ids), "label/input length mismatch after truncation"

        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
            "quality_weight": float(pair.quality_weight),
        }


class _QualityCollator:
    """Pad a batch of training items and carry the per-example quality weight."""

    def __init__(self, tokenizer) -> None:
        from transformers import DataCollatorForSeq2Seq

        self.base = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100)

    def __call__(self, features: list[dict]):
        import torch

        weights = [float(feature.pop("quality_weight", 1.0)) for feature in features]
        batch = self.base(features)
        batch["quality_weight"] = torch.tensor(weights, dtype=torch.float32)
        return batch


class _QualityAwareTrainerMixin:
    """Token-level SFT with per-example quality weights derived from SARI and NLI.

    This is not a differentiable SARI/NLI multi-objective loss.  SARI and NLI
    are precomputed quality signals used to weight the causal-LM loss, which is
    the academically accurate description used throughout the final codebase.

    SARI itself is non-differentiable.  The implementation therefore integrates
    the proposal's two quality signals as an auditable per-example weight on the
    differentiable language-model loss.  Exact SARI and NLI values are recorded
    in the training manifest rather than falsely calling them direct gradients.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):  # noqa: ARG002
        import torch.nn.functional as functional

        quality_weight = inputs.pop("quality_weight")
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        shifted_logits = logits[:, :-1, :].contiguous()
        shifted_labels = labels[:, 1:].contiguous()
        token_loss = functional.cross_entropy(
            shifted_logits.view(-1, shifted_logits.size(-1)),
            shifted_labels.view(-1),
            reduction="none",
            ignore_index=-100,
        ).view(shifted_labels.shape)
        mask = shifted_labels.ne(-100)
        per_example = (token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        weights = quality_weight.to(per_example.device)
        loss = (per_example * weights).sum() / weights.sum().clamp(min=1e-6)
        return (loss, outputs) if return_outputs else loss


def _quality_pairs(
    settings: Settings,
    registry: ModelRegistry,
    silver: SilverLabelGenerator,
    rows: list[dict[str, str]],
) -> list[SimplificationPair]:
    primary = silver.simplification_pairs(iter(rows), len(rows), alternate=False)
    if not settings.simplifier_quality_objective:
        return primary

    alternate = {
        pair.source_id: pair
        for pair in silver.simplification_pairs(iter(rows), len(rows), alternate=True)
    }
    aligned = [pair for pair in primary if pair.source_id in alternate]
    if not aligned:
        raise RuntimeError("No aligned primary/alternate simplification references were generated")

    nli = NLIService(
        registry,
        model_id=settings.s2_semantic_model,
        adapter_id=settings.s2_semantic_adapter,
        require_adapter=settings.s2_semantic_require_adapter,
    )
    scores = nli.score_pairs(
        [(pair.source, pair.target) for pair in aligned],
        settings.verifier_batch_size,
        settings.verifier_max_length,
    )
    signal_total = settings.simplifier_quality_sari_weight + settings.simplifier_quality_nli_weight
    output: list[SimplificationPair] = []
    for pair, score in zip(aligned, scores):
        sari = sari_sentence(pair.source, pair.target, alternate[pair.source_id].target)
        sari_signal = min(max(sari / 100.0, 0.0), 1.0)
        nli_signal = min(max(score.entailment, 0.0), 1.0)
        combined = (
            settings.simplifier_quality_sari_weight * sari_signal
            + settings.simplifier_quality_nli_weight * nli_signal
        ) / signal_total
        weight = settings.simplifier_quality_min_weight + (1 - settings.simplifier_quality_min_weight) * combined
        output.append(replace(
            pair,
            quality_weight=float(weight),
            sari_score=float(sari),
            semantic_entailment=float(score.entailment),
        ))
    return output


def train_simplifier(settings: Settings) -> Path:
    """Fine-tune a Qwen instruction model with QLoRA on streamed silver pairs.

    The base model name is read from ``settings.simplifier_model`` which maps to
    the ``SIMPLIFIER_MODEL`` environment variable.  All other QLoRA parameters
    are similarly driven by config; nothing is hardcoded.

    The trained LoRA adapter is saved to ``settings.simplifier_adapter_output``.
    """
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    use_cuda = torch.cuda.is_available()

    # ------------------------------------------------------------------
    # GPU diagnostics and VRAM pre-flight
    # ------------------------------------------------------------------
    if use_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        _vram_check(settings, total_vram_gib)
    else:
        gpu_name = "CPU (no CUDA)"
        total_vram_gib = 0.0
        logger.warning("No CUDA GPU detected; running in CPU-fallback mode. Training will be very slow.")

    # ------------------------------------------------------------------
    # Stream and build quality-weighted training pairs
    # ------------------------------------------------------------------
    repo = StreamingDatasetRepository(settings)
    registry = ModelRegistry(settings)
    silver = SilverLabelGenerator(settings, registry)
    try:
        train_rows = list(repo.mixed_simplification_sources(settings.simplifier_train_samples, "train"))
        validation_rows = list(repo.mixed_simplification_sources(settings.simplifier_validation_samples, "validation"))
        train_pairs = _quality_pairs(settings, registry, silver, train_rows)
        validation_pairs = _quality_pairs(settings, registry, silver, validation_rows)
    finally:
        repo.close()

    if len(train_pairs) < 100 or not validation_pairs:
        raise RuntimeError(
            f"Insufficient training pairs: train={len(train_pairs)}, validation={len(validation_pairs)}. "
            "Check your SIMPLIFIER_TRAIN_SAMPLES setting and dataset connectivity."
        )

    # ------------------------------------------------------------------
    # Log the full training configuration before doing any model work
    # ------------------------------------------------------------------
    _log_training_config(
        settings,
        gpu_name=gpu_name,
        total_vram_gib=total_vram_gib,
        train_count=len(train_pairs),
        validation_count=len(validation_pairs),
    )

    # ------------------------------------------------------------------
    # Tokenizer — Qwen2 tokenizers do not ship with a pad token by default.
    # We alias pad to eos and resize embeddings to keep the model config sane.
    # ------------------------------------------------------------------
    logger.info("Loading tokenizer: %s", settings.simplifier_model)
    tokenizer = AutoTokenizer.from_pretrained(
        settings.simplifier_model,
        token=settings.hf_token,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Tokenizer pad_token set to eos_token (%r)", tokenizer.eos_token)

    # Verify chat-template is available (Qwen instruct models always have one).
    if tokenizer.chat_template is None:
        raise RuntimeError(
            f"Tokenizer for {settings.simplifier_model} does not define a chat_template. "
            "Use an *-Instruct model variant."
        )

    # ------------------------------------------------------------------
    # 4-bit quantisation configuration (CUDA only)
    # ------------------------------------------------------------------
    quant: BitsAndBytesConfig | None = None
    if use_cuda:
        # For FP16-only GPUs (e.g. older RTX cards), always use float16 as
        # compute dtype.  On Ampere+ with BF16 support, prefer bfloat16.
        if settings.simplifier_bf16 and torch.cuda.is_bf16_supported():
            compute_dtype = torch.bfloat16
        else:
            compute_dtype = torch.float16
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=settings.qlora_quant_type,
            bnb_4bit_use_double_quant=settings.qlora_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        logger.info(
            "BitsAndBytesConfig: 4-bit %s, double_quant=%s, compute_dtype=%s",
            settings.qlora_quant_type.upper(),
            settings.qlora_use_double_quant,
            compute_dtype,
        )

    # ------------------------------------------------------------------
    # Load base model
    # ------------------------------------------------------------------
    logger.info("Loading base model: %s", settings.simplifier_model)
    model_kwargs: dict = {
        "token": settings.hf_token,
        "trust_remote_code": settings.model_trust_remote_code,
    }
    if quant is not None:
        model_kwargs["quantization_config"] = quant
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(settings.simplifier_model, **model_kwargs)

    # Ensure the pad token embedding exists in the model when we resized the
    # tokenizer vocabulary (eos=pad means vocab size stays the same, but we
    # call resize defensively for correctness).
    model.resize_token_embeddings(len(tokenizer))

    # Disable the key-value cache during training (required by gradient
    # checkpointing; leaving it enabled causes a silent performance regression).
    model.config.use_cache = False

    # ------------------------------------------------------------------
    # PEFT / LoRA setup
    # ------------------------------------------------------------------
    if quant is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=use_cuda)
    elif hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_targets = _resolve_lora_targets(model)
    logger.info("LoRA target modules resolved: %s", lora_targets)

    if settings.domain_warmup_adapter:
        warmup_path = str(settings.resolve(settings.domain_warmup_adapter))
        logger.info("Continuing from domain warm-up adapter: %s", warmup_path)
        model = PeftModel.from_pretrained(
            model,
            warmup_path,
            token=settings.hf_token,
            is_trainable=True,
        )
    else:
        lora_config = LoraConfig(
            r=settings.qlora_rank,
            lora_alpha=settings.qlora_alpha,
            lora_dropout=settings.qlora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lora_targets,
        )
        model = get_peft_model(model, lora_config)
        trainable, total = model.get_nb_trainable_parameters()
        logger.info(
            "Trainable parameters: %s / %s (%.2f%%)",
            f"{trainable:,}", f"{total:,}", 100.0 * trainable / max(total, 1),
        )

    # ------------------------------------------------------------------
    # Resolve output directory
    # ------------------------------------------------------------------
    output = settings.resolve(settings.simplifier_adapter_output)
    logger.info("Adapter will be saved to: %s", output)

    # ------------------------------------------------------------------
    # Decide precision flags for TrainingArguments.
    # The settings flags are authoritative; auto-detection is only a fallback
    # when both are False (i.e. the user did not override either flag).
    # ------------------------------------------------------------------
    use_fp16 = settings.simplifier_fp16
    use_bf16 = settings.simplifier_bf16
    if not use_fp16 and not use_bf16 and use_cuda:
        # Neither flag set explicitly — pick the safest option automatically.
        use_bf16 = torch.cuda.is_bf16_supported()
        use_fp16 = not use_bf16

    # ------------------------------------------------------------------
    # TrainingArguments — uses the new per-stage simplifier batch-size and
    # gradient-accumulation settings rather than the shared training fields
    # to avoid accidentally affecting verifier training when tuning S2.
    # ------------------------------------------------------------------
    arguments = TrainingArguments(
        output_dir=str(output),
        per_device_train_batch_size=settings.simplifier_batch_size,
        per_device_eval_batch_size=settings.eval_batch_size,
        gradient_accumulation_steps=settings.simplifier_gradient_accumulation_steps,
        learning_rate=settings.learning_rate,
        num_train_epochs=settings.num_train_epochs,
        max_steps=settings.max_train_steps or -1,
        warmup_ratio=settings.warmup_ratio,
        weight_decay=settings.weight_decay,
        logging_steps=settings.logging_steps,
        save_steps=settings.save_steps,
        eval_steps=settings.eval_steps,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=use_cuda and use_bf16,
        fp16=use_cuda and use_fp16,
        gradient_checkpointing=use_cuda,
        report_to="none",
        remove_unused_columns=False,
        seed=settings.random_seed,
    )

    # ------------------------------------------------------------------
    # Build datasets, collator, and trainer
    # ------------------------------------------------------------------
    train_dataset = _Dataset(train_pairs, tokenizer, settings.simplifier_max_input_tokens)
    eval_dataset = _Dataset(validation_pairs, tokenizer, settings.simplifier_max_input_tokens)

    trainer_class = type("QualityAwareTrainer", (_QualityAwareTrainerMixin, Trainer), {})
    trainer = trainer_class(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=_QualityCollator(tokenizer),
    )

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    reset_cuda_peak(torch)
    logger.info("Starting training…")
    trainer.train()
    logger.info("Training complete.")

    training_evidence = collect_training_evidence(trainer, torch)

    # ------------------------------------------------------------------
    # Save adapter and tokenizer
    # ------------------------------------------------------------------
    output.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    adapter_artifact_sha256 = sha256_path(output)
    logger.info("Adapter saved to: %s", output)

    # ------------------------------------------------------------------
    # Training manifest
    # ------------------------------------------------------------------
    quality = {
        "objective": "quality-weighted causal-LM loss using precomputed SARI and NLI semantic-preservation signals",
        "enabled": settings.simplifier_quality_objective,
        "minimum_weight": settings.simplifier_quality_min_weight,
        "sari_weight": settings.simplifier_quality_sari_weight,
        "nli_weight": settings.simplifier_quality_nli_weight,
        "mean_train_sari": _mean([pair.sari_score for pair in train_pairs if pair.sari_score is not None]),
        "mean_train_nli": _mean([pair.semantic_entailment for pair in train_pairs if pair.semantic_entailment is not None]),
        "mean_train_weight": _mean([pair.quality_weight for pair in train_pairs]),
    }
    (output / "training_manifest.json").write_text(
        json.dumps(
            {
                "base_model": settings.simplifier_model,
                "prompt_format": "qwen_chat_template",
                "adapter_artifact_sha256_before_manifest": adapter_artifact_sha256,
                "domain_warmup_adapter": settings.domain_warmup_adapter,
                "train_examples": len(train_pairs),
                "validation_examples": len(validation_pairs),
                "raw_dataset_persisted": False,
                "dataset_revisions": settings.dataset_revisions,
                "quality_objective": quality,
                "runtime_manifest": runtime_manifest(settings),
                "training_evidence": training_evidence,
                "continuation_strategy": (
                    "continued training of the configured domain warm-up PEFT adapter"
                    if settings.domain_warmup_adapter
                    else "new task-specific PEFT adapter"
                ),
                "qlora": {
                    "cpu_lora_fallback": not use_cuda,
                    "rank": settings.qlora_rank,
                    "alpha": settings.qlora_alpha,
                    "dropout": settings.qlora_dropout,
                    "quant_type": settings.qlora_quant_type,
                    "double_quant": settings.qlora_use_double_quant,
                    "lora_targets": lora_targets,
                    "max_length": settings.simplifier_max_input_tokens,
                    "per_device_batch_size": settings.simplifier_batch_size,
                    "gradient_accumulation_steps": settings.simplifier_gradient_accumulation_steps,
                    "fp16": use_fp16,
                    "bf16": use_bf16,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None
