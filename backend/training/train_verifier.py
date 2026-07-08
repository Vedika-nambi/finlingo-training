from __future__ import annotations

import json
from pathlib import Path
from collections import Counter

from backend.app.core.config import Settings
from backend.app.core.provenance import runtime_manifest, sha256_path
from backend.app.services.dataset_streams import StreamingDatasetRepository
from backend.app.services.model_registry import ModelRegistry
from backend.training.silver_labels import SilverLabelGenerator
from backend.training.evidence import collect_training_evidence, reset_cuda_peak

LABEL2ID = {"entailment": 0, "neutral": 1, "contradiction": 2}


class _Dataset:
    def __init__(self, rows, tokenizer, max_length): self.rows, self.tokenizer, self.max_length = rows, tokenizer, max_length
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row = self.rows[i]
        encoded = self.tokenizer(row["premise"], row["hypothesis"], truncation=True, max_length=self.max_length)
        encoded["labels"] = LABEL2ID[row["label"]]
        return encoded


def _collect(settings, split, limit, silver, repo):
    snli_n, contract_n = int(limit * .45), int(limit * .40)
    synthetic_n = limit - snli_n - contract_n
    rows = []
    try:
        rows.extend(repo.snli_pairs(split, snli_n))
    except Exception:
        pass
    try:
        rows.extend(repo.contractnli_pairs(split, limit=contract_n))
    except Exception:
        pass
    source_split = "train" if split == "train" else "test"
    try:
        rows.extend(silver.synthetic_nli(repo.cuad_clauses(source_split, max(1, synthetic_n // 3 + 1)), synthetic_n))
    except Exception:
        pass
    if len(rows) < limit:
        seen = {(row.get("premise"), row.get("hypothesis")) for row in rows}
        try:
            for row in repo.snli_pairs(split, limit):
                key = (row.get("premise"), row.get("hypothesis"))
                if key in seen:
                    continue
                rows.append(row)
                seen.add(key)
                if len(rows) >= limit:
                    break
        except Exception:
            pass
    return [r for r in rows if r.get("label") in LABEL2ID and r.get("premise") and r.get("hypothesis")][:limit]


def _peft_targets(model) -> tuple[list[str], list[str] | None]:
    """Resolve architecture-specific attention/MLP projections for PEFT.

    DeBERTa and ModernBERT use different module names; hardcoding one set
    silently breaks the other verifier. Only leaf names actually present in
    the loaded model are returned.
    """
    preferred = {
        "query_proj", "key_proj", "value_proj", "q_proj", "k_proj", "v_proj",
        "o_proj", "dense", "Wqkv", "Wo", "Wi", "out_proj",
    }
    present = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    targets = sorted(preferred & present)
    if not targets:
        raise RuntimeError(
            "Could not identify LoRA projection modules for this verifier architecture. "
            f"Available leaf modules include: {sorted(present)[:80]}"
        )
    save = [name for name in ("classifier", "pooler", "head") if name in present]
    return targets, (save or None)


def train_verifier(settings: Settings, *, model_id: str | None = None, output_dir: Path | None = None) -> Path:
    """QLoRA fine-tune DeBERTa/ModernBERT on streamed SNLI + ContractNLI + financial pairs."""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from sklearn.metrics import precision_recall_fscore_support
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig, DataCollatorWithPadding, Trainer, TrainingArguments
    use_cuda = torch.cuda.is_available()
    model_id = model_id or settings.verifier_training_base_model
    output = settings.resolve(output_dir or settings.verifier_adapter_output)
    repo = StreamingDatasetRepository(settings); silver = SilverLabelGenerator(settings, ModelRegistry(settings))
    try:
        train = _collect(settings, "train", settings.verifier_train_samples, silver, repo)
        val = _collect(settings, "validation", settings.verifier_validation_samples, silver, repo)
    finally:
        repo.close()
    min_train = min(100, settings.verifier_train_samples)
    if len(train) < min_train or not val: raise RuntimeError(f"Insufficient NLI examples: train={len(train)}, val={len(val)}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=settings.hf_token, trust_remote_code=settings.model_trust_remote_code)
    quant = None
    if use_cuda:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=settings.qlora_quant_type,
                                   bnb_4bit_use_double_quant=settings.qlora_use_double_quant,
                                   bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    model_kwargs = {
        "token": settings.hf_token,
        "num_labels": 3,
        "label2id": LABEL2ID,
        "id2label": {v:k for k,v in LABEL2ID.items()},
        "ignore_mismatched_sizes": True,
        "trust_remote_code": settings.model_trust_remote_code,
    }
    if quant is not None:
        model_kwargs.update({"quantization_config": quant, "device_map": "auto"})
    model = AutoModelForSequenceClassification.from_pretrained(model_id, **model_kwargs)
    if quant is not None:
        model = prepare_model_for_kbit_training(model)
    targets, modules_to_save = _peft_targets(model)
    model = get_peft_model(model, LoraConfig(
        r=settings.qlora_rank,
        lora_alpha=settings.qlora_alpha,
        lora_dropout=settings.qlora_dropout,
        bias="none",
        task_type="SEQ_CLS",
        target_modules=targets,
        modules_to_save=modules_to_save,
    ))
    def metrics(pred):
        labels = pred.label_ids; predictions = np.argmax(pred.predictions, axis=-1)
        p, r, f1, _ = precision_recall_fscore_support(labels, predictions, average="macro", zero_division=0)
        return {"macro_precision": p, "macro_recall": r, "macro_f1": f1, "accuracy": float(np.mean(labels == predictions))}
    args = TrainingArguments(output_dir=str(output), per_device_train_batch_size=settings.train_batch_size,
        per_device_eval_batch_size=settings.eval_batch_size, gradient_accumulation_steps=settings.gradient_accumulation_steps,
        learning_rate=settings.learning_rate, num_train_epochs=settings.num_train_epochs, max_steps=settings.max_train_steps or -1,
        warmup_ratio=settings.warmup_ratio, weight_decay=settings.weight_decay, logging_steps=settings.logging_steps,
        save_steps=settings.save_steps, eval_steps=settings.eval_steps, eval_strategy="steps", save_strategy="steps",
        load_best_model_at_end=True, metric_for_best_model="eval_macro_f1", greater_is_better=True,
        bf16=use_cuda and torch.cuda.is_bf16_supported(), fp16=use_cuda and not torch.cuda.is_bf16_supported(), gradient_checkpointing=use_cuda,
        report_to="none", seed=settings.random_seed)
    trainer = Trainer(model=model, args=args, train_dataset=_Dataset(train, tokenizer, settings.verifier_max_length),
                      eval_dataset=_Dataset(val, tokenizer, settings.verifier_max_length),
                      data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics)
    reset_cuda_peak(torch)
    trainer.train()
    training_evidence = collect_training_evidence(trainer, torch)
    output.mkdir(parents=True, exist_ok=True); trainer.model.save_pretrained(output); tokenizer.save_pretrained(output)
    adapter_artifact_sha256 = sha256_path(output)
    (output / "training_manifest.json").write_text(json.dumps({"base_model": model_id, "adapter_artifact_sha256_before_manifest": adapter_artifact_sha256, "train_examples": len(train),
        "validation_examples": len(val), "label2id": LABEL2ID, "sources": [settings.snli_dataset, settings.contractnli_dataset, settings.cuad_dataset],
        "dataset_revisions": settings.dataset_revisions,
        "lora_target_modules": targets, "modules_to_save": modules_to_save,
        "cpu_lora_fallback": not use_cuda,
        "raw_dataset_persisted": False,
        "train_label_distribution": dict(Counter(row["label"] for row in train)),
        "validation_label_distribution": dict(Counter(row["label"] for row in val)),
        "training_evidence": training_evidence,
        "runtime_manifest": runtime_manifest(settings)}, indent=2), encoding="utf-8")
    return output
