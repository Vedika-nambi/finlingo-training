from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Single canonical configuration for the seven-stage FinLingo++ pipeline.

    Dataset examples are always consumed with Hugging Face ``streaming=True``.
    No raw dataset, regulatory corpus, FAISS index, or uploaded document is
    persisted to project storage or S3. Model/adapter weights are executable
    artefacts and may be cached by Hugging Face when local execution is used.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False, env_ignore_empty=True
    )

    # App / API
    app_name: str = "FinLingo++"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    host: str = "127.0.0.1"
    port: int = 8000
    max_upload_mb: int = 30
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000"
    persist_reports: bool = False
    output_dir: Path = Path("reports")
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[3])

    # Credentials
    hf_token: str | None = None
    openai_api_key: str | None = None
    azure_openai_endpoint: str | None = None
    azure_openai_api_version: str | None = None

    # Execution. hf_endpoint is an AWS-free hosted alternative.
    model_backend: Literal["local", "hf_endpoint"] = "local"
    # Legacy single endpoint. Prefer task-specific URLs below so S2 and S5
    # cannot silently use the wrong merged model/adapter.
    hf_generation_endpoint_url: str | None = None
    hf_simplifier_endpoint_url: str | None = None
    hf_risk_endpoint_url: str | None = None
    hf_endpoint_supports_routing: bool = False
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    model_cache_dir: Path | None = None
    allow_base_models: bool = False
    model_trust_remote_code: bool = False
    release_causal_models_between_stages: bool = True

    # S1 parser
    parser_ocr_min_chars_per_page: int = 40
    parser_ocr_dpi: int = 250
    parser_min_clause_words: int = 3
    parser_max_pages: int = 500
    parser_max_clauses: int = 2_000

    # S2 Qwen + QLoRA
    # Model name is fully configurable. Switch to Qwen/Qwen2.5-3B-Instruct by
    # setting SIMPLIFIER_MODEL in .env.  Do not hardcode any model name in
    # training code; always read from settings.simplifier_model.
    simplifier_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    simplifier_adapter: str | None = None
    domain_warmup_adapter: str | None = None
    # simplifier_max_input_tokens governs the TOTAL sequence budget for the
    # tokenised chat-template prompt + assistant response during training and
    # inference.  512 is a safe default for consumer GPUs with limited VRAM.
    simplifier_max_input_tokens: int = 512
    simplification_source_max_words: int = 600
    simplifier_max_new_tokens: int = 256
    simplifier_temperature: float = 0.1
    simplifier_retries: int = 3
    simplifier_min_semantic_entailment: float = 0.75
    simplifier_fail_on_unaccepted: bool = False
    suppress_unaccepted_simplification: bool = True
    fk_generation_target: float = 8.0
    fk_acceptance_target: float = 9.0
    qlora_rank: int = 16
    qlora_alpha: int = 32
    qlora_dropout: float = 0.05
    qlora_use_double_quant: bool = True
    qlora_quant_type: Literal["nf4", "fp4"] = "nf4"
    # Per-stage training hyperparameters for the S2 Qwen simplifier.
    # These are independent of the shared train_batch_size / gradient_accumulation
    # fields so that verifier training is not accidentally changed when tuning S2.
    simplifier_batch_size: int = 1
    simplifier_gradient_accumulation_steps: int = 16
    # Precision flags for S2 training.  FP16 is the safe default for consumer
    # NVIDIA GPUs that do not support bfloat16 natively (e.g., RTX 30-series).
    # Set SIMPLIFIER_BF16=true and SIMPLIFIER_FP16=false on Ampere/Ada/Hopper.
    simplifier_fp16: bool = True
    simplifier_bf16: bool = False

    # S3 in-memory FAISS / BM25
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 384
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64
    top_k_retrieval: int = 8
    embedding_batch_size: int = 64
    regulatory_request_timeout: float = 45.0
    regulatory_max_chars_per_source: int = 500_000
    regulatory_max_pages_per_source: int = 20
    regulatory_min_chunk_tokens: int = 40
    regulatory_sources_path: Path = Path("configs/regulatory_sources.yaml")
    regulatory_urls_json: str = ""

    # S4
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    reranker_comparison_models: str = "cross-encoder/ms-marco-MiniLM-L-6-v2,cross-encoder/ms-marco-MiniLM-L-12-v2"
    reranker_batch_size: int = 16
    top_j_reranked: int = 5
    # Optional abstention gate. Leave unset to retain the proposal's top-j=5
    # behavior; set after calibration to drop obviously irrelevant evidence.
    reranker_min_score: float | None = None
    retrieval_query_mode: Literal["original", "simplified", "combined"] = "simplified"

    # S5
    risk_model: str | None = None
    risk_adapter: str | None = None
    risk_max_input_tokens: int = 4096
    risk_temperature: float = 0.0
    risk_max_new_tokens: int = 256
    risk_parse_retries: int = 2
    risk_abstain_label: str = "Needs Review"
    risk_require_adapter: bool = False
    risk_require_evidence_for_risk: bool = True
    risk_few_shot_path: Path = Path("configs/risk_few_shot.yaml")
    risk_taxonomy_path: Path = Path("configs/risk_taxonomy.yaml")
    risk_max_secondary_labels: int = 3

    # S6
    verifier_model: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    verifier_training_base_model: str = "microsoft/deberta-v3-large"
    verifier_adapter: str | None = None
    modernbert_model: str = "tasksource/ModernBERT-large-nli"
    modernbert_training_base_model: str = "answerdotai/ModernBERT-large"
    modernbert_adapter: str | None = None
    verifier_batch_size: int = 16
    verifier_max_length: int = 512
    faithfulness_tau: float = 0.75
    faithfulness_taus: str = "0.65,0.70,0.75,0.80"
    attribution_tau: float = 0.75
    faithfulness_primary_premise: Literal["retrieved_chunk", "source_clause", "dual"] = "retrieved_chunk"
    verifier_require_adapter: bool = True
    verifier_temperature: float = 1.0
    verifier_calibration_path: Path | None = None
    verifier_feedback_enabled: bool = False
    verifier_feedback_retries: int = 1

    # S2 semantic-preservation gate is intentionally independent of the final
    # S6 thesis verifier to avoid circular candidate selection/evaluation.
    s2_semantic_model: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    s2_semantic_adapter: str | None = None
    s2_semantic_require_adapter: bool = False

    # OpenAI judge / silver labels
    judge_model: str = "gpt-4o"
    silver_label_model: str = "gpt-4o"
    silver_label_batch_size: int = 8
    synthetic_nli_batch_size: int = 6
    openai_max_retries: int = 3
    # Optional, user-supplied current pricing for reproducible GPT-judge cost reporting.
    gpt_input_cost_per_million: float | None = None
    gpt_output_cost_per_million: float | None = None
    gpt_cost_currency: str = "USD"

    # Streaming datasets
    cuad_dataset: str = "theatticusproject/cuad-qa"
    cuad_config: str | None = None
    contractnli_dataset: str = "kiddothe2b/contract-nli"
    contractnli_configs: str = "contractnli_a,contractnli_b"
    snli_dataset: str = "stanfordnlp/snli"
    financebench_dataset: str = "PatronusAI/financebench"
    faithbench_url: str = "https://raw.githubusercontent.com/vectara/FaithBench/main/FaithBench.csv"
    faithbench_timeout: float = 60.0
    faithbench_max_examples: int = 500
    cfpb_dataset: str = "joey234/cfpb_complaints"
    edgar_dataset: str = "eloukas/edgar-corpus"
    edgar_config: str | None = "full"
    edgar_trust_remote_code: bool = False
    dataset_shuffle_buffer: int = 10_000
    random_seed: int = 42
    dataset_revisions_json: str = "{}"
    model_revisions_json: str = "{}"

    # QLoRA training
    domain_warmup_samples: int = 20_000
    domain_warmup_validation_samples: int = 1_000
    domain_warmup_adapter_output: Path = Path("models/stage2_domain_warmup_adapter")
    simplifier_train_samples: int = 30_000
    simplifier_validation_samples: int = 2_000
    simplifier_quality_objective: bool = True
    simplifier_quality_min_weight: float = 0.25
    simplifier_quality_sari_weight: float = 0.5
    simplifier_quality_nli_weight: float = 0.5
    verifier_train_samples: int = 30_000
    verifier_validation_samples: int = 2_000
    train_batch_size: int = 1
    eval_batch_size: int = 4
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-4
    num_train_epochs: float = 3.0
    max_train_steps: int | None = None
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    logging_steps: int = 10
    save_steps: int = 250
    eval_steps: int = 250
    simplifier_adapter_output: Path = Path("models/stage2_qlora_adapter")
    verifier_adapter_output: Path = Path("models/stage6_qlora_adapter")

    # Evaluation / FLB
    flb_size: int = 500
    flb_human_review_size: int = 100
    final_evaluation_require_all_human_review: bool = True
    final_evaluation_min_review_fraction: float = 1.0
    final_evaluation_allow_provisional_evidence: bool = False
    final_evaluation_require_risk_scores: bool = True
    flb_min_bertscore: float = 0.88
    bertscore_model: str = "roberta-large"
    flb_min_sari: float = 40.0
    flb_candidate_multiplier: int = 3
    flb_judge_min_score: int = 4
    target_risk_macro_f1: float = 0.75
    target_faithfulness_precision: float = 0.90
    target_faithfulness_recall: float = 0.80
    target_attribution_accuracy: float = 0.75
    target_hallucination_rate: float = 0.08
    finbert_model: str = "ProsusAI/finbert"
    finbert_train_samples: int = 1500
    selfcheck_samples: int = 5
    selfcheck_temperature: float = 0.8
    baseline_max_examples: int = 500
    bootstrap_samples: int = 1000
    financebench_max_examples: int = 150
    financebench_distractors: int = 7
    financebench_generation_model: str | None = None
    financebench_generation_adapter: str | None = None
    financebench_max_input_tokens: int = 4096
    financebench_temperature: float = 0.0

    @field_validator(
        "faithfulness_tau", "attribution_tau", "simplifier_temperature", "selfcheck_temperature",
        "simplifier_min_semantic_entailment",
        "qlora_dropout", "warmup_ratio", "weight_decay", "final_evaluation_min_review_fraction",
        "simplifier_quality_min_weight", "simplifier_quality_sari_weight", "simplifier_quality_nli_weight",
    )
    @classmethod
    def unit_interval(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("value must be in [0,1]")
        return value

    @model_validator(mode="after")
    def validate_pipeline(self) -> "Settings":
        if self.top_j_reranked > self.top_k_retrieval:
            raise ValueError("TOP_J_RERANKED cannot exceed TOP_K_RETRIEVAL")
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        if self.embedding_dimensions <= 0:
            raise ValueError("EMBEDDING_DIMENSIONS must be positive")
        if self.parser_ocr_dpi < 72:
            raise ValueError("PARSER_OCR_DPI must be at least 72")
        if self.parser_max_pages <= 0 or self.parser_max_clauses <= 0:
            raise ValueError("Parser page and clause limits must be positive")
        if self.verifier_temperature <= 0:
            raise ValueError("VERIFIER_TEMPERATURE must be positive")
        if self.risk_temperature < 0 or self.financebench_temperature < 0:
            raise ValueError("Generation temperatures cannot be negative")
        if self.verifier_feedback_retries < 0:
            raise ValueError("VERIFIER_FEEDBACK_RETRIES cannot be negative")
        if self.risk_max_secondary_labels < 0:
            raise ValueError("RISK_MAX_SECONDARY_LABELS cannot be negative")
        if self.reranker_min_score is not None and not isinstance(self.reranker_min_score, (int, float)):
            raise ValueError("RERANKER_MIN_SCORE must be numeric when set")
        if self.simplifier_quality_sari_weight + self.simplifier_quality_nli_weight <= 0:
            raise ValueError("At least one simplifier quality-objective weight must be positive")
        return self

    @property
    def cors_origins(self) -> list[str]:
        return [x.strip() for x in self.allowed_origins.split(",") if x.strip()]

    @property
    def tau_values(self) -> tuple[float, ...]:
        values = tuple(float(x.strip()) for x in self.faithfulness_taus.split(",") if x.strip())
        if not values or any(not 0 <= x <= 1 for x in values):
            raise ValueError("FAITHFULNESS_TAUS must contain values in [0,1]")
        return values

    @property
    def reranker_models(self) -> tuple[str, ...]:
        values = tuple(item.strip() for item in self.reranker_comparison_models.split(",") if item.strip())
        if not values:
            raise ValueError("RERANKER_COMPARISON_MODELS must contain at least one model")
        return values

    @property
    def regulatory_sources(self) -> list[dict[str, str]]:
        if self.regulatory_urls_json.strip():
            raw = json.loads(self.regulatory_urls_json)
        else:
            import yaml
            path = self.resolve(self.regulatory_sources_path)
            if not path.exists():
                raise ValueError(f"Regulatory sources file not found: {path}")
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            raw = payload.get("sources") or []
        required = {"source", "jurisdiction", "url"}
        if not isinstance(raw, list):
            raise ValueError("Regulatory sources must be a list")
        parsed = []
        for item in raw:
            if not isinstance(item, dict) or not required.issubset(item):
                raise ValueError(f"Every regulatory source must contain {sorted(required)}")
            parsed.append({str(key): str(value) for key, value in item.items()})
        return parsed

    @property
    def dataset_revisions(self) -> dict[str, str]:
        raw = json.loads(self.dataset_revisions_json)
        if not isinstance(raw, dict):
            raise ValueError("DATASET_REVISIONS_JSON must be a JSON object")
        return {str(dataset): str(revision) for dataset, revision in raw.items() if str(revision).strip()}

    def dataset_revision(self, dataset_id: str) -> str | None:
        return self.dataset_revisions.get(dataset_id)

    @property
    def model_revisions(self) -> dict[str, str]:
        raw = json.loads(self.model_revisions_json)
        if not isinstance(raw, dict):
            raise ValueError("MODEL_REVISIONS_JSON must be a JSON object")
        return {str(model): str(revision) for model, revision in raw.items() if str(revision).strip()}

    def model_revision(self, model_id: str) -> str | None:
        return self.model_revisions.get(model_id)

    def endpoint_for(self, purpose: str) -> str | None:
        if purpose.startswith("S2"):
            return self.hf_simplifier_endpoint_url or self.hf_generation_endpoint_url
        if purpose.startswith("S5"):
            return self.hf_risk_endpoint_url or self.hf_generation_endpoint_url
        return self.hf_generation_endpoint_url

    def resolve(self, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (self.project_root / path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
