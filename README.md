# FinLingo++ — Simple Run Guide

FinLingo++ is the seven-stage thesis pipeline:

`Document → Simplification → Retrieval → Reranking → Risk Classification → Faithfulness Verification → Report`

The code streams datasets from Hugging Face, fetches regulatory sources from their public URLs, and does not use AWS or S3.

## 1. Requirements

- Python 3.10+
- GPU recommended for QLoRA training; CPU fallback is supported for smaller-scale runs
- Node.js 20.19+ or 22.12+
- Tesseract OCR for scanned PDFs
- Hugging Face token
- OpenAI API key

## 2. Install the project

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

Build the frontend once:

```powershell
cd frontend-react
npm ci
npm run build
cd ..
```

## 3. Configure `.env`

Open `.env` and add at least:

```env
HF_TOKEN=hf_your_token
OPENAI_API_KEY=sk_your_key
```

For the final thesis run, also add the exact Hugging Face dataset and model revisions used in your experiments. Do not commit `.env` or share your keys.

## 4. Check the environment

```powershell
python main.py stream-check
python main.py preflight
```

- `stream-check` confirms that each configured dataset can be read through the API.
- `preflight` checks credentials, models, adapters, calibration, and configuration.

Fix any reported error before training.

## 5. First-time training and experiment run

Use this command to run the full research workflow; GPU is recommended:

```powershell
python main.py research-run --train --file "path\to\sample.pdf" --review-all --output-dir reports
```

This performs:

1. EDGAR domain warm-up
2. S2 simplifier QLoRA training
3. S6 DeBERTa verifier training
4. ModernBERT comparator training
5. Verifier calibration
6. EDA and dataset checks
7. S1–S7 document analysis
8. RQ1–RQ3 evaluation
9. Five ablations
10. Reranker and retrieval comparisons
11. Multi-verifier comparison
12. RQ4 failure analysis
13. FinanceBench retrieval evaluation

The default benchmark size is taken from `FLB_SIZE` in `.env` and is normally 500 unique clauses.

Training outputs are saved under:

```text
models/
```

Experiment outputs are saved under:

```text
reports/
```

The run status is written to:

```text
reports/research_run_status.json
```

## 6. Complete the human review file

The first run creates:

```text
reports/flb_human_review.csv
```

This file must be reviewed and completed before the results are treated as final thesis results. Do not leave required labels blank and do not treat automatically generated labels as final human ground truth.

Check reviewer agreement with:

```powershell
python main.py score-review reports/flb_human_review.csv
```

## 7. Run the strict final evaluation

After the adapters are trained, calibration exists, and the review CSV is complete, run:

```powershell
python main.py evaluate-trained --file "path\to\sample.pdf" --review-file reports/flb_human_review.csv --final --output-dir reports\final
```

This is the final command to use for thesis results. It does not retrain the models.

Confirm that:

- no phase is marked `error`;
- the strict preflight passes;
- the evaluation uses all reviewed FLB rows;
- SARI, BERTScore, FK Grade, risk macro-F1, faithfulness precision/recall, attribution accuracy, and unsupported-sentence rate are present;
- all five ablations and model comparisons are present;
- model/dataset revisions and configuration are recorded.

## 8. Run the web application

```powershell
python main.py serve
```

Open:

```text
http://127.0.0.1:8000
```

## 9. Analyse one document from the command line

```powershell
python main.py analyse "path\to\document.pdf" --output reports\document_report.json
```

Supported inputs:

- PDF
- scanned PDF through Tesseract OCR
- DOCX
- TXT

## 10. Do I need to train again?

No. Train once and keep the folders under `models/`.

Run training again only when you intentionally change something important, such as:

- the training dataset or split;
- the base model;
- QLoRA parameters;
- training parameters;
- the risk taxonomy;
- the verifier training data.

For normal evaluation, document analysis, and the web application, reuse the saved adapters and run `evaluate-trained`, `analyse`, or `serve`.

## 11. Useful commands

```powershell
# Run all automated tests
pytest

# Strict final requirement check
python main.py preflight --final

# Aggregate EDA only
python main.py eda --sample-size 2000

# Leakage audit
python main.py leakage-check --sample-size 5000

# Threshold evaluation
python main.py tau-sweep

# Five ablations
python main.py ablations

# DeBERTa vs ModernBERT vs GPT judge
python main.py multiverifier

# MiniLM L-6 vs L-12
python main.py reranker-comparison

# Original vs simplified vs combined retrieval query
python main.py retrieval-query-ablation

# RQ4 failure analysis
python main.py failure-analysis
```

## 12. Stage 2 Qwen QLoRA simplifier

The Stage 2 simplification model uses `Qwen/Qwen2.5-1.5B-Instruct` fine-tuned with 4-bit QLoRA. The model name is fully configurable via `.env`; no model name is hardcoded in the training script.

### Switching models

Open `.env` and change:

```env
# Default — fits in ~3 GiB VRAM (4-bit QLoRA)
SIMPLIFIER_MODEL=Qwen/Qwen2.5-1.5B-Instruct

# Larger variant — requires ~5 GiB VRAM
SIMPLIFIER_MODEL=Qwen/Qwen2.5-3B-Instruct
```

No code change is needed. Run `python main.py train-simplifier` again after switching.

### Key training settings in `.env`

```env
SIMPLIFIER_MAX_LENGTH=512           # sequence budget (raise to 1024 if VRAM allows)
SIMPLIFIER_BATCH_SIZE=1             # per-device batch size
SIMPLIFIER_GRADIENT_ACCUMULATION_STEPS=16
SIMPLIFIER_FP16=true                # RTX 20/30-series; set false and BF16=true for RTX 40-series
SIMPLIFIER_BF16=false
QLORA_RANK=16
QLORA_ALPHA=32
QLORA_DROPOUT=0.05
BNB_4BIT_QUANT_TYPE=nf4
BNB_4BIT_USE_DOUBLE_QUANT=true
```

### Smoke test (technical validation only — NOT thesis results)

This runs 1 training step on a tiny sample to verify the training stack works end-to-end. Results from a smoke test must never be used as thesis evidence.

```powershell
# In .env, temporarily set:
#   SIMPLIFIER_TRAIN_SAMPLES=20
#   SIMPLIFIER_VALIDATION_SAMPLES=5
#   MAX_TRAIN_STEPS=1
python main.py train-simplifier
```

### Full Stage 2 training

```powershell
python main.py train-simplifier
```

The adapter is saved to `models/stage2_qlora_adapter`.

### Resume from checkpoint

Set `SIMPLIFIER_ADAPTER=models/stage2_qlora_adapter/checkpoint-NNN` in `.env` and re-run the training command. The trainer resumes from that checkpoint.

---

## 13. Four-system model comparison

The `compare-models` command evaluates four systems on the same held-out examples and exports results to CSV, JSON, and Markdown.

### What each profile means

| Profile | S2 adapter | RAG (S3–S4) | S5 Risk | S6 Verifier |
|---|---|---|---|---|
| `base_qwen` | none (zero-shot) | no | no | no |
| `finetuned_qwen` | trained adapter | no | no | no |
| `qwen_rag_no_verifier` | trained adapter | yes | yes | no |
| `full_finlingo` | trained adapter | yes | yes | yes |

### Prerequisites

Before running `compare-models`, you need:

1. Trained Stage 2 adapter: `python main.py train-simplifier`
2. Trained Stage 6 verifier: `python main.py train-verifier`
3. Verifier calibration: `python main.py calibrate-verifier`

### Smoke test (10 examples — technical validation only)

```powershell
python main.py compare-models --max-examples 10 --output-dir reports\comparison_smoke
```

Results in this directory are labelled as smoke-test output and must not be used as thesis evidence.

### Full comparison run

```powershell
python main.py compare-models --output-dir reports\comparison
```

With a completed human review file for final faithfulness metrics:

```powershell
python main.py compare-models --output-dir reports\comparison --review-file reports\flb_human_review.csv
```

Skip bootstrap significance tests (faster):

```powershell
python main.py compare-models --output-dir reports\comparison --skip-statistical-tests
```

### Expected output files

```text
reports/comparison/model_comparison.csv   — flat metrics table
reports/comparison/model_comparison.json  — full results with CIs and provenance
reports/comparison/model_comparison.md    — human-readable Markdown report
```

### Interpreting N/A metrics

- Faithfulness precision, recall, F1, and hallucination rate are marked `N/A` for profiles that do not run Stage 6.
- `unsupported_rate` is the fraction of generated sentences below the faithfulness threshold. It is **not** a proven hallucination rate without independent human ground-truth labels.
- Risk Macro-F1 is `N/A` for `base_qwen` and `finetuned_qwen` because Stage 5 is not run.

### Using a human review file

Pass `--review-file reports/flb_human_review.csv` to apply adjudicated labels before scoring. Final faithfulness metrics require this file. Without it, faithfulness scores are marked provisional.

---

## Important notes

- Public FCA, EUR-Lex, CFPB, and FaithBench sources do not require the Hugging Face token.
- Hugging Face datasets use `HF_TOKEN` and streaming mode.
- OpenAI embeddings, silver-label generation, and optional judging use `OPENAI_API_KEY` and may incur API cost.
- The system is a research prototype and does not provide legal or financial advice.
- Final thesis scores must come from the completed run outputs; the repository does not contain fabricated results.
