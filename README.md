# ScamShield-ML

**Cascade phishing & scam triage engine** combining deterministic URL/OTP rules, classical ML (`XGBoost` + `MiniLM` embeddings), a lazy **INT8 quantized `ONNX` Transformer** (`DistilBERT`), **`FAISS`** template similarity matching, **`SHAP`** feature attribution, and an optional **Gemini** zero-shot benchmark & grounded analyst brief — served via `FastAPI` with pluggable `local | s3 | hf` artifact loading and **zero PyTorch at serving time**.

## Architecture

```mermaid
flowchart LR
    A["Incoming SMS / Email"] --> B["L1: Deterministic URL & OTP Rules (~0 ms)"]
    B -- "high-precision hit" --> Z["SCAM Verdict"]
    B -- "pass" --> C["L2: 22 URL/Lexical Signals + MiniLM INT8 ONNX (384-d) -> XGBoost"]
    C -- "score <= 0.10 & no FAISS hit" --> Y["BENIGN (fast exit)"]
    C -- "score >= 0.90" --> Z
    C -- "uncertain band (0.10 - 0.90)" --> D["L3: Lazy DistilBERT INT8 ONNX"]
    D --> E["L4: Calibrated Ensemble + FAISS Bonus + SHAP Top-5"]
    E --> F["Optional: Redis Campaign Escalation + Gemini Grounded Brief"]
```

## Key Engineering Highlights
- **Leakage-free real-data pipeline (`src/data/dataset_builder.py`):** Combines **UCI SMS Spam Collection** (`5,574` real English SMS) + **`zefang-liu/phishing-email-dataset`** (`18,650` real English emails via `--include-phishing-emails`, plus optional `--extra-csv`), performs exact/conflict dedup and `4,000`-char alignment, and applies **`GroupShuffleSplit`** on strict domain / masked-template groups so spam campaigns never leak across splits.
- **Reproducible `Pandas` EDA (`src/data/eda.py`):** Saves `results/eda_summary.json` (including explicit train/val/test group-overlap assertions) and `results/eda_overview.png`.
- **Fixed-FPR threshold calibration (`src/training/train_tabular.py`):** Calibrates decision thresholds on validation data to keep **false-positive rate `<= 1%`** (blocking legitimate bank/work messages is costly).
- **Lean, PyTorch-free serving image (`Dockerfile`):** Exports both `MiniLM` and `DistilBERT` to **INT8 dynamic-quantized `ONNX`** (`dynamo=False`) and runs inference purely via `onnxruntime` + `tokenizers` inside a non-root container (`scamshield`).
- **Session-safe scaling (`src/pipeline/session.py`):** Uses **Redis** when `REDIS_URL` is configured (safe across multiple workers) and TTL-bounded in-memory tracking for single-worker deployments (`--workers 1`).
- **Privacy-safe audit logs (`src/api/main.py`):** Logs SHA-256 prefix, message length, cascade route, score, and latency — **never raw user message text**.
- **Pluggable AWS/HF artifacts (`src/models/artifacts.py`):** `ARTIFACT_SOURCE=local | s3 | hf` with EC2 IAM role support and pinned `HF_REVISION` warning.

## Repository Layout

```text
scamshield-ml/
├── configs/config.yaml                # Single source of truth for thresholds & paths
├── src/
│   ├── data/                          # Deduplication, GroupShuffleSplit & Pandas EDA
│   ├── features/                      # Safe URL parser, L1 rules & 22-dim extractor
│   ├── models/                        # ONNX embedder/classifier, FAISS, SHAP, S3/HF loader
│   ├── pipeline/                      # Cascade engine, Redis session tracker, Gemini brief
│   ├── training/                      # LogReg/XGBoost, DistilBERT INT8 ONNX & ablation eval
│   └── api/                           # FastAPI service, Pydantic schemas, auth & rate limit
├── eval/benchmark_gemini.py           # Gemini zero-shot vs. Cascade ML benchmark
├── app/streamlit_app.py               # Interactive dark-mode-safe demo UI
├── notebooks/train_and_eval_colab.ipynb
├── nginx/default.conf                 # EC2 reverse proxy config
└── .github/workflows/                 # CI (ruff + pytest + Docker) & AWS OIDC deploy
```

## Verified Results *(Pending First Colab Run)*

> No metrics are hardcoded before training. Run `notebooks/train_and_eval_colab.ipynb` on a free Google Colab T4 GPU to generate authoritative `results/metrics.json`, `results/eda_summary.json`, `results/confusion_matrix.png`, and `results/gemini_benchmark.json`, then copy the verified numbers here.

| Model / Stage | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC | `p50` / `p95` Latency | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| L1 Rules Only | TBD | TBD | TBD | TBD | — | — | TBD | High-precision fast block |
| LogisticRegression Baseline | TBD | TBD | TBD | TBD | TBD | TBD | TBD | Linear benchmark |
| XGBoost Standalone | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 5-fold `GroupKFold` CV |
| DistilBERT INT8 ONNX | TBD | TBD | TBD | TBD | TBD | TBD | TBD | FP32 → INT8 quantized |
| **Full Cascade (L1–L4)** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | `%` routed to L3: TBD |
| Gemini Zero-Shot (sample) | TBD | TBD | TBD | TBD | — | — | TBD | Cost / 10k msgs: TBD |

## Quick Start

### 1. Train & Evaluate (Free Google Colab T4)
Open `notebooks/train_and_eval_colab.ipynb` in Colab (GPU runtime: `T4`), run all cells, then:
- Commit `results/*.json` and `results/*.png` to GitHub.
- Upload `artifacts/` (gitignored) to **Amazon S3** or a private/public **HuggingFace Hub** repo.

### 2. Run Locally with Docker Compose
```bash
cp .env.example .env
# Place downloaded artifacts/ in ./artifacts/
docker compose up --build
# API docs: http://localhost:8000/docs | UI: http://localhost:8501
```

### 3. Deploy to AWS (`S3` + `ECR` + `EC2`, billing-safe checklist)
1. **First**, check your Free Tier eligibility/credits in the AWS Billing Console and create a **`$1`–`$5` Budget Alert**.
2. Create an **S3 bucket** (upload `artifacts/` under `s3://<bucket>/scamshield/v1/`) and an **ECR repository**.
3. Launch a small **EC2** instance with an IAM role granting read-only access to that S3 prefix + ECR pull (add `2 GB` swap if using a `1 GB` RAM instance), install Docker + `nginx/default.conf`, and enable HTTPS (e.g., Caddy/Certbot).
4. Configure GitHub OIDC (`AWS_ROLE_TO_ASSUME`) + repo variables (`AWS_REGION`, `ECR_REPOSITORY`, `S3_BUCKET`, `S3_PREFIX`) and trigger **Actions → Deploy to AWS (ECR + EC2)**.

### 4. Tests & Linting
```bash
ruff check src eval app tests
TESTING=1 pytest -v
```

## License
MIT — see [LICENSE](LICENSE).
