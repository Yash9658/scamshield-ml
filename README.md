# ScamShield-ML

**Cascade phishing & scam triage engine** combining deterministic URL/OTP rules, classical ML (`XGBoost` + `MiniLM` embeddings), a lazy **INT8 quantized `ONNX` Transformer** (`DistilBERT`), **`FAISS`** template similarity matching, **`SHAP`** feature attribution, and an optional **Gemini** zero-shot benchmark & grounded analyst brief — served via `FastAPI` with pluggable `local | s3 | hf` artifact loading and **zero PyTorch at serving time**.

## Live AWS Deployment (`ap-south-1` Mumbai)
- **Interactive UI (Streamlit Cloud):** https://scamshield-ml-cfr9eql7mzobgrkzgupsak.streamlit.app/
- **API Docs (Swagger):** http://13.200.235.42/docs
- **Health Check:** http://13.200.235.42/health (`engine_loaded: true`, `artifact_source: "s3"`, `faiss_vectors: 4979`)
- **Stack:** `EC2 (t3.micro + 2 GB swap)` · `Nginx` reverse proxy · non-root `Docker` (`ONNX Runtime`, zero PyTorch) · private **`S3`** bucket loaded via least-privilege **`IAM` role (`ScamShieldEC2Role`, zero hardcoded AWS keys)**
- **Verified live route latencies (smoke test):**
  - `L1_RULES` (OTP + IP URL): `SCAM (0.99)` in **`0.52 ms`**
  - `L2_FAST_SAFE` / `L2_FAST_SCAM` (warm): **`~7–15 ms`**
  - `L3_CASCADE` (ambiguous invoice email rescued by `DistilBERT INT8`): `XGBoost 0.1017 → DistilBERT 0.0002 → BENIGN (0.0459)` in **`28.5 ms`**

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

## Verified Results (Colab T4 + CPU INT8 ONNX Benchmark)

Evaluated on **`22,644` deduplicated real English messages** (`5,574` UCI SMS Spam + `18,650` `zefang-liu/phishing-email-dataset` → dropped `19` empty, **`533` conflicting-label**, `1,028` exact duplicates) split across **`19,029` unique `template_group`s** with **zero train/val/test group overlap** (`train: 16,041`, `val: 3,363`, `test: 3,240`).

### Held-Out Test Ablation (`3,240` unseen messages, `1,068` scam/phishing)

| Model / Stage | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC | `mean` / `p50` / `p95` Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 Rules Only | `67.81%` | **`100.00%`** | `2.34%` | `0.0457` | **`0.00%`** | — | — | `~0 ms` |
| LogisticRegression Baseline | `93.73%` | `96.36%` | `84.18%` | `0.8986` | `1.57%` | `0.9878` | `0.9750` | — |
| XGBoost Standalone *(5-fold `GroupKFold` CV F1: `0.9412 ± 0.0049`)* | `96.57%` | `96.41%` | `93.07%` | `0.9471` | `1.70%` | `0.9938` | `0.9886` | — |
| DistilBERT INT8 ONNX (standalone) | `98.49%` | `97.13%` | **`98.31%`** | `0.9772` | `1.43%` | **`0.9983`** | **`0.9969`** | `111.7` / `118.1` / `229.5 ms` |
| **Full Cascade (L1–L4, calibrated `thr=0.5678`)** | **`98.61%`** | **`97.67%`** | `98.13%` | **`0.9790`** | **`1.15%`** | `0.9961` | `0.9925` | **`46.3` / `32.3` / `202.7 ms`** |

*(Source: [results/metrics.json](results/metrics.json), [results/eda_summary.json](results/eda_summary.json), [results/transformer_export_meta.json](results/transformer_export_meta.json). Optional Gemini zero-shot benchmark not yet run.)*

### Headline Engineering Takeaways
- **Higher accuracy & F1, `3.7×` lower median CPU latency:** Full Cascade **beats standalone `DistilBERT`** on Accuracy (`98.61%` vs `98.49%`), Precision (`97.67%` vs `97.13%`), F1 (`0.9790` vs `0.9772`), and FPR (`1.15%` vs `1.43%` — `25` vs `31` false positives) while cutting `p50` latency **`118.1 ms → 32.3 ms`** (`mean` **`111.7 ms → 46.3 ms`**, `-58.6%`).
- **Only `15.12%` of traffic hits `DistilBERT`:**
  - `L1_RULES`: `25` (`0.77%`) — `25/25 = 100%` precision, `0` false positives
  - `L2_FAST_SAFE`: `1,863` (`57.50%`)
  - `L2_FAST_SCAM`: `862` (`26.60%`)
  - `L3_CASCADE`: **`490` (`15.12%`)**
- **INT8 ONNX quantization (zero PyTorch at serving):**
  - `distilbert-base-uncased`: **`267.96 MB → 67.38 MB` (`-74.9%`)** with `val` ROC-AUC **`0.9985 → 0.9984`** (`-0.0001`) and `val` F1 `@0.5` `0.9768 → 0.9743`.
  - `all-MiniLM-L6-v2`: **`90.9 MB → 23.03 MB` (`~75%` smaller)**.
  - Total production `artifacts/` bundle (including `7.65 MB` `FAISS` index & `1.14 MB` `XGBoost`): **`~102 MB`**.
- **Honest generalization & trade-offs:**
  - Ensemble threshold calibrated on `val` (`FPR=0.84%`, `F1=0.9786`) generalized cleanly to unseen `test` (`FPR=1.15%`, `F1=0.9790` — `0.0004` F1 gap).
  - Standalone `DistilBERT` keeps slightly higher ranking AUC (`0.9983` vs `0.9961`) because fast-exited `L2` rows emit `XGBoost` probabilities across the score spectrum, while the cascade achieves better thresholded `F1` and `FPR`.
  - Benign emails show higher mean `url_count` (`0.69` vs `0.39`) due to link-heavy legitimate digests vs. linkless SMS/OTP scams, whereas `credential_hits` is **`34×` higher** in scams (`0.176` vs `0.005`) and `urgency_hits` is `4.2×` higher — proving why combining semantic embeddings + lexical signals + transformer beats URL-only rules.

### Plots

![EDA Overview](results/eda_overview.png)
![Cascade Test Confusion Matrix](results/confusion_matrix.png)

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
