"""Train baseline LogisticRegression + XGBoost, export MiniLM INT8 ONNX & FAISS index.

Includes pure-NumPy fixed-FPR threshold calibration so tests run without scikit-learn.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.config import load_config
from src.features.extractor import (
    combine_features,
    extract_tabular_batch,
)
from src.models.faiss_index import build_and_save_faiss_index


def calibrate_threshold_at_max_fpr(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    max_fpr: float = 0.01,
) -> dict[str, float]:
    """Pick the lowest threshold achieving FPR <= max_fpr that maximizes recall/F1."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_scores = np.asarray(y_scores, dtype=np.float64)
    neg_total = max(1, int((y_true == 0).sum()))
    pos_total = max(1, int((y_true == 1).sum()))

    candidates = np.unique(np.concatenate([np.linspace(0.05, 0.99, 189), y_scores]))
    best = {"threshold": 0.95, "fpr": 0.0, "recall": 0.0, "precision": 0.0, "f1": 0.0}
    for thr in candidates:
        preds = (y_scores >= thr).astype(np.int32)
        fp = int(((preds == 1) & (y_true == 0)).sum())
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fpr = fp / neg_total
        if fpr > max_fpr:
            continue
        recall = tp / pos_total
        precision = tp / max(1, tp + fp)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        if (f1 > best["f1"]) or (f1 == best["f1"] and recall > best["recall"]):
            best = {
                "threshold": round(float(thr), 4),
                "fpr": round(float(fpr), 4),
                "recall": round(float(recall), 4),
                "precision": round(float(precision), 4),
                "f1": round(float(f1), 4),
            }
    return best


def export_minilm_int8_onnx(model_name: str, onnx_out: Path, tok_out: Path, max_len: int) -> None:
    """Export MiniLM encoder to INT8 dynamic-quantized ONNX + tokenizer.json."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel, AutoTokenizer

    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    fp32_tmp = onnx_out.with_suffix(".fp32.onnx")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    dummy = tokenizer(
        ["Sample message for ONNX export"],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_len,
    )
    inputs = (dummy["input_ids"], dummy["attention_mask"])

    with torch.no_grad():
        torch.onnx.export(
            model,
            inputs,
            str(fp32_tmp),
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "last_hidden_state": {0: "batch", 1: "seq"},
            },
            opset_version=14,
            dynamo=False,
        )

    quantize_dynamic(str(fp32_tmp), str(onnx_out), weight_type=QuantType.QInt8)
    fp32_tmp.unlink(missing_ok=True)
    tokenizer.backend_tokenizer.save(str(tok_out))
    print(f"Exported MiniLM INT8 ONNX ({onnx_out.stat().st_size / 1e6:.2f} MB) -> {onnx_out}")


def _embed_with_onnx(onnx_path: Path, tok_path: Path, texts: list[str], max_len: int) -> np.ndarray:
    from src.models.onnx_embedder import OnnxMiniLMEmbedder

    emb = OnnxMiniLMEmbedder(onnx_path, tok_path, max_len=max_len)
    chunks = []
    batch_size = 64
    for i in range(0, len(texts), batch_size):
        chunks.append(emb.encode(texts[i : i + batch_size]))
    return np.vstack(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train tabular + embedding ScamShield models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--no-embeddings", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import joblib
    import pandas as pd
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    cfg = load_config()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.data_dir / "train.csv")
    val_df = pd.read_csv(args.data_dir / "val.csv")

    tr_texts = train_df["text"].astype(str).tolist()
    va_texts = val_df["text"].astype(str).tolist()
    y_train = train_df["label"].astype(int).to_numpy()
    y_val = val_df["label"].astype(int).to_numpy()
    groups = train_df["template_group"].astype(str).to_numpy()

    X_tr_tab = extract_tabular_batch(tr_texts)
    X_va_tab = extract_tabular_batch(va_texts)

    tr_embs = va_embs = None
    if not args.no_embeddings:
        emb_onnx = args.out_dir / cfg["artifacts"]["files"]["embedder_onnx"]
        emb_tok = args.out_dir / cfg["artifacts"]["files"]["embedder_tokenizer"]
        if not emb_onnx.exists() or not emb_tok.exists():
            export_minilm_int8_onnx(
                cfg["models"]["embedding_model"],
                emb_onnx,
                emb_tok,
                int(cfg["models"]["embedding_max_len"]),
            )
        tr_embs = _embed_with_onnx(
            emb_onnx, emb_tok, tr_texts, int(cfg["models"]["embedding_max_len"])
        )
        va_embs = _embed_with_onnx(
            emb_onnx, emb_tok, va_texts, int(cfg["models"]["embedding_max_len"])
        )

        # Build FAISS index strictly from TRAIN positive (scam) rows (zero val/test leakage!)
        pos_mask = y_train == 1
        scam_meta = [
            {"preview": str(t)[:140], "source": str(s)}
            for t, s, flag in zip(tr_texts, train_df["source"], pos_mask, strict=False)
            if flag
        ]
        n_vec = build_and_save_faiss_index(
            tr_embs[pos_mask],
            scam_meta,
            args.out_dir / cfg["artifacts"]["files"]["faiss_index"],
            args.out_dir / cfg["artifacts"]["files"]["faiss_meta"],
        )
        print(f"Built FAISS scam index with {n_vec} training vectors.")

    X_train = combine_features(X_tr_tab, tr_embs)
    X_val = combine_features(X_va_tab, va_embs)

    # Fit scaler strictly on train
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    joblib.dump(scaler, args.out_dir / cfg["artifacts"]["files"]["scaler"])

    # Baseline: Logistic Regression
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=args.seed)
    logreg.fit(X_train_s, y_train)
    lr_val_probs = logreg.predict_proba(X_val_s)[:, 1]
    joblib.dump(logreg, args.out_dir / cfg["artifacts"]["files"]["logreg_baseline"])
    print(
        f"LogReg Val | ROC-AUC={roc_auc_score(y_val, lr_val_probs):.4f} "
        f"PR-AUC={average_precision_score(y_val, lr_val_probs):.4f}"
    )

    # Primary L2: XGBoost with GroupKFold CV
    neg_count = int((y_train == 0).sum())
    pos_count = max(1, int((y_train == 1).sum()))
    scale_pos = neg_count / pos_count

    gkf = GroupKFold(n_splits=5)
    cv_f1s = []
    for tr_idx, hold_idx in gkf.split(X_train_s, y_train, groups=groups):
        fold_model = xgb.XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.75,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=args.seed,
            n_jobs=-1,
        )
        fold_model.fit(X_train_s[tr_idx], y_train[tr_idx])
        fold_probs = fold_model.predict_proba(X_train_s[hold_idx])[:, 1]
        cv_f1s.append(f1_score(y_train[hold_idx], (fold_probs >= 0.5).astype(int)))

    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.75,
        scale_pos_weight=scale_pos,
        eval_metric="logloss",
        random_state=args.seed,
        n_jobs=-1,
    )
    xgb_model.fit(X_train_s, y_train)
    xgb_val_probs = xgb_model.predict_proba(X_val_s)[:, 1]
    xgb_model.save_model(str(args.out_dir / cfg["artifacts"]["files"]["xgb_model"]))

    max_fpr = float(cfg["models"].get("target_fpr", 0.01))
    xgb_cal = calibrate_threshold_at_max_fpr(y_val, xgb_val_probs, max_fpr=max_fpr)
    lr_cal = calibrate_threshold_at_max_fpr(y_val, lr_val_probs, max_fpr=max_fpr)

    thresholds = {
        "target_fpr": max_fpr,
        "xgb_only_threshold": xgb_cal["threshold"],
        "logreg_threshold": lr_cal["threshold"],
        "xgb_cv_f1_mean": round(float(np.mean(cv_f1s)), 4),
        "xgb_cv_f1_std": round(float(np.std(cv_f1s)), 4),
        "xgb_val_roc_auc": round(float(roc_auc_score(y_val, xgb_val_probs)), 4),
        "xgb_val_pr_auc": round(float(average_precision_score(y_val, xgb_val_probs)), 4),
        "xgb_val_calibrated": xgb_cal,
        "logreg_val_calibrated": lr_cal,
        "final_threshold": xgb_cal["threshold"],
        "w_xgb": float(cfg["cascade"]["w_xgb"]),
        "w_transformer": float(cfg["cascade"]["w_transformer"]),
    }
    (args.out_dir / cfg["artifacts"]["files"]["thresholds"]).write_text(
        json.dumps(thresholds, indent=2), encoding="utf-8"
    )
    print(json.dumps(thresholds, indent=2))


if __name__ == "__main__":
    main()
