"""Unified held-out evaluation & ablation suite -> results/metrics.json."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.config import load_config
from src.features.extractor import combine_features, extract_tabular_batch
from src.features.signals import evaluate_signals
from src.pipeline.engine import ScamShieldEngine
from src.training.train_tabular import calibrate_threshold_at_max_fpr


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Pure-NumPy binary classification summary (no external dependency required)."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.int32)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / max(1, fp + tn)
    acc = (tp + tn) / max(1, len(y_true))
    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "fpr": round(float(fpr), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def latency_summary(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all stages on held-out test set.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    import joblib
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    cfg = load_config()
    cfg["artifacts"]["source"] = "local"
    cfg["artifacts"]["local_dir"] = str(args.artifacts_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    val_df = pd.read_csv(args.data_dir / "val.csv")
    test_df = pd.read_csv(args.data_dir / "test.csv")
    te_texts = test_df["text"].astype(str).tolist()
    y_test = test_df["label"].astype(int).to_numpy()
    y_val = val_df["label"].astype(int).to_numpy()

    engine = ScamShieldEngine.from_config(cfg)
    thresholds_path = args.artifacts_dir / cfg["artifacts"]["files"]["thresholds"]
    thr_data = json.loads(thresholds_path.read_text(encoding="utf-8"))
    max_fpr = float(cfg["models"].get("target_fpr", 0.01))

    # 1) L1 rules only
    l1_preds = np.array([int(evaluate_signals(t).hard_block) for t in te_texts])
    ablation: dict[str, Any] = {"l1_rules_only": binary_metrics(y_test, l1_preds)}

    # 2) LogisticRegression baseline + 3) XGBoost standalone
    te_tab = extract_tabular_batch(te_texts)
    te_embs = (
        np.vstack(
            [engine.embedder.encode(te_texts[i : i + 64]) for i in range(0, len(te_texts), 64)]
        )
        if engine.embedder is not None
        else None
    )
    X_test = combine_features(te_tab, te_embs)
    X_test_s = engine.scaler.transform(X_test) if engine.scaler is not None else X_test

    logreg = joblib.load(args.artifacts_dir / cfg["artifacts"]["files"]["logreg_baseline"])
    lr_probs = logreg.predict_proba(X_test_s)[:, 1]
    lr_metrics = binary_metrics(y_test, (lr_probs >= thr_data["logreg_threshold"]).astype(int))
    lr_metrics["roc_auc"] = round(float(roc_auc_score(y_test, lr_probs)), 4)
    lr_metrics["pr_auc"] = round(float(average_precision_score(y_test, lr_probs)), 4)
    ablation["logreg_baseline"] = lr_metrics

    xgb_probs = engine.xgb_model.predict_proba(X_test_s)[:, 1]
    xgb_metrics = binary_metrics(y_test, (xgb_probs >= thr_data["xgb_only_threshold"]).astype(int))
    xgb_metrics["roc_auc"] = round(float(roc_auc_score(y_test, xgb_probs)), 4)
    xgb_metrics["pr_auc"] = round(float(average_precision_score(y_test, xgb_probs)), 4)
    ablation["xgboost_standalone"] = xgb_metrics

    # 4) Transformer standalone + recalibrate ensemble threshold on val
    if engine.transformer is not None:
        tx_lat: list[float] = []
        tx_probs_list = []
        for t in te_texts:
            t0 = time.perf_counter()
            tx_probs_list.append(engine.transformer.predict_proba(t))
            tx_lat.append((time.perf_counter() - t0) * 1000.0)
        tx_probs = np.asarray(tx_probs_list, dtype=np.float64)
        tx_metrics = binary_metrics(y_test, (tx_probs >= 0.5).astype(int))
        tx_metrics["roc_auc"] = round(float(roc_auc_score(y_test, tx_probs)), 4)
        tx_metrics["pr_auc"] = round(float(average_precision_score(y_test, tx_probs)), 4)
        tx_metrics["latency"] = latency_summary(tx_lat)
        ablation["transformer_int8_onnx"] = tx_metrics

        # Recalibrate ensemble threshold strictly on VAL set
        va_texts = val_df["text"].astype(str).tolist()
        va_tab = extract_tabular_batch(va_texts)
        va_embs = (
            np.vstack(
                [engine.embedder.encode(va_texts[i : i + 64]) for i in range(0, len(va_texts), 64)]
            )
            if engine.embedder is not None
            else None
        )
        X_val_s = (
            engine.scaler.transform(combine_features(va_tab, va_embs))
            if engine.scaler is not None
            else combine_features(va_tab, va_embs)
        )
        va_xgb = engine.xgb_model.predict_proba(X_val_s)[:, 1]
        va_tx = np.concatenate(
            [
                engine.transformer.predict_proba_batch(va_texts[i : i + 32])
                for i in range(0, len(va_texts), 32)
            ]
        )
        ens_val = engine.w_xgb * va_xgb + engine.w_transformer * va_tx
        ens_cal = calibrate_threshold_at_max_fpr(y_val, ens_val, max_fpr=max_fpr)
        engine.final_threshold = ens_cal["threshold"]
        thr_data["final_threshold"] = ens_cal["threshold"]
        thr_data["ensemble_val_calibrated"] = ens_cal
        thresholds_path.write_text(json.dumps(thr_data, indent=2), encoding="utf-8")

    # 5) Full Cascade end-to-end (no SHAP overhead for clean latency benchmark)
    cascade_preds = []
    cascade_scores = []
    cascade_lat = []
    routes: dict[str, int] = {}
    tx_calls = 0
    for t in te_texts:
        res = engine.classify(t, include_shap=False)
        cascade_preds.append(int(res.is_scam))
        cascade_scores.append(res.final_score)
        cascade_lat.append(res.latency_ms)
        routes[res.route_taken] = routes.get(res.route_taken, 0) + 1
        tx_calls += int(res.used_transformer)

    casc_arr = np.asarray(cascade_preds, dtype=np.int32)
    casc_scores = np.asarray(cascade_scores, dtype=np.float64)
    cascade_metrics = binary_metrics(y_test, casc_arr)
    cascade_metrics["roc_auc"] = round(float(roc_auc_score(y_test, casc_scores)), 4)
    cascade_metrics["pr_auc"] = round(float(average_precision_score(y_test, casc_scores)), 4)
    cascade_metrics["latency"] = latency_summary(cascade_lat)
    cascade_metrics["route_counts"] = routes
    cascade_metrics["transformer_invocation_rate_pct"] = round(
        (tx_calls / max(1, len(te_texts))) * 100.0, 2
    )
    ablation["full_cascade"] = cascade_metrics

    report = {
        "test_samples": int(len(y_test)),
        "test_positive_count": int(y_test.sum()),
        "target_max_fpr": max_fpr,
        "calibrated_final_threshold": engine.final_threshold,
        "xgb_group_cv_f1_mean": thr_data.get("xgb_cv_f1_mean"),
        "xgb_group_cv_f1_std": thr_data.get("xgb_cv_f1_std"),
        "ablation": ablation,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Confusion matrix plot for full cascade
    cm = cascade_metrics["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Benign", "Scam"])
    ax.set_yticks([0, 1], labels=["Benign", "Scam"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("ScamShield-ML Cascade Test Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", color="black", fontsize=12)
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(args.out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
