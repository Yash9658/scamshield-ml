"""Fine-tune DistilBERT/DeBERTa-v3-small and export INT8 quantized ONNX (dynamo=False)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune L3 transformer and export INT8 ONNX.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from sklearn.metrics import f1_score, roc_auc_score
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    cfg = load_config()
    model_name = args.model_name or cfg["models"]["transformer_model"]
    max_len = int(cfg["models"]["transformer_max_len"])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.data_dir / "train.csv")
    val_df = pd.read_csv(args.data_dir / "val.csv")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_len,
            padding="max_length",
        )

    tr_ds = Dataset.from_pandas(train_df[["text", "label"]].astype({"text": str, "label": int}))
    va_ds = Dataset.from_pandas(val_df[["text", "label"]].astype({"text": str, "label": int}))
    tr_ds = tr_ds.map(tokenize_fn, batched=True)
    va_ds = va_ds.map(tokenize_fn, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
        p1 = probs[:, 1]
        return {
            "roc_auc": float(roc_auc_score(labels, p1)),
            "f1": float(f1_score(labels, (p1 >= 0.5).astype(int))),
        }

    ckpt_dir = args.out_dir / "tx_checkpoints"
    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="roc_auc",
        seed=args.seed,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tr_ds,
        eval_dataset=va_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # Export FP32 ONNX (dynamo=False for PyTorch 2.9+ self-contained ONNX compatibility)
    model_cpu = trainer.model.to("cpu")
    model_cpu.eval()
    dummy = tokenizer(
        ["Urgent: verify your account now"],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_len,
    )
    onnx_fp32 = args.out_dir / "transformer_fp32.onnx"
    onnx_int8 = args.out_dir / cfg["artifacts"]["files"]["transformer_onnx"]
    tok_out = args.out_dir / cfg["artifacts"]["files"]["transformer_tokenizer"]

    input_names = ["input_ids", "attention_mask"]
    inputs = (dummy["input_ids"], dummy["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    if "token_type_ids" in dummy:
        input_names.append("token_type_ids")
        inputs = (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}

    with torch.no_grad():
        torch.onnx.export(
            model_cpu,
            inputs,
            str(onnx_fp32),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=14,
            dynamo=False,
        )

    quantize_dynamic(str(onnx_fp32), str(onnx_int8), weight_type=QuantType.QInt8)
    fp32_mb = onnx_fp32.stat().st_size / 1e6
    int8_mb = onnx_int8.stat().st_size / 1e6
    onnx_fp32.unlink(missing_ok=True)
    tokenizer.backend_tokenizer.save(str(tok_out))

    # Parity check on validation sample
    from src.models.onnx_classifier import OnnxSequenceClassifier

    ort_clf = OnnxSequenceClassifier(onnx_int8, tok_out, max_len=max_len)
    val_texts = val_df["text"].astype(str).tolist()
    val_labels = val_df["label"].astype(int).to_numpy()
    ort_probs = np.concatenate(
        [ort_clf.predict_proba_batch(val_texts[i : i + 32]) for i in range(0, len(val_texts), 32)]
    )
    meta = {
        "model_name": model_name,
        "fp32_onnx_mb": round(fp32_mb, 2),
        "int8_onnx_mb": round(int8_mb, 2),
        "size_reduction_pct": round((1.0 - int8_mb / max(1e-6, fp32_mb)) * 100.0, 1),
        "val_roc_auc_int8": round(float(roc_auc_score(val_labels, ort_probs)), 4),
        "val_f1_05_int8": round(float(f1_score(val_labels, (ort_probs >= 0.5).astype(int))), 4),
    }
    (args.out_dir / "transformer_export_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
