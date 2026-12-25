"""Reproducible Pandas EDA & leakage audit charts saved to results/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.features.extractor import TABULAR_FEATURE_NAMES, extract_tabular_batch


def run_eda(data_dir: Path, out_dir: Path) -> dict:
    """Compute Pandas EDA stats, verify zero group overlap, and save clean plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for name in ("train", "val", "test"):
        df = pd.read_csv(data_dir / f"{name}.csv")
        df["split"] = name
        splits[name] = df

    train_g = set(splits["train"]["template_group"])
    val_g = set(splits["val"]["template_group"])
    test_g = set(splits["test"]["template_group"])
    overlap = {
        "train_val": len(train_g & val_g),
        "train_test": len(train_g & test_g),
        "val_test": len(val_g & test_g),
    }

    full = pd.concat(splits.values(), ignore_index=True)
    tab = extract_tabular_batch(full["text"].astype(str).tolist())
    feat_df = pd.DataFrame(tab, columns=TABULAR_FEATURE_NAMES)
    full = pd.concat([full, feat_df], axis=1)

    summary = {
        "total_rows": int(len(full)),
        "unique_template_groups": int(full["template_group"].nunique()),
        "group_overlap": overlap,
        "by_split": {
            name: {
                "rows": int(len(df)),
                "positive_count": int(df["label"].sum()),
                "positive_rate": round(float(df["label"].mean()), 4),
                "sources": df["source"].value_counts().to_dict(),
            }
            for name, df in splits.items()
        },
        "mean_features_by_class": {
            str(cls): {
                col: round(float(sub[col].mean()), 4)
                for col in (
                    "char_len",
                    "word_count",
                    "url_count",
                    "shannon_entropy",
                    "urgency_hits",
                    "credential_hits",
                    "phone_or_otp_hits",
                    "currency_count",
                )
            }
            for cls, sub in full.groupby("label")
        },
    }

    # Plot 1: class balance across splits
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    counts = full.groupby(["split", "label"]).size().unstack(fill_value=0)
    counts.rename(columns={0: "Benign", 1: "Scam/Phishing"}).plot(
        kind="bar", stacked=True, ax=axes[0], color=["#2f855a", "#c53030"]
    )
    axes[0].set_title("Class Distribution by Split (GroupShuffleSplit)")
    axes[0].set_ylabel("Messages")
    axes[0].tick_params(axis="x", rotation=0)

    # Plot 2: message length distribution (clipped at 98th percentile for clarity)
    cap = full["char_len"].quantile(0.98)
    for cls, label, color in ((0, "Benign", "#2f855a"), (1, "Scam/Phishing", "#c53030")):
        vals = full.loc[full["label"] == cls, "char_len"].clip(upper=cap)
        axes[1].hist(vals, bins=30, alpha=0.55, label=label, color=color, density=True)
    axes[1].set_title("Character Length Density (clipped p98)")
    axes[1].set_xlabel("Characters")
    axes[1].legend()

    # Plot 3: phishing signal prevalence
    signal_cols = [
        "url_count",
        "urgency_hits",
        "credential_hits",
        "brand_impersonation_hits",
        "phone_or_otp_hits",
        "currency_count",
    ]
    rates = full.groupby("label")[signal_cols].apply(lambda g: (g > 0).mean()).T
    rates.rename(columns={0: "Benign", 1: "Scam/Phishing"}).plot(
        kind="barh", ax=axes[2], color=["#2f855a", "#c53030"]
    )
    axes[2].set_title("Fraction of Messages With Signal > 0")
    axes[2].set_xlabel("Prevalence")

    plt.tight_layout()
    plt.savefig(out_dir / "eda_overview.png", dpi=150)
    plt.close(fig)

    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pandas EDA & leakage audit.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    summary = run_eda(args.data_dir, args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
