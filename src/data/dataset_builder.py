"""Build a clean, deduplicated, leakage-free phishing/scam dataset.

Supports:
1. UCI SMS Spam Collection (auto-downloaded, 5,574 English SMS rows)
2. HuggingFace `zefang-liu/phishing-email-dataset` (18,650 English emails,
   enabled with `--include-phishing-emails`)
3. Optional local CSV (--extra-csv) with columns [text, label, source]

Anti-leakage guarantees:
- Drops exact normalized duplicates (keeping first occurrence; conflicting labels dropped).
- Truncates overly long bodies to `max_chars` (matching serving `api.max_text_len`).
- Assigns every row a deterministic `template_group` hash derived from its primary URL
  domain or canonicalized message skeleton (URLs/emails/long numbers masked).
- Splits train / val / test strictly by `template_group` so no near-identical template
  or phishing domain leaks across splits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import random
import sys
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.features.signals import make_template_skeleton, normalize_text
from src.features.url_parser import analyze_urls

UCI_SMS_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
HF_PHISHING_EMAIL_URL = (
    "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/resolve/main/"
    "Phishing_Email.csv"
)


@dataclass(frozen=True)
class SampleRecord:
    text: str
    label: int  # 0 = benign, 1 = phishing/scam
    source: str
    text_norm: str
    template_group: str


def compute_group_id(text: str) -> str:
    """Stable hash grouping messages that share a phishing domain or template skeleton."""
    url_stats = analyze_urls(text)
    skeleton = make_template_skeleton(text, primary_domain=url_stats.primary_domain)
    return hashlib.sha256(skeleton.encode("utf-8")).hexdigest()[:16]


def deduplicate_records(
    raw_rows: list[tuple[str, int, str]],
    max_chars: int = 4000,
) -> tuple[list[SampleRecord], dict[str, int]]:
    """Normalize, truncate to max_chars, drop empties, dups, and label conflicts."""
    by_norm: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    stats = {
        "raw_rows": len(raw_rows),
        "empty_dropped": 0,
        "conflict_dropped": 0,
        "dups_dropped": 0,
    }

    for text, label, source in raw_rows:
        norm = normalize_text(text)[:max_chars].strip()
        if not norm:
            stats["empty_dropped"] += 1
            continue
        by_norm[norm.lower()].append((norm, int(label), source))

    cleaned: list[SampleRecord] = []
    for norm_key in sorted(by_norm):
        entries = by_norm[norm_key]
        labels = {lbl for _, lbl, _ in entries}
        if len(labels) > 1:
            stats["conflict_dropped"] += len(entries)
            continue
        stats["dups_dropped"] += len(entries) - 1
        text, label, source = entries[0]
        cleaned.append(
            SampleRecord(
                text=text,
                label=label,
                source=source,
                text_norm=norm_key,
                template_group=compute_group_id(text),
            )
        )

    stats["clean_rows"] = len(cleaned)
    stats["unique_groups"] = len({r.template_group for r in cleaned})
    return cleaned, stats


def stratified_group_split(
    records: list[SampleRecord],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    """Split records by `template_group` with class-balanced greedy group assignment.

    Zero group overlap between train, val, and test is verified before returning.
    """
    if not (0.0 < val_frac < 0.5 and 0.0 < test_frac < 0.5 and val_frac + test_frac < 0.8):
        raise ValueError("Invalid split fractions.")

    grouped: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.template_group].append(rec)

    pos_groups: list[str] = []
    neg_groups: list[str] = []
    for gid, members in grouped.items():
        pos_ratio = sum(m.label for m in members) / len(members)
        if pos_ratio >= 0.5:
            pos_groups.append(gid)
        else:
            neg_groups.append(gid)

    rng = random.Random(seed)
    rng.shuffle(pos_groups)
    rng.shuffle(neg_groups)

    def _split_bucket(bucket: list[str]) -> tuple[set[str], set[str], set[str]]:
        n_total = len(bucket)
        n_test = max(1, round(n_total * test_frac)) if n_total >= 3 else 0
        n_val = max(1, round(n_total * val_frac)) if n_total >= 3 else 0
        test_ids = set(bucket[:n_test])
        val_ids = set(bucket[n_test : n_test + n_val])
        train_ids = set(bucket[n_test + n_val :])
        return train_ids, val_ids, test_ids

    pos_tr, pos_va, pos_te = _split_bucket(pos_groups)
    neg_tr, neg_va, neg_te = _split_bucket(neg_groups)

    train_groups = pos_tr | neg_tr
    val_groups = pos_va | neg_va
    test_groups = pos_te | neg_te

    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)

    train = [r for r in records if r.template_group in train_groups]
    val = [r for r in records if r.template_group in val_groups]
    test = [r for r in records if r.template_group in test_groups]
    return train, val, test


def load_uci_sms(raw_dir: Path) -> list[tuple[str, int, str]]:
    """Download and parse the public UCI SMS Spam Collection dataset."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_file = raw_dir / "SMSSpamCollection"
    if not cache_file.exists():
        print(f"Downloading UCI SMS Spam Collection -> {cache_file} ...")
        with urllib.request.urlopen(UCI_SMS_URL, timeout=60) as resp:  # noqa: S310
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            content = zf.read("SMSSpamCollection")
        cache_file.write_bytes(content)

    rows: list[tuple[str, int, str]] = []
    with cache_file.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t", maxsplit=1)
            if len(parts) != 2:
                continue
            raw_lbl, text = parts
            label = 1 if raw_lbl.strip().lower() == "spam" else 0
            rows.append((text, label, "uci_sms"))
    return rows


def _raise_csv_field_limit() -> None:
    """Raise stdlib csv field limit safely across 32/64-bit platforms."""
    limit = sys.maxsize
    while limit > 0:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def parse_phishing_email_rows(
    csv_path: Path,
    max_rows: int | None = None,
    seed: int = 42,
) -> list[tuple[str, int, str]]:
    """Parse `zefang-liu/phishing-email-dataset` CSV rows (`Email Text`, `Email Type`)."""
    _raise_csv_field_limit()
    rows: list[tuple[str, int, str]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for item in reader:
            text = str(item.get("Email Text") or "")
            raw_type = str(item.get("Email Type") or "").strip().lower()
            if raw_type == "phishing email":
                lbl = 1
            elif raw_type == "safe email":
                lbl = 0
            else:
                continue
            rows.append((text, lbl, "hf_phishing_email"))
    if max_rows is not None and len(rows) > max_rows:
        rng = random.Random(seed)
        pos = [r for r in rows if r[1] == 1]
        neg = [r for r in rows if r[1] == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)
        n_pos = min(len(pos), max(1, round(max_rows * len(pos) / len(rows))))
        n_neg = min(len(neg), max_rows - n_pos)
        rows = pos[:n_pos] + neg[:n_neg]
    return rows


def load_hf_phishing_emails(
    raw_dir: Path,
    max_rows: int | None = None,
    seed: int = 42,
) -> list[tuple[str, int, str]]:
    """Download & parse `zefang-liu/phishing-email-dataset` (18,650 real English emails)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_file = raw_dir / "Phishing_Email.csv"
    if not cache_file.exists():
        print(f"Downloading zefang-liu/phishing-email-dataset -> {cache_file} ...")
        with urllib.request.urlopen(HF_PHISHING_EMAIL_URL, timeout=120) as resp:  # noqa: S310
            cache_file.write_bytes(resp.read())
    return parse_phishing_email_rows(cache_file, max_rows=max_rows, seed=seed)


def load_extra_csv(csv_path: Path) -> list[tuple[str, int, str]]:
    """Load an optional extra CSV with columns `text`, `label` (0/1), optional `source`."""
    rows: list[tuple[str, int, str]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for item in reader:
            text = str(item.get("text", ""))
            raw_lbl = str(item.get("label", "")).strip().lower()
            if raw_lbl in ("1", "spam", "phishing", "scam", "true"):
                lbl = 1
            elif raw_lbl in ("0", "ham", "benign", "legitimate", "false"):
                lbl = 0
            else:
                continue
            src = str(item.get("source") or csv_path.stem)
            rows.append((text, lbl, src))
    return rows


def write_split_csv(path: Path, records: list[SampleRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["text", "label", "source", "template_group"]
        )
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "text": r.text,
                    "label": r.label,
                    "source": r.source,
                    "template_group": r.template_group,
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free ScamShield-ML splits.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--include-phishing-emails",
        action="store_true",
        help="Also download zefang-liu/phishing-email-dataset (18,650 real English emails).",
    )
    parser.add_argument(
        "--max-email-rows",
        type=int,
        default=None,
        help="Optional stratified cap on phishing email rows for faster iteration.",
    )
    parser.add_argument("--extra-csv", type=Path, default=None)
    parser.add_argument("--max-chars", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_rows = load_uci_sms(args.raw_dir)
    if args.include_phishing_emails:
        raw_rows.extend(
            load_hf_phishing_emails(
                args.raw_dir, max_rows=args.max_email_rows, seed=args.seed
            )
        )
    if args.extra_csv:
        raw_rows.extend(load_extra_csv(args.extra_csv))

    records, stats = deduplicate_records(raw_rows, max_chars=args.max_chars)
    train, val, test = stratified_group_split(records, seed=args.seed)

    write_split_csv(args.out_dir / "train.csv", train)
    write_split_csv(args.out_dir / "val.csv", val)
    write_split_csv(args.out_dir / "test.csv", test)

    print(f"Dataset stats: {stats}")
    for name, split in (("train", train), ("val", val), ("test", test)):
        pos = sum(r.label for r in split)
        print(f"  {name:5s}: {len(split):6d} rows | pos={pos} ({pos / max(1, len(split)):.1%})")


if __name__ == "__main__":
    main()
