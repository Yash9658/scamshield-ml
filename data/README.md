# Datasets

Raw and processed datasets are gitignored. Use `src/data/dataset_builder.py` (or
`notebooks/train_and_eval_colab.ipynb`) to fetch and normalize **real public datasets** with
deterministic deduplication and leakage-free `GroupShuffleSplit` splits.

## Supported Real Public Sources
1. **UCI SMS Spam Collection** (`5,574` real English SMS messages)
   - URL: https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
2. **Phishing Email Dataset (`zefang-liu/phishing-email-dataset`)** (`18,650` real English emails, `LGPL-3.0`, non-gated)
   - URL: https://huggingface.co/datasets/zefang-liu/phishing-email-dataset
   - Columns: `Email Text`, `Email Type` (`Safe Email` -> `0`, `Phishing Email` -> `1`)
   - Enabled via `--include-phishing-emails` (optional `--max-email-rows` stratified cap)
3. **Optional custom CSV (`--extra-csv`)** with columns `[text, label, source]`.

## Anti-Leakage Protocol
Every record receives:
- Normalized text truncated to `4,000` characters (matching serving `api.max_text_len`).
- Exact duplicate removal and conflicting-label removal.
- `template_group`: strict primary non-shortener domain hash (`dom:<domain>`) when present,
  otherwise canonicalized message skeleton hash (emails/URLs/3+ digit numbers masked).
- Train / Val / Test splits use **`GroupShuffleSplit`** on `template_group`, ensuring
  near-identical spam templates and identical phishing domains **never** cross splits.
