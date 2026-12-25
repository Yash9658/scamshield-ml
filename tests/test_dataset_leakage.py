"""Tests for deduplication, conflict removal, and zero-leakage GroupShuffleSplit."""

from __future__ import annotations

from src.data.dataset_builder import (
    compute_group_id,
    deduplicate_records,
    parse_phishing_email_rows,
    stratified_group_split,
)


def test_compute_group_id_groups_same_domain_and_masked_templates():
    a = "Your package needs action at http://bad-login.xyz/track?id=11111"
    b = "Final notice for order 99999 visit http://bad-login.xyz/confirm?id=22222"
    assert compute_group_id(a) == compute_group_id(b)

    t1 = "Call 987654 now to claim code 12345"
    t2 = "Call 111222 now to claim code 99988"
    assert compute_group_id(t1) == compute_group_id(t2)

    s1 = "Win gift card at https://bit.ly/aaa"
    s2 = "Meeting notes uploaded at https://bit.ly/bbb"
    assert compute_group_id(s1) != compute_group_id(s2)


def test_deduplicate_drops_empty_dups_and_conflicting_labels():
    raw = [
        ("   ", 0, "s1"),
        ("Win cash now!", 1, "s1"),
        ("win   cash now!", 1, "s2"),
        ("Ambiguous message", 0, "s1"),
        ("Ambiguous message", 1, "s2"),
        ("See you at 6pm", 0, "s1"),
    ]
    cleaned, stats = deduplicate_records(raw)
    assert stats["empty_dropped"] == 1
    assert stats["dups_dropped"] == 1
    assert stats["conflict_dropped"] == 2
    assert len(cleaned) == 2
    assert {r.text for r in cleaned} == {"Win cash now!", "See you at 6pm"}


def test_stratified_group_split_has_zero_group_overlap():
    raw = []
    for i in range(40):
        raw.append((f"Benign study message topic alpha-{i} meeting room", 0, "syn"))
        raw.append((f"Urgent scam {i} visit http://evil-{i}.xyz/pay", 1, "syn"))
        raw.append((f"Reminder scam {i} confirm http://evil-{i}.xyz/login", 1, "syn"))

    records, _ = deduplicate_records(raw)
    train, val, test = stratified_group_split(records, val_frac=0.15, test_frac=0.15, seed=42)

    tg = {r.template_group for r in train}
    vg = {r.template_group for r in val}
    eg = {r.template_group for r in test}
    assert tg.isdisjoint(vg)
    assert tg.isdisjoint(eg)
    assert vg.isdisjoint(eg)
    assert len(train) + len(val) + len(test) == len(records)
    assert sum(r.label for r in val) > 0
    assert sum(r.label for r in test) > 0


def test_parse_phishing_email_rows_and_stratified_cap(tmp_path):
    csv_file = tmp_path / "Phishing_Email.csv"
    csv_file.write_text(
        "Unnamed: 0,Email Text,Email Type\n"
        '0,"Please verify your account at http://fake.xyz",Phishing Email\n'
        '1,"Meeting agenda attached for Friday",Safe Email\n'
        '2,"Unknown row ignored",Other\n'
        '3,"Final notice: confirm login now",Phishing Email\n'
        '4,"Lunch at 1pm near cafeteria",Safe Email\n',
        encoding="utf-8",
    )
    all_rows = parse_phishing_email_rows(csv_file)
    assert len(all_rows) == 4
    assert sum(lbl for _, lbl, _ in all_rows) == 2
    assert all(src == "hf_phishing_email" for _, _, src in all_rows)

    capped = parse_phishing_email_rows(csv_file, max_rows=2, seed=42)
    assert len(capped) == 2
    assert sum(lbl for _, lbl, _ in capped) == 1


def test_parse_phishing_email_rows_handles_large_field(tmp_path):
    csv_file = tmp_path / "Phishing_Email_big.csv"
    big_body = "urgent verify account " + ("a" * 10_500_000)
    csv_file.write_text(
        f'Unnamed: 0,Email Text,Email Type\n0,"{big_body}",Phishing Email\n',
        encoding="utf-8",
    )
    rows = parse_phishing_email_rows(csv_file)
    assert len(rows) == 1
    assert rows[0][1] == 1
