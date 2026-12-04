#!/usr/bin/env python3
"""Normalize column alignment in manual labelling CSV sheets.

Fixes rows with 21 or 23+ columns caused by missing/extra hint columns so that:
  - First 10 columns (arxiv_id .. citing_sentence) remain intact
  - Middle columns are padded/merged into exactly 8 hint columns (hint_1..hint_8)
  - Last 4 columns (true_ref_arxiv_id, unsure, annotator, note) are aligned cleanly

Usage:
  python fix_manual_sheets.py --sheets-dir data/matching/labelling/manual_sheets
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List


EXPECTED_HEADER = [
    "arxiv_id",
    "citation_key",
    "entry_type",
    "title",
    "authors",
    "year",
    "doi",
    "journal",
    "url",
    "citing_sentence",
    "hint_1",
    "hint_2",
    "hint_3",
    "hint_4",
    "hint_5",
    "hint_6",
    "hint_7",
    "hint_8",
    "true_ref_arxiv_id",
    "unsure",
    "annotator",
    "note",
]


def normalize_row(row: List[str], n_cols: int = 22) -> tuple[List[str], bool]:
    if len(row) == n_cols:
        return row, False
    if len(row) < 14:
        raise ValueError(f"Row too short ({len(row)} cols) to safely align: {row[:4]}")

    prefix = row[:10]
    suffix = row[-4:]  # true_ref_arxiv_id, unsure, annotator, note
    hints = row[10:-4]

    if len(hints) < 8:
        hints = hints + [""] * (8 - len(hints))
    elif len(hints) > 8:
        # Keep first 7 hints and join any extra hint fragments into hint_8
        hints = hints[:7] + [" ; ".join(h for h in hints[7:] if h)]

    fixed = prefix + hints + suffix
    assert len(fixed) == n_cols
    return fixed, True


def main() -> None:
    parser = argparse.ArgumentParser(description="Fix column shifts in manual_sheets CSV files.")
    parser.add_argument(
        "--sheets-dir",
        type=Path,
        default=Path("data/matching/labelling/manual_sheets"),
        help="Directory containing manual CSV sheets",
    )
    args = parser.parse_args()

    csv_files = sorted(args.sheets_dir.glob("*.csv"))
    if not csv_files:
        raise SystemExit(f"No CSV files found in {args.sheets_dir}")

    total_fixed_rows = 0
    total_files_modified = 0

    for path in csv_files:
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        if not rows:
            continue

        header = rows[0]
        if len(header) != len(EXPECTED_HEADER):
            print(f"[SKIP] Unexpected header length ({len(header)}) in {path.name}")
            continue

        new_rows = [header]
        fixed_in_file = 0
        for r in rows[1:]:
            if not any(cell.strip() for cell in r):
                continue
            fixed_r, changed = normalize_row(r, n_cols=len(header))
            if changed:
                fixed_in_file += 1
            new_rows.append(fixed_r)

        if fixed_in_file > 0:
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(new_rows)
            total_fixed_rows += fixed_in_file
            total_files_modified += 1
            print(f"[FIXED] {path.name}: aligned {fixed_in_file} row(s) to 22 columns")

    print(f"\n[DONE] Modified {total_files_modified}/{len(csv_files)} files, fixed {total_fixed_rows} rows.")


if __name__ == "__main__":
    main()