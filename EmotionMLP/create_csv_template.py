#!/usr/bin/env python3
"""Create a header-only CSV containing the exact required schema."""
import argparse
import csv
from pathlib import Path

from labels import CURRENT_COLUMN, DOMAIN_COLUMNS, HISTORY_AVAILABLE_COLUMN, HISTORY_COLUMN, LABELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("dataset_template.csv"))
    args = parser.parse_args()
    fields = [CURRENT_COLUMN, HISTORY_COLUMN, *LABELS, *DOMAIN_COLUMNS, HISTORY_AVAILABLE_COLUMN]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerow(fields)
    print(f"Created {args.output.resolve()} with {len(fields)} columns ({len(LABELS)} label columns).")
    print("The file contains only a header; add valid examples before training.")


if __name__ == "__main__":
    main()
