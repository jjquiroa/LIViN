"""CSV discovery, strict validation, metadata grouping and grouped multilabel splits."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from labels import (
    CURRENT_COLUMN,
    DOMAIN_COLUMNS,
    HISTORY_AVAILABLE_COLUMN,
    HISTORY_COLUMN,
    LABELS,
)

LOG = logging.getLogger("intent_mlp.data")
OPTIONAL_GROUP_COLUMNS = ("split_group_id", "conversation_id", "augmentation_group_id", "template_id")


@dataclass
class Sample:
    current: str
    history: str
    domains: tuple[float, float, float, float]
    history_available: int
    labels: bytes  # compact 65-byte binary label vector
    source_id: str
    group_key: str
    source_file: str
    row_number: int


def _clean_text(value: str | None) -> str:
    return (value or "").strip()


def _parse_binary(value: str, field: str) -> int:
    value = (value or "").strip()
    if value not in {"0", "1"}:
        raise ValueError(f"{field} must be exactly 0 or 1; received {value!r}")
    return int(value)


def _parse_float01(value: str, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number; received {value!r}") from exc
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{field} must be finite and inside [0, 1]; received {value!r}")
    return number


def _source_from_path(csv_path: Path, dataset_root: Path, explicit_source: str) -> str:
    explicit_source = _clean_text(explicit_source)
    if explicit_source:
        return explicit_source
    relative = csv_path.relative_to(dataset_root)
    # A first-level folder is treated as a source. CSVs directly in dataset/ are
    # separate sources, using their filename as source identity.
    if len(relative.parts) >= 2:
        return relative.parts[0]
    return relative.stem


def _group_key(row: dict[str, str], source_id: str, current: str, history: str) -> str:
    # Explicit grouping metadata takes priority. IDs are namespaced by source
    # unless the user supplies split_group_id, which is assumed globally unique.
    for column in OPTIONAL_GROUP_COLUMNS:
        value = _clean_text(row.get(column, ""))
        if value:
            if column == "split_group_id":
                return f"split_group::{value}"
            return f"{source_id}::{column}::{value}"
    digest = hashlib.sha256((current + "\x1f" + history).encode("utf-8")).hexdigest()
    return f"text_hash::{digest}"


def discover_csv_files(dataset_root: Path) -> list[Path]:
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset folder does not exist: {dataset_root}")
    if not dataset_root.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset_root}")
    files = sorted(path for path in dataset_root.rglob("*") if path.is_file() and path.suffix.lower() == ".csv")
    if not files:
        raise FileNotFoundError(f"No .csv files were found recursively under: {dataset_root}")
    return files


def load_csv_dataset(
    dataset_root: Path,
    *,
    skip_invalid_rows: bool = False,
    max_reported_errors: int = 30,
) -> tuple[list[Sample], dict]:
    """Load all CSVs recursively. By default any malformed row aborts the load."""
    files = discover_csv_files(dataset_root)
    LOG.info("Discovered %d CSV file(s) below %s", len(files), dataset_root)
    for path in files:
        LOG.info("  CSV: %s", path.relative_to(dataset_root))

    required = {CURRENT_COLUMN, HISTORY_COLUMN, HISTORY_AVAILABLE_COLUMN, *DOMAIN_COLUMNS, *LABELS}
    samples: list[Sample] = []
    errors: list[str] = []
    warnings: Counter = Counter()
    per_file = {}

    for csv_path in files:
        rel = str(csv_path.relative_to(dataset_root))
        file_rows = 0
        file_valid = 0
        try:
            handle = csv_path.open("r", encoding="utf-8-sig", newline="")
        except OSError as exc:
            errors.append(f"{rel}: cannot open file: {exc}")
            continue

        with handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                errors.append(f"{rel}: empty file or missing CSV header")
                continue
            headers = [h.strip() if h else "" for h in reader.fieldnames]
            if len(headers) != len(set(headers)):
                errors.append(f"{rel}: duplicate column names in header")
                continue
            missing = sorted(required - set(headers))
            if missing:
                errors.append(f"{rel}: missing required columns: {', '.join(missing)}")
                continue
            reader.fieldnames = headers

            for row_number, row in enumerate(reader, start=2):
                file_rows += 1
                try:
                    current = _clean_text(row.get(CURRENT_COLUMN, ""))
                    if not current:
                        current = "..."  # User-defined silence marker.

                    history_available = _parse_binary(row.get(HISTORY_AVAILABLE_COLUMN, ""), HISTORY_AVAILABLE_COLUMN)
                    history_raw = _clean_text(row.get(HISTORY_COLUMN, ""))
                    if history_available == 1 and not history_raw:
                        raise ValueError("history_available=1 but conversation_history is empty")
                    if history_available == 0 and history_raw:
                        warnings["history_text_ignored_when_unavailable"] += 1
                    history = history_raw if history_available == 1 else ""

                    domains = tuple(
                        _parse_float01(row.get(name, ""), name) for name in DOMAIN_COLUMNS
                    )
                    labels = bytes(
                        _parse_binary(row.get(name, ""), name) for name in LABELS
                    )
                    if sum(labels) == 0:
                        raise ValueError("all 65 labels are 0; this row is invalid by dataset policy")

                    source_id = _source_from_path(csv_path, dataset_root, row.get("source_id", ""))
                    group_key = _group_key(row, source_id, current, history)
                    samples.append(
                        Sample(
                            current=current,
                            history=history,
                            domains=domains,
                            history_available=history_available,
                            labels=labels,
                            source_id=source_id,
                            group_key=group_key,
                            source_file=rel,
                            row_number=row_number,
                        )
                    )
                    file_valid += 1
                except Exception as exc:  # collect row-level data problems for a useful report
                    message = f"{rel}:{row_number}: {exc}"
                    if len(errors) < max_reported_errors:
                        errors.append(message)
                    else:
                        warnings["additional_unreported_row_errors"] += 1

        per_file[rel] = {"rows_seen": file_rows, "rows_valid": file_valid}
        LOG.info("Loaded %s: %d row(s), %d valid", rel, file_rows, file_valid)

    if errors and not skip_invalid_rows:
        details = "\n  - ".join(errors)
        raise ValueError(
            f"Dataset validation failed with {len(errors) + warnings['additional_unreported_row_errors']} reported/limited error(s).\n"
            f"  - {details}\n"
            "Fix the CSV rows or rerun with --skip-invalid-rows to explicitly skip malformed rows."
        )
    if errors:
        LOG.warning("Skipped malformed rows. First %d issue(s):", len(errors))
        for error in errors:
            LOG.warning("  %s", error)

    if not samples:
        raise ValueError("No valid training rows remain after CSV validation.")

    label_positive_counts = np.zeros(len(LABELS), dtype=np.int64)
    for sample in samples:
        label_positive_counts += np.frombuffer(sample.labels, dtype=np.uint8)
    absent = [LABELS[i] for i, count in enumerate(label_positive_counts) if count == 0]
    LOG.info("Valid rows: %d", len(samples))
    LOG.info("Unique sources: %d", len({sample.source_id for sample in samples}))
    LOG.info("Labels with zero positive examples: %d", len(absent))
    if absent:
        LOG.warning("No positive examples found for: %s", ", ".join(absent))
    if warnings:
        for key, count in warnings.items():
            LOG.warning("Data warning %s: %d occurrence(s)", key, count)

    domains_matrix = np.asarray([sample.domains for sample in samples], dtype=np.float32)
    source_counts = Counter(sample.source_id for sample in samples)
    report = {
        "csv_files_found": len(files),
        "rows_valid": len(samples),
        "sources": sorted({sample.source_id for sample in samples}),
        "source_row_counts": dict(source_counts),
        "history_available_rows": int(sum(sample.history_available for sample in samples)),
        "history_unavailable_rows": int(sum(1 - sample.history_available for sample in samples)),
        "domain_statistics": {
            name: {
                "min": float(domains_matrix[:, i].min()),
                "max": float(domains_matrix[:, i].max()),
                "mean": float(domains_matrix[:, i].mean()),
                "std": float(domains_matrix[:, i].std()),
            }
            for i, name in enumerate(DOMAIN_COLUMNS)
        },
        "per_file": per_file,
        "warnings": dict(warnings),
        "label_positive_counts": {name: int(label_positive_counts[i]) for i, name in enumerate(LABELS)},
        "labels_without_positives": absent,
    }
    return samples, report


def _greedy_group_split(
    indices: np.ndarray,
    samples: list[Sample],
    labels: np.ndarray,
    ratios=(0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Deterministic heuristic: keep groups intact and approximately balance multilabel counts."""
    group_to_indices: dict[str, list[int]] = defaultdict(list)
    for index in indices.tolist():
        group_to_indices[samples[index].group_key].append(index)
    groups = list(group_to_indices.items())
    if len(groups) < 3:
        raise ValueError(
            f"Only {len(groups)} independent leakage group(s) remain; at least 3 are required for train/validation/test. "
            "Add data or provide more granular valid grouping metadata."
        )

    rng = np.random.default_rng(seed)
    total_labels = labels[indices].sum(axis=0).astype(np.float64)
    total_rows = len(indices)
    target_sizes = np.asarray(ratios, dtype=np.float64) * total_rows
    target_labels = np.asarray(ratios, dtype=np.float64)[:, None] * total_labels[None, :]
    current_sizes = np.zeros(3, dtype=np.float64)
    current_labels = np.zeros((3, labels.shape[1]), dtype=np.float64)
    bins: list[list[int]] = [[], [], []]

    group_info = []
    for key, member_indices in groups:
        member_array = np.asarray(member_indices, dtype=np.int64)
        positive_counts = labels[member_array].sum(axis=0).astype(np.float64)
        rarity = float(np.sum(positive_counts / np.maximum(total_labels, 1.0)))
        jitter = float(rng.random()) * 1e-6
        group_info.append((key, member_array, positive_counts, len(member_array), rarity + jitter))
    group_info.sort(key=lambda item: (item[4], item[3]), reverse=True)

    for group_number, (key, member_indices, group_label_counts, group_size, _) in enumerate(group_info):
        candidate_scores = []
        active_labels = group_label_counts > 0
        for split_index in range(3):
            # Prefer the partition with the largest remaining size deficit, with
            # a smaller multilabel-deficit term to distribute rare categories.
            size_deficit = (target_sizes[split_index] - current_sizes[split_index]) / max(target_sizes[split_index], 1.0)
            if np.any(active_labels):
                label_deficits = (
                    target_labels[split_index, active_labels] - current_labels[split_index, active_labels]
                ) / np.maximum(target_labels[split_index, active_labels], 1.0)
                label_deficit = float(np.mean(label_deficits))
            else:
                label_deficit = 0.0
            candidate_scores.append(float(0.80 * size_deficit + 0.20 * label_deficit))

        if group_number < 3:
            selected_split = group_number
        else:
            selected_split = int(np.argmax(candidate_scores))
        bins[selected_split].extend(member_indices.tolist())
        current_sizes[selected_split] += group_size
        current_labels[selected_split] += group_label_counts

    names = ("train", "validation", "test")
    result = {name: np.asarray(sorted(bin_indices), dtype=np.int64) for name, bin_indices in zip(names, bins)}
    for name, part in result.items():
        if len(part) == 0:
            raise RuntimeError(f"Grouped split produced an empty {name} partition.")
    return result


def _choose_unseen_sources(samples: list[Sample], fraction: float, seed: int) -> set[str]:
    sources = sorted({sample.source_id for sample in samples})
    if len(sources) < 4 or fraction <= 0:
        LOG.warning(
            "Source-held-out test is disabled: found %d source(s). At least 4 are recommended for a useful independent source test.",
            len(sources),
        )
        return set()

    rng = random.Random(seed)
    rng.shuffle(sources)
    n_holdout = max(1, int(round(len(sources) * fraction)))
    n_holdout = min(n_holdout, len(sources) - 2)
    selected = set(sources[:n_holdout])
    LOG.info("Selected %d/%d source(s) for the unseen-source test: %s", len(selected), len(sources), sorted(selected))
    return selected


def make_splits(
    samples: list[Sample],
    *,
    seed: int = 42,
    source_test_fraction: float = 0.10,
    disable_source_test: bool = False,
) -> dict[str, np.ndarray]:
    labels = np.stack([np.frombuffer(sample.labels, dtype=np.uint8) for sample in samples]).astype(np.uint8, copy=False)
    all_indices = np.arange(len(samples), dtype=np.int64)

    heldout_sources = set() if disable_source_test else _choose_unseen_sources(samples, source_test_fraction, seed)
    heldout_group_keys = {
        sample.group_key for sample in samples if sample.source_id in heldout_sources
    }
    source_test = np.asarray(
        [i for i, sample in enumerate(samples) if sample.group_key in heldout_group_keys],
        dtype=np.int64,
    )
    source_test_set = set(source_test.tolist())
    remaining = np.asarray([i for i in all_indices.tolist() if i not in source_test_set], dtype=np.int64)

    if len(remaining) < 3:
        raise ValueError("Too few rows remain after source holdout. Reduce --source-test-fraction or add more data.")
    main = _greedy_group_split(remaining, samples, labels, ratios=(0.8, 0.1, 0.1), seed=seed)
    main["source_test"] = source_test

    # Assert no leakage group crosses any partition.
    partition_groups = {}
    for name, part in main.items():
        partition_groups[name] = {samples[i].group_key for i in part.tolist()}
    names = list(partition_groups)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = partition_groups[names[i]].intersection(partition_groups[names[j]])
            if overlap:
                raise RuntimeError(f"Leakage detected between {names[i]} and {names[j]}: {len(overlap)} group(s)")

    for name, part in main.items():
        if len(part):
            positive_counts = labels[part].sum(axis=0)
            LOG.info(
                "Split %-12s rows=%8d (%.2f%%), positives=%8d, groups=%d",
                name,
                len(part),
                100.0 * len(part) / len(samples),
                int(positive_counts.sum()),
                len({samples[i].group_key for i in part.tolist()}),
            )
        else:
            LOG.warning("Split %-12s is empty", name)
    return main
