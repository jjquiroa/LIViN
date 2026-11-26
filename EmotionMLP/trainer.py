#!/usr/bin/env python3
"""Verbose trainer for the 65-label multilabel intent/emotion MLP.

Expected layout:
  project/
    trainer.py
    predict.py
    model.py
    embedder.py
    labels.py
    dataset/**/*.csv

The first run downloads ModernBERT unless it is already present in the Hugging Face cache.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from data import discover_csv_files, load_csv_dataset, make_splits
from embedder import DEFAULT_MODEL_ID, ModernBERTEmbedder, choose_device
from labels import DOMAIN_COLUMNS, LABELS
from metrics import calculate_metrics, save_metrics, tune_thresholds
from model import IntentMLP, count_parameters
from utils import configure_logging, json_dump, log_memory, set_seed

LOG = logging.getLogger("intent_mlp.trainer")
SCHEMA_VERSION = 4


class MLPArrayDataset(Dataset):
    """Lazy row access over NumPy .npy memory maps."""

    def __init__(self, cache_dir: Path, indices: np.ndarray, embedding_mode: str):
        self.current = np.load(cache_dir / "current_embeddings.npy", mmap_mode="r")
        self.history = np.load(cache_dir / "history_embeddings.npy", mmap_mode="r")
        self.domains = np.load(cache_dir / "domains.npy", mmap_mode="r")
        self.history_available = np.load(cache_dir / "history_available.npy", mmap_mode="r")
        self.labels = np.load(cache_dir / "labels.npy", mmap_mode="r")
        self.indices = np.asarray(indices, dtype=np.int64)
        self.embedding_mode = embedding_mode

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = int(self.indices[item])
        current = torch.from_numpy(np.array(self.current[index], dtype=np.float32, copy=True))
        history = torch.from_numpy(np.array(self.history[index], dtype=np.float32, copy=True))
        if self.embedding_mode == "l2":
            current = torch.nn.functional.normalize(current, p=2, dim=0)
            history = torch.nn.functional.normalize(history, p=2, dim=0)
        domains = torch.from_numpy(np.array(self.domains[index], dtype=np.float32, copy=True))
        history_present = torch.tensor(float(self.history_available[index]), dtype=torch.float32)
        labels = torch.from_numpy(np.array(self.labels[index], dtype=np.float32, copy=True))
        return current, history, domains, history_present, labels


def _dataset_fingerprint(
    dataset_root: Path,
    model_id: str,
    max_length: int,
    history_max_tokens: int,
    split_seed: int,
    source_test_fraction: float,
    disable_source_test: bool,
    skip_invalid_rows: bool,
) -> tuple[str, list[dict]]:
    files = discover_csv_files(dataset_root)
    file_metadata = []
    for path in files:
        stat = path.stat()
        file_metadata.append({
            "relative_path": str(path.relative_to(dataset_root)),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })
    fingerprint_payload = {
        "schema_version": SCHEMA_VERSION,
        "files": file_metadata,
        "model_id": model_id,
        "prefix": "classification: ",
        "pooling": "masked_mean",
        "embedding_dim": 768,
        "current_max_tokens": max_length,
        "history_max_tokens": history_max_tokens,
        "split_seed": split_seed,
        "source_test_fraction": source_test_fraction,
        "disable_source_test": disable_source_test,
        "skip_invalid_rows": skip_invalid_rows,
    }
    encoded = json.dumps(fingerprint_payload, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:20]
    return digest, file_metadata


def _write_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array, allow_pickle=False)


def prepare_cache(args) -> tuple[Path, dict]:
    dataset_root = args.dataset_dir.resolve()
    fingerprint, file_metadata = _dataset_fingerprint(
        dataset_root,
        args.model_id,
        args.current_max_tokens,
        args.history_max_tokens,
        args.split_seed,
        args.source_test_fraction,
        args.disable_source_test,
        args.skip_invalid_rows,
    )
    cache_dir = args.cache_dir.resolve() / fingerprint
    manifest_path = cache_dir / "manifest.json"

    if manifest_path.exists() and not args.rebuild_cache:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            required_files = [
                "current_embeddings.npy", "history_embeddings.npy", "domains.npy",
                "history_available.npy", "labels.npy", "train_indices.npy",
                "validation_indices.npy", "test_indices.npy", "source_test_indices.npy",
            ]
            missing = [name for name in required_files if not (cache_dir / name).exists()]
            if not missing and manifest.get("fingerprint") == fingerprint:
                LOG.info("Reusing compatible dataset/embedding cache: %s", cache_dir)
                LOG.info("Cache contains %s row(s)", f"{manifest['rows']:,}")
                return cache_dir, manifest
            LOG.warning("Cache manifest found but files are missing/incompatible: %s", missing)
        except Exception as exc:
            LOG.warning("Could not read cache manifest; rebuilding cache: %s", exc)

    # Remove the completion marker before rewriting files, so an interrupted rebuild
    # can never be mistaken for a valid older cache on the next invocation.
    if manifest_path.exists():
        manifest_path.unlink()
    LOG.info("No compatible cache found. Parsing CSVs and building a fresh cache.")
    samples, data_report = load_csv_dataset(
        dataset_root,
        skip_invalid_rows=args.skip_invalid_rows,
    )
    LOG.info("Creating grouped multilabel partitions...")
    splits = make_splits(
        samples,
        seed=args.split_seed,
        source_test_fraction=args.source_test_fraction,
        disable_source_test=args.disable_source_test,
    )

    cache_dir.mkdir(parents=True, exist_ok=True)
    count = len(samples)
    labels = np.stack([np.frombuffer(sample.labels, dtype=np.uint8) for sample in samples]).astype(np.uint8, copy=False)
    domains = np.asarray([sample.domains for sample in samples], dtype=np.float32)
    history_available = np.asarray([sample.history_available for sample in samples], dtype=np.uint8)
    _write_npy(cache_dir / "labels.npy", labels)
    _write_npy(cache_dir / "domains.npy", domains)
    _write_npy(cache_dir / "history_available.npy", history_available)
    for name, indices in splits.items():
        _write_npy(cache_dir / f"{name}_indices.npy", indices.astype(np.int64))

    LOG.info("Saved labels/domains/availability and split indices for %s rows", f"{count:,}")
    LOG.info("Initializing ModernBERT to extract frozen embeddings...")
    embedder = ModernBERTEmbedder(
        model_id=args.model_id,
        device=args.device,
        max_length=args.current_max_tokens,
        history_max_tokens=args.history_max_tokens,
        local_files_only=args.local_files_only,
    )
    class SampleTextColumn:
        def __init__(self, records, attribute):
            self.records = records
            self.attribute = attribute
        def __len__(self):
            return len(self.records)
        def __getitem__(self, item):
            if isinstance(item, slice):
                return [getattr(record, self.attribute) for record in self.records[item]]
            return getattr(self.records[item], self.attribute)

    current_texts = SampleTextColumn(samples, "current")
    history_texts = SampleTextColumn(samples, "history")
    embedder.encode_dataset_to_memmaps(
        current_texts,
        history_texts,
        history_available,
        cache_dir,
        batch_size=args.embedding_batch_size,
        log_every=args.embedding_log_every,
    )

    split_label_counts = {}
    for split_name, split_indices in splits.items():
        counts = labels[split_indices].sum(axis=0).astype(int)
        split_label_counts[split_name] = {label: int(counts[i]) for i, label in enumerate(LABELS)}
        missing_in_split = [LABELS[i] for i, value in enumerate(counts) if value == 0]
        LOG.info(
            "Label coverage in %-12s: %d/%d labels have at least one positive example",
            split_name, len(LABELS) - len(missing_in_split), len(LABELS)
        )
        if split_name == "train" and missing_in_split:
            LOG.warning("Training partition has no positives for: %s", ", ".join(missing_in_split))
    metadata_report = {
        "fingerprint": fingerprint,
        "schema_version": SCHEMA_VERSION,
        "rows": count,
        "label_count": len(LABELS),
        "label_order": LABELS,
        "domain_order": DOMAIN_COLUMNS,
        "model_id": args.model_id,
        "task_prefix": "classification: ",
        "pooling": "masked_mean",
        "embedding_dim": 768,
        "current_max_tokens": embedder.max_length,
        "history_max_tokens": args.history_max_tokens,
        "data_report": data_report,
        "split_sizes": {name: int(len(index)) for name, index in splits.items()},
        "split_label_positive_counts": split_label_counts,
        "files": file_metadata,
    }
    json_dump(data_report, cache_dir / "data_report.json")
    json_dump(metadata_report, cache_dir / "manifest.json")  # written last: cache is now complete
    LOG.info("Dataset cache completed successfully: %s", cache_dir)
    del samples, current_texts, history_texts, labels, domains, history_available, embedder
    return cache_dir, metadata_report


def _build_optimizer(model: nn.Module, learning_rate: float, weight_decay: float):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim == 1 or name.endswith("bias") or "norm" in name.lower():
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=learning_rate)


def _make_loader(cache_dir: Path, indices: np.ndarray, mode: str, args, shuffle: bool) -> DataLoader:
    dataset = MLPArrayDataset(cache_dir, indices, mode)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=(args.device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )


@torch.inference_mode()
def _predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    all_logits, all_labels = [], []
    total_loss = 0.0
    total_rows = 0
    loss_fn = nn.BCEWithLogitsLoss()
    for current, history, domains, history_present, labels in loader:
        current = current.to(device, non_blocking=True)
        history = history.to(device, non_blocking=True)
        domains = domains.to(device, non_blocking=True)
        history_present = history_present.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(current, history, domains, history_present)
        loss = loss_fn(logits, labels)
        total_loss += float(loss.item()) * labels.shape[0]
        total_rows += int(labels.shape[0])
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels), total_loss / max(total_rows, 1)


def _log_metrics(title: str, metrics: dict, logger: logging.Logger = LOG) -> None:
    logger.info(
        "%s | Macro-F1=%.5f Micro-F1=%.5f Macro-P=%.5f Macro-R=%.5f mAP=%.5f Brier=%.5f ECE=%.5f Hamming=%.5f ExactMatch=%.5f",
        title,
        metrics["macro_f1"],
        metrics["micro_f1"],
        metrics["macro_precision"],
        metrics["macro_recall"],
        metrics["macro_pr_auc_average_precision"],
        metrics["macro_brier_score"],
        metrics["macro_expected_calibration_error_10_bins"],
        metrics["hamming_loss"],
        metrics["exact_match_ratio"],
    )
    worst = sorted(metrics["per_label"].items(), key=lambda item: item[1]["f1"])[:8]
    logger.info("Lowest-F1 labels for %s:", title)
    for name, item in worst:
        logger.info(
            "  %-38s F1=%.4f P=%.4f R=%.4f AP=%.4f support=%d pred=%d threshold=%.2f ECE=%.4f",
            name,
            item["f1"], item["precision"], item["recall"], item["pr_auc_average_precision"],
            item["support_positive"], item["predicted_positive"], item["threshold"], item["expected_calibration_error_10_bins"],
        )


def train_one_run(
    cache_dir: Path,
    manifest: dict,
    args,
    architecture: str,
    embedding_mode: str,
    seed: int,
) -> dict:
    set_seed(seed, deterministic=args.deterministic)
    run_name = f"arch_{architecture}_emb_{embedding_mode}_seed_{seed}"
    run_dir = args.output_dir.resolve() / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    LOG.info("=" * 100)
    LOG.info("Starting run: %s", run_name)
    LOG.info("Architecture=%s | embedding_mode=%s | seed=%d", architecture, embedding_mode, seed)

    train_indices = np.load(cache_dir / "train_indices.npy")
    validation_indices = np.load(cache_dir / "validation_indices.npy")
    test_indices = np.load(cache_dir / "test_indices.npy")
    source_test_indices = np.load(cache_dir / "source_test_indices.npy")
    train_loader = _make_loader(cache_dir, train_indices, embedding_mode, args, shuffle=True)
    validation_loader = _make_loader(cache_dir, validation_indices, embedding_mode, args, shuffle=False)
    test_loader = _make_loader(cache_dir, test_indices, embedding_mode, args, shuffle=False)
    source_test_loader = (
        _make_loader(cache_dir, source_test_indices, embedding_mode, args, shuffle=False)
        if len(source_test_indices) else None
    )

    model = IntentMLP(
        architecture=architecture,
        num_labels=len(LABELS),
        dropout=args.dropout,
    ).to(args.device)
    parameter_count = count_parameters(model)
    LOG.info("Model initialized | trainable parameters=%s", f"{parameter_count:,}")
    LOG.info(
        "Rows | train=%s validation=%s test=%s unseen_source_test=%s",
        f"{len(train_indices):,}", f"{len(validation_indices):,}", f"{len(test_indices):,}",
        f"{len(source_test_indices):,}",
    )
    LOG.info("Training configuration: batch=%d lr=%g wd=%g dropout=%.3f epochs=%d patience=%d", 
             args.batch_size, args.learning_rate, args.weight_decay, args.dropout, args.epochs, args.patience)

    optimizer = _build_optimizer(model, args.learning_rate, args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = max(1, int(total_steps * args.warmup_fraction))

    def lr_multiplier(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history_rows = []
    best_path = run_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        start_time = time.time()
        train_loss_sum = 0.0
        train_rows = 0
        batch_count = len(train_loader)
        for batch_number, batch in enumerate(train_loader, start=1):
            current, history, domains, history_present, labels = batch
            current = current.to(args.device, non_blocking=True)
            history = history.to(args.device, non_blocking=True)
            domains = domains.to(args.device, non_blocking=True)
            history_present = history_present.to(args.device, non_blocking=True)
            labels = labels.to(args.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(current, history, domains, history_present)
            loss = loss_fn(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch={epoch}, batch={batch_number}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.gradient_clip)
            optimizer.step()
            scheduler.step()

            train_loss_sum += float(loss.item()) * labels.shape[0]
            train_rows += int(labels.shape[0])
            if batch_number == 1 or batch_number % args.log_every_batches == 0 or batch_number == batch_count:
                current_lr = optimizer.param_groups[0]["lr"]
                LOG.info(
                    "Epoch %d/%d | batch %d/%d | loss=%.6f | grad_norm=%.4f | lr=%.7g",
                    epoch, args.epochs, batch_number, batch_count, loss.item(), float(grad_norm), current_lr,
                )

        train_loss = train_loss_sum / max(train_rows, 1)
        val_logits, val_truth, val_loss = _predict_loader(model, validation_loader, args.device)
        val_probabilities = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -80, 80)))
        val_metrics = calculate_metrics(val_truth, val_probabilities, thresholds=0.5)
        epoch_seconds = time.time() - start_time
        current_lr = optimizer.param_groups[0]["lr"]
        LOG.info(
            "EPOCH %02d SUMMARY | train_loss=%.6f | val_loss=%.6f | val_macro_f1@0.5=%.5f | val_micro_f1@0.5=%.5f | seconds=%.1f",
            epoch, train_loss, val_loss, val_metrics["macro_f1"], val_metrics["micro_f1"], epoch_seconds,
        )
        history_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_macro_f1_at_0_5": val_metrics["macro_f1"],
            "validation_micro_f1_at_0_5": val_metrics["micro_f1"],
            "learning_rate": current_lr,
            "seconds": epoch_seconds,
        })

        if val_metrics["macro_f1"] > best_macro_f1 + args.min_delta:
            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint = {
                "state_dict": model.state_dict(),
                "architecture": architecture,
                "num_labels": len(LABELS),
                "label_order": LABELS,
                "domain_order": DOMAIN_COLUMNS,
                "embedding_dim": 768,
                "input_dim": 1541,
                "dropout": args.dropout,
                "embedding_mode": embedding_mode,
                "embedding_model_id": manifest["model_id"],
                "task_prefix": manifest["task_prefix"],
                "pooling": manifest["pooling"],
                "current_max_tokens": manifest["current_max_tokens"],
                "history_max_tokens": manifest["history_max_tokens"],
                "thresholds": [0.5] * len(LABELS),
                "parameter_count": parameter_count,
                "seed": seed,
                "validation_macro_f1_at_0_5": best_macro_f1,
                "best_epoch": best_epoch,
                "dataset_fingerprint": manifest["fingerprint"],
            }
            torch.save(checkpoint, best_path)
            LOG.info("New best checkpoint saved: %s (validation Macro-F1=%.5f)", best_path, best_macro_f1)
        else:
            epochs_without_improvement += 1
            LOG.info("No improvement: %d/%d patience epoch(s)", epochs_without_improvement, args.patience)

        log_memory(args.device, LOG)
        if epochs_without_improvement >= args.patience:
            LOG.info("Early stopping activated at epoch %d; best epoch was %d", epoch, best_epoch)
            break

    if not best_path.exists():
        raise RuntimeError(f"No checkpoint was saved for run {run_name}")
    try:
        best_checkpoint = torch.load(best_path, map_location=args.device, weights_only=False)
    except TypeError:  # compatibility with older PyTorch releases
        best_checkpoint = torch.load(best_path, map_location=args.device)
    model.load_state_dict(best_checkpoint["state_dict"])

    # Thresholds are selected only on validation; test sets are never used for tuning.
    val_logits, val_truth, final_val_loss = _predict_loader(model, validation_loader, args.device)
    val_probabilities = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -80, 80)))
    thresholds = tune_thresholds(val_truth, val_probabilities)
    val_tuned_metrics = calculate_metrics(val_truth, val_probabilities, thresholds)
    _log_metrics("VALIDATION (thresholds tuned on validation)", val_tuned_metrics)

    best_checkpoint["thresholds"] = thresholds.tolist()
    best_checkpoint["validation_macro_f1_tuned"] = val_tuned_metrics["macro_f1"]
    best_checkpoint["best_epoch"] = best_epoch
    torch.save(best_checkpoint, best_path)

    test_logits, test_truth, test_loss = _predict_loader(model, test_loader, args.device)
    test_probabilities = 1.0 / (1.0 + np.exp(-np.clip(test_logits, -80, 80)))
    test_metrics = calculate_metrics(test_truth, test_probabilities, thresholds)
    test_metrics["loss"] = test_loss
    _log_metrics("TEST (seen-source held-out test)", test_metrics)
    save_metrics(test_metrics, run_dir / "test_metrics.json")

    source_test_metrics = None
    if source_test_loader is not None:
        source_logits, source_truth, source_loss = _predict_loader(model, source_test_loader, args.device)
        source_probabilities = 1.0 / (1.0 + np.exp(-np.clip(source_logits, -80, 80)))
        source_test_metrics = calculate_metrics(source_truth, source_probabilities, thresholds)
        source_test_metrics["loss"] = source_loss
        _log_metrics("UNSEEN-SOURCE TEST", source_test_metrics)
        save_metrics(source_test_metrics, run_dir / "unseen_source_test_metrics.json")
    else:
        LOG.warning("No unseen-source test partition was available; only the grouped conventional test was evaluated.")

    save_metrics(val_tuned_metrics, run_dir / "validation_metrics_tuned.json")
    json_dump({label: float(thresholds[i]) for i, label in enumerate(LABELS)}, run_dir / "thresholds.json")
    with (run_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    run_summary = {
        "run_name": run_name,
        "architecture": architecture,
        "embedding_mode": embedding_mode,
        "seed": seed,
        "parameter_count": parameter_count,
        "best_epoch": best_epoch,
        "best_validation_macro_f1_at_0_5": best_macro_f1,
        "validation_macro_f1_tuned": val_tuned_metrics["macro_f1"],
        "test_macro_f1": test_metrics["macro_f1"],
        "unseen_source_test_macro_f1": None if source_test_metrics is None else source_test_metrics["macro_f1"],
        "checkpoint": str(best_path),
        "run_dir": str(run_dir),
    }
    json_dump(run_summary, run_dir / "run_summary.json")
    LOG.info("Completed run %s", run_name)
    LOG.info("Checkpoint: %s", best_path)
    return run_summary


def parse_args():
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train the 65-label multilabel MLP using recursively discovered CSV files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-dir", type=Path, default=project_root / "dataset", help="Root dataset folder (CSV files are discovered recursively).")
    parser.add_argument("--output-dir", type=Path, default=project_root / "artifacts", help="Where run checkpoints and reports are written.")
    parser.add_argument("--cache-dir", type=Path, default=project_root / "artifacts" / "cache", help="Embedding/data cache root.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps")
    parser.add_argument("--local-files-only", action="store_true", help="Do not download the encoder/tokenizer from Hugging Face.")
    parser.add_argument("--current-max-tokens", type=int, default=8192, help="Maximum encoded length for the current message, including prefix/special tokens.")
    parser.add_argument("--history-max-tokens", type=int, default=100, help="Keep the most recent N tokenizer tokens in the previous conversation.")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--embedding-log-every", type=int, default=50)
    parser.add_argument("--rebuild-cache", action="store_true", help="Force CSV validation and embedding extraction again.")
    parser.add_argument("--skip-invalid-rows", action="store_true", help="Explicitly skip malformed rows instead of aborting the dataset load.")
    parser.add_argument("--disable-source-test", action="store_true", help="Disable the additional held-out-source test.")
    parser.add_argument("--source-test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42, help="Seed used only for dataset partitioning.")
    parser.add_argument("--architecture", choices=["A", "B", "C", "all"], default="B")
    parser.add_argument("--embedding-mode", choices=["original", "l2", "both"], default="both")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated training seeds.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--warmup-fraction", type=float, default=0.03)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every-batches", type=int, default=100)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if not 0.0 <= args.source_test_fraction < 0.5:
        parser.error("--source-test-fraction must be >= 0 and < 0.5")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size and patience must be positive")
    if args.embedding_batch_size < 1 or args.embedding_log_every < 1 or args.current_max_tokens < 8 or args.history_max_tokens < 1:
        parser.error("embedding batch size, logging interval and token limits must be positive")
    if args.log_every_batches < 1 or args.num_workers < 0:
        parser.error("log-every-batches must be positive and num-workers must be >= 0")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.gradient_clip <= 0:
        parser.error("learning-rate and gradient-clip must be positive; weight-decay must be >= 0")
    if not 0.0 < args.warmup_fraction < 1.0:
        parser.error("warmup-fraction must be between 0 and 1")
    if not 0.0 < args.dropout < 1.0:
        parser.error("dropout must be between 0 and 1")
    try:
        args.seeds = [int(part.strip()) for part in args.seeds.split(",") if part.strip()]
    except ValueError:
        parser.error("--seeds must be a comma-separated list of integers")
    if not args.seeds:
        parser.error("At least one seed must be supplied")
    args.device = choose_device(args.device)
    args.output_dir = args.output_dir.resolve()
    args.cache_dir = args.cache_dir.resolve()
    return args


def main():
    args = parse_args()
    configure_logging(verbose=not args.quiet)
    LOG.info("=" * 100)
    LOG.info("65-label multilabel MLP trainer starting")
    LOG.info("Python=%s | PyTorch=%s | NumPy=%s", sys.version.split()[0], torch.__version__, np.__version__)
    LOG.info("Device selected: %s", args.device)
    LOG.info("Dataset directory: %s", args.dataset_dir.resolve())
    LOG.info("Output directory: %s", args.output_dir)
    LOG.info("Encoder: %s", args.model_id)
    LOG.info("Prefix: classification: | Pooling: masked mean | Normalization experiments: %s", args.embedding_mode)
    LOG.info("Domain input order: %s", ", ".join(DOMAIN_COLUMNS))
    LOG.info("Label count: %d", len(LABELS))

    cache_dir, manifest = prepare_cache(args)
    LOG.info("Cache ready | rows=%s | splits=%s", f"{manifest['rows']:,}", manifest["split_sizes"])

    architectures = ["A", "B", "C"] if args.architecture == "all" else [args.architecture]
    embedding_modes = ["original", "l2"] if args.embedding_mode == "both" else [args.embedding_mode]
    results = []
    total_runs = len(architectures) * len(embedding_modes) * len(args.seeds)
    run_number = 0
    for architecture in architectures:
        for embedding_mode in embedding_modes:
            for seed in args.seeds:
                run_number += 1
                LOG.info("RUN MATRIX: %d/%d", run_number, total_runs)
                results.append(
                    train_one_run(cache_dir, manifest, args, architecture, embedding_mode, seed)
                )

    summary_path = args.output_dir / "experiment_summary.json"
    json_dump({
        "dataset_fingerprint": manifest["fingerprint"],
        "runs": results,
    }, summary_path)
    LOG.info("All requested runs completed. Summary: %s", summary_path)
    ranked = sorted(results, key=lambda item: item["test_macro_f1"], reverse=True)
    LOG.info("Run ranking by conventional test Macro-F1:")
    for rank, result in enumerate(ranked, start=1):
        LOG.info(
            "%2d. %-42s test Macro-F1=%.5f | unseen-source Macro-F1=%s",
            rank,
            result["run_name"],
            result["test_macro_f1"],
            "n/a" if result["unseen_source_test_macro_f1"] is None else f"{result['unseen_source_test_macro_f1']:.5f}",
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        LOG.error("Training interrupted by user. Completed checkpoints remain on disk.")
        raise
    except Exception:
        logging.basicConfig(level=logging.ERROR)
        LOG.exception("Trainer failed. The traceback above identifies the failure point.")
        raise
