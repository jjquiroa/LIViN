#!/usr/bin/env python3
"""Verbose single-message or CSV-batch inference for a trained 65-label MLP."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

from embedder import ModernBERTEmbedder, choose_device
from labels import CURRENT_COLUMN, DOMAIN_COLUMNS, HISTORY_AVAILABLE_COLUMN, HISTORY_COLUMN, LABELS
from model import IntentMLP
from utils import configure_logging

LOG = logging.getLogger("intent_mlp.predict")


def _parse_domain(value, column: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{column} must be numeric, got {value!r}") from exc
    if not np.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{column} must be inside [0,1], got {value!r}")
    return number


def _read_input_csv(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Input CSV has no header: {path}")
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        required = {CURRENT_COLUMN, *DOMAIN_COLUMNS}
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"Input CSV is missing required column(s): {', '.join(missing)}")
        for row_number, raw in enumerate(reader, start=2):
            current = (raw.get(CURRENT_COLUMN) or "").strip() or "..."
            history = (raw.get(HISTORY_COLUMN) or "").strip()
            if HISTORY_AVAILABLE_COLUMN in raw and (raw.get(HISTORY_AVAILABLE_COLUMN) or "").strip() != "":
                flag_text = raw[HISTORY_AVAILABLE_COLUMN].strip()
                if flag_text not in {"0", "1"}:
                    raise ValueError(f"{path}:{row_number}: history_available must be 0 or 1, got {flag_text!r}")
                history_available = int(flag_text)
            else:
                history_available = int(bool(history))
            if history_available and not history:
                raise ValueError(f"{path}:{row_number}: history_available=1 but conversation_history is empty")
            if not history_available:
                history = ""
            domains = [_parse_domain(raw.get(column, ""), column) for column in DOMAIN_COLUMNS]
            rows.append({
                "current": current,
                "history": history,
                "history_available": history_available,
                "domains": domains,
                "row_number": row_number,
            })
    if not rows:
        raise ValueError(f"Input CSV contains no data rows: {path}")
    return rows


def _load_checkpoint(path: Path, device: torch.device) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    required = {"state_dict", "architecture", "label_order", "domain_order", "embedding_model_id", "thresholds", "embedding_mode", "task_prefix", "pooling"}
    missing = sorted(required - set(checkpoint))
    if missing:
        raise ValueError(f"Checkpoint is missing required metadata: {', '.join(missing)}")
    if checkpoint["label_order"] != LABELS:
        raise ValueError("Checkpoint label order does not match this program's canonical 65-label schema.")
    if checkpoint["domain_order"] != DOMAIN_COLUMNS:
        raise ValueError("Checkpoint domain order does not match the current program schema.")
    if len(checkpoint["thresholds"]) != len(LABELS):
        raise ValueError("Checkpoint must contain exactly 65 thresholds.")
    if checkpoint["task_prefix"] != "classification: ":
        raise ValueError(f"Unsupported encoder task prefix in checkpoint: {checkpoint['task_prefix']!r}")
    if checkpoint["pooling"] != "masked_mean":
        raise ValueError(f"Unsupported embedding pooling in checkpoint: {checkpoint['pooling']!r}")
    if checkpoint.get("input_dim", 1541) != 1541:
        raise ValueError("Checkpoint input dimension is incompatible with this 1541-feature model.")
    return checkpoint


def _prepare_tensors(rows: list[dict], checkpoint: dict, args, device: torch.device):
    embedder = ModernBERTEmbedder(
        model_id=checkpoint["embedding_model_id"],
        device=device,
        max_length=int(checkpoint.get("current_max_tokens", 8192)),
        history_max_tokens=int(checkpoint.get("history_max_tokens", 100)),
        local_files_only=args.local_files_only,
    )
    currents = [row["current"] for row in rows]
    current_embeddings = embedder.encode(currents, batch_size=args.embedding_batch_size)

    history_embeddings = np.zeros((len(rows), 768), dtype=np.float32)
    present_indices = [i for i, row in enumerate(rows) if row["history_available"] == 1]
    if present_indices:
        history_texts = [embedder.prepare_history(rows[i]["history"]) for i in present_indices]
        history_embeddings[present_indices] = embedder.encode(
            history_texts, batch_size=args.embedding_batch_size
        )
    domains = np.asarray([row["domains"] for row in rows], dtype=np.float32)
    history_present = np.asarray([row["history_available"] for row in rows], dtype=np.float32)

    current_tensor = torch.from_numpy(current_embeddings).to(device)
    history_tensor = torch.from_numpy(history_embeddings).to(device)
    if checkpoint["embedding_mode"] == "l2":
        current_tensor = torch.nn.functional.normalize(current_tensor, p=2, dim=1)
        history_tensor = torch.nn.functional.normalize(history_tensor, p=2, dim=1)
    elif checkpoint["embedding_mode"] != "original":
        raise ValueError(f"Unknown checkpoint embedding mode: {checkpoint['embedding_mode']!r}")

    return (
        current_tensor,
        history_tensor,
        torch.from_numpy(domains).to(device),
        torch.from_numpy(history_present).to(device),
    )


def _run_predictions(model, tensors, thresholds: np.ndarray, device: torch.device):
    model.eval()
    with torch.inference_mode():
        logits = model(*tensors)
        probabilities = torch.sigmoid(logits).float().cpu().numpy()
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("The classifier produced NaN/Inf probabilities; inspect checkpoint and input embeddings.")
    predictions = (probabilities >= thresholds.reshape(1, -1)).astype(np.uint8)
    return probabilities, predictions


def _print_single_result(row: dict, probabilities: np.ndarray, predictions: np.ndarray, thresholds: np.ndarray, top_k: int):
    selected = np.flatnonzero(predictions)
    LOG.info("Current message: %r", row["current"])
    LOG.info("History available: %s", bool(row["history_available"]))
    LOG.info("Domain scores (%s): %s", ", ".join(DOMAIN_COLUMNS), row["domains"])
    LOG.info("Predicted labels: %d/%d", len(selected), len(LABELS))
    if len(selected):
        LOG.info("Positive predictions:")
        for index in selected[np.argsort(probabilities[selected])[::-1]]:
            LOG.info("  %-38s probability=%.4f threshold=%.2f", LABELS[index], probabilities[index], thresholds[index])
    else:
        LOG.warning("No label crossed its saved threshold. This is not the same as an all-zero training example.")
    top = np.argsort(probabilities)[::-1][: max(1, min(top_k, len(LABELS)))]
    LOG.info("Top %d probabilities (including labels below threshold):", len(top))
    for index in top:
        marker = "PREDICTED" if predictions[index] else "below threshold"
        LOG.info("  %-38s %.4f | threshold=%.2f | %s", LABELS[index], probabilities[index], thresholds[index], marker)


def _write_batch_csv(path: Path, rows: list[dict], probabilities: np.ndarray, predictions: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["current", "conversation_history", "history_available", *DOMAIN_COLUMNS, "predicted_labels"]
    fields += [f"prob_{label}" for label in LABELS]
    fields += [f"pred_{label}" for label in LABELS]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows):
            result = {
                "current": row["current"],
                "conversation_history": row["history"],
                "history_available": row["history_available"],
                "predicted_labels": ";".join(LABELS[j] for j in np.flatnonzero(predictions[i])),
            }
            result.update({DOMAIN_COLUMNS[j]: row["domains"][j] for j in range(len(DOMAIN_COLUMNS))})
            result.update({f"prob_{label}": float(probabilities[i, j]) for j, label in enumerate(LABELS)})
            result.update({f"pred_{label}": int(predictions[i, j]) for j, label in enumerate(LABELS)})
            writer.writerow(result)
    LOG.info("Wrote %d prediction row(s) to %s", len(rows), path)


def parse_args():
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run the trained multilabel classifier on one message or a CSV batch.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best_model.pt")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--current", help="Current message. Empty/whitespace is converted to '...'.")
    input_group.add_argument("--input-csv", type=Path, help="Batch CSV with current + four domain columns; history columns are optional.")
    parser.add_argument("--history", default="", help="Previous conversation text for single-message inference.")
    parser.add_argument("--history-available", choices=["0", "1"], default=None, help="Override inferred availability for single-message inference.")
    parser.add_argument("--rpg-comprehension", type=float, default=0.5)
    parser.add_argument("--cyberpunk-comprehension", type=float, default=0.5)
    parser.add_argument("--internet-comprehension", type=float, default=0.5)
    parser.add_argument("--advanced-english-comprehension", type=float, default=0.5)
    parser.add_argument("--output-csv", type=Path, default=None, help="Batch output path; defaults beside input CSV.")
    parser.add_argument("--json-output", action="store_true", help="Print a machine-readable JSON result for single-message inference.")
    parser.add_argument("--top-k", type=int, default=15, help="How many highest-probability labels to show in verbose single-message output.")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    args.device = choose_device(args.device)
    args.checkpoint = args.checkpoint.resolve()
    return args


def main():
    args = parse_args()
    configure_logging(verbose=not args.quiet)
    LOG.info("Starting inference")
    LOG.info("PyTorch=%s | device=%s", torch.__version__, args.device)
    checkpoint = _load_checkpoint(args.checkpoint, args.device)
    LOG.info("Loaded checkpoint: %s", args.checkpoint)
    LOG.info(
        "Model metadata | architecture=%s | embedding_mode=%s | encoder=%s | best_epoch=%s | parameters=%s",
        checkpoint["architecture"], checkpoint["embedding_mode"], checkpoint["embedding_model_id"],
        checkpoint.get("best_epoch", "unknown"), f"{checkpoint.get('parameter_count', 0):,}",
    )

    model = IntentMLP(
        architecture=checkpoint["architecture"],
        num_labels=len(LABELS),
        dropout=float(checkpoint.get("dropout", 0.2)),
    ).to(args.device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    thresholds = np.asarray(checkpoint["thresholds"], dtype=np.float32)

    if args.current is not None:
        current = args.current.strip() or "..."
        history = args.history.strip()
        history_available = int(args.history_available) if args.history_available is not None else int(bool(history))
        if history_available and not history:
            raise ValueError("--history-available 1 requires non-empty --history")
        if not history_available:
            if history:
                LOG.warning("History text was supplied but history_available=0; the text will be ignored.")
            history = ""
        domains = [
            _parse_domain(args.rpg_comprehension, DOMAIN_COLUMNS[0]),
            _parse_domain(args.cyberpunk_comprehension, DOMAIN_COLUMNS[1]),
            _parse_domain(args.internet_comprehension, DOMAIN_COLUMNS[2]),
            _parse_domain(args.advanced_english_comprehension, DOMAIN_COLUMNS[3]),
        ]
        rows = [{
            "current": current,
            "history": history,
            "history_available": history_available,
            "domains": domains,
        }]
    else:
        rows = _read_input_csv(args.input_csv.resolve())
        LOG.info("Loaded %d input row(s) from %s", len(rows), args.input_csv.resolve())

    tensors = _prepare_tensors(rows, checkpoint, args, args.device)
    probabilities, predictions = _run_predictions(model, tensors, thresholds, args.device)
    neutral_index = LABELS.index("emotional_neutral")
    other_emotions = [i for i, label in enumerate(LABELS) if label.startswith("emotional_") and label != "emotional_neutral"]
    conflict_count = int(np.sum((predictions[:, neutral_index] == 1) & (predictions[:, other_emotions].sum(axis=1) > 0)))
    if conflict_count:
        LOG.warning(
            "%d row(s) predict emotional_neutral together with another emotion. Raw independent sigmoid predictions are preserved; no hard rule was applied.",
            conflict_count,
        )

    if args.current is not None:
        _print_single_result(rows[0], probabilities[0], predictions[0], thresholds, args.top_k)
        if args.json_output:
            payload = {
                "current": rows[0]["current"],
                "history_available": rows[0]["history_available"],
                "probabilities": {label: float(probabilities[0, i]) for i, label in enumerate(LABELS)},
                "predictions": {label: int(predictions[0, i]) for i, label in enumerate(LABELS)},
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        output_path = args.output_csv or args.input_csv.with_name(args.input_csv.stem + "_predictions.csv")
        _write_batch_csv(output_path.resolve(), rows, probabilities, predictions)
        LOG.info("Prediction completion | rows=%d | positive predictions=%d", len(rows), int(predictions.sum()))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        LOG.error("Prediction interrupted by user.")
        raise
    except Exception:
        logging.basicConfig(level=logging.ERROR)
        LOG.exception("Prediction failed. Review the traceback and preceding validation logs.")
        raise
