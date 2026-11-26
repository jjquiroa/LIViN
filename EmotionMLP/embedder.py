"""Frozen ModernBERT embedding extraction for classification features."""
from __future__ import annotations

import logging
from typing import Iterable, Sequence

import numpy as np
import torch

LOG = logging.getLogger("intent_mlp.embedder")
DEFAULT_MODEL_ID = "nomic-ai/modernbert-embed-base"
TASK_PREFIX = "classification: "
EMBEDDING_DIM = 768


def choose_device(requested: str | torch.device = "auto") -> torch.device:
    if isinstance(requested, torch.device):
        return requested
    requested = str(requested).lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    if device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS was requested, but PyTorch MPS is not available.")
    return device


class ModernBERTEmbedder:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        max_length: int = 8192,
        history_max_tokens: int = 100,
        local_files_only: bool = False,
    ):
        self.model_id = model_id
        self.device = choose_device(device)
        self.max_length = int(max_length)
        self.history_max_tokens = int(history_max_tokens)
        self.local_files_only = local_files_only
        if self.max_length < 8:
            raise ValueError("max_length must be at least 8")
        if self.history_max_tokens < 1:
            raise ValueError("history_max_tokens must be positive")

        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError("transformers is required. Install dependencies with: pip install -r requirements.txt") from exc

        LOG.info("Loading tokenizer: %s", model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        LOG.info("Loading frozen encoder: %s", model_id)
        self.model = AutoModel.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        self.model.to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        hidden_size = int(getattr(self.model.config, "hidden_size", 0))
        if hidden_size != EMBEDDING_DIM:
            raise ValueError(
                f"Expected ModernBERT hidden size {EMBEDDING_DIM}, got {hidden_size}. "
                "The current MLP expects 768-dimensional embeddings."
            )
        model_limit = getattr(self.model.config, "max_position_embeddings", self.max_length)
        self.max_length = min(self.max_length, int(model_limit))
        LOG.info(
            "Encoder ready | device=%s | hidden=%d | max_length=%d | history_content_tokens=%d | pooling=masked mean | prefix=%r",
            self.device,
            hidden_size,
            self.max_length,
            self.history_max_tokens,
            TASK_PREFIX,
        )

    def prepare_history(self, text: str | None) -> str:
        """Keep the most recent N tokenizer tokens, then decode back to text."""
        text = (text or "").strip()
        if not text:
            return ""
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )
        token_ids = encoded["input_ids"]
        if len(token_ids) > self.history_max_tokens:
            token_ids = token_ids[-self.history_max_tokens :]
            text = self.tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        return text.strip()

    @staticmethod
    def _masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand_as(last_hidden_state).to(last_hidden_state.dtype)
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    @torch.inference_mode()
    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 16,
        log_every: int = 50,
        show_progress: bool = True,
    ) -> np.ndarray:
        if batch_size < 1:
            raise ValueError("embedding batch_size must be positive")
        if not texts:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        result = np.empty((len(texts), EMBEDDING_DIM), dtype=np.float32)
        total_batches = (len(texts) + batch_size - 1) // batch_size
        for batch_number, start in enumerate(range(0, len(texts), batch_size), start=1):
            batch_texts = [TASK_PREFIX + (text if text.strip() else "...") for text in texts[start : start + batch_size]]
            tokens = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            outputs = self.model(**tokens)
            pooled = self._masked_mean_pool(outputs.last_hidden_state, tokens["attention_mask"])
            batch_embeddings = pooled.float().cpu().numpy()
            if not np.isfinite(batch_embeddings).all():
                raise FloatingPointError(f"ModernBERT produced NaN/Inf at embedding batch {batch_number}")
            result[start : start + len(batch_embeddings)] = batch_embeddings
            if show_progress and (batch_number == 1 or batch_number % log_every == 0 or batch_number == total_batches):
                LOG.info(
                    "Embedding progress: batch %d/%d | %d/%d text(s)",
                    batch_number,
                    total_batches,
                    min(start + batch_size, len(texts)),
                    len(texts),
                )
        return result

    @torch.inference_mode()
    def encode_dataset(
        self,
        currents: Sequence[str],
        histories: Sequence[str],
        history_available: np.ndarray,
        batch_size: int = 16,
        log_every: int = 50,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not (len(currents) == len(histories) == len(history_available)):
            raise ValueError("currents, histories and history_available must have equal lengths")
        count = len(currents)
        LOG.info("Starting current-message embedding extraction for %d row(s)", count)
        current_embeddings = self.encode(currents, batch_size=batch_size, log_every=log_every)

        history_embeddings = np.zeros((count, EMBEDDING_DIM), dtype=np.float32)
        present_indices = np.flatnonzero(history_available.astype(np.uint8))
        LOG.info("History available for %d/%d row(s)", len(present_indices), count)
        if len(present_indices):
            prepared_histories = [self.prepare_history(histories[int(i)]) for i in present_indices]
            encoded_histories = self.encode(
                prepared_histories, batch_size=batch_size, log_every=log_every
            )
            history_embeddings[present_indices] = encoded_histories

        return current_embeddings, history_embeddings

    def encode_dataset_to_memmaps(
        self,
        currents: Sequence[str],
        histories: Sequence[str],
        history_available: np.ndarray,
        output_dir,
        batch_size: int = 16,
        log_every: int = 50,
    ) -> tuple[str, str]:
        """Stream embeddings to .npy memory maps instead of holding all vectors in RAM."""
        from pathlib import Path

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        count = len(currents)
        if not (len(histories) == len(history_available) == count):
            raise ValueError("currents, histories and history_available must have equal lengths")

        current_path = output_dir / "current_embeddings.npy"
        history_path = output_dir / "history_embeddings.npy"
        current_map = np.lib.format.open_memmap(
            current_path, mode="w+", dtype=np.float32, shape=(count, EMBEDDING_DIM)
        )
        history_map = np.lib.format.open_memmap(
            history_path, mode="w+", dtype=np.float32, shape=(count, EMBEDDING_DIM)
        )
        history_map[:] = 0.0

        total_chunks = (count + batch_size - 1) // batch_size
        LOG.info("Streaming embeddings into memory-mapped arrays | rows=%d | chunks=%d", count, total_chunks)
        for chunk_number, start in enumerate(range(0, count, batch_size), start=1):
            end = min(start + batch_size, count)
            current_batch = self.encode(currents[start:end], batch_size=batch_size, log_every=10**9, show_progress=False)
            current_map[start:end] = current_batch

            available_local = np.flatnonzero(history_available[start:end].astype(np.uint8))
            if len(available_local):
                original_indices = start + available_local
                history_texts = [self.prepare_history(histories[int(i)]) for i in original_indices]
                history_batch = self.encode(history_texts, batch_size=batch_size, log_every=10**9, show_progress=False)
                history_map[original_indices] = history_batch

            if chunk_number == 1 or chunk_number % log_every == 0 or chunk_number == total_chunks:
                LOG.info(
                    "Dataset embedding progress: chunk %d/%d | rows %d-%d of %d | history rows in chunk=%d",
                    chunk_number, total_chunks, start + 1, end, count, len(available_local)
                )
                current_map.flush()
                history_map.flush()

        current_map.flush()
        history_map.flush()
        del current_map, history_map
        LOG.info("Finished writing embedding arrays: %s and %s", current_path, history_path)
        return str(current_path), str(history_path)
