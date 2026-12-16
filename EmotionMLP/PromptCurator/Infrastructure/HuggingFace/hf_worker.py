#!/usr/bin/env python3
"""Small, non-interactive adapter around the official huggingface_hub API.

The access token is read only from HF_TOKEN in this child process. The request itself
arrives through stdin so it is never added to argv or written to a file.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any


def main() -> int:
    try:
        from huggingface_hub import CommitOperationAdd, HfApi

        request: dict[str, Any] = json.load(sys.stdin)
        action = request.get("action")

        if action == "detect_accelerator":
            accelerator = "unknown"
            try:
                import torch
                if torch.cuda.is_available():
                    accelerator = "gpu"
            except Exception:
                pass
            if accelerator != "gpu":
                try:
                    import torch_xla.runtime as xr
                    if xr.global_runtime_device_count() > 0:
                        accelerator = "tpu"
                except Exception:
                    try:
                        import torch_xla.core.xla_model as xm
                        if xm.get_xla_supported_devices():
                            accelerator = "tpu"
                    except Exception:
                        pass
            if accelerator == "unknown":
                try:
                    import torch  # noqa: F401
                    accelerator = "cpu"
                except Exception:
                    accelerator = "unknown"
            print(json.dumps({"accelerator": accelerator}))
            return 0

        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            raise RuntimeError("HF_TOKEN was not supplied to the Hugging Face worker.")
        api = HfApi(token=token)
        repo_id = request.get("repoId")
        repo_type = request.get("repoType", "dataset")

        if not repo_id:
            raise ValueError("repoId is required")

        if action == "head":
            info = api.repo_info(
                repo_id=repo_id,
                repo_type=repo_type,
                revision=request.get("revision", "main"),
            )
            print(json.dumps({"sha": info.sha}))
            return 0

        if action == "resolve_file":
            revision = request.get("revision", "main")
            path = request.get("path")
            if not path:
                raise ValueError("path is required")
            info = api.repo_info(repo_id=repo_id, repo_type=repo_type, revision=revision)
            # Pin metadata lookup to the exact commit returned by repo_info. Looking up the
            # moving branch name twice could pair an older commit SHA with a newer blob ID.
            entries = api.get_paths_info(
                repo_id=repo_id,
                paths=[path],
                repo_type=repo_type,
                revision=info.sha,
            )
            file_info = next((entry for entry in entries if getattr(entry, "path", None) == path), None)
            if file_info is None:
                raise FileNotFoundError(f"Repository file not found: {path}")
            print(json.dumps({
                "revisionSha": info.sha,
                "blobId": file_info.blob_id,
                "sizeBytes": file_info.size,
            }))
            return 0

        if action == "create_commit":
            additions = request.get("additions") or []
            if not additions:
                raise ValueError("At least one addition is required")
            operations = []
            for item in additions:
                local_path = Path(item["localPath"]).expanduser().resolve(strict=True)
                remote_path = item["pathInRepo"]
                if not local_path.is_file():
                    raise FileNotFoundError(str(local_path))
                operations.append(CommitOperationAdd(
                    path_in_repo=remote_path,
                    path_or_fileobj=str(local_path),
                ))

            result = api.create_commit(
                repo_id=repo_id,
                repo_type=repo_type,
                revision=request.get("revision", "main"),
                parent_commit=request["parentCommit"],
                commit_message=request.get("commitMessage", "PromptCurator checkpoint"),
                operations=operations,
                num_threads=max(1, int(request.get("uploadThreads", 4))),
            )
            print(json.dumps({"oid": result.oid, "commitUrl": result.commit_url}))
            return 0

        raise ValueError(f"Unsupported action: {action}")

    except Exception as exc:  # stderr only; stdout remains machine-readable
        print(f"Hugging Face worker error: {type(exc).__name__}: {exc}", file=sys.stderr)
        if os.environ.get("PROMPTCURATOR_TRACEBACK", "0") == "1":
            traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
