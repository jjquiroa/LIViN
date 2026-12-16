#!/usr/bin/env python3
"""Minimal JSON stdin/stdout adapter for huggingface_hub. HF_TOKEN is env-only."""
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
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            raise RuntimeError("HF_TOKEN was not supplied to the Hugging Face worker.")
        api = HfApi(token=token)
        repo_id = request.get("repoId")
        repo_type = request.get("repoType", "dataset")
        if not repo_id:
            raise ValueError("repoId is required")

        if action == "head":
            info = api.repo_info(repo_id=repo_id, repo_type=repo_type, revision=request.get("revision", "main"))
            print(json.dumps({"sha": info.sha}))
            return 0
        if action == "resolve_file":
            revision = request.get("revision", "main")
            path = request.get("path")
            if not path:
                raise ValueError("path is required")
            info = api.repo_info(repo_id=repo_id, repo_type=repo_type, revision=revision)
            entries = api.get_paths_info(repo_id=repo_id, paths=[path], repo_type=repo_type, revision=info.sha)
            item = next((entry for entry in entries if getattr(entry, "path", None) == path), None)
            if item is None:
                raise FileNotFoundError(f"Repository file not found: {path}")
            print(json.dumps({"revisionSha": info.sha, "blobId": item.blob_id, "sizeBytes": item.size}))
            return 0
        if action == "create_commit":
            additions = request.get("additions") or []
            if not additions:
                raise ValueError("At least one addition is required")
            operations = []
            for item in additions:
                local = Path(item["localPath"]).expanduser().resolve(strict=True)
                if not local.is_file():
                    raise FileNotFoundError(str(local))
                operations.append(CommitOperationAdd(path_in_repo=item["pathInRepo"], path_or_fileobj=str(local)))
            result = api.create_commit(
                repo_id=repo_id, repo_type=repo_type,
                revision=request.get("revision", "main"),
                parent_commit=request["parentCommit"],
                commit_message=request.get("commitMessage", "PromptCurator checkpoint"),
                operations=operations, num_threads=max(1, int(request.get("uploadThreads", 4))),
            )
            print(json.dumps({"oid": result.oid, "commitUrl": result.commit_url}))
            return 0
        raise ValueError(f"Unsupported action: {action}")
    except Exception as exc:
        print(f"Hugging Face worker error: {type(exc).__name__}: {exc}", file=sys.stderr)
        if os.environ.get("PROMPTCURATOR_TRACEBACK", "0") == "1":
            traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
