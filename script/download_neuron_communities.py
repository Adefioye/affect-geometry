#!/usr/bin/env python3
"""Download and verify an archived neuron-community run into the local olmo-2 folder."""

from __future__ import annotations

import argparse
from pathlib import Path

from _upload_common import human_size, safe_slug
from dotenv import dotenv_values
from huggingface_hub import HfApi, RepoFile, snapshot_download
from upload_neuron_communities import verify_upload

from affect_geometry.logging import configure_file_logging, get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "kokolamba/exp3-olmo2"
DEFAULT_RUN = "exp5-olmo2-v3-fidelity"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--run-id", default=DEFAULT_RUN)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    if args.run_id in {".", ".."} or safe_slug(args.run_id) != args.run_id:
        parser.error("--run-id must be a single lowercase filesystem-safe name")

    destination = PROJECT_ROOT / "olmo-2" / args.run_id
    if destination.exists() or destination.is_symlink():
        parser.error(f"Destination already exists; refusing to replace it: {destination}")
    token = dotenv_values(PROJECT_ROOT / ".env").get("HF_TOKEN")
    if not token:
        parser.error("HF_TOKEN is missing from the project .env file")

    prefix = f"neuron-communities/{args.run_id}"
    configure_file_logging(
        PROJECT_ROOT / "logs" / f"olmo-2__{args.run_id}__hub-download",
        "download_neuron_communities",
        repo=args.repo_id,
        path=prefix,
    )
    logger = get_logger()
    try:
        api = HfApi(token=token)
        revision = api.repo_info(
            args.repo_id, repo_type="dataset", revision=args.revision
        ).sha
        remote_files = [
            entry
            for entry in api.list_repo_tree(
                args.repo_id, prefix, recursive=True, revision=revision, repo_type="dataset"
            )
            if isinstance(entry, RepoFile)
        ]
        if not remote_files:
            raise RuntimeError(f"No files found under {prefix}")
        print(f"Source: hf://datasets/{args.repo_id}/{prefix}@{revision}", flush=True)
        print(f"Destination: {destination}", flush=True)
        print(
            f"Selected: {len(remote_files)} files, "
            f"{human_size(sum(entry.size for entry in remote_files))}",
            flush=True,
        )
        staging = PROJECT_ROOT / "outputs/hub-downloads" / safe_slug(args.repo_id) / revision
        logger.info("download.start revision=%s files=%d", revision, len(remote_files))
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            revision=revision,
            token=token,
            allow_patterns=[f"{prefix}/**"],
            local_dir=staging,
            max_workers=8,
        )
        staged_run = staging / prefix
        local_files = {
            Path(entry.path).relative_to(prefix).as_posix(): staging / entry.path
            for entry in remote_files
        }
        verify_upload(api, args.repo_id, prefix, revision, local_files)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Destination appeared during download: {destination}")
        staged_run.rename(destination)
        logger.info("download.verified files=%d destination=%s", len(local_files), destination)
        print(f"Verified {len(local_files)} files: {destination}")
    except Exception as error:
        message = f"{type(error).__name__}: {error}".replace(token, "[REDACTED]")
        logger.error("download.failed %s", message)
        raise SystemExit(f"Download failed: {message}") from None


if __name__ == "__main__":
    main()
