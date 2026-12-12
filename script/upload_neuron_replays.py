#!/usr/bin/env python3
"""Archive the saved OLMo 2 union replay run in its Hugging Face dataset."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from _upload_common import human_size, load_manifest, load_project_environment
from upload_neuron_communities import DEFAULT_MODEL, DEFAULT_REPO, REMOTE_FOLDER, verify_upload

from affect_geometry.logging import configure_file_logging, get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "exp5-olmo2-v3-union-replays"
RUN_DIRECTORY = PROJECT_ROOT / "outputs" / "neuron-replays" / RUN_ID
DESTINATION = f"{REMOTE_FOLDER}/{RUN_ID}"


def replay_files(run_directory: Path) -> dict[str, Path]:
    manifest = load_manifest(run_directory)
    if (
        manifest["source_model"]["model_id"] != DEFAULT_MODEL
        or manifest["config"]["run_id"] != RUN_ID
    ):
        raise ValueError(f"Unexpected model or run ID in {run_directory / 'manifest.json'}")

    files = {}
    for path in sorted(run_directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Replay run contains a symbolic link: {path}")
        if path.is_file():
            files[path.relative_to(run_directory).as_posix()] = path
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print the local upload plan")
    args = parser.parse_args()

    files = replay_files(RUN_DIRECTORY)
    size = human_size(sum(path.stat().st_size for path in files.values()))
    print(f"Local run: {RUN_DIRECTORY}", flush=True)
    print(f"Destination: hf://datasets/{DEFAULT_REPO}/{DESTINATION}/", flush=True)
    print(f"Selected: {len(files)} files, {size}", flush=True)
    if args.dry_run:
        return

    load_project_environment(PROJECT_ROOT)
    token = os.environ.get("HF_TOKEN")
    if not token:
        parser.error("Set HF_TOKEN in the project .env file or export it in the environment")

    from huggingface_hub import HfApi

    configure_file_logging(
        PROJECT_ROOT / "logs" / f"olmo-2__{RUN_ID}__hub-upload",
        "upload_neuron_replays",
        repo=DEFAULT_REPO,
        path=DESTINATION,
        files=len(files),
    )
    logger = get_logger()
    try:
        api = HfApi(token=token)
        api.dataset_info(DEFAULT_REPO)
        commit = api.upload_folder(
            repo_id=DEFAULT_REPO,
            repo_type="dataset",
            folder_path=RUN_DIRECTORY,
            path_in_repo=DESTINATION,
            allow_patterns=list(files),
            commit_message=f"Archive EXP5 neuron replay artifacts for {RUN_ID}",
        )
        verify_upload(api, DEFAULT_REPO, DESTINATION, commit.oid, files)
    except Exception as error:
        message = f"{type(error).__name__}: {error}".replace(token, "[REDACTED]")
        logger.error("upload.failed %s", message)
        raise SystemExit(f"Upload failed: {message}") from None

    url = f"{api.endpoint}/datasets/{DEFAULT_REPO}/tree/{commit.oid}/{DESTINATION}"
    logger.info("upload.verified files=%d url=%s", len(files), url)
    print(f"Verified {len(files)} files: {url}")


if __name__ == "__main__":
    main()
