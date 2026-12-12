#!/usr/bin/env python3
"""Archive the three completed EXP6 activation scaling runs on Hugging Face."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from _upload_common import human_size, load_manifest, load_project_environment
from upload_neuron_communities import REMOTE_FOLDER, verify_upload

from affect_geometry.logging import configure_file_logging, get_logger, progress

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_FILES = {
    "discovery/masks.json",
    "metrics.csv",
    "selected_gains.json",
    "validation/gain_grid.csv",
    *(
        f"{split}/{name}.parquet"
        for split in ("validation", "test")
        for name in ("cohort", "predictions", "path_scores")
    ),
}
HEAD_FILES = ("discovery/head_attribution.parquet", "discovery/head_frequencies.csv")
NEURON_FILES = (
    "discovery/architecture.json",
    "discovery/cohort.parquet",
    "discovery/label_paths.json",
    "discovery/neuron_attribution.parquet",
    "discovery/neuron_frequencies.csv",
)


@dataclass(frozen=True)
class ArchiveTarget:
    model: str
    run_id: str
    repo_id: str
    discovery_files: tuple[str, ...]

    @property
    def prefix(self) -> str:
        return f"{REMOTE_FOLDER}/{self.run_id}"


TARGETS = (
    ArchiveTarget(
        model="allenai/OLMo-2-1124-7B-Instruct",
        run_id="exp6-olmo2-activation-scaling",
        repo_id="kokolamba/exp3-olmo2",
        discovery_files=HEAD_FILES,
    ),
    ArchiveTarget(
        model="google/gemma-2-9b",
        run_id="exp6-gemma2-9b-activation-scaling",
        repo_id="kokolamba/exp3-gemma2",
        discovery_files=HEAD_FILES + NEURON_FILES,
    ),
    ArchiveTarget(
        model="swiss-ai/Apertus-8B-Instruct-2509",
        run_id="exp6-apertus-8b-activation-scaling",
        repo_id="kokolamba/exp3-apertus",
        discovery_files=NEURON_FILES,
    ),
)


def run_files(run: Path, target: ArchiveTarget) -> dict[str, Path]:
    if run.is_symlink():
        raise ValueError(f"EXP6 run directory is a symbolic link: {run}")
    manifest = load_manifest(run)
    if (
        manifest.get("experiment") != "exp6_activation_scaling"
        or manifest.get("config", {}).get("run_id") != target.run_id
        or manifest.get("source_model", {}).get("model_id") != target.model
    ):
        raise ValueError(f"Expected EXP6 run {target.run_id} for {target.model} in {run}")

    status = json.loads((run / "status.json").read_text())
    if status.get("complete") is not True or status.get("stage") != "complete":
        raise ValueError(f"EXP6 run {target.run_id} is incomplete (stage: {status.get('stage')})")

    files = {}
    for path in sorted(run.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"EXP6 run contains a symbolic link: {path}")
        if path.is_file():
            files[path.relative_to(run).as_posix()] = path
    required = RESULT_FILES.union(target.discovery_files)
    missing = sorted(
        name for name in required if name not in files or files[name].stat().st_size == 0
    )
    if missing:
        names = ", ".join(missing)
        raise ValueError(f"EXP6 run {target.run_id} has missing or empty files: {names}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs/exp6")
    parser.add_argument("--dry-run", action="store_true", help="Validate runs and print the plan")
    args = parser.parse_args()

    root = args.output_root.expanduser().resolve()
    try:
        selections = [(target, run_files(root / target.run_id, target)) for target in TARGETS]
    except (OSError, ValueError) as error:
        parser.error(str(error))

    for target, files in selections:
        size = human_size(sum(path.stat().st_size for path in files.values()))
        print(f"Local run: {root / target.run_id}", flush=True)
        print(f"Destination: hf://datasets/{target.repo_id}/{target.prefix}/", flush=True)
        print(f"Selected: {len(files)} files, {size}", flush=True)
    if args.dry_run:
        return

    load_project_environment(PROJECT_ROOT)
    from huggingface_hub import HfApi

    api = HfApi(token=True)
    revisions = {target.repo_id: api.dataset_info(target.repo_id).sha for target in TARGETS}
    for target, files in progress(selections, description="Archiving EXP6 runs", unit="run"):
        model_slug = target.repo_id.rsplit("/", 1)[-1]
        configure_file_logging(
            PROJECT_ROOT / "logs" / f"{model_slug}__{target.run_id}__hub-upload",
            "upload_activation_scaling",
            repo=target.repo_id,
            path=target.prefix,
            files=len(files),
        )
        logger = get_logger()
        try:
            commit = api.upload_folder(
                repo_id=target.repo_id,
                repo_type="dataset",
                folder_path=root / target.run_id,
                path_in_repo=target.prefix,
                parent_commit=revisions[target.repo_id],
                allow_patterns=list(files),
                commit_message=f"Archive EXP6 activation scaling artifacts for {target.run_id}",
            )
            verify_upload(api, target.repo_id, target.prefix, commit.oid, files)
        except Exception:
            logger.exception("upload.failed run_id=%s", target.run_id)
            raise
        url = f"{api.endpoint}/datasets/{target.repo_id}/tree/{commit.oid}/{target.prefix}"
        logger.info("upload.verified run_id=%s files=%d url=%s", target.run_id, len(files), url)
        print(f"Verified {len(files)} files: {url}", flush=True)


if __name__ == "__main__":
    main()
