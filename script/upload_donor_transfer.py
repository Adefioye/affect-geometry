#!/usr/bin/env python3
"""Archive completed EXP7 donor retrieval and EXP8 transfer outputs on Hugging Face."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _upload_common import human_size, load_project_environment
from upload_neuron_communities import REMOTE_FOLDER, verify_upload

from affect_geometry.classification.protocol import MODELS
from affect_geometry.logging import configure_file_logging, get_logger, progress
from affect_geometry.persistence.correctness_geometry import checksum, fingerprint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_SLUGS = {"apertus": "apertus-8b", "gemma2": "gemma2-9b", "olmo2": "olmo2"}
EXP7_ARTIFACTS = {"donors.parquet"}
EXP8_ARTIFACTS = {
    "donors.sqlite",
    "manifest.json",
    "metrics.csv",
    "selected_gains.json",
    "status.json",
    "validation/gain_grid.csv",
    *(
        f"{split}/{name}"
        for split in ("validation", "test")
        for name in ("path_scores.parquet", "predictions.parquet", "records.sqlite")
    ),
}
CHECKPOINT = "checkpoints/run.json"
REPORT = "analysis-report/analysis.md"
SWEEP_FILES = tuple(
    f"analysis-report/plots/validation-strength-sweep.{extension}" for extension in ("csv", "png")
)


def require_artifact(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.as_posix() != name or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid run artifact path in {root}: {name}")
    path = root / relative
    if path.resolve() != path:
        raise ValueError(f"Symbolic link in run artifact path: {path}")
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty run artifact: {path}")
    return path


def run_files(
    run: Path, model: str, experiment: str, required: set[str]
) -> tuple[dict[str, Path], dict, dict]:
    manifest_path = require_artifact(run, "manifest.json")
    manifest = json.loads(manifest_path.read_text())
    population = manifest.get("population", {})
    if (
        manifest.get("experiment") != experiment
        or population.get("model") != model
        or population.get("source_model", {}).get("model_id") != MODELS[model][0]
    ):
        raise ValueError(f"Expected {experiment} for {model} in {manifest_path}")

    checkpoint_path = require_artifact(run, CHECKPOINT)
    checkpoint = json.loads(checkpoint_path.read_text())
    artifacts = checkpoint["artifacts"]
    if checkpoint["provenance"] != fingerprint(manifest) or not required.issubset(artifacts):
        raise ValueError(f"Invalid or incomplete run checkpoint in {run}")

    files = {"manifest.json": manifest_path, CHECKPOINT: checkpoint_path}
    for name, digest in sorted(artifacts.items()):
        path = require_artifact(run, name)
        if checksum(path) != digest:
            raise ValueError(f"Run artifact checksum mismatch: {path}")
        files[name] = path
    return files, manifest, checkpoint


def model_archives(root: Path, model: str) -> dict[str, dict[str, Path]]:
    exp7, manifest7, checkpoint7 = run_files(
        root / "exp7" / model, model, "exp7_donor_retrieval", EXP7_ARTIFACTS
    )
    exp8, manifest8, _ = run_files(
        root / "exp8" / model, model, "exp8_donor_transfer", EXP8_ARTIFACTS
    )
    if json.loads(exp8["status.json"].read_text()) != {"stage": "complete", "complete": True}:
        raise ValueError(f"EXP8 validation and test must be complete for {model}")
    if manifest8.get("population") != manifest7["population"] or manifest8.get("exp7") != {
        "manifest": checkpoint7["provenance"],
        "donors_sha256": checkpoint7["artifacts"]["donors.parquet"],
    }:
        raise ValueError(f"EXP8 provenance does not match the EXP7 donor output for {model}")

    exp8_root = root / "exp8"
    if (exp8_root / model / REPORT).is_file():
        exp8[REPORT] = require_artifact(exp8_root / model, REPORT)
    if any((exp8_root / name).exists() for name in SWEEP_FILES):
        exp8.update({name: require_artifact(exp8_root, name) for name in SWEEP_FILES})

    slug = MODEL_SLUGS[model]
    return {
        f"{REMOTE_FOLDER}/exp7-{slug}-donor-retrieval": exp7,
        f"{REMOTE_FOLDER}/exp8-{slug}-donor-transfer": exp8,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the upload plan")
    args = parser.parse_args()

    try:
        root = args.output_root.expanduser().resolve()
        archives = {model: model_archives(root, model) for model in MODEL_SLUGS}
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))

    repos = {model: f"kokolamba/exp3-{model}" for model in archives}
    for model, runs in archives.items():
        for prefix, files in runs.items():
            size = human_size(sum(path.stat().st_size for path in files.values()))
            destination = f"hf://datasets/{repos[model]}/{prefix}/"
            print(f"{destination} ({len(files)} files, {size})", flush=True)
    if args.dry_run:
        return

    load_project_environment(PROJECT_ROOT)
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=True)
    parents = {repo: api.dataset_info(repo, revision="main").sha for repo in repos.values()}
    for model, runs in progress(archives.items(), description="Archiving EXP7–8", unit="model"):
        repo = repos[model]
        configure_file_logging(
            PROJECT_ROOT / "logs" / f"{model}__exp7-exp8__hub-upload",
            "upload_donor_transfer",
            repo=repo,
        )
        logger = get_logger()
        try:
            commit = api.create_commit(
                repo_id=repo,
                repo_type="dataset",
                revision="main",
                parent_commit=parents[repo],
                operations=[
                    CommitOperationAdd(path_in_repo=f"{prefix}/{name}", path_or_fileobj=path)
                    for prefix, files in runs.items()
                    for name, path in files.items()
                ],
                commit_message=f"Archive EXP7 donor retrieval and EXP8 donor transfer for {model}",
            )
            for prefix, files in runs.items():
                verify_upload(api, repo, prefix, commit.oid, files)
                url = f"{api.endpoint}/datasets/{repo}/tree/{commit.oid}/{prefix}"
                logger.info("upload.verified files=%d url=%s", len(files), url)
                print(f"Verified {len(files)} files at {url}", flush=True)
        except Exception:
            logger.exception("upload.failed model=%s", model)
            raise


if __name__ == "__main__":
    main()
