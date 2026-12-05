"""Publish completed EXP2 membership runs under new folders in their original datasets."""

import csv
import io
import json
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path

from affect_geometry.classification.data import EXPECTED
from affect_geometry.classification.membership import membership_top1
from affect_geometry.classification.protocol import EMOTIONS, MODELS, digest, score
from affect_geometry.classification.reference import BASELINES, file_hash
from affect_geometry.classification.storage import atomic_json
from affect_geometry.logging import progress

REQUIRED = (
    "manifest.json",
    "membership_paths.json",
    *(
        f"analyses/{name}.csv"
        for name in (
            "summary",
            "confusion",
            "label_metrics",
            "macro_metrics",
            "sample_outcomes",
        )
    ),
    "analyses/sample_indexes.json",
    "comparison/accuracy_comparison.csv",
    "comparison/sample_comparison.csv",
    "comparison/status.json",
)


@dataclass(frozen=True)
class MembershipUpload:
    root: Path
    model: str
    repo_id: str
    folder: str
    files: tuple
    index: dict

    @property
    def url(self):
        return f"https://huggingface.co/datasets/{self.repo_id}/tree/main/{self.folder}"


def _csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _validate_report_split(root, files, split, ids):
    allowed = {split, "all"}
    for path in files:
        if path.suffix != ".csv":
            continue
        for row in _csv_rows(path):
            if (
                row.get("split", split) not in allowed
                or row.get("source_split", split) != split
                or ("sample_id" in row and row["sample_id"] not in ids)
            ):
                raise ValueError(f"Report contains rows outside the {split} split: {path}")
    indexes = json.loads((root / "analyses/sample_indexes.json").read_text())
    if any(index["split"] != split or not ids.issuperset(index["sample_ids"]) for index in indexes):
        raise ValueError(f"Sample indexes contain rows outside the {split} split")


def prepare_membership_upload(root, model, *, expected_split=None):
    """Validate locally without model loading or network access; allow genuine accuracy changes."""
    import pyarrow.parquet as pq

    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    run_split = manifest.get("split") or "all"
    repo = f"kokolamba/exp2-goemotions-single-label-{model}"
    if (
        manifest.get("experiment") != "exp2_membership_reproduction_v1"
        or manifest["model_id"] != MODELS[model][0]
        or manifest["run_id"] != root.name
        or manifest.get("pilot_limit")
        or manifest.get("membership_top1") is not True
        or manifest["reference"]["repo_id"] != repo
        or manifest["reference"]["revision"] != BASELINES[model]
    ):
        raise ValueError("Model, run, or reference does not match the EXP2 membership destination")
    if run_split not in ("all", *EXPECTED) or (
        expected_split is not None and run_split != expected_split
    ):
        raise ValueError(
            f"Unexpected split in run manifest: {run_split!r} (expected {expected_split!r})"
        )
    splits = dict(EXPECTED) if run_split == "all" else {run_split: EXPECTED[run_split]}
    parquet_files = {split: root / "dataset" / f"{split}.parquet" for split in splits}
    selected = {*(root / name for name in REQUIRED), *parquet_files.values()}
    for path in sorted(selected):
        if not path.is_file():
            raise ValueError(f"Missing run artifact: {path}")
    paths = json.loads((root / "membership_paths.json").read_text())
    if (
        paths.get("labels") != EMOTIONS
        or set(paths.get("paths", {})) != set(EMOTIONS)
        or paths.get("stop_id") not in paths.get("native_stop_ids", [])
    ):
        raise ValueError("Missing canonical membership path metadata")
    for path in paths["paths"].values():
        if len(path) < 2 or path[-1] != paths["stop_id"]:
            raise ValueError("Invalid canonical label-plus-stop path")
    ids, order, counts = set(), [], {}
    for split_index, (split, expected) in enumerate(splits.items()):
        n = strict = relaxed = member = 0
        for batch in pq.ParquetFile(parquet_files[split]).iter_batches(1024):
            for row in batch.to_pylist():
                if (
                    row["source_split"] != split
                    or row["sample_id"] in ids
                    or row["status"] != "completed"
                    or row.get("membership_status") != "completed"
                ):
                    raise ValueError("Incomplete, duplicate, or misassigned result rows")
                parsed = score(row["raw_response"], row["emotion"])
                if (
                    any(row[key] != parsed[key] for key in ("correct", "compat_correct"))
                    or row["model_id"] != manifest["model_id"]
                    or row["model_revision"] != manifest["model_revision"]
                    or row["prompt_hash"] != digest(row["rendered_prompt"])
                ):
                    raise ValueError("Generation outcomes or provenance are inconsistent")
                vectors = [
                    row.get(key)
                    for key in (
                        "membership_label_scores",
                        "membership_stop_scores",
                        "membership_log_scores",
                    )
                ]
                if any(
                    v is None or len(v) != 28 or not all(isfinite(x) for x in v) for v in vectors
                ):
                    raise ValueError("Missing or nonfinite membership scores")
                if not all(
                    isclose(a + b, total, abs_tol=1e-6)
                    for a, b, total in zip(*vectors, strict=True)
                ):
                    raise ValueError("Membership label/stop scores do not sum to complete paths")
                prediction = membership_top1(vectors[-1])
                if (
                    prediction != row["membership_top1_prediction"]
                    or (prediction == row["emotion"]) != row["membership_top1_correct"]
                ):
                    raise ValueError("Membership outcomes do not match complete-path scores")
                ids.add(row["sample_id"])
                order.append((split_index, row["source_row"], row["sample_id"]))
                n += 1
                strict += row["correct"]
                relaxed += row["compat_correct"]
                member += row["membership_top1_correct"]
        if n != expected:
            raise ValueError(f"Incomplete {split}: expected {expected}, got {n}")
        counts[split] = dict(n=n, strict=strict, relaxed=relaxed, membership=member)
    if digest("\n".join(sid for _, _, sid in sorted(order))) != manifest["sample_ids_hash"]:
        raise ValueError("Uploaded population differs from the original source order")
    counts["all"] = {
        k: sum(c[k] for c in counts.values()) for k in ("n", "strict", "relaxed", "membership")
    }
    summary = {(r["split"], r["emotion"]): r for r in _csv_rows(root / "analyses/summary.csv")}
    comparison = {
        (r["split"], r["emotion"], r["metric"]): r
        for r in _csv_rows(root / "comparison/accuracy_comparison.csv")
    }
    for split, actual in counts.items():
        row = summary[(split, "all")]
        if (
            int(row["n_total"]) != actual["n"]
            or int(row["n_completed"]) != actual["n"]
            or int(row["n_membership_completed"]) != actual["n"]
        ):
            raise ValueError("Stale or incomplete metric summaries")
        for metric, column in (
            ("strict", "correct_pct"),
            ("relaxed", "compat_correct_pct"),
            ("membership", "membership_top1_accuracy_pct"),
        ):
            if not isclose(float(row[column]), 100 * actual[metric] / actual["n"], abs_tol=1e-8):
                raise ValueError("Metric summary differs from saved predictions")
            if metric != "membership":
                paired = comparison[(split, "all", metric)]
                if (
                    paired["complete"] != "True"
                    or int(paired["n_completed"]) != actual["n"]
                    or int(paired["fresh_correct"]) != actual[metric]
                ):
                    raise ValueError("Stale or incomplete baseline comparison")
    status = json.loads((root / "comparison/status.json").read_text())
    if (
        status.get("generation_complete") is not True
        or status.get("membership_complete") is not True
        or status.get("membership_completed") != counts["all"]["n"]
    ):
        raise ValueError("Run completion status is incomplete")
    for directory in ("analyses", "comparison", "plot_data", "plots"):
        selected.update(p for p in (root / directory).rglob("*") if p.is_file())
    if any(p.is_symlink() or not p.resolve().is_relative_to(root) for p in selected):
        raise ValueError("An upload artifact escapes its run directory")
    files = tuple(sorted(selected))
    if run_split != "all":
        _validate_report_split(root, files, run_split, ids)
    index = dict(
        model=model,
        model_id=manifest["model_id"],
        run_id=manifest["run_id"],
        reference=manifest["reference"],
        split_counts=splits,
        files_sha256={p.relative_to(root).as_posix(): file_hash(p) for p in files},
    )
    return MembershipUpload(root, model, repo, f"runs/{manifest['run_id']}", files, index)


def preflight_membership_upload(plan, api, download):
    """Check the pinned baseline and reserve a new folder without overwriting a prior release."""
    current = api.repo_info(plan.repo_id, repo_type="dataset")
    baseline = download(
        plan.repo_id,
        "manifest.json",
        repo_type="dataset",
        revision=BASELINES[plan.model],
        token=api.token,
    )
    expected = plan.index["reference"]["files_sha256"]["manifest.json"]
    if file_hash(baseline) != expected:
        raise ValueError("Destination's pinned baseline differs from the local run reference")
    names = set(api.list_repo_files(plan.repo_id, repo_type="dataset", revision=current.sha))
    existing = {name for name in names if name.startswith(plan.folder + "/")}
    if existing:
        index_name = f"{plan.folder}/upload_manifest.json"
        if index_name not in existing:
            raise ValueError(f"Destination folder already exists: {plan.url}")
        saved = download(
            plan.repo_id, index_name, repo_type="dataset", revision=current.sha, token=api.token
        )
        wanted = {f"{plan.folder}/{name}" for name in plan.index["files_sha256"]} | {index_name}
        if json.loads(Path(saved).read_text()) != plan.index or existing != wanted:
            raise ValueError("Destination already contains different artifacts; use a new run ID")
    return dict(parent_commit=current.sha, already_uploaded=bool(existing))


def publish_membership_upload(plan, api, download, remote):
    """One commit per model, followed by checksum verification at its immutable revision."""
    from huggingface_hub import CommitOperationAdd

    # Detect file changes after validation or remote preflight.
    if any(file_hash(plan.root / name) != sha for name, sha in plan.index["files_sha256"].items()):
        raise ValueError("Local run artifacts changed after validation")
    if remote["already_uploaded"]:
        revision = remote["parent_commit"]
    else:
        operations = [
            CommitOperationAdd(
                path_in_repo=f"{plan.folder}/{p.relative_to(plan.root).as_posix()}",
                path_or_fileobj=p,
            )
            for p in plan.files
        ]
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"{plan.folder}/upload_manifest.json",
                path_or_fileobj=io.BytesIO((json.dumps(plan.index, indent=2) + "\n").encode()),
            )
        )
        commit = api.create_commit(
            repo_id=plan.repo_id,
            repo_type="dataset",
            parent_commit=remote["parent_commit"],
            operations=operations,
            commit_message=f"Add EXP2 membership results: {plan.root.name}",
        )
        revision = commit.oid
    for name, expected in progress(
        plan.index["files_sha256"].items(),
        description=f"Verifying {plan.model} upload",
        unit="file",
    ):
        local = download(
            plan.repo_id,
            f"{plan.folder}/{name}",
            repo_type="dataset",
            revision=revision,
            token=api.token,
        )
        if file_hash(local) != expected:
            raise ValueError(f"Uploaded artifact checksum mismatch: {name}")
    index_path = download(
        plan.repo_id,
        f"{plan.folder}/upload_manifest.json",
        repo_type="dataset",
        revision=revision,
        token=api.token,
    )
    if json.loads(Path(index_path).read_text()) != plan.index:
        raise ValueError("Uploaded manifest verification failed")
    receipt = dict(
        repo_id=plan.repo_id,
        revision=revision,
        folder=plan.folder,
        url=f"https://huggingface.co/datasets/{plan.repo_id}/tree/{revision}/{plan.folder}",
        verified=True,
    )
    atomic_json(plan.root / "hf_publication.json", receipt)
    return receipt
