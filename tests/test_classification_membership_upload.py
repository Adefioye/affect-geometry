"""Complete-only publication, isolated Hub folders, checksum verification, and repeat uploads."""

import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_classification_membership import FakeGenerator, FakeScorer
from test_classification_membership import reference as reference

from affect_geometry.classification.protocol import EMOTIONS
from affect_geometry.classification.reference import BASELINES, ClassificationReference
from affect_geometry.classification.reproduction import reproduce
from affect_geometry.persistence.classification_membership import (
    preflight_membership_upload,
    prepare_membership_upload,
    publish_membership_upload,
)


@pytest.fixture
def completed(reference, tmp_path, request):
    class Scorer(FakeScorer):
        def metadata(self):
            return dict(
                labels=EMOTIONS,
                stop_id=2,
                native_stop_ids=[2],
                paths={label: [i + 10, 2] for i, label in enumerate(EMOTIONS)},
            )

        def score_batch(self, rows):
            results = super().score_batch(rows)
            for result in results:
                result["membership_stop_scores"] = [-0.1] * 28
                result["membership_label_scores"] = [
                    s + 0.1 for s in result["membership_log_scores"]
                ]
            return results

    split = getattr(request, "param", None)
    if split:
        reference = ClassificationReference(reference.root, reference.model, split=split)
    suffix = f"-{split}" if split else ""
    root = tmp_path / "outputs" / reference.model / f"membership-top1{suffix}-v1"
    reproduce(reference, root, generator_factory=FakeGenerator, scorer_factory=Scorer)
    return root, reference


class Hub:
    token = "test-private-token"

    def __init__(self, directory, reference):
        self.directory, self.reference = directory, reference
        self.sha, self.commits, self.files, self.corrupt = "original-head", [], {}, False

    def repo_info(self, repo, **kwargs):
        assert repo == "kokolamba/exp2-goemotions-single-label-apertus"
        assert kwargs["repo_type"] == "dataset"
        return SimpleNamespace(sha=self.sha)

    def list_repo_files(self, repo, **kwargs):
        assert kwargs["revision"] == self.sha
        return ["manifest.json", "data/original.parquet", *self.files]

    def download(self, repo, name, *, revision, **kwargs):
        if name == "manifest.json" and revision == BASELINES["apertus"]:
            return self.reference.root / "manifest.json"
        assert revision == self.sha
        return self.files[name]

    def create_commit(self, **kwargs):
        assert kwargs["parent_commit"] == self.sha
        self.commits.append(kwargs)
        suffix = f"-{self.reference.split}" if self.reference.split else ""
        for op in kwargs["operations"]:
            assert op.path_in_repo.startswith(f"runs/membership-top1{suffix}-v1/")
            path = self.directory / op.path_in_repo
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(op.path_or_fileobj, (str, Path)):
                shutil.copyfile(op.path_or_fileobj, path)
            else:
                path.write_bytes(op.path_or_fileobj.getvalue())
            self.files[op.path_in_repo] = path
        self.sha = "published-commit"
        if self.corrupt:
            next(iter(self.files.values())).write_bytes(b"corrupt upload")
        return SimpleNamespace(oid=self.sha)


@pytest.mark.parametrize("completed", [None, "test"], indirect=True, ids=["all", "test"])
def test_complete_run_uploads_only_under_new_folder_and_is_idempotent(completed, tmp_path):
    root, reference = completed
    plan = prepare_membership_upload(root, "apertus")
    assert plan.folder == f"runs/{root.name}"
    assert plan.index["split_counts"] == reference.splits
    assert {p.name for p in plan.files if p.parent == root / "dataset"} == {
        f"{split}.parquet" for split in reference.splits
    }
    assert not any("checkpoints" in str(p.relative_to(root)) for p in plan.files)
    hub = Hub(tmp_path / "hub", reference)
    remote = preflight_membership_upload(plan, hub, hub.download)
    receipt = publish_membership_upload(plan, hub, hub.download, remote)
    assert receipt["verified"] and receipt["revision"] == "published-commit"
    assert len(hub.commits) == 1
    assert json.loads((root / "hf_publication.json").read_text()) == receipt
    repeated = prepare_membership_upload(root, "apertus")
    assert repeated.index == plan.index  # The local receipt is not another upload artifact.
    remote = preflight_membership_upload(repeated, hub, hub.download)
    assert remote["already_uploaded"]
    publish_membership_upload(repeated, hub, hub.download, remote)
    assert len(hub.commits) == 1


def test_partial_membership_and_wrong_model_are_rejected(completed):
    root, _ = completed
    with pytest.raises(ValueError, match="destination"):
        prepare_membership_upload(root, "olmo2")
    with pytest.raises(ValueError, match="Unexpected split"):
        prepare_membership_upload(root, "apertus", expected_split="test")
    path = root / "dataset/train.parquet"
    records = pq.read_table(path).to_pylist()
    records[0]["membership_status"] = "error"
    pq.write_table(pa.Table.from_pylist(records), path)
    with pytest.raises(ValueError, match="Incomplete"):
        prepare_membership_upload(root, "apertus")


def test_existing_different_folder_is_never_overwritten(completed, tmp_path):
    root, reference = completed
    plan = prepare_membership_upload(root, "apertus")
    hub = Hub(tmp_path / "hub", reference)
    hub.files[plan.folder + "/old-file.json"] = tmp_path / "old-file.json"
    with pytest.raises(ValueError, match="already exists"):
        preflight_membership_upload(plan, hub, hub.download)
    assert not hub.commits


def test_changes_after_validation_and_corrupt_round_trip_are_detected(completed, tmp_path):
    root, reference = completed
    plan = prepare_membership_upload(root, "apertus")
    hub = Hub(tmp_path / "hub", reference)
    remote = preflight_membership_upload(plan, hub, hub.download)
    source = root / "manifest.json"
    contents = source.read_bytes()
    source.write_bytes(contents + b"\n")
    with pytest.raises(ValueError, match="changed after validation"):
        publish_membership_upload(plan, hub, hub.download, remote)
    assert not hub.commits
    source.write_bytes(contents)
    hub.corrupt = True
    with pytest.raises(ValueError, match="checksum mismatch"):
        publish_membership_upload(plan, hub, hub.download, remote)
    assert not (root / "hf_publication.json").exists()


def test_stale_summary_is_rejected(completed):
    import pandas as pd

    root, _ = completed
    path = root / "analyses/summary.csv"
    summary = pd.read_csv(path)
    summary.loc[0, "membership_top1_accuracy_pct"] = 0
    summary.to_csv(path, index=False)
    with pytest.raises(ValueError, match="differs from saved predictions"):
        prepare_membership_upload(root, "apertus")


@pytest.mark.parametrize("completed", ["test"], indirect=True)
def test_test_split_rejects_out_of_scope_reports(completed):
    root, _ = completed
    path = root / "plot_data/summary.csv"
    path.write_text(path.read_text().replace(",test,", ",train,", 1))
    with pytest.raises(ValueError, match="outside the test split"):
        prepare_membership_upload(root, "apertus", expected_split="test")


@pytest.mark.parametrize("completed", ["test"], indirect=True)
def test_dry_run_defaults_to_test_and_makes_no_hub_requests(completed, monkeypatch, capsys):
    import huggingface_hub

    root, _ = completed
    script = Path(__file__).resolve().parents[1] / "script/upload_classification_membership.py"
    spec = importlib.util.spec_from_file_location("membership_uploader", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "configure_file_logging", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "load_hf_token", lambda: None)

    def no_network(*_args, **_kwargs):
        raise AssertionError("Dry run must not instantiate a Hub client")

    monkeypatch.setattr(huggingface_hub, "HfApi", no_network)
    cli.main(["--model", "apertus", "--output-root", str(root.parents[1]), "--dry-run"])
    text = capsys.readouterr().out
    assert "runs/membership-top1-test-v1" in text and "no Hugging Face requests" in text
    assert not (root / "hf_publication.json").exists()
