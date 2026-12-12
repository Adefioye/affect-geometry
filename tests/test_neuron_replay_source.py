"""Portable Hub imports validate scientific inputs before any GPU model is loaded."""

from pathlib import Path

import pandas as pd
import pytest

from affect_geometry.classification.protocol import EMOTIONS, score
from affect_geometry.data.neuron_replay import (
    INPUT_FILES,
    ReplaySource,
    download_replay_source,
)
from affect_geometry.persistence.correctness_geometry import checksum, fingerprint
from affect_geometry.persistence.neuron_transfer import NeuronStore, RecordLedger


@pytest.fixture
def source_archive(tmp_path):
    root = tmp_path / "archive"
    config = dict(
        top_k=5, attribution_target="next_token", alpha=0.25, test_per_outcome=1, model_id="fixture"
    )
    store = NeuronStore(root, dict(config=config, source_manifest=dict(model_revision="a" * 40)))
    payload = dict(
        config=config,
        shortlist=dict(
            communities=[
                dict(community_id="c", members=[[0, 6]]),
            ]
        ),
        test_ids=["a", "b"],
    )
    store.json("frozen.json", dict(payload=payload, fingerprint=fingerprint(payload)))
    store.json("architecture.json", dict(widths={"0": 8}))
    store.json("label_paths.json", {label: [i + 10, 2] for i, label in enumerate(EMOTIONS)})
    store.json("smoke_profile.json", dict(score_tolerance=0.01))
    test = pd.DataFrame(
        [
            dict(sample_id="a", emotion="anger", prompt_hash="a-hash", correct=True),
            dict(sample_id="b", emotion="joy", prompt_hash="b-hash", correct=False),
        ]
    )
    store.parquet("test.parquet", test)
    store.parquet(
        "discovery.parquet",
        pd.DataFrame(
            [
                dict(sample_id="donor", emotion="anger", correct=True),
                dict(sample_id="another", emotion="joy", correct=True),
            ]
        ),
    )
    store.parquet(
        "attribution.parquet",
        pd.DataFrame(
            [
                dict(
                    sample_id=sid,
                    layer=0,
                    channel=j,
                    rank=rank,
                    activation=j / 10,
                    attribution_target="next_token",
                )
                for sid, channels in (("donor", range(5)), ("another", range(2, 7)))
                for rank, j in enumerate(channels)
            ]
        ),
    )
    pairs = pd.DataFrame(
        [
            dict(
                community_id="c",
                sample_id="a",
                same_label=dict(
                    donor_id="donor",
                    donor_prompt_hash="donor-hash",
                    abstention=None,
                ),
            ),
            dict(
                community_id="c",
                sample_id="b",
                same_label=dict(
                    donor_id=None,
                    donor_prompt_hash=None,
                    abstention="no_verified_donor",
                ),
            ),
        ]
    )
    store.parquet("donor_pairs.parquet", pairs)
    predictions, paths = [], []
    for row in test.to_dict("records"):
        for arm in ("baseline", "community"):
            predictions.append(
                dict(
                    **score("anger", row["emotion"]),
                    sample_id=row["sample_id"],
                    emotion=row["emotion"],
                    prompt_hash=row["prompt_hash"],
                    arm=arm,
                    community_id="baseline" if arm == "baseline" else "c",
                    alpha=0 if arm == "baseline" else 0.25,
                    raw_response="anger",
                    generated_token_ids=[10, 2],
                    generation_finish_reason="eos",
                    membership_top1_prediction="anger",
                    membership_top1_correct=row["emotion"] == "anger",
                    rival="joy",
                    donor_id=None,
                )
            )
        for i, label in enumerate(EMOTIONS):
            total = 1.0 if label == "anger" else -3.0
            paths.append(
                dict(
                    sample_id=row["sample_id"],
                    arm="baseline",
                    label=label,
                    total=total,
                    label_score=total + 0.1,
                    stop_score=-0.1,
                    label_tokens=1,
                    token_ids=[i + 10, 2],
                )
            )
    store.parquet("predictions.parquet", pd.DataFrame(predictions))
    store.parquet("path_scores.parquet", pd.DataFrame(paths))
    coordinates = store.arrays(
        "donor_activations/cache.npz",
        members=[[0, j] for j in range(8)],
        values=[j / 10 for j in range(8)],
    )
    with RecordLedger(root / "test/donors.sqlite", {"fixture": True}) as ledger:
        ledger.put(
            "donor",
            dict(
                donor_id="donor",
                prompt_hash="donor-hash",
                generation=dict(correct=True),
                coordinates_path="donor_activations/cache.npz",
                coordinates_sha256=checksum(coordinates),
                attribution=[
                    dict(
                        layer=0,
                        channel=j,
                        activation=j / 10,
                        rank=j,
                        attribution_target="next_token",
                    )
                    for j in range(5)
                ],
            ),
        )
    store.finish()
    assert all((root / name).is_file() for name in INPUT_FILES)
    return root


def test_archive_contains_all_required_replay_inputs_and_is_never_modified(source_archive):
    before = {
        p.relative_to(source_archive): checksum(p) for p in source_archive.rglob("*") if p.is_file()
    }
    source = ReplaySource(source_archive)
    assert len(source.test) == 2 and len(source.communities) == 1
    donor = source.donors[("donor", "donor-hash")]
    assert donor["coordinates"][(0, 6)] == pytest.approx(0.6)
    assert set(donor["top_values"]) == {(0, j) for j in range(5)}
    assert source.neuron_sets["community"] == ((0, 6),)
    assert source.neuron_sets["top5"] == tuple((0, j) for j in range(7))
    assert (0, 6) not in donor["top_values"]  # The global training union exceeds this donor's set.
    after = {
        p.relative_to(source_archive): checksum(p) for p in source_archive.rglob("*") if p.is_file()
    }
    assert before == after


def test_corrupt_donor_values_rejected_before_loading_model(source_archive):
    (source_archive / "donor_activations/cache.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        ReplaySource(source_archive)


def test_missing_test_pair_is_not_silently_abstained(source_archive):
    path = source_archive / "donor_pairs.parquet"
    pd.read_parquet(path).iloc[:1].to_parquet(path, index=False)
    # Re-sign the fixture checkpoint to exercise semantic checks after transport integrity.
    import json

    checkpoint = source_archive / "checkpoints/run.json"
    record = json.loads(checkpoint.read_text())
    record["artifacts"]["donor_pairs.parquet"] = checksum(path)
    checkpoint.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Missing/extra"):
        ReplaySource(source_archive)


@pytest.mark.parametrize("mutation", ["missing_prompt", "duplicate_channel"])
def test_incomplete_original_training_attribution_cannot_shrink_the_union(source_archive, mutation):
    import json

    path = source_archive / "attribution.parquet"
    attrs = pd.read_parquet(path)
    if mutation == "missing_prompt":
        attrs = attrs[attrs.sample_id.eq("donor")]
    else:
        attrs.loc[1, "channel"] = attrs.loc[0, "channel"]
    attrs.to_parquet(path, index=False)
    checkpoint = source_archive / "checkpoints/run.json"
    record = json.loads(checkpoint.read_text())
    record["artifacts"]["attribution.parquet"] = checksum(path)
    checkpoint.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="complete top-five-per-layer training data"):
        ReplaySource(source_archive)


def test_hub_download_pins_revision_and_excludes_expensive_fidelity_artifacts(
    monkeypatch, tmp_path
):
    import huggingface_hub

    calls = {}

    class API:
        def __init__(self, token):
            assert token == "fixture-token"

        def repo_info(self, repo_id, **kwargs):
            assert kwargs["revision"] == "main" and kwargs["repo_type"] == "dataset"
            return type("Info", (), {"sha": "b" * 40})()

    monkeypatch.setattr(huggingface_hub, "HfApi", API)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **kw: calls.update(kw))
    root, hub = download_replay_source(
        tmp_path, "user/repo", "neuron-communities/run", "main", "fixture-token"
    )
    assert hub["revision"] == calls["revision"] == "b" * 40
    assert root == Path(tmp_path) / "user--repo" / ("b" * 40) / "neuron-communities/run"
    patterns = calls["allow_patterns"]
    assert any(p.endswith("test/donors.sqlite") for p in patterns)
    assert any(p.endswith("donor_activations/*.npz") for p in patterns)
    assert any(p.endswith("attribution.parquet") for p in patterns)
    assert not any("fidelity/" in p or p.endswith("test/predictions.sqlite") for p in patterns)


def test_cli_resume_uses_original_hub_commit_even_with_main_default(
    source_archive,
    monkeypatch,
    tmp_path,
):
    import json

    from affect_geometry.data.neuron_replay import DEFAULT_FOLDER, DEFAULT_REPO
    from affect_geometry.neurons import replay_cli

    hub = dict(repo_id=DEFAULT_REPO, folder=DEFAULT_FOLDER, revision="b" * 40)
    output = tmp_path / "outputs"
    run = output / "exp5-olmo2-v3-union-replays"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps(dict(source=dict(hub=hub))))
    revisions = []

    def download(cache, repo, folder, revision, token):
        revisions.append(revision)
        return source_archive, hub

    monkeypatch.setattr(replay_cli, "download_replay_source", download)
    monkeypatch.setattr(replay_cli, "configure_file_logging", lambda *a, **k: None)
    monkeypatch.setattr(replay_cli, "load_hf_token", lambda: "fixture-token")
    replay_cli.main(["--output-root", str(output), "--dry-run"])
    assert revisions == ["b" * 40]
