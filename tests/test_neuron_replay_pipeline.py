"""Frozen input policy, mixed scheduling, partial reports, and resume without recomputation."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from affect_geometry.classification.protocol import EMOTIONS, score
from affect_geometry.experiments.neuron_replay import (
    NeuronReplayExperiment,
    ReplayConfig,
    replay_plan,
    replay_tasks,
)
from affect_geometry.persistence.neuron_transfer import RecordLedger


def values_for(label):
    return {
        emotion: dict(
            total=1.0 if emotion == label else -3.0,
            label_score=1.1 if emotion == label else -2.9,
            stop_score=-0.1,
            label_tokens=1,
            token_ids=[i + 10, 2],
        )
        for i, emotion in enumerate(EMOTIONS)
    }


def generated(label, gold):
    return dict(
        **score(label, gold),
        raw_response=label,
        generated_token_ids=[10, 2],
        generation_finish_reason="eos",
        edit_audit=[],
    )


@pytest.fixture
def replay_source():
    rows = pd.DataFrame(
        [
            dict(
                sample_id="a",
                emotion="anger",
                correct=True,
                prompt_hash="a-hash",
                label_order=list(EMOTIONS),
            ),
            dict(
                sample_id="b",
                emotion="joy",
                correct=False,
                prompt_hash="b-hash",
                label_order=list(EMOTIONS),
            ),
        ]
    )
    communities = [
        dict(community_id="c1", members=[[0, 6]]),
        dict(community_id="c2", members=[[0, 7]]),
    ]
    pairs = {}
    for cid in ("c1", "c2"):
        for sid in ("a", "b"):
            absent = cid == "c1" and sid == "b"
            pairs[(cid, sid)] = dict(
                donor_id=None if absent else "donor",
                donor_prompt_hash=None if absent else "donor-hash",
                abstention="no_eligible_donor" if absent else None,
            )
    baselines = {
        row.sample_id: dict(
            generation=generated("anger", row.emotion),
            scores=values_for("anger"),
            membership_top1_prediction="anger",
            rival="joy",
            prompt_hash=row.prompt_hash,
        )
        for row in rows.itertuples()
    }
    references = pd.DataFrame(
        [
            dict(
                sample_id=sid,
                community_id=cid,
                alpha=0.25,
                correct=sid == "a",
                membership_top1_correct=sid == "a",
                donor_id=pair["donor_id"],
            )
            for (cid, sid), pair in pairs.items()
        ]
    )
    return SimpleNamespace(
        test=rows,
        communities=communities,
        pairs=pairs,
        baselines=baselines,
        members={c["community_id"]: {tuple(v) for v in c["members"]} for c in communities},
        neuron_sets=dict(
            community=((0, 6), (0, 7)),
            top5=tuple((0, j) for j in range(9)),
        ),
        donors={
            ("donor", "donor-hash"): dict(
                coordinates={(0, 6): 0.7, (0, 7): -0.2},
                top_values={(0, i): float(i) for i in range(5)},
            )
        },
        discovery=pd.DataFrame([dict(sample_id="donor", emotion="anger")]).set_index("sample_id"),
        source_manifest=dict(model_id="fixture", max_new_tokens=3),
        config=dict(alpha=0.25, model_id="fixture"),
        references=references,
        provenance=dict(artifacts={"fixture": "immutable"}),
        widths={0: 12},
        label_paths={label: [i + 10, 2] for i, label in enumerate(EMOTIONS)},
        tolerance=1e-5,
        baseline_predictions=rows,
        baseline_paths=pd.DataFrame(
            [
                dict(sample_id=sid, label=label, **values)
                for sid, baseline in baselines.items()
                for label, values in baseline["scores"].items()
            ]
        ),
    )


class ReplayRunner:
    calls = []
    coordinate_calls = []
    fail_at = None

    def __init__(self, config, manifest):
        self.widths = {0: 12}
        self.scorer = SimpleNamespace(
            metadata=lambda: {label: [i + 10, 2] for i, label in enumerate(EMOTIONS)}
        )

    def encode(self, row, menu=None):
        return dict(row, prompt_hash="donor-hash" if menu is not None else row["prompt_hash"])

    def evaluate(self, info, gold, edits):
        type(self).calls.append(edits)
        if type(self).fail_at == len(type(self).calls):
            raise RuntimeError("simulated interruption")
        result = []
        for edit in edits:
            label = gold if edit is not None and edit.alpha >= 1 else "anger"
            result.append(dict(generation=generated(label, gold), scores=values_for(label)))
        return result

    def coordinates(self, info, members):
        type(self).coordinate_calls.append((info["prompt_hash"], tuple(members)))
        return {tuple(member): float(member[1]) + 0.125 for member in members}


def test_plan_and_both_arms_use_fixed_unions_across_all_donor_policies(replay_source):
    config = ReplayConfig()
    plan = replay_plan(replay_source, config)
    assert plan["experiments"]["community"]["inference_conditions"] == 8
    assert plan["experiments"]["top5"]["inference_conditions"] == 10
    assert plan["experiments"]["community"]["conditions"] == 16
    assert plan["experiments"]["top5"]["conditions"] == 18
    assert plan["neuron_counts"] == dict(community=2, top5=9)
    assert plan["donor_coordinate_forwards_up_to"] == 1
    tasks = list(replay_tasks(replay_source, config, replay_source.test.iloc[0].to_dict()))
    top = [t for t in tasks if t["experiment"] == "top5"]
    assert len(tasks) == 17 and len(top) == 9
    assert {t["alpha"] for t in top} == {0, 0.5, 1, 1.5, 2}
    assert all(t["members"] == replay_source.neuron_sets["top5"] for t in top)
    assert all(t["edit"] is None and t["needs_capture"] for t in top if t["alpha"] > 0)
    mask = [t for t in top if t["alpha"] == 0]
    assert len(mask) == 1 and mask[0]["edit"].mask_others
    assert mask[0]["donor_policy_id"] == "global_mask" and mask[0]["pair"]["donor_id"] is None
    assert all(
        set(t["edit"].values) == set(replay_source.neuron_sets["community"])
        and not t["edit"].mask_others
        for t in tasks
        if t["experiment"] == "community"
    )
    assert plan["top5_nonmember_policy"] == dict(mask_only="zero", donor_transfer="unchanged")


def test_both_replays_metrics_abstentions_and_resume(replay_source, tmp_path):
    ReplayRunner.calls, ReplayRunner.coordinate_calls, ReplayRunner.fail_at = [], [], None
    config = ReplayConfig(output_root=str(tmp_path), report_every=1)
    experiment = NeuronReplayExperiment(replay_source, config, ReplayRunner)
    experiment.run()
    edits = [e for batch in ReplayRunner.calls for e in batch if e is not None]
    assert len(edits) == 18
    assert ReplayRunner.coordinate_calls == [("donor-hash", replay_source.neuron_sets["top5"])]
    for edit in edits:
        members = set(edit.values)
        assert members in [set(v) for v in replay_source.neuron_sets.values()]
        if not edit.mask_others and members == set(replay_source.neuron_sets["top5"]):
            # Values outside the donor's own top five come from its clean forward, never zero-fill.
            assert edit.values[(0, 8)] == 8.125
    assert any(
        any(e and e.mask_others for e in batch) and any(e and not e.mask_others for e in batch)
        for batch in ReplayRunner.calls
    )
    metrics = pd.read_csv(config.root / "metrics.csv")
    assert len(metrics) == 17 and metrics.complete.all() and metrics.n.eq(2).all()
    c = metrics.query('experiment == "community" and donor_policy_id == "c2" and alpha == 1')
    assert c.iloc[0].accuracy == 1 and c.iloc[0].membership_top1_accuracy == 1
    assert c.iloc[0].repaired == 1 and c.iloc[0].damaged == 0
    preds = pd.read_parquet(config.root / "top5/predictions.parquet")
    assert len(preds) == 18 and preds.neuron_count.eq(9).all()
    assert not preds.loc[preds.alpha.gt(0), "mask_others"].any()
    mask_only = preds[preds.alpha.eq(0)]
    assert len(mask_only) == 2 and mask_only.mask_others.all()
    assert mask_only.donor_id.isna().all() and mask_only.abstention.isna().all()
    assert mask_only.donor_policy_id.eq("global_mask").all()
    top_metrics = metrics[metrics.experiment.eq("top5")]
    assert top_metrics.loc[top_metrics.alpha.gt(0), "nonmember_policy"].eq("unchanged").all()
    assert top_metrics.loc[top_metrics.alpha.eq(0), "nonmember_policy"].eq("zero").all()
    abstentions = preds[preds.donor_policy_id.eq("c1") & preds.sample_id.eq("b")]
    assert len(abstentions) == 4 and not abstentions.correct.any()
    assert abstentions.abstention.eq("no_eligible_donor").all()
    paths = pd.read_parquet(config.root / "top5/path_scores.parquet")
    assert paths.groupby(["sample_id", "donor_policy_id", "alpha"]).size().eq(28).all()

    def forbidden(*_):
        raise AssertionError("A completed resume must not load a model")

    NeuronReplayExperiment(replay_source, config, forbidden).run()
    with pytest.raises(ValueError, match="provenance changed"):
        NeuronReplayExperiment(replay_source, replace(config, alphas=(0.5,)), forbidden)


def test_top5_transfer_only_completes_with_only_requested_strengths(replay_source, tmp_path):
    ReplayRunner.calls, ReplayRunner.coordinate_calls, ReplayRunner.fail_at = [], [], None
    config = ReplayConfig(
        output_root=str(tmp_path),
        experiments=("top5",),
        alphas=(2.5, 3.0, 3.5, 4.0),
        transfer_only=True,
    )
    plan = replay_plan(replay_source, config)
    assert set(plan["experiments"]) == {"top5"}
    assert plan["experiments"]["top5"]["conditions"] == 16
    assert plan["experiments"]["top5"]["inference_conditions"] == 8
    assert plan["top5_nonmember_policy"] == {"donor_transfer": "unchanged"}

    NeuronReplayExperiment(replay_source, config, ReplayRunner).run()

    edits = [edit for batch in ReplayRunner.calls for edit in batch if edit is not None]
    assert len(edits) == 8 and all(not edit.mask_others for edit in edits)
    assert {edit.alpha for edit in edits} == set(config.alphas)
    metrics = pd.read_csv(config.root / "metrics.csv")
    assert metrics.experiment.eq("top5").all() and metrics.condition.eq("donor_transfer").all()
    assert set(metrics.alpha) == set(config.alphas)
    assert json.loads((config.root / "status.json").read_text()) == dict(
        complete=True, expected_conditions=8, completed_conditions=8, recorded_predictions=16
    )
    assert not (config.root / "community").exists()


def test_interruption_exports_partial_then_resumes_missing_conditions(replay_source, tmp_path):
    ReplayRunner.calls, ReplayRunner.coordinate_calls, ReplayRunner.fail_at = [], [], 4
    config = ReplayConfig(output_root=str(tmp_path), report_every=1)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        NeuronReplayExperiment(replay_source, config, ReplayRunner).run()
    partial = pd.read_csv(config.root / "metrics.csv")
    assert not partial.complete.all()
    assert len(ReplayRunner.coordinate_calls) == 1
    ReplayRunner.calls, ReplayRunner.fail_at = [], None
    NeuronReplayExperiment(replay_source, config, ReplayRunner).run()
    assert len(ReplayRunner.coordinate_calls) == 1  # Reuse the captured full-union cache.
    assert pd.read_csv(config.root / "metrics.csv").complete.all()
    for name in config.experiments:
        with RecordLedger(
            config.root / name / "records.sqlite",
            NeuronReplayExperiment(replay_source, config).store.manifest,
        ) as ledger:
            assert len(list(ledger.rows())) == (16 if name == "community" else 18)


def test_corrupt_resumed_full_union_values_are_rejected(replay_source, tmp_path):
    ReplayRunner.calls, ReplayRunner.coordinate_calls, ReplayRunner.fail_at = [], [], 3
    config = ReplayConfig(output_root=str(tmp_path))
    with pytest.raises(RuntimeError, match="simulated interruption"):
        NeuronReplayExperiment(replay_source, config, ReplayRunner).run()
    capture = next((config.root / "donor_union_activations").glob("*.npz"))
    capture.write_bytes(b"corrupt")
    ReplayRunner.calls, ReplayRunner.fail_at = [], None
    with pytest.raises(ValueError, match="Corrupt resumed donor union"):
        NeuronReplayExperiment(replay_source, config, ReplayRunner).run()


@pytest.mark.parametrize("alphas", [(0,), (float("nan"),), (0.5, 0.5), (-1,)])
def test_invalid_strengths_rejected(alphas):
    with pytest.raises(ValueError):
        ReplayConfig(alphas=alphas)
