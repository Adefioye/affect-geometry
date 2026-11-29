"""Fidelity definitions, same-subspan certification, and transactional resume contracts."""

import hashlib
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from affect_geometry.evaluation.neuron_fidelity import FidelityEvaluator, distribution_metrics
from affect_geometry.experiments.neuron_transfer_config import NeuronTransferConfig
from affect_geometry.neurons.communities import control_members, discover_communities
from affect_geometry.neurons.fidelity import (
    identify_hubs,
    member_subspans,
    passes_fidelity,
    select_fidelity_communities,
    summarize_fidelity,
)
from affect_geometry.persistence.neuron_transfer import RecordLedger


def thresholds(**kwargs):
    return SimpleNamespace(
        fidelity_tau_necessity=0.7,
        fidelity_tau_sufficiency=0.2,
        fidelity_tau_layer=0.7,
        fidelity_min_prompts=1,
        community_budget=20,
        score_batch_size=2,
        **kwargs,
    )


def test_full_vocabulary_forward_kl_and_top_token_probability():
    clean, edited = np.array([0.8, 0.2]), np.array([0.4, 0.6])
    result = distribution_metrics(np.log(clean), np.log(edited))
    assert result["kl"] == pytest.approx(np.sum(clean * np.log(clean / edited)))
    assert result["kl"] != pytest.approx(distribution_metrics(np.log(edited), np.log(clean))["kl"])
    assert result["top1_probability_change"] == pytest.approx(0.4)
    assert not result["top1_agreement"]
    assert distribution_metrics(np.log(clean), np.log(clean))["kl"] == 0
    # Changing only a token outside the 28 labels must still affect the full-vocab KL.
    baseline, changed = np.zeros(128), np.zeros(128)
    changed[100] = 12
    assert distribution_metrics(baseline, changed)["kl"] > 1
    with pytest.raises(ValueError, match="finite"):
        distribution_metrics(baseline, changed[:28])


def test_hubs_use_strict_distinct_prompt_frequency():
    records = [
        dict(sample_id=str(i), layer=0, channel=channel)
        for channel, count in [(1, 2), (2, 3)]
        for i in range(count)
    ]
    frame = pd.DataFrame(records)
    hubs = identify_hubs(frame, map(str, range(10))).set_index("channel")
    assert not hubs.loc[1, "is_hub"]  # Exactly 20% is not a hub.
    assert hubs.loc[2, "is_hub"]
    assert hubs.loc[2, "frequency"] == 0.3
    with pytest.raises(ValueError, match="Duplicate"):
        identify_hubs(pd.concat([frame, frame.iloc[:1]]), map(str, range(10)))
    with pytest.raises(ValueError, match="population"):
        identify_hubs(frame, ["unrelated"])


def test_fidelity_defaults_and_independent_panel_configuration():
    config = NeuronTransferConfig("source", "fidelity")
    assert config.selection_method == "goodfire_fidelity"
    assert config.attribution_target == "next_token"
    assert config.hub_frequency_threshold == 0.2
    assert config.score_batch_size == 32
    # The independent panel can exceed a deliberately small development discovery bank.
    NeuronTransferConfig("source", "fidelity", discovery_per_emotion=2, selection_per_emotion=3)
    for change in [
        dict(selection_method="unknown"),
        dict(attribution_target="unknown"),
        dict(hub_frequency_threshold=1.0),
        dict(fidelity_tau_necessity=float("nan")),
        dict(fidelity_min_prompts=0),
    ]:
        with pytest.raises(ValueError):
            NeuronTransferConfig("source", "fidelity", **change)


def test_transfer_location_controls_exclude_learned_hubs():
    importance = pd.DataFrame(
        dict(layer=[0] * 6, channel=list(range(6)), importance=[10.0, 9.0, 8.0, 7.0, 6.0, 5.0])
    )
    control = control_members(
        dict(community_id="c", members=[[0, 1], [0, 2]]), {0: 6}, importance, 42, hubs=[[0, 0]]
    )
    for members in control.values():
        assert len(members) == 2
        assert not {tuple(v) for v in members} & {(0, 0), (0, 1), (0, 2)}
    assert control["unclustered"] == [[0, 3], [0, 4]]


def test_member_layer_slices_and_same_span_thresholds():
    assert member_subspans([(9, 0), (2, 1), (5, 0), (2, 3)]) == [
        [2],
        [2, 5],
        [2, 5, 9],
        [5],
        [5, 9],
        [9],
    ]
    config = thresholds()
    assert passes_fidelity(0.7, 0.2, 0.7, config)
    assert not passes_fidelity(0.69, 0.1, 0.9, config)
    assert not passes_fidelity(0.8, 0.21, 0.9, config)
    assert not passes_fidelity(0.8, 0.1, 0.69, config)
    assert not passes_fidelity(np.nan, 0.1, 0.9, config)


def test_hub_stripping_precedes_size_cap_after_leiden(monkeypatch):
    pytest.importorskip("leidenalg")
    import leidenalg

    monkeypatch.setattr(leidenalg, "find_partition", lambda *a, **kw: [[0, 1, 2]])
    edges = pd.DataFrame(
        dict(layer_i=[0, 0], channel_i=[0, 1], layer_j=[0, 0], channel_j=[1, 2], excess=[9.0, 9.0])
    )
    attrs = pd.DataFrame(dict(sample_id=["x"] * 3, layer=[0] * 3, channel=[0, 1, 2]))
    config = SimpleNamespace(resolutions=[8, 32], seed=42, minimum_size=2, maximum_size=2)
    assert not discover_communities(edges, attrs, "model", config)
    candidates = discover_communities(edges, attrs, "model", config, hubs=[(0, 0)])
    assert len(candidates) == 1
    assert candidates[0]["members"] == [[0, 1], [0, 2]]
    assert candidates[0]["raw_size"] == 3 and candidates[0]["hubs_removed"] == 1
    assert candidates[0]["resolutions"] == [8.0, 32.0]


def test_coverage_selection_and_unbiased_full_span_summary():
    candidates = [dict(community_id=v, members=[[0, i]]) for i, v in enumerate("abc")]
    prompts = pd.DataFrame(
        [
            dict(
                community_id=c, sample_id=str(i), emotion="joy", eligible=i != 3, passed=i in passed
            )
            for c, passed in [("a", {0, 1}), ("b", {0, 1}), ("c", {2})]
            for i in range(4)
        ]
    )
    chosen = select_fidelity_communities(candidates, prompts, thresholds())
    assert [c["community_id"] for c in chosen] == ["a", "c"]
    assert [c["new_training_prompts"] for c in chosen] == [2, 1]
    values = pd.DataFrame(
        [
            dict(
                community_id="a",
                emotion="joy",
                passed=False,
                kl_necessity=v,
                kl_sufficiency=0.3,
                kl_layer_necessity=1.0,
                delta_necessity_sufficiency=v - 0.3,
                delta_layer_sufficiency=0.7,
            )
            for v in [1.0, 2.0, 3.0]
        ]
    )
    summary = summarize_fidelity(candidates, prompts, values)
    overall = summary.loc[summary.community_id.eq("a") & summary.emotion.eq("__all__")].iloc[0]
    assert overall.n == 4 and overall.eligible == 3 and overall.certified == 2
    assert overall.coverage == 0.5 and overall.full_span_certified == 0
    assert overall.mean_kl_necessity == 2
    assert overall.median_delta_necessity_sufficiency == 1.7


class ResumeRunner:
    def __init__(self):
        self.calls, self.fail_at = 0, 2
        self.conditions_seen = []

    def encode(self, row):
        return dict(prompt_hash="hash", ids=[1, 2])

    def attribution(self, info, gold):
        return [dict(layer=0, channel=1)]

    def prompt_logits(self, info):
        return np.array([8.0, 0.0, 0.0])

    def fidelity_logits(self, info, specs):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("interrupted")
        self.conditions_seen.extend(specs)
        values = []
        for spec in specs:
            # No single span passes all three tests: necessity only passes in layer 0,
            # sufficiency only passes in layer 2. Combining passing tests is invalid.
            unchanged = (spec["mode"] == "necessity" and spec["layers"] != [0]) or (
                spec["mode"] == "sufficiency" and spec["layers"] == [2]
            )
            values.append([8.0, 0.0, 0.0] if unchanged else [0.0, 8.0, 0.0])
        return np.array(values)


def test_interrupted_evaluation_reuses_conditions_and_never_mixes_passing_spans(tmp_path):
    runner = ResumeRunner()
    candidates = [
        dict(community_id="c", members=[[0, 1], [2, 1]]),
        dict(community_id="inactive", members=[[1, 4]]),
    ]
    with ExitStack() as stack:
        ledgers = [
            stack.enter_context(RecordLedger(tmp_path / f"{name}.sqlite", {"v": 1}))
            for name in ["attrs", "conditions", "spans", "prompts"]
        ]
        evaluator = FidelityEvaluator(thresholds(), lambda: runner, *ledgers)
        row = dict(sample_id="x", emotion="joy")
        with pytest.raises(RuntimeError, match="interrupted"):
            evaluator.evaluate(row, candidates, [])
        assert len(list(ledgers[1].rows())) == 2
        runner.fail_at = None
        evaluator.evaluate(row, candidates, [])
        prompt = ledgers[3].get("c:x")
        assert prompt["eligible"] and not prompt["passed"]
        assert prompt["tested_spans"] == 3 and prompt["certified_spans"] == 0
        assert not ledgers[3].get("inactive:x")["eligible"]
        spans = list(ledgers[2].rows())
        assert len(spans) == 3
        for record in spans:
            assert record["delta_necessity_sufficiency"] == pytest.approx(
                record["kl_necessity"] - record["kl_sufficiency"]
            )
        assert len(runner.conditions_seen) == 9  # First batch was reused, not re-inferred.
        calls = runner.calls
        evaluator.evaluate(row, candidates, [])
        assert runner.calls == calls


def test_upstream_whole_community_necessity_prerequisite(tmp_path):
    class WholeFails(ResumeRunner):
        def fidelity_logits(self, info, specs):
            return np.array(
                [
                    [8.0, 0.0, 0.0]
                    if spec["mode"] == "sufficiency"
                    or (spec["mode"] == "necessity" and spec["layers"] == [0, 2])
                    else [0.0, 8.0, 0.0]
                    for spec in specs
                ]
            )

    runner = WholeFails()
    with ExitStack() as stack:
        ledgers = [
            stack.enter_context(RecordLedger(tmp_path / f"{i}.sqlite", {})) for i in range(4)
        ]
        evaluator = FidelityEvaluator(thresholds(), lambda: runner, *ledgers)
        evaluator.evaluate(
            dict(sample_id="x", emotion="joy"),
            [dict(community_id="c", members=[[0, 1], [2, 1]])],
            [],
        )
        records = list(ledgers[2].rows())
        partial = next(r for r in records if r["layers"] == [0])
        assert passes_fidelity(
            partial["kl_necessity"],
            partial["kl_sufficiency"],
            partial["kl_layer_necessity"],
            thresholds(),
        )
        assert partial["kl_whole_necessity"] == 0
        assert not partial["whole_community_necessary"] and not partial["passed"]
        assert not ledgers[3].get("c:x")["passed"]


@pytest.mark.parametrize(
    "name,sha",
    [
        ("subspan.py", "d565afe38670b29d8033eb64f1dec5d805b57506"),
        ("span_local.py", "d5241ae7d0f9c275e47a1d3c4b7732be9885428c"),
        ("hubs.py", "503c7a85f8d30e9aa03721d2bd9613009a81c7b3"),
    ],
)
def test_pinned_fidelity_source_is_unmodified(name, sha):
    data = (
        Path(__file__).resolve().parents[1] / "third_party" / "goodfire-neuron-communities" / name
    ).read_bytes()
    assert hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == sha
