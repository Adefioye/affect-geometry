"""Native gain derivatives and validation-to-test isolation for EXP6."""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from test_neuron_transfer_native import native as native

from affect_geometry.classification.protocol import EMOTIONS, score
from affect_geometry.evaluation.activation_scaling import NativeScalingRunner
from affect_geometry.experiments.activation_scaling import (
    ActivationScalingExperiment,
    ScalingConfig,
)


def test_whole_head_gain_matches_gradient_and_preserves_baseline(native):
    model, tokenizer, _, _ = native
    runner = NativeScalingRunner(
        SimpleNamespace(stop_token_id=None, label_prefix=" ", score_batch_size=16),
        dict(chat=False, max_new_tokens=3),
        model=model,
        tokenizer=tokenizer,
    )
    info = dict(ids=[1, 80, 81, 82], prompt_position=3)
    ids = torch.tensor([info["ids"]])
    with torch.no_grad():
        target = int(model(ids, use_cache=False).logits[0, -1].argmax())
    records = runner.attribute_heads(info, target, top_k=2)
    assert len(records) == 4
    assert all(record["native_top_token_id"] == target for record in records)
    selected = max(records, key=lambda row: row["importance"])
    runner.set_members([(selected["layer"], selected["head"])], [(0, 0)])

    def objective(gain):
        with torch.no_grad(), runner._patch([(gain, 1)], [3]):
            logits = model(ids, use_cache=False).logits[0, -1]
            return float(logits.log_softmax(-1)[target])

    eps = 0.01
    numerical = (objective(1 + eps) - objective(1 - eps)) / (2 * eps)
    assert numerical == pytest.approx(selected["signed_contribution"], abs=5e-5)
    pairs = [(1, 1), (1.25, 1), (1, 1.25), (1.25, 1.25)]
    for pair, mixed in zip(pairs, runner.evaluate(info, "anger", pairs), strict=True):
        (single,) = runner.evaluate(info, "anger", [pair])
        assert (
            mixed["generation"]["generated_token_ids"]
            == single["generation"]["generated_token_ids"]
        )
        assert set(mixed["scores"]) == set(EMOTIONS)
        for label in EMOTIONS:
            assert mixed["scores"][label]["total"] == pytest.approx(
                single["scores"][label]["total"], abs=5e-6
            )
    assert not model._forward_pre_hooks


def test_validation_freezes_four_test_arms_and_resume_keeps_test_untuned(tmp_path):
    source = SimpleNamespace(
        discovery=pd.DataFrame([dict(sample_id="train", emotion="anger")]).set_index("sample_id"),
        target_tokens={"train": 10},
        neuron_sets={"top5": ((0, 1),)},
        widths={0: 8},
        config={},
        source_manifest={},
        label_paths={},
        provenance={},
    )
    population = pd.DataFrame(
        [
            dict(
                sample_id=f"{split}-{correct}",
                source_split=split,
                emotion="anger",
                correct=correct,
                normalized_text_hash=f"{split}-{correct}",
                prompt_hash=f"{split}-{correct}",
            )
            for split in ("validation", "test")
            for correct in (True, False)
        ]
    )
    config = ScalingConfig(
        output_root=tmp_path,
        per_outcome=1,
        head_gains=(1, 1.1, 1.25),
        neuron_gains=(1, 1.1, 1.25),
        heads_per_layer=2,
    )
    events = []

    class Runner:
        widths = source.widths
        scorer = SimpleNamespace(metadata=lambda: {})
        heads_per_layer = 8

        def encode(self, row):
            return row

        def attribute_heads(self, info, token, top_k):
            assert info["sample_id"] == "train" and token == 10
            events.append(("attribution", None))
            return [
                dict(layer=0, head=i, target_token_id=10, native_top_token_id=10)
                for i in range(top_k)
            ]

        def set_members(self, heads, neurons):
            assert heads == [(0, 0), (0, 1)]
            assert neurons == ((0, 1),)

        def evaluate(self, info, gold, pairs):
            split = info["source_split"]
            if split == "test":
                assert (config.root / "selected_gains.json").is_file()
            events.append((split, tuple(pairs)))
            results = []
            winner = (1.1, 1.25) if split == "validation" else (1.25, 1.1)
            for pair in pairs:
                prediction = gold if (info["correct"] or pair == winner) else "joy"
                generation = dict(
                    **score(prediction, gold),
                    raw_response=prediction,
                    generated_token_ids=[10],
                    generation_finish_reason="eos",
                )
                scores = {label: {"total": float(label == prediction)} for label in EMOTIONS}
                results.append(dict(generation=generation, scores=scores))
            return results

    def new_experiment():
        return ActivationScalingExperiment(source, population, {}, config, lambda *_: Runner())

    root = new_experiment().run(validation_only=True)
    assert {split for split, _ in events} == {"attribution", "validation"}
    assert len(pd.read_csv(root / "validation/gain_grid.csv")) == 9
    events.clear()
    new_experiment().run()
    assert {split for split, _ in events} == {"test"}
    assert set(pair for _, batch in events for pair in batch) == {
        (1, 1),
        (1.1, 1),
        (1, 1.25),
        (1.1, 1.25),
    }
    saved = pd.read_csv(root / "metrics.csv")
    assert len(saved) == 8
    assert saved.loc[saved.arm.eq("baseline"), "strict_accuracy"].eq(0.5).all()
    assert saved.loc[saved.arm.eq("heads_and_neurons"), "strict_accuracy"].tolist() == [1.0, 0.5]
    assert len(pd.read_parquet(root / "test/path_scores.parquet")) == 4 * 2 * len(EMOTIONS)
    new_experiment().run(validation_only=True)
    assert len(pd.read_csv(root / "metrics.csv")) == 8
