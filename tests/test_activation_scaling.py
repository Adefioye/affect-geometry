"""Native gain derivatives and validation-to-test isolation for EXP6."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from test_neuron_transfer_native import TinyTokenizer
from test_neuron_transfer_native import native as native
from transformers import Gemma2Config, Gemma2ForCausalLM

from affect_geometry.classification.protocol import EMOTIONS, digest, score
from affect_geometry.data.activation_scaling import Exp3ScalingSource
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


def test_gemma_joint_attribution_and_continuation_scores_match_native_forward():
    torch.manual_seed(42)
    model = Gemma2ForCausalLM(
        Gemma2Config(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            query_pre_attn_scalar=4,
            eos_token_id=2,
            pad_token_id=0,
        )
    )
    runner = NativeScalingRunner(
        SimpleNamespace(stop_token_id=None, label_prefix=" ", score_batch_size=16),
        dict(chat=False, max_new_tokens=3),
        model=model,
        tokenizer=TinyTokenizer(),
    )
    info = dict(ids=[1, 80, 81, 82], prompt_position=3)
    heads, neurons = runner.attribute_heads_and_neurons(info, top_k=2)
    assert len(heads) == len(neurons) == 4
    ids = torch.tensor([info["ids"]])
    with torch.no_grad():
        target = int(model(ids, use_cache=False).logits[0, -1].argmax())
    assert {r["target_token_id"] for r in heads + neurons} == {target}

    head, neuron = (max(rows, key=lambda row: row["importance"]) for rows in (heads, neurons))
    runner.set_members([(head["layer"], head["head"])], [(neuron["layer"], neuron["channel"])])

    def objective(pair):
        with torch.no_grad(), runner._patch([pair], [3]):
            logits = model(ids, use_cache=False).logits[0, -1]
            return float(logits.log_softmax(-1)[target])

    eps = 0.01
    assert (objective((1 + eps, 1)) - objective((1 - eps, 1))) / (2 * eps) == pytest.approx(
        head["signed_contribution"], abs=1e-4
    )
    assert (objective((1, 1 + eps)) - objective((1, 1 - eps))) / (2 * eps) == pytest.approx(
        neuron["signed_contribution"], abs=1e-4
    )

    label = "disapproval"
    path = runner.scorer.paths[label].ids
    sequence = torch.tensor([info["ids"] + list(path[:-1])])
    with torch.no_grad():
        full = model(sequence, use_cache=False).logits[0, 3:].log_softmax(-1)
        ((label_score, stop_score),) = runner.scorer.forward_path_batch(info["ids"], [label])
    expected = full[torch.arange(len(path)), torch.tensor(path)]
    assert float(label_score) == pytest.approx(float(expected[:-1].sum()), abs=2e-6)
    assert float(stop_score) == pytest.approx(float(expected[-1]), abs=2e-6)


def test_apertus_neuron_gain_matches_gradient_without_attention_hooks(monkeypatch):
    apertus = pytest.importorskip("transformers.models.apertus.modeling_apertus")
    torch.manual_seed(42)
    model = apertus.ApertusForCausalLM(
        apertus.ApertusConfig(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            hidden_act="xielu",
            dtype=torch.float32,
            eos_token_id=2,
            pad_token_id=0,
        )
    )

    def forbid_head_hook(*_):
        pytest.fail("Neuron-only scaling attached an attention hook")

    for layer in model.model.layers:
        monkeypatch.setattr(layer.self_attn.o_proj, "register_forward_pre_hook", forbid_head_hook)
    tokenizer = TinyTokenizer()
    tokenizer.chat_template = "Apertus chat template"
    runner = NativeScalingRunner(
        SimpleNamespace(
            stop_token_id=None,
            label_prefix="",
            score_batch_size=16,
            scale_heads=False,
            use_archived_prompts=True,
        ),
        dict(chat=True, chat_template=tokenizer.chat_template, max_new_tokens=3),
        model=model,
        tokenizer=tokenizer,
    )
    rendered = "Current date: 2026-10-27"
    row = dict(
        rendered_prompt=rendered,
        label_order=EMOTIONS,
        prompt_hash=digest(rendered),
        input_token_count=len(tokenizer.encode(rendered)),
    )
    info = runner.encode(row)
    assert info["rendered_prompt"] == rendered
    with pytest.raises(ValueError, match="prompt reconstruction mismatch"):
        runner.encode(row | {"prompt_hash": "invalid"})
    neurons = runner.attribute_neurons(info, top_k=5)
    assert len(neurons) == 10
    selected = max(neurons, key=lambda row: row["importance"])
    runner.set_members([], [(selected["layer"], selected["channel"])])
    ids = torch.tensor([info["ids"]])

    def objective(gain):
        with torch.no_grad(), runner._patch([(1, gain)], [info["prompt_position"]]):
            logits = model(ids, use_cache=False).logits[0, -1]
            assert int(logits.argmax()) == selected["target_token_id"]
            return float(logits.log_softmax(-1)[selected["target_token_id"]])

    eps = 0.01
    assert (objective(1 + eps) - objective(1 - eps)) / (2 * eps) == pytest.approx(
        selected["signed_contribution"], abs=1e-4
    )
    results = runner.evaluate(info, "anger", [(1, 1), (1, 1.25)])
    assert all(set(result["scores"]) == set(EMOTIONS) for result in results)


@pytest.mark.parametrize("model", ["olmo2", "gemma2", "apertus"])
def test_validation_freezes_test_arms_and_resumes(tmp_path, model):
    scale_heads = model != "apertus"
    discover_neurons = model != "olmo2"
    training = pd.DataFrame([dict(sample_id="train", emotion="anger")]).set_index("sample_id")
    widths = {0: 8}
    if discover_neurons:
        source = Exp3ScalingSource(training, {"dtype": "float32"}, {}, layer_count=1)
    else:
        source = SimpleNamespace(
            discovery=training,
            target_tokens={"train": 10},
            neuron_sets={"top5": ((0, 1),)},
            widths=widths,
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
        head_gains=(1, 1.1, 1.25) if scale_heads else (1,),
        neuron_gains=(1, 1.1, 1.25),
        heads_per_layer=2 if scale_heads else None,
    )
    events = []

    class Runner:
        scorer = SimpleNamespace(metadata=lambda: {})
        heads_per_layer = 8
        head_widths = {0: 4}

        def __init__(self):
            self.widths = widths

        def encode(self, row):
            return row

        def attribute_heads(self, info, token, top_k):
            assert scale_heads
            assert info["sample_id"] == "train" and token == 10
            events.append(("attribution", None))
            return [
                dict(layer=0, head=i, target_token_id=10, native_top_token_id=10)
                for i in range(top_k)
            ]

        def attribute_heads_and_neurons(self, info, top_k):
            heads = self.attribute_heads(info, 10, top_k)
            neurons = [dict(layer=0, channel=i) for i in range(top_k)]
            return heads, neurons

        def attribute_neurons(self, info, top_k):
            assert model == "apertus" and info["sample_id"] == "train"
            events.append(("attribution", None))
            return [dict(layer=0, channel=i) for i in range(top_k)]

        def set_members(self, heads, neurons):
            assert heads == ([(0, 0), (0, 1)] if scale_heads else [])
            expected = tuple((0, i) for i in range(5)) if discover_neurons else ((0, 1),)
            assert neurons == expected

        def evaluate(self, info, gold, pairs):
            split = info["source_split"]
            if split == "test":
                assert (config.root / "selected_gains.json").is_file()
            events.append((split, tuple(pairs)))
            results = []
            winner = (1.1 if scale_heads else 1, 1.25) if split == "validation" else (1.25, 1.1)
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
    assert len(pd.read_csv(root / "validation/gain_grid.csv")) == (9 if scale_heads else 3)
    if not scale_heads:
        assert set(json.loads((root / "discovery/masks.json").read_text())) == {
            "training_neuron_union"
        }
        assert not list((root / "discovery").glob("head_*"))
    if discover_neurons:
        assert len(pd.read_parquet(root / "discovery/neuron_attribution.parquet")) == 5
        assert pd.read_csv(root / "discovery/neuron_frequencies.csv").top5_frequency.eq(1).all()
    events.clear()
    new_experiment().run()
    assert {split for split, _ in events} == {"test"}
    expected = {(1, 1), (1, 1.25)}
    if scale_heads:
        expected.update({(1.1, 1), (1.1, 1.25)})
    assert set(pair for _, batch in events for pair in batch) == expected
    saved = pd.read_csv(root / "metrics.csv")
    assert len(saved) == 2 * len(expected)
    assert saved.loc[saved.arm.eq("baseline"), "strict_accuracy"].eq(0.5).all()
    active = "heads_and_neurons" if scale_heads else "neurons_only"
    assert saved.loc[saved.arm.eq(active), "strict_accuracy"].tolist() == [1.0, 0.5]
    test_paths = pd.read_parquet(root / "test/path_scores.parquet")
    assert len(test_paths) == len(expected) * 2 * len(EMOTIONS)
    new_experiment().run(validation_only=True)
    assert len(pd.read_csv(root / "metrics.csv")) == len(saved)
