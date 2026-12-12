"""Replay interventions on small real OLMo/Llama models, including mixed-arm batches."""

from types import SimpleNamespace

import pytest
import torch
from test_neuron_transfer_native import native as native

from affect_geometry.classification.protocol import EMOTIONS
from affect_geometry.evaluation.neuron_replay import NativeReplayRunner
from affect_geometry.interventions.neuron_replay import ReplayEdit, ReplayPatch


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mixed_masks_interpolation_extrapolation_and_position_isolation(native, dtype):
    model, _, _, adapter = native
    model.to(dtype)
    ids = torch.tensor([[1, 80, 81]]).repeat(4, 1)
    edits = [
        None,
        ReplayEdit({(0, 2): -2.0}, 2),
        ReplayEdit({(0, 1): 4.0, (0, 3): -3.0}, 0, True),
        ReplayEdit({(0, 1): 4.0, (0, 3): -3.0}, 1.5),
    ]
    with torch.no_grad(), adapter.capture() as captured:
        model(ids, use_cache=False)
    clean = captured[0]
    with torch.no_grad(), ReplayPatch(adapter, edits, [2, 1, 2, 0]) as patch:
        with adapter.capture() as captured:
            model(ids, use_cache=False)
    expected = clean.clone()
    expected[1, 1, 2] = (-clean[1, 1, 2].float() - 4).to(dtype)
    expected[2, 2] = 0
    expected[2, 2, [1, 3]] = clean[2, 2, [1, 3]]
    expected[3, 0, 1] = (-0.5 * clean[3, 0, 1].float() + 6).to(dtype)
    expected[3, 0, 3] = (-0.5 * clean[3, 0, 3].float() - 4.5).to(dtype)
    assert torch.equal(captured[0], expected)
    assert len(patch.audit) == 3
    assert not patch.handles and not model._forward_pre_hooks


def test_replay_never_masks_decode_and_cleans_up_after_failure(native):
    model, _, _, adapter = native
    edit = ReplayEdit({(0, 2): 1.0, (1, 3): -1.0}, 1, True)
    with torch.no_grad(), ReplayPatch(adapter, [edit], [0]) as patch:
        first = model(torch.tensor([[1]]), use_cache=True)
        with adapter.capture() as decoded:
            model(torch.tensor([[80]]), past_key_values=first.past_key_values, use_cache=True)
    assert patch.forward_count == 2 and len(patch.audit) == 2
    assert torch.count_nonzero(decoded[0]) > 1
    with pytest.raises(RuntimeError, match="sentinel"):
        with ReplayPatch(adapter, [edit], [0]) as failed:
            raise RuntimeError("sentinel")
    assert not failed.handles and not model._forward_pre_hooks
    with pytest.raises(ValueError, match="Nonfinite"):
        ReplayPatch(adapter, [ReplayEdit({(0, 2): float("inf")}, 1)], [0])


def test_mixed_native_generation_and_all_label_paths_equal_single_condition_runs(native):
    model, tokenizer, _, _ = native
    runner = NativeReplayRunner(
        SimpleNamespace(stop_token_id=None, label_prefix=" ", score_batch_size=11),
        dict(chat=False, max_new_tokens=3),
        model=model,
        tokenizer=tokenizer,
    )
    info = dict(ids=[1, 80, 81], prompt_position=2)
    edits = [
        None,
        ReplayEdit({(0, 2): 1, (1, 3): -2}, 1.5),
        ReplayEdit({(0, 1): 4, (1, 1): -3}, 0, True),
        ReplayEdit({(0, 1): 4, (1, 1): -3}, 2),
    ]
    batch = runner.evaluate(info, "anger", edits)
    for edit, result in zip(edits, batch, strict=True):
        single = runner.evaluate(info, "anger", [edit])[0]
        assert (
            result["generation"]["generated_token_ids"]
            == single["generation"]["generated_token_ids"]
        )
        assert set(result["scores"]) == set(EMOTIONS)
        for label in EMOTIONS:
            assert result["scores"][label]["total"] == pytest.approx(
                single["scores"][label]["total"],
                abs=5e-6,
            )
    # Check compatibility with the original, unmodified EXP5 scoring/patch path.
    edit = edits[1]
    old_scores, _ = runner.scores(info, patch=runner.patch(edit.values, edit.values, edit.alpha))
    assert all(
        batch[1]["scores"][label]["total"] == pytest.approx(old_scores[label]["total"], abs=5e-6)
        for label in EMOTIONS
    )
    assert not model._forward_pre_hooks


def test_top5_strengths_keep_all_other_recipient_channels_active_in_each_layer(native):
    model, _, _, adapter = native
    donor = {(layer, j): float(j - 2) for layer in adapter.widths for j in range(5)}
    edits = [ReplayEdit(donor, 0, True)] + [ReplayEdit(donor, alpha) for alpha in (0.5, 1, 1.5, 2)]
    ids = torch.tensor([[1, 80, 81]]).repeat(len(edits), 1)
    before, handles = {}, []
    # Capture current layer inputs BEFORE the edit, including earlier-layer edit effects.
    for layer, module in adapter.modules.items():

        def capture(_module, args, layer=layer):
            before[layer] = args[0].detach().clone()

        handles.append(module.register_forward_pre_hook(capture))
    try:
        with torch.no_grad(), ReplayPatch(adapter, edits, [2] * len(edits)):
            with adapter.capture() as after:
                model(ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    for layer in adapter.widths:
        expected = before[layer].clone()
        expected[0, 2] = 0
        expected[0, 2, :5] = before[layer][0, 2, :5]
        for row, alpha in enumerate((0.5, 1, 1.5, 2), 1):
            target = torch.tensor([donor[(layer, j)] for j in range(5)])
            expected[row, 2, :5] = (1 - alpha) * before[layer][row, 2, :5] + alpha * target
            assert torch.equal(after[layer][row, 2, 5:], before[layer][row, 2, 5:])
            assert torch.count_nonzero(after[layer][row, 2, 5:]) > 0
        assert torch.equal(after[layer], expected)


def test_clean_donor_forward_captures_every_union_coordinate_including_non_top5(native):
    model, tokenizer, _, adapter = native
    runner = NativeReplayRunner(
        SimpleNamespace(stop_token_id=None, label_prefix=" ", score_batch_size=8),
        dict(chat=False, max_new_tokens=3),
        model=model,
        tokenizer=tokenizer,
    )
    info = dict(ids=[1, 80, 81], prompt_position=2)
    # A training-wide union can include channels outside this donor's own five.
    members = [(layer, channel) for layer in adapter.widths for channel in (0, 2, 5, 7)]
    with torch.no_grad(), adapter.capture() as captured:
        model(torch.tensor([info["ids"]]), use_cache=False)
    values = runner.coordinates(info, members)
    assert set(values) == set(members)
    for (layer, channel), value in values.items():
        assert value == float(captured[layer][0, 2, channel])
    assert not model._forward_pre_hooks
