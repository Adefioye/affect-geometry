"""Whole-head attribution and donor-free scaling through native projections."""

from collections import defaultdict
from contextlib import ExitStack

import torch

from affect_geometry.evaluation.neuron_replay import NativeReplayRunner
from affect_geometry.interventions.activation_scaling import ActivationScaling
from affect_geometry.models.huggingface import decoder_layers
from affect_geometry.neurons.attribution import attribute, rank_neurons


class NativeScalingRunner(NativeReplayRunner):
    # Carry the intervention at the prompt position into later greedy decoding steps.
    generation_options = {"use_cache": True}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.head_projections = {}
        self.head_widths = {}
        if not getattr(self.config, "scale_heads", True):
            return
        self.heads_per_layer = self.model.config.num_attention_heads
        for layer, block in enumerate(decoder_layers(self.model)):
            attention = block.self_attn
            projection = attention.o_proj
            width = attention.head_dim
            if not isinstance(projection, torch.nn.Linear):
                raise ValueError("Expected an unfused attention output projection")
            if projection.in_features != self.heads_per_layer * width:
                raise ValueError("Unexpected layout before the attention output projection")
            self.head_projections[layer] = projection
            self.head_widths[layer] = width

    def attribute_heads(self, info, target_token, top_k=5):
        heads, _ = self._attribute(info, top_k, target_token, include_neurons=False)
        return heads

    def attribute_heads_and_neurons(self, info, top_k=5):
        return self._attribute(info, top_k, target_token=None, include_neurons=True)

    def attribute_neurons(self, info, top_k=5):
        return attribute(
            self.adapter, self.scorer, info["ids"], gold=None, top_k=top_k, target="next_token"
        )

    def _attribute(self, info, top_k, target_token, *, include_neurons):
        captured_heads = {}
        with ExitStack() as hooks:
            for layer, module in self.head_projections.items():

                def capture(_module, args, layer=layer):
                    captured_heads[layer] = args[0]

                hooks.callback(module.register_forward_pre_hook(capture).remove)
            captured_neurons = (
                hooks.enter_context(self.adapter.capture()) if include_neurons else {}
            )
            with torch.enable_grad(), self.adapter.gradient_anchor():
                ids = torch.tensor([info["ids"]], device=self.scorer.device)
                # Gemma 2's large vocabulary only needs projecting at the final prompt position.
                kwargs = {"logits_to_keep": 1} if self.model.config.model_type == "gemma2" else {}
                logits = (
                    self.model(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        use_cache=False,
                        **kwargs,
                    )
                    .logits[0, -1]
                    .float()
                )
                native_top = int(logits.detach().argmax())
                if target_token is None:
                    target_token = native_top
                objective = logits.log_softmax(-1)[target_token]
                head_tensors = tuple(captured_heads[layer] for layer in self.head_projections)
                neuron_tensors = tuple(
                    captured_neurons[layer] for layer in sorted(captured_neurons)
                )
                gradients = torch.autograd.grad(objective, head_tensors + neuron_tensors)
        records = []
        pos = info["prompt_position"]
        head_gradients = gradients[: len(head_tensors)]
        for layer, gradient in zip(self.head_projections, head_gradients, strict=True):
            products = captured_heads[layer][0, pos].detach().float() * gradient[0, pos].float()
            signed = products.reshape(self.heads_per_layer, self.head_widths[layer]).sum(-1)
            signed = signed.cpu()
            if not torch.isfinite(signed).all():
                raise ValueError("Nonfinite head attribution")
            top = torch.argsort(signed.abs(), descending=True, stable=True)[:top_k]
            for rank, head in enumerate(top.tolist()):
                contribution = float(signed[head])
                records.append(
                    dict(
                        layer=layer,
                        head=head,
                        rank=rank,
                        signed_contribution=contribution,
                        importance=abs(contribution),
                        target_token_id=target_token,
                        native_top_token_id=native_top,
                    )
                )
        neurons = rank_neurons(
            captured_neurons,
            gradients[len(head_tensors) :],
            pos,
            top_k,
            target="next_token",
            target_token=target_token,
        )
        return records, neurons

    def set_members(self, heads, neurons):
        head_columns = defaultdict(list)
        for layer, head in heads:
            width = self.head_widths[layer]
            if not 0 <= head < self.heads_per_layer:
                raise ValueError(f"Invalid attention head {(layer, head)}")
            head_columns[self.head_projections[layer]].extend(
                range(head * width, (head + 1) * width)
            )
        neuron_columns = defaultdict(list)
        for layer, channel in self.adapter.validate_members(neurons):
            neuron_columns[self.adapter.modules[layer]].append(channel)
        self.sites = (dict(head_columns), dict(neuron_columns))

    def _patch(self, edits, positions):
        return ActivationScaling(self.model, self.sites, edits, positions)
