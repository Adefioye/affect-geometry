"""Batched, prompt-position-only native MLP masks for the three fidelity interventions."""

import torch


class NeuronAblation:
    def __init__(self, adapter, specifications, positions):
        self.adapter, self.positions = adapter, list(positions)
        if len(specifications) != len(self.positions) or not specifications:
            raise ValueError("Ablation requests must match a nonempty batch")
        self.edits = {}
        for row, specification in enumerate(specifications):
            mode = specification["mode"]
            if mode not in {"necessity", "sufficiency", "layer_necessity"}:
                raise ValueError("Unknown fidelity intervention")
            members = set(adapter.validate_members(specification["members"]))
            hubs = set(adapter.validate_members(specification["hubs"]))
            for layer in specification["layers"]:
                if layer not in adapter.widths:
                    raise ValueError("Unknown intervention layer")
                if mode == "necessity":
                    channels = sorted(
                        j for member_layer, j in members - hubs if member_layer == layer
                    )
                else:
                    retained = hubs | members if mode == "sufficiency" else hubs
                    channels = sorted(j for member_layer, j in retained if member_layer == layer)
                self.edits.setdefault(layer, []).append((row, mode, channels))
        self.handles, self.audit = [], []
        self.forward_count = 0

    def __enter__(self):
        if self.handles:
            raise RuntimeError("Ablation request is already active")
        self.forward_count, self.audit = 0, []

        def start(_module, _args):
            self.forward_count += 1

        self.handles.append(self.adapter.model.register_forward_pre_hook(start))
        try:
            for layer, edits in self.edits.items():

                def mask(_module, args, layer=layer, edits=edits):
                    if self.forward_count != 1:
                        return None
                    original = args[0]
                    if (
                        original.shape[0] != len(self.positions)
                        or min(self.positions) < 0
                        or max(self.positions) >= original.shape[1]
                    ):
                        raise ValueError("Ablation batch or saved prompt position mismatch")
                    rows = torch.arange(len(self.positions), device=original.device)
                    pos = torch.tensor(self.positions, device=original.device)
                    state = original[rows, pos]
                    factors = torch.ones_like(state)
                    for row, mode, channels in edits:
                        if mode == "necessity":
                            factors[row, channels] = 0
                        else:
                            factors[row] = 0
                            factors[row, channels] = 1
                    replacement = state * factors
                    edited = original.clone()
                    edited[rows, pos] = replacement
                    self.audit.append(dict(layer=layer, forward=self.forward_count))
                    return (edited, *args[1:])

                self.handles.append(self.adapter.modules[layer].register_forward_pre_hook(mask))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
