"""Row-specific donor interpolation and fixed-neuron masks in one shared model forward."""

from dataclasses import dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class ReplayEdit:
    values: dict
    alpha: float
    mask_others: bool = False


class ReplayPatch:
    """Intervene once, at each row's final prompt position; never on decode tokens."""

    def __init__(self, adapter, edits, positions):
        if not edits or len(edits) != len(positions):
            raise ValueError("Replay edit/position batch mismatch")
        self.adapter, self.positions = adapter, positions
        self.edits, self.handles, self.audit = {}, [], []
        self.forward_count = 0
        for row, edit in enumerate(edits):
            if edit is None:
                continue
            members = adapter.validate_members(edit.values)
            if not members or not isfinite(edit.alpha) or edit.alpha < 0:
                raise ValueError("Invalid replay interpolation")
            if not all(isfinite(v) for v in edit.values.values()):
                raise ValueError("Nonfinite donor activation")
            for layer in sorted({layer for layer, _ in members}):
                channels = [j for member_layer, j in members if member_layer == layer]
                self.edits.setdefault(layer, []).append((row, channels, edit))

    def __enter__(self):
        if self.handles:
            raise RuntimeError("Replay patch is already active")
        self.forward_count, self.audit = 0, []

        def start(_module, _args):
            self.forward_count += 1

        self.handles.append(self.adapter.model.register_forward_pre_hook(start))
        try:
            for layer, edits in self.edits.items():

                def patch(_module, args, layer=layer, edits=edits):
                    if self.forward_count != 1:
                        return None
                    original = args[0]
                    if (
                        original.ndim != 3
                        or original.shape[0] != len(self.positions)
                        or min(self.positions) < 0
                        or max(self.positions) >= original.shape[1]
                    ):
                        raise ValueError("Replay tensor/position batch mismatch")
                    modified = original.clone()
                    for row, channels, edit in edits:
                        pos = self.positions[row]
                        state = original[row, pos].float()
                        target = torch.tensor(
                            [edit.values[(layer, j)] for j in channels], device=original.device
                        )
                        retained = (1 - edit.alpha) * state[channels] + edit.alpha * target
                        replacement = torch.zeros_like(state) if edit.mask_others else state.clone()
                        replacement[channels] = retained
                        native = replacement.to(original.dtype)
                        modified[row, pos] = native
                    rows = [row for row, _, _ in edits]
                    pos = [self.positions[row] for row in rows]
                    changed = modified[rows, pos]
                    if not torch.isfinite(changed).all():
                        raise ValueError("Replay activation overflows the native dtype")
                    norms = (changed.float() - original[rows, pos].float()).norm(dim=-1)
                    for (row, channels, edit), norm in zip(
                        edits, norms.cpu().tolist(), strict=True
                    ):
                        self.audit.append(
                            dict(
                                layer=layer,
                                batch_row=row,
                                position=self.positions[row],
                                count=len(channels),
                                masked_others=edit.mask_others,
                                norm=norm,
                                forward=self.forward_count,
                            )
                        )
                    return (modified, *args[1:])

                self.handles.append(self.adapter.modules[layer].register_forward_pre_hook(patch))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
