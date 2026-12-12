"""Apply a scalar to each selected head or neuron on the first model forward."""

from contextlib import ExitStack

import torch


class ActivationScaling:
    def __init__(self, model, sites, gains, positions):
        self.model, self.sites = model, sites
        self.gains, self.positions = gains, positions
        self.audit = []
        self.forward_count = 0
        self.hooks = ExitStack()

    def __enter__(self):
        self.audit.clear()
        self.forward_count = 0
        active = [
            [
                (row, self.positions[row], pair[arm])
                for row, pair in enumerate(self.gains)
                if pair[arm] != 1
            ]
            for arm in range(len(self.sites))
        ]
        if not any(active):
            return self
        try:
            self.hooks.callback(self.model.register_forward_pre_hook(self._start).remove)
            for sites, rows in zip(self.sites, active, strict=True):
                if not rows:
                    continue
                for module, channels in sites.items():
                    hook = module.register_forward_pre_hook(self._hook(channels, rows))
                    self.hooks.callback(hook.remove)
        except BaseException:
            self.hooks.close()
            raise
        return self

    def _start(self, _module, _args):
        self.forward_count += 1

    def _hook(self, channels, rows):
        def scale(_module, args):
            if self.forward_count != 1:
                return None
            original = args[0]
            device = original.device
            batch, positions, gains = zip(*rows, strict=True)
            batch = torch.tensor(batch, device=device)
            positions = torch.tensor(positions, device=device)
            gains = torch.tensor(gains, dtype=torch.float32, device=device)
            columns = torch.tensor(channels, device=device)
            index = (batch[:, None], positions[:, None], columns[None, :])
            modified = original.clone()
            modified[index] = (original[index].float() * gains[:, None]).to(original.dtype)
            self.audit.extend(dict(batch_row=row, position=pos) for row, pos, _ in rows)
            return (modified, *args[1:])

        return scale

    def __exit__(self, *_):
        self.hooks.close()
