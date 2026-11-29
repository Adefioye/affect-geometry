"""True-gradient native activation attribution, with signed sparse top-k records."""

import torch


def attribute(adapter, scorer, prompt_ids, gold, top_k=5, totals=None, target="gold_label_path"):
    with torch.enable_grad(), adapter.gradient_anchor(), adapter.capture() as captured:
        target_token = None
        if target == "next_token":
            ids = torch.tensor([prompt_ids], device=scorer.device)
            logits = (
                adapter.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                .logits[0, -1]
                .float()
            )
            target_token = int(logits.detach().argmax())
            loss = logits.log_softmax(-1)[target_token]
        elif target == "gold_label_path":
            parts = scorer.forward_paths(prompt_ids, [gold])[gold]
            loss = parts[0] + parts[1]
        else:
            raise ValueError(f"Unknown attribution target: {target}")
        tensors = tuple(captured[layer] for layer in sorted(captured))
        if not tensors or not loss.requires_grad:
            raise RuntimeError("Attribution is disconnected from the native loss path")
        derivatives = torch.autograd.grad(loss, tensors)
        records = []
        position = len(prompt_ids) - 1
        for layer, tensor, derivative in zip(sorted(captured), tensors, derivatives, strict=True):
            a = tensor[0, position].detach().float()
            g = derivative[0, position].detach().float()
            signed = a * g
            if not torch.isfinite(signed).all() or not torch.isfinite(g).all():
                raise ValueError("Nonfinite attribution")
            if totals is not None:
                totals[layer] = signed.abs().cpu().numpy()
            order = torch.argsort(signed.abs(), descending=True, stable=True)[:top_k]
            for rank, channel in enumerate(order.tolist()):
                records.append(
                    dict(
                        layer=layer,
                        channel=channel,
                        activation=float(a[channel]),
                        gradient=float(g[channel]),
                        signed_contribution=float(signed[channel]),
                        importance=float(signed[channel].abs()),
                        rank=rank,
                        attribution_target=target,
                        target_token_id=target_token,
                    )
                )
    captured.clear()
    return records
