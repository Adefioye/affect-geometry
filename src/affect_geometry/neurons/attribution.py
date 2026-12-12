"""True-gradient native activation attribution, with signed sparse top-k records."""

import torch


def attribute(adapter, scorer, prompt_ids, gold, top_k=5, totals=None, target="gold_label_path"):
    with torch.enable_grad(), adapter.gradient_anchor(), adapter.capture() as captured:
        target_token = None
        if target == "next_token":
            ids = torch.tensor([prompt_ids], device=scorer.device)
            kwargs = {"logits_to_keep": 1} if adapter.model.config.model_type == "apertus" else {}
            logits = (
                adapter.model(
                    input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, **kwargs
                )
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
    return rank_neurons(
        captured,
        derivatives,
        len(prompt_ids) - 1,
        top_k,
        target=target,
        target_token=target_token,
        totals=totals,
    )


def rank_neurons(captured, derivatives, position, top_k, *, target, target_token, totals=None):
    records = []
    for layer, derivative in zip(sorted(captured), derivatives, strict=True):
        activation = captured[layer][0, position].detach().float()
        gradient = derivative[0, position].detach().float()
        signed = activation * gradient
        magnitude = signed.abs()
        if not (torch.isfinite(signed) & torch.isfinite(gradient)).all():
            raise ValueError("Nonfinite attribution")
        if totals is not None:
            totals[layer] = magnitude.cpu().numpy()
        order = torch.argsort(magnitude, descending=True, stable=True)[:top_k]
        values = torch.stack((activation[order], gradient[order], signed[order]), dim=1).tolist()
        for rank, (channel, (act, grad, contribution)) in enumerate(zip(order.tolist(), values)):
            records.append(
                dict(
                    layer=layer,
                    channel=channel,
                    activation=act,
                    gradient=grad,
                    signed_contribution=contribution,
                    importance=abs(contribution),
                    rank=rank,
                    attribution_target=target,
                    target_token_id=target_token,
                )
            )
    return records
