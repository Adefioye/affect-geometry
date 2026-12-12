"""Goodfire hub definitions, member-layer subspans, and prompt-coverage selection.

Semantics follow Goodfire f0fc9db972992ac00598812f998c5ce26ff9f4db:
graph/hubs.py, eval/subspan.py, and eval/span_local.py (MIT).
"""

import numpy as np
import pandas as pd

from affect_geometry.classification.protocol import EMOTIONS


def identify_hubs(attributions, sample_ids, threshold=0.20):
    """Strictly > threshold of distinct discovery prompts, not merely nonzero activations."""
    ids = set(sample_ids)
    columns = ["layer", "channel", "prompt_count", "discovery_prompts", "frequency", "is_hub"]
    if attributions.empty:
        return pd.DataFrame(columns=columns)
    if not ids or not set(attributions.sample_id).issubset(ids):
        raise ValueError("Attributions do not match the discovery population")
    if attributions.duplicated(["sample_id", "layer", "channel"]).any():
        raise ValueError("Duplicate neuron attribution within a discovery prompt")
    counts = (
        attributions.groupby(["layer", "channel"])
        .sample_id.nunique()
        .rename("prompt_count")
        .reset_index()
    )
    counts["discovery_prompts"] = len(ids)
    counts["frequency"] = counts.prompt_count / len(ids)
    counts["is_hub"] = counts.frequency.gt(threshold)
    return counts[columns]


def member_subspans(members):
    """Contiguous slices of sorted member layers; nonmember layers in the gaps stay clean."""
    layers = sorted({int(layer) for layer, _ in members})
    return [layers[a : b + 1] for a in range(len(layers)) for b in range(a, len(layers))]


def passes_fidelity(necessity, sufficiency, layer_necessity, config):
    return bool(
        necessity >= config.fidelity_tau_necessity
        and sufficiency <= config.fidelity_tau_sufficiency
        and layer_necessity >= config.fidelity_tau_layer
    )


def summarize_fidelity(candidates, prompts, full_spans):
    """Full-span KL summaries have one observation per eligible prompt, without span-search bias."""
    records = []
    for candidate in candidates:
        cid = candidate["community_id"]
        p = prompts[prompts.community_id.eq(cid)] if len(prompts) else prompts
        f = full_spans[full_spans.community_id.eq(cid)] if len(full_spans) else full_spans
        for label in ("__all__", *EMOTIONS):
            panel = p if label == "__all__" or not len(p) else p[p.emotion.eq(label)]
            values = f if label == "__all__" or not len(f) else f[f.emotion.eq(label)]
            eligible = int(panel.eligible.sum()) if len(panel) else 0
            certified = int(panel.passed.sum()) if len(panel) else 0
            row = dict(
                community_id=cid,
                emotion=label,
                n=len(panel),
                eligible=eligible,
                certified=certified,
                coverage=certified / len(panel) if len(panel) else 0.0,
                eligible_pass_rate=certified / eligible if eligible else None,
                full_span_certified=int(values.passed.sum()) if len(values) else 0,
            )
            for name in (
                "kl_necessity",
                "kl_sufficiency",
                "kl_layer_necessity",
                "delta_necessity_sufficiency",
                "delta_layer_sufficiency",
            ):
                data = values[name].to_numpy(float) if len(values) else np.array([])
                row[f"mean_{name}"] = float(data.mean()) if len(data) else None
                for statistic, q in (("q25", 0.25), ("median", 0.5), ("q75", 0.75)):
                    row[f"{statistic}_{name}"] = float(np.quantile(data, q)) if len(data) else None
            records.append(row)
    columns = [
        "community_id",
        "emotion",
        "n",
        "eligible",
        "certified",
        "coverage",
        "eligible_pass_rate",
        "full_span_certified",
    ]
    columns += [
        f"{stat}_{name}"
        for name in (
            "kl_necessity",
            "kl_sufficiency",
            "kl_layer_necessity",
            "delta_necessity_sufficiency",
            "delta_layer_sufficiency",
        )
        for stat in ("mean", "q25", "median", "q75")
    ]
    return pd.DataFrame(records, columns=columns)


def select_fidelity_communities(candidates, prompts, config):
    """Greedy union of certified training prompts, with deterministic ID ties, fixed pre-test."""
    covered, shortlist = set(), []
    passing = {}
    for candidate in candidates:
        rows = (
            prompts[prompts.community_id.eq(candidate["community_id"]) & prompts.passed]
            if len(prompts)
            else prompts
        )
        ids = set(rows.sample_id) if len(rows) else set()
        if len(ids) >= config.fidelity_min_prompts:
            passing[candidate["community_id"]] = ids
    remaining = [c for c in candidates if c["community_id"] in passing]
    while remaining and len(shortlist) < config.community_budget:
        remaining.sort(
            key=lambda c: (
                -len(passing[c["community_id"]] - covered),
                -len(passing[c["community_id"]]),
                c["community_id"],
            )
        )
        candidate = remaining.pop(0)
        ids = passing[candidate["community_id"]]
        novel = ids - covered
        if not novel:
            break
        shortlist.append(
            dict(candidate, certified_training_prompts=len(ids), new_training_prompts=len(novel))
        )
        covered.update(ids)
    return shortlist
