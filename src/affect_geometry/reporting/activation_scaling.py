"""Paired EXP6 metrics and exports from the completed prediction ledgers."""

import pandas as pd


def summarize(records, baseline, split):
    frame = pd.DataFrame(
        {key: value for key, value in record.items() if key != "scores"} for record in records
    )
    reference = baseline.set_index("sample_id")
    rows = []
    for (head_gain, neuron_gain), group in frame.groupby(["head_gain", "neuron_gain"]):
        if group.sample_id.duplicated().any() or set(group.sample_id) != set(reference.index):
            raise ValueError("EXP6 condition is missing or repeating cohort members")
        before = reference.loc[group.sample_id]
        strict = group.correct.to_numpy(bool)
        membership = group.membership_correct.to_numpy(bool)
        baseline_strict = before.correct.to_numpy(bool)
        baseline_membership = before.membership_correct.to_numpy(bool)
        rows.append(
            dict(
                split=split,
                head_gain=head_gain,
                neuron_gain=neuron_gain,
                n=len(group),
                strict_accuracy=float(strict.mean()),
                membership_top1_accuracy=float(membership.mean()),
                valid_label_rate=float(group.valid_label.mean()),
                strict_delta=float((strict.sum() - baseline_strict.sum()) / len(group)),
                membership_delta=float((membership.sum() - baseline_membership.sum()) / len(group)),
                strict_repairs=int((strict & ~baseline_strict).sum()),
                strict_regressions=int((~strict & baseline_strict).sum()),
                membership_repairs=int((membership & ~baseline_membership).sum()),
                membership_regressions=int((~membership & baseline_membership).sum()),
            )
        )
    return frame, pd.DataFrame(rows)


def export_split(store, split, records, baseline, conditions):
    predictions, metrics = summarize(records, pd.DataFrame(baseline), split)
    store.parquet(f"{split}/predictions.parquet", predictions)
    store.parquet(
        f"{split}/path_scores.parquet",
        pd.DataFrame(
            dict(
                sample_id=row["sample_id"],
                head_gain=row["head_gain"],
                neuron_gain=row["neuron_gain"],
                label=label,
                **scores,
            )
            for row in records
            for label, scores in row["scores"].items()
        ),
    )
    if set(zip(metrics.head_gain, metrics.neuron_gain)) != set(conditions):
        raise ValueError(f"Incomplete {split} experiment")
    return metrics


def named_arms(pair):
    heads, neurons = pair
    return dict(
        baseline=(1, 1),
        heads_only=(heads, 1),
        neurons_only=(1, neurons),
        heads_and_neurons=(heads, neurons),
    )


def choose_gains(metrics):
    """Select one pair so that the four final arms form a genuine factorial comparison."""
    joint = metrics.loc[metrics.head_gain.ne(1) & metrics.neuron_gain.ne(1)].copy()
    joint["mean_accuracy"] = (joint.strict_accuracy + joint.membership_top1_accuracy) / 2
    joint["gain_distance"] = (joint.head_gain - 1).abs() + (joint.neuron_gain - 1).abs()
    best = joint.sort_values(
        ["mean_accuracy", "membership_top1_accuracy", "gain_distance", "head_gain", "neuron_gain"],
        ascending=[False, False, True, True, True],
    ).iloc[0]
    return float(best.head_gain), float(best.neuron_gain)


def final_metrics(metrics, arms):
    return pd.DataFrame(
        dict(arm=arm, **row)
        for split in metrics.split.unique()
        for arm, (head, neuron) in arms.items()
        for row in metrics.loc[
            metrics.split.eq(split) & metrics.head_gain.eq(head) & metrics.neuron_gain.eq(neuron)
        ].to_dict("records")
    )
