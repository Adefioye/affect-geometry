"""Explicitly paired accuracy summaries, including incomplete resumable replays."""

import pandas as pd

from affect_geometry.persistence.correctness_geometry import jsonable


def flatten_record(record):
    generation = record["generation"]
    return dict(
        **{
            k: record[k]
            for k in (
                "sample_id",
                "emotion",
                "experiment",
                "donor_policy_id",
                "condition",
                "neuron_count",
                "alpha",
                "donor_id",
                "donor_prompt_hash",
                "abstention",
                "prompt_hash",
                "mask_others",
            )
        },
        **{
            k: generation[k]
            for k in (
                "raw_response",
                "generated_token_ids",
                "predicted_emotion",
                "correct",
                "valid_label",
                "generation_finish_reason",
            )
        },
        membership_top1_prediction=record["membership_top1_prediction"],
        membership_top1_correct=record["membership_top1_prediction"] == record["emotion"],
    )


def metric_row(frame, baseline, expected, **identity):
    before = baseline.set_index("sample_id").loc[frame.sample_id]
    a, b = before.correct.to_numpy(bool), frame.correct.to_numpy(bool)
    m, n = (
        before.membership_top1_correct.to_numpy(bool),
        frame.membership_top1_correct.to_numpy(bool),
    )
    return dict(
        **identity,
        n=len(frame),
        expected_n=expected,
        complete=len(frame) == expected,
        accuracy=float(b.mean()),
        baseline_accuracy=float(a.mean()),
        accuracy_delta=float(b.mean() - a.mean()),
        membership_top1_accuracy=float(n.mean()),
        baseline_membership_top1_accuracy=float(m.mean()),
        membership_top1_accuracy_delta=float(n.mean() - m.mean()),
        repaired=int((~a & b).sum()),
        damaged=int((a & ~b).sum()),
        membership_repaired=int((~m & n).sum()),
        membership_damaged=int((m & ~n).sum()),
        donor_coverage=float(frame.donor_id.notna().mean()),
    )


def write_replay_report(store, source, config, ledgers):
    golds = source.test.set_index("sample_id").emotion
    baseline = pd.DataFrame(
        [
            dict(
                sample_id=sid,
                correct=v["generation"]["correct"],
                membership_top1_correct=v["membership_top1_prediction"] == golds[sid],
            )
            for sid, v in source.baselines.items()
        ]
    )
    expected = len(baseline)
    metrics = []
    # Old alpha=.25 rows edited individual communities, not their union; retain
    # them separately rather than treating them as a union-strength reference.
    store.parquet("reference_predictions.parquet", source.references)
    recorded_predictions = 0
    for experiment, ledger in ledgers.items():
        records = list(ledger.rows())
        recorded_predictions += len(records)
        if not records:
            continue
        frame = pd.DataFrame([flatten_record(record) for record in records])
        if frame.duplicated(["donor_policy_id", "sample_id", "alpha"]).any():
            raise ValueError("Duplicate replay predictions")
        store.parquet(f"{experiment}/predictions.parquet", frame)
        # Preserve every complete canonical path; CSV metrics alone cannot recover membership rank.
        paths = [
            dict(
                sample_id=r["sample_id"],
                donor_policy_id=r["donor_policy_id"],
                condition=r["condition"],
                neuron_count=r["neuron_count"],
                alpha=r["alpha"],
                label=label,
                **values,
            )
            for r in records
            for label, values in r["scores"].items()
        ]
        store.parquet(f"{experiment}/path_scores.parquet", pd.DataFrame(paths))
        rows = []
        for (policy, alpha), group in frame.groupby(["donor_policy_id", "alpha"], sort=True):
            if not set(group.sample_id) <= set(baseline.sample_id):
                raise ValueError("Replay includes an unknown recipient")
            condition = "mask_only" if experiment == "top5" and alpha == 0 else "donor_transfer"
            row = metric_row(
                group,
                baseline,
                expected,
                experiment=experiment,
                donor_policy_id=policy,
                neuron_count=len(source.neuron_sets[experiment]),
                alpha=alpha,
                condition=condition,
                nonmember_policy="zero" if condition == "mask_only" else "unchanged",
            )
            rows.append(row)
            metrics.append(row)
        store.csv(f"{experiment}/metrics.csv", pd.DataFrame(rows))
    columns = [
        "experiment",
        "donor_policy_id",
        "neuron_count",
        "alpha",
        "condition",
        "n",
        "expected_n",
        "complete",
        "accuracy",
        "membership_top1_accuracy",
        "repaired",
        "damaged",
    ]
    table = pd.DataFrame(metrics) if metrics else pd.DataFrame(columns=columns)
    store.csv("metrics.csv", table)
    expected_conditions = len(source.communities) * len(config.alphas) * len(config.experiments)
    expected_conditions += config.run_mask_only
    complete = table
    complete_run = len(complete) == expected_conditions and complete.complete.all()
    store.json(
        "status.json",
        dict(
            complete=bool(complete_run),
            expected_conditions=expected_conditions,
            completed_conditions=int(complete.complete.sum()),
            recorded_predictions=recorded_predictions,
        ),
    )
    state = "complete" if complete_run else "partial — resume before comparing strengths"
    lines = [
        "# EXP5 frozen-donor replays",
        "",
        f"Status: **{state}**.",
        f"Model: `{source.config['model_id']}`; recipients: {expected}; "
        f"original donor policies: {len(source.communities)}.",
        "",
        f"Unedited strict accuracy: {100 * baseline.correct.mean():.1f}%; "
        f"membership top-1: {100 * baseline.membership_top1_correct.mean():.1f}%.",
        "",
        "The replays use the frozen recipients, donor renderings, and native label paths. "
        "Edits apply at the final prompt position.",
        "",
    ]
    if "community" in config.experiments:
        lines += [
            f"Community transfer patches the **{len(source.neuron_sets['community'])}-neuron "
            f"union of all {len(source.communities)} saved communities**.",
            "",
        ]
    if "top5" in config.experiments:
        lines += [
            "Training top-five transfer patches the "
            f"**{len(source.neuron_sets['top5'])}-neuron union of top-five-per-layer records "
            f"across all {len(source.discovery)} correct discovery prompts**. "
            "It uses the same fixed coordinates on donor and recipient.",
            "",
        ]
    if config.run_mask_only:
        lines += [
            "The global mask at alpha=0 zeros nonmembers and retains the recipient's values "
            "inside the training union. It runs once per recipient.",
            "",
        ]
    lines += [
        "Each original community ID now labels only its archived DONOR POLICY; it does not limit "
        "the patched neuron set. Results remain separate by policy to preserve the original "
        "donor choices without silently selecting a new donor. Identical donor/recipient/strength "
        "conditions are inferred once and reused across policies.",
        "",
        "Positive-strength transfers keep other recipient channels active. Missing transfer "
        "donors retain baseline outputs. Alpha>1 extrapolates beyond the donor.",
        "",
        "Clean donor activations for the entire fixed union are captured and cached when "
        "the archive does not contain every coordinate; missing values are never filled with "
        "zero or copied from a different training prompt. No new attribution is needed.",
        "",
        "| Experiment | Donor policy | Neurons | Condition | α | n / expected | "
        "Strict % | Membership % | "
        "Strict repairs / damage | Complete |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in table.to_dict("records"):
        lines.append(
            f"| {row['experiment']} | `{row['donor_policy_id'][:12]}` | {row['neuron_count']} | "
            f"{row['condition']} | "
            f"{row['alpha']:g} | {row['n']}/{row['expected_n']} | {100 * row['accuracy']:.1f} | "
            f"{100 * row['membership_top1_accuracy']:.1f} | {row['repaired']}/{row['damaged']} | "
            f"{'yes' if row['complete'] else 'NO — partial'} |"
        )
    lines += [
        "",
        "Accuracy deltas in metrics.csv are fractions; multiply by 100 for percentage "
        "points. Partial rows use only their completed prompts and the matching baseline "
        "subset; their denominators are explicit. No confidence or population improvement "
        "claim is made by this exploratory sweep of a previously inspected, balanced test "
        "cohort with gold-guided donors. Differences between policy rows reflect the original "
        "donor choices and coverage.",
        "",
        "Sources: manifest.json records the pinned Hub commit (or local source checksums), "
        "model revision, settings, code and software. See plan.json, baseline_checks.json, "
        "metrics.csv, each experiment's predictions.parquet/path_scores.parquet/records.sqlite, "
        "baseline_predictions.parquet, baseline_path_scores.parquet, "
        "neuron_sets.json, donor_union_coordinates.sqlite, donor_union_activations/, "
        "and reference_predictions.parquet. The saved original α=0.25 rows edited individual "
        "communities, so they are retained separately and are not union-strength comparisons.",
    ]
    store._write("report.md", lambda p: p.write_text("\n".join(lines) + "\n"))
    return jsonable(table.to_dict("records"))
