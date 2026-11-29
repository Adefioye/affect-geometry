"""Standalone KL tables and CSV-driven fidelity reports, including unsuccessful discovery."""

import numpy as np
import pandas as pd

from affect_geometry.evaluation.neuron_fidelity import MODES


def span_schema():
    import pyarrow as pa

    return pa.schema(
        [(v, pa.string()) for v in ("community_id", "sample_id", "emotion", "prompt_hash")]
        + [
            ("layers", pa.list_(pa.int64())),
            ("n_layers", pa.int64()),
            ("full_span", pa.bool_()),
            ("clean_top1", pa.int64()),
            ("clean_top1_probability", pa.float64()),
            ("kl_whole_necessity", pa.float64()),
            ("whole_community_necessary", pa.bool_()),
            ("passed", pa.bool_()),
        ]
        + [
            (f"{name}_{mode}", pa.bool_() if name == "top1_agreement" else pa.float64())
            for mode in MODES
            for name in ("kl", "top1_probability_change", "top1_agreement")
        ]
        + [
            (name, pa.float64())
            for name in ("delta_necessity_sufficiency", "delta_layer_sufficiency")
        ]
    )


def write_fidelity_report(store, config, prefix, summary, full_spans, selected):
    hubs = store.read_json("hubs.json")
    selected_ids = {c["community_id"] for c in selected}
    rows = []
    for record in full_spans.to_dict("records"):
        for mode in MODES:
            rows.append(
                dict(
                    model_id=config.model_id,
                    run_id=config.run_id,
                    panel=prefix,
                    community_id=record["community_id"],
                    sample_id=record["sample_id"],
                    emotion=record["emotion"],
                    mode=mode,
                    kl_nats=record[f"kl_{mode}"],
                    top1_probability_change=record[f"top1_probability_change_{mode}"],
                    top1_agreement=record[f"top1_agreement_{mode}"],
                    passed_all_tests=record["passed"],
                    kl_whole_necessity=record["kl_whole_necessity"],
                    whole_community_necessary=record["whole_community_necessary"],
                    delta_necessity_sufficiency=record["delta_necessity_sufficiency"],
                    delta_layer_sufficiency=record["delta_layer_sufficiency"],
                )
            )
    columns = [
        "model_id",
        "run_id",
        "panel",
        "community_id",
        "sample_id",
        "emotion",
        "mode",
        "kl_nats",
        "top1_probability_change",
        "top1_agreement",
        "passed_all_tests",
        "kl_whole_necessity",
        "whole_community_necessary",
        "delta_necessity_sufficiency",
        "delta_layer_sufficiency",
    ]
    plot_path = store.csv(f"{prefix}/plot_data/kl.csv", pd.DataFrame(rows, columns=columns))
    paths = [plot_path]
    table = summary[summary.emotion.eq("__all__")] if len(summary) else summary
    listed = table[table.community_id.isin(selected_ids)] if len(table) else table
    if listed.empty:
        listed = (
            table.sort_values(["certified", "community_id"], ascending=[False, True]).head(20)
            if len(table)
            else table
        )
    lines = [
        "# Goodfire fidelity evaluation",
        "",
        f"Panel: `{prefix}`. Model: `{config.model_id}`. Run: `{config.run_id}`.",
        "",
        f"Selection method: `{config.selection_method}`; "
        f"attribution target: `{config.attribution_target}`. "
        f"Hubs: {len(hubs['members'])}, identified on "
        f"{hubs['discovery_prompts']} discovery comments "
        f"with strictly greater than {100 * hubs['threshold']:g}% top-k frequency.",
        "",
        "KL is D_KL(clean || intervened) over the full native next-token vocabulary, in nats. "
        "The clean baseline is exactly zero KL against itself. "
        "Tests intervene only at the final prompt position; "
        "nonmember layers in gaps, attention, and residual paths remain active.",
        "",
        f"A prompt/subspan passes only if necessity >= {config.fidelity_tau_necessity:g}, "
        f"sufficiency <= {config.fidelity_tau_sufficiency:g}, "
        f"and layer necessity >= {config.fidelity_tau_layer:g} "
        "all hold on that same subspan. As in the upstream necessary-pair stage, "
        "the whole community must also meet the necessity threshold. "
        "Hubs remain active in every condition. "
        "Every contiguous slice of the ordered member-layer list is tested, "
        "including the full span. Only prompts with at least one community member "
        "in their top-k attribution set are eligible.",
        "",
        "| Community | Panel n | Eligible | Certified on any span | Full-span certified "
        "| Median full-span KL: remove C / keep C+H / keep H "
        "| Median full-span ΔKL: necessity−sufficiency / layer−sufficiency |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]

    def number(value):
        return "—" if pd.isna(value) else f"{value:.4g}"

    for row in listed.to_dict("records"):
        kls = " / ".join(number(row[f"median_kl_{mode}"]) for mode in MODES)
        differences = " / ".join(
            number(row[f"median_delta_{name}_sufficiency"]) for name in ("necessity", "layer")
        )
        lines.append(
            f"| `{row['community_id'][:12]}` | {row['n']} | {row['eligible']} "
            f"| {row['certified']} | {row['full_span_certified']} | {kls} | {differences} |"
        )
    lines += [
        "",
        "KL means, quartiles, and the differentials KL(remove C) − KL(keep C+H) "
        "and KL(keep H) − KL(keep C+H) are in summary.csv. Raw same-subspan values, "
        "probability changes of the clean top-1 token, and "
        "top-1 agreement are in span_metrics.parquet. The differentials are descriptive; the three "
        "individual threshold tests determine qualification.",
        "",
        f"Candidates need at least {config.fidelity_min_prompts} certified training prompts. "
        "No qualifying groups is a valid finding. Greedy selection covers previously uncovered "
        "certified training prompts, with stable-ID ties, up to the configured budget. "
        "Ineligible prompts remain in the panel coverage denominator. "
        "Selection uses training data disjoint from discovery; "
        "test-panel results never revise the shortlist. "
        "No generated-label accuracy is inferred from these KL tests.",
        "",
    ]
    plot = pd.read_csv(plot_path)
    plot = plot[plot.community_id.isin(set(listed.community_id))] if len(listed) else plot.iloc[:0]
    if len(plot):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ids = listed.community_id.tolist()
        fig, axes = plt.subplots(1, 3, figsize=(12, max(3.5, len(ids) * 0.3)), sharey=True)
        thresholds = (
            config.fidelity_tau_necessity,
            config.fidelity_tau_sufficiency,
            config.fidelity_tau_layer,
        )
        for ax, mode, threshold in zip(axes, MODES, thresholds, strict=True):
            for index, cid in enumerate(ids):
                values = plot.loc[plot.community_id.eq(cid) & plot["mode"].eq(mode), "kl_nats"]
                if not len(values):
                    continue
                lo, mid, hi = np.quantile(values, [0.25, 0.5, 0.75])
                ax.plot([lo, hi], [index, index], color="C0")
                ax.plot(mid, index, "o", color="C0")
            ax.axvline(threshold, color="C1", linestyle="--")
            ax.set_title(mode.replace("_", " "))
            ax.set_xscale("symlog", linthresh=0.01)
            ax.set_yticks(range(len(ids)), [cid[:10] for cid in ids])
            ax.set_xlabel("KL(clean || intervened), nats")
        fig.suptitle("Full-member-span fidelity: medians and interquartile ranges")
        fig.tight_layout()
        target = store.root / prefix / "figures/kl.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=160)
        plt.close(fig)
        paths.append(target)
        lines += [
            "![Full-span KL medians and quartiles](figures/kl.png)",
            "",
            "Each row is a community; columns show the three interventions. "
            "Points are full-span medians across eligible prompts and bars are interquartile "
            "ranges; dashed lines show pass thresholds. The horizontal axis uses a symmetric "
            "log scale with a linear region near zero. Full-span summaries use one observation "
            "per eligible prompt and may differ from any-subspan pass coverage in the table. "
            "These are conditional fidelity diagnostics, not emotion accuracy or transfer gains.",
            "",
        ]
    lines += [
        "Sources: the pinned Goodfire `eval/subspan.py`, `eval/span_local.py`, and `graph/hubs.py` "
        "reference; this run's hubs.json, prompt_metrics.parquet, "
        "span_metrics.parquet, summary.csv, "
        "and plot_data/kl.csv. The figure consumes the standalone plot CSV.",
        "",
    ]
    paths.append(store._write(f"{prefix}/report.md", lambda p: p.write_text("\n".join(lines))))
    return paths
