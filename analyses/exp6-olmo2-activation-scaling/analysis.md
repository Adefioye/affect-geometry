# EXP6 OLMo-2 activation scaling

Neuron gain drove the largest accuracy changes on validation. On held-out test, the baseline had the highest strict accuracy, and the largest membership top-1 gain was one additional correct label with neurons alone. The validation-selected joint edit reduced strict accuracy from 50.0% to 48.5% and left membership top-1 at 42.5%.

## Run and verification

`exp6-olmo2-activation-scaling` completed on December 2, 2026 with exit code 0 and no errors in the run log. The outputs contain all 1,210 discovery prompts and 193,600 head attributions, all 49 validation conditions, and all four test arms. The saved outputs reproduce both metrics and contain 28 finite label-path scores per prediction. The gain-grid checksum and selection rule reproduce the saved gains. One candidate per split changed archived baseline stratum and was replaced as designed.

The run used `allenai/OLMo-2-1124-7B-Instruct` on single-label GoEmotions, with seed 42 and 200 distinct comments per split. Each panel was balanced at 100 strictly correct and 100 strictly incorrect baseline responses. **Strict accuracy** counts correct labels from free generation. **Membership top-1** counts gold labels ranked first by summed log probability across the 28 canonical label-plus-stop paths. Gains multiply the comment’s own activations at the final prompt token. The masks cover 743 of 1,024 attention heads (19–30 per layer) and 6,017 of 352,256 MLP channels across 32 layers.

## Validation gain sweep

![Heatmaps of strict accuracy and membership top-1 across all 49 validation gain pairs.](plots/validation-gain-grid.png)

Head gain varies along columns and neuron gain along rows. The panels use different color scales for percentage-point changes from baseline. The dashed outline marks the baseline and the solid outline marks the selected joint gains.

- **Heads alone.** Across 0.50×–2.00×, strict accuracy stayed at 49.0%–50.0% and membership top-1 at 40.0%–41.5%, against baselines of 50.0% and 41.0%. At 0.75×, strict accuracy tied baseline and membership rose by 0.5 percentage points (pp).
- **Neuron suppression.** At 0.50×, strict accuracy fell to 32.0%–35.5% across head gains while membership stayed at 39.5%–42.0% and valid-label rates stayed at 99.5%–100%. With heads unedited, all 37 strict regressions at 0.50× were valid but wrong labels. At 0.75× neurons and 1.25× heads, membership reached the grid maximum of 42.5% (+1.5 pp) while strict accuracy fell to 45.0% (−5.0 pp).
- **Neuron amplification.** At 1.25×–2.00×, both accuracies fell below baseline at every head gain. At 2.00× neurons with heads unedited, strict accuracy was 41.5%, membership was 38.5%, and valid-label rate fell from 99.5% to 93.5%. Strong amplification affected both free generation and canonical label ranking.

The selection rule maximized the mean of the two accuracies among pairs that edited both masks. It chose **0.50× heads and 1.25× neurons**, with a validation mean of 44.25% versus 45.50% for baseline. The unrestricted grid maximum was 45.75% at 0.75× heads alone. These grid peaks are descriptive and only the four prespecified arms below were evaluated on test.

## Held-out test

Test changes in parentheses are percentage points from the paired baseline.

| Arm | Head × neuron gain | Validation strict | Validation membership | Test strict | Test membership |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 1.00 × 1.00 | 50.0% | 41.0% | 50.0% | 42.5% |
| Heads only | 0.50 × 1.00 | 49.5% | 41.5% | 49.0% (−1.0) | 41.5% (−1.0) |
| Neurons only | 1.00 × 1.25 | 47.0% | 39.5% | 49.0% (−1.0) | 43.0% (+0.5) |
| Heads and neurons | 0.50 × 1.25 | 48.5% | 40.0% | 48.5% (−1.5) | 42.5% (0.0) |

The joint edit repaired two strict errors and introduced five, including two invalid responses. Membership had two repairs and two regressions. The test interaction, measured as the joint change minus the sum of the two single-edit changes, was +0.5 pp on each metric. Pointwise 95% paired bootstrap intervals included zero for every test change and both interactions. For the joint edit, the intervals were [−4.0, +1.0] pp strict and [−2.0, +2.0] pp membership. The bootstrap used 50,000 resamples within baseline strict-outcome strata, with seed 42.

The large neuron-gain effects describe the validation panel. The tuned interventions provided no clear held-out improvement on these balanced cohorts. The masks cover different fractions of their respective components, and post-attention RMSNorm could attenuate uniform head scaling. The comparison measures the sensitivity of these masks under this intervention.

## Sources

- [Run manifest](../../outputs/exp6/exp6-olmo2-activation-scaling/manifest.json) · [Completion status](../../outputs/exp6/exp6-olmo2-activation-scaling/status.json) · [Run log](../../logs/olmo-2__exp6-olmo2-activation-scaling/run.log) · [Experiment protocol](../../experiments/exp6-activation-scaling.md)
- [Discovery masks](../../outputs/exp6/exp6-olmo2-activation-scaling/discovery/masks.json) · [Head attributions](../../outputs/exp6/exp6-olmo2-activation-scaling/discovery/head_attribution.parquet) · [Validation gain grid](../../outputs/exp6/exp6-olmo2-activation-scaling/validation/gain_grid.csv) · [Plot-ready CSV](../../outputs/exp6/exp6-olmo2-activation-scaling/analysis-report/plot-data/validation-gain-grid.csv) · [Selected gains](../../outputs/exp6/exp6-olmo2-activation-scaling/selected_gains.json) · [Four-arm metrics](../../outputs/exp6/exp6-olmo2-activation-scaling/metrics.csv)
- [Validation predictions](../../outputs/exp6/exp6-olmo2-activation-scaling/validation/predictions.parquet) · [Validation path scores](../../outputs/exp6/exp6-olmo2-activation-scaling/validation/path_scores.parquet) · [Test predictions](../../outputs/exp6/exp6-olmo2-activation-scaling/test/predictions.parquet) · [Test path scores](../../outputs/exp6/exp6-olmo2-activation-scaling/test/path_scores.parquet)
