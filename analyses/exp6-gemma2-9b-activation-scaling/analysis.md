# EXP6 Gemma 2 9B activation scaling

Neuron gain drove the largest validation swings. On held-out test, the tuned joint edit reduced strict accuracy from 50.0% to 45.0% and membership top-1 from 59.5% to 53.5%. The heads-only edit changed each metric by at most one percentage point (pp).

## Run and verification

`exp6-gemma2-9b-activation-scaling` completed on December 2, 2026. The run used `google/gemma-2-9b` on single-label GoEmotions with seed 42. Validation and test each had 200 distinct comments, balanced at 100 strict-correct and 100 strict-incorrect baseline responses. Ten archived candidates per split changed baseline stratum and were replaced. The saved predictions reproduce all 49 validation conditions and four test arms, with 28 finite label-path scores per prediction. The gain-grid checksum and selection rule reproduce the saved gains.

**Strict accuracy** counts correct labels from free generation. **Membership top-1** counts gold labels ranked first by summed log probability across the 28 canonical label-plus-stop paths. Gains multiply the comment’s own activations at the final prompt token. The masks use the union of the top five heads and MLP channels per layer across 980 strict-correct training prompts. They cover 651 of 672 heads (96.9%, 14–16 per layer) and 3,822 of 602,112 MLP channels (0.63%) across 42 layers.

## Validation gain sweep

![Gemma 2 9B heatmaps of strict accuracy and membership top-1 for all 49 validation gain pairs.](plots/validation-gain-grid.png)

Columns vary head gain and rows vary neuron gain. Cell values are absolute accuracies, with a separate color scale for change from baseline in each panel. The dashed outline marks baseline and the solid outline marks the selected joint gains.

- **Heads alone.** Strict accuracy fell from 50.0% to 43.5%–49.5%, while membership rose from 53.0% to 55.0%–55.5% at every non-unit head gain.
- **Neuron suppression.** At 0.50×, strict accuracy fell to 35.0%–36.5% and membership to 40.0%–40.5% across head gains, while valid-label rates rose from 66.5% to 80.0%–83.5%. With heads unedited, 33 of the 38 strict regressions still produced valid labels.
- **Neuron amplification.** At 1.25×, membership rose slightly at every head gain as strict accuracy fell to 32.0%–40.0%. At 2.00× with heads unedited, strict accuracy fell to 25.5%, membership to 48.5%, and valid-label rate to 34.0%. Invalid responses accounted for 47 of 50 strict regressions in that condition.

The selection rule chose **1.50× heads and 0.75× neurons**, breaking a tie between joint edits on membership. Its validation mean of the two accuracies was 48.50%, versus 51.50% at baseline. The unrestricted grid maximum was 52.25%, shared by three heads-only settings. Those grid peaks are descriptive. Test used the four prespecified arms below.

## Held-out test

Parentheses show the change from the paired test baseline in pp.

| Arm | Head × neuron gain | Validation strict | Validation membership | Test strict | Test membership |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 1.00 × 1.00 | 50.0% | 53.0% | 50.0% | 59.5% |
| Heads only | 1.50 × 1.00 | 48.5% | 55.0% | 49.0% (−1.0) | 59.0% (−0.5) |
| Neurons only | 1.00 × 0.75 | 44.5% | 52.5% | 45.0% (−5.0) | 55.0% (−4.5) |
| Heads and neurons | 1.50 × 0.75 | 44.5% | 52.5% | 45.0% (−5.0) | 53.5% (−6.0) |

The joint edit repaired 6 strict errors and introduced 16, including 8 invalid responses. Membership had 3 repairs and 15 regressions. Pointwise 95% paired bootstrap intervals for strict and membership changes were [−9.5, −1.0] and [−10.0, −2.0] pp for the joint edit, and [−9.5, −0.5] and [−8.5, −1.0] pp for neurons alone. Heads-only intervals included zero. The joint change minus the sum of the single-edit changes was +1.0 pp strict and −1.0 pp membership, with both interaction intervals spanning zero. The bootstrap used 50,000 resamples within baseline strict-outcome strata, with seed 42.

Both models’ tuned joint edits failed to improve held-out accuracy. The Gemma and OLMo 2 test panels share only 12 of 200 comments, and their discovery masks cover different fractions of heads and channels. The effects describe the tested masks on each model’s balanced panel. [OLMo 2 analysis](../exp6-olmo2-activation-scaling/analysis.md)

## Sources

- [Run manifest](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/manifest.json) · [Completion status](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/status.json) · [Run log](../../logs/gemma2-9b__exp6-gemma2-9b-activation-scaling/run.log) · [Experiment protocol](../../experiments/exp6-activation-scaling.md)
- [Discovery cohort](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/discovery/cohort.parquet) · [Head attributions](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/discovery/head_attribution.parquet) · [Neuron attributions](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/discovery/neuron_attribution.parquet) · [Masks](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/discovery/masks.json) · [Architecture](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/discovery/architecture.json)
- [Validation gain grid](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/validation/gain_grid.csv) · [Plot-ready CSV](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/analysis-report/plot-data/validation-gain-grid.csv) · [Selected gains](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/selected_gains.json) · [Four-arm metrics](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/metrics.csv)
- [Validation predictions](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/validation/predictions.parquet) · [Validation path scores](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/validation/path_scores.parquet) · [Test cohort](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/test/cohort.parquet) · [Test predictions](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/test/predictions.parquet) · [Test path scores](../../outputs/exp6/exp6-gemma2-9b-activation-scaling/test/path_scores.parquet)
