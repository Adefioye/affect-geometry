# EXP6 Apertus 8B Instruct activation scaling

Every neuron edit lowered both validation accuracies. On held-out test, the selected 1.25× gain reduced strict accuracy by 4.0 percentage points (pp). Membership top-1 rose by 1.0 pp, with a confidence interval that included zero.

## Run and verification

`exp6-apertus-8b-activation-scaling` completed on December 2, 2026 using `swiss-ai/Apertus-8B-Instruct-2509` on single-label GoEmotions with seed 42. Validation and test each used 200 distinct comments, balanced at 100 strictly correct and 100 strictly incorrect baseline responses. Five validation candidates and two test candidates changed baseline stratum on replay and were replaced. The saved predictions and 28 finite label-path scores per prediction reproduced all seven validation conditions and both test arms. The mask and gain-grid checksums matched, and the selection rule reproduced the saved gain.

The neuron mask takes the union of the top five MLP channels per layer and prompt by absolute activation times gradient across 1,206 strict-correct training prompts. It covers 3,739 of 688,128 channels (0.54%) across 32 layers. The edit scales post-xIELU activations at the final prompt token, with head gain fixed at 1.00×. **Strict accuracy** counts correct labels from free generation. **Membership top-1** counts gold labels ranked first by summed log probability across the 28 canonical label-plus-stop paths.

## Validation gain sweep

![Two panels showing strict accuracy, membership top-1, and valid-label rate across seven Apertus neuron gains.](plots/validation-neuron-gain.png)

The top panel shows both accuracies and the bottom panel shows the rate of valid labels in free generation. Vertical markers identify baseline and the selected gain. Both accuracies peaked at 50.0% at baseline.

- At **0.50×**, strict accuracy fell to 36.5% and membership top-1 to 37.5%. At **0.75×**, strict accuracy fell to 42.5%, and all 17 strict regressions produced valid but incorrect labels.
- Above **1.00×**, all three metrics fell as gain increased. At **2.00×**, strict accuracy reached 35.0%, membership top-1 reached 43.0%, and valid-label rate fell from 99.5% to 75.5%.

The validation rule selected **1.25×**, which had the highest mean of the two accuracies among non-unit gains at 46.0%, versus 50.0% at baseline.

## Held-out test

Parentheses show changes from the paired test baseline in pp.

| Arm | Neuron gain | Validation strict | Validation membership | Test strict | Test membership |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 1.00× | 50.0% | 50.0% | 50.0% | 49.0% |
| Neurons only | 1.25× | 45.0% | 47.0% | 46.0% (−4.0) | 50.0% (+1.0) |

The edit repaired two strict errors and introduced ten, seven of which were invalid responses. Valid-label rate fell from 99.5% to 96.0%. Membership had five repairs and three regressions. Pointwise 95% paired bootstrap intervals were [−7.5, −1.0] pp for strict accuracy and [−1.5, +4.0] pp for membership. The bootstrap used 50,000 resamples within baseline strict-outcome strata with seed 42. These effects apply to this mask and the balanced test panel, whose 50% strict baseline was set by sampling.

## Sources

- [Run manifest](../../outputs/exp6/exp6-apertus-8b-activation-scaling/manifest.json) · [Completion status](../../outputs/exp6/exp6-apertus-8b-activation-scaling/status.json) · [Run log](../../logs/apertus-8b__exp6-apertus-8b-activation-scaling/run.log) · [Experiment protocol](../../experiments/exp6-activation-scaling.md#apertus-8b-instruct)
- [Neuron attributions](../../outputs/exp6/exp6-apertus-8b-activation-scaling/discovery/neuron_attribution.parquet) · [Mask](../../outputs/exp6/exp6-apertus-8b-activation-scaling/discovery/masks.json) · [Validation gain grid](../../outputs/exp6/exp6-apertus-8b-activation-scaling/validation/gain_grid.csv) · [Plot-ready CSV](../../outputs/exp6/exp6-apertus-8b-activation-scaling/analysis-report/plot-data/validation-neuron-gain.csv) · [Selected gain](../../outputs/exp6/exp6-apertus-8b-activation-scaling/selected_gains.json) · [Arm metrics](../../outputs/exp6/exp6-apertus-8b-activation-scaling/metrics.csv)
- [Validation predictions](../../outputs/exp6/exp6-apertus-8b-activation-scaling/validation/predictions.parquet) · [Validation path scores](../../outputs/exp6/exp6-apertus-8b-activation-scaling/validation/path_scores.parquet) · [Test predictions](../../outputs/exp6/exp6-apertus-8b-activation-scaling/test/predictions.parquet) · [Test path scores](../../outputs/exp6/exp6-apertus-8b-activation-scaling/test/path_scores.parquet)
