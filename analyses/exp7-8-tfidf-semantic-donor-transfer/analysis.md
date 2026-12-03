# Donor activation transfer in Experiments 7 and 8

On held-out test, **Apertus improved on both metrics with both retrievers, OLMo improved on both with semantic retrieval, and Gemma declined on both with either retriever.** OLMo’s TF-IDF transfer improved strict accuracy by 5.5 percentage points and reduced membership top-1 by 2.0 points.

## EXP7 donor retrieval

TF-IDF and MiniLM semantic retrieval each picked one donor from the model’s strictly correct GoEmotions training comments with the recipient’s gold emotion. Both excluded near-duplicates. The donor banks held 8,226 comments for Apertus, 9,512 for OLMo, and 3,199 for Gemma. The two methods picked the same donor for 17–20 of 200 validation comments and 15–30 of 200 test comments per model. Both missed the same OLMo validation comment. [Experiment protocol](../experiments/exp7-exp8-donor-transfer.md)

## EXP8 validation and held-out test

**Strict accuracy** counts correct freely generated labels. **Membership top-1** counts cases where the gold label has the highest score among 28 label-plus-stop paths. Each model used 200 validation and 200 test comments, with 100 strict baseline successes in each split by design.

EXP8 edited MLP activations at the final prompt token using the EXP6 masks for Apertus and Gemma and the EXP5 fidelity mask for OLMo. At α = 1.00 the donor value replaces the recipient value. At α = 0.50 the edit moves halfway toward the donor, and α > 1.00 extrapolates beyond it. Each retriever’s α maximized the mean of both validation accuracies over seven nonzero strengths from 0.50 to 2.00. The selected strengths were frozen before test. Donors had to pass strict revalidation with the recipient’s label order. Abstentions retained the baseline result and stayed in the denominator.

| Model | Retriever | Selected α | Val. strict | Val. membership | Test strict | Test membership | Test edits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apertus 8B Instruct | Baseline | 0.00 | 50.0% | 50.0% | 50.0% | 49.0% | — |
| | TF-IDF | **1.50** | 61.5% (+11.5) | 62.5% (+12.5) | 60.5% (+10.5) | 63.0% (+14.0) | 164/200 |
| | Semantic | **1.75** | 61.0% (+11.0) | 64.0% (+14.0) | 61.0% (+11.0) | 62.0% (+13.0) | 161/200 |
| OLMo 2 7B Instruct | Baseline | 0.00 | 50.0% | 41.0% | 50.0% | 42.5% | — |
| | TF-IDF | **1.50** | 56.0% (+6.0) | 46.0% (+5.0) | 55.5% (+5.5) | 40.5% (−2.0) | 154/200 |
| | Semantic | **1.50** | 54.5% (+4.5) | 42.5% (+1.5) | 58.5% (+8.5) | 48.0% (+5.5) | 163/200 |
| Gemma 2 9B | Baseline | 0.00 | 50.0% | 53.0% | 50.0% | 59.5% | — |
| | TF-IDF | **0.50** | 46.5% (−3.5) | 56.5% (+3.5) | 45.5% (−4.5) | 58.0% (−1.5) | 128/200 |
| | Semantic | **0.50** | 48.0% (−2.0) | 55.5% (+2.5) | 47.0% (−3.0) | 59.0% (−0.5) | 136/200 |

Parentheses show percentage-point changes from the model’s baseline on the same split.

![Validation accuracy changes across intervention strengths for both retrievers and all three models](../outputs/exp8/analysis-report/plots/validation-strength-sweep.png)

The sweep shows changes from the unedited baseline at each α. Outlined markers show the frozen strengths. [Plot-ready CSV](../outputs/exp8/analysis-report/plots/validation-strength-sweep.csv)

- **Apertus** stayed above baseline on both validation metrics from α = 0.75 through 1.75. TF-IDF peaked at 1.50 on both. Semantic membership peaked at 1.75 and offset a 0.5-point strict drop from 1.50. Both methods fell sharply at 2.00.
- **OLMo** had smaller gains. TF-IDF led semantic on both validation metrics at α = 1.50 and had its best membership score there. Semantic membership peaked at 1.00, while strict accuracy and the joint mean peaked at 1.50. TF-IDF strict accuracy fell below baseline at 2.00.
- **Gemma** lost strict accuracy at every tested strength. Both methods peaked on membership at 0.50, the smallest strength tested. At that setting TF-IDF tied the unedited mean of 51.50%, and semantic exceeded it by 0.25 points. The membership gains disappeared on test.

In a post hoc check across all 12 held-out comparisons with baseline, two-sided exact McNemar tests with Holm correction supported all four Apertus gains (adjusted p ≤ 0.0085) and OLMo’s semantic strict gain (p = 0.027). OLMo’s semantic membership gain was less certain (p = 0.260). These are within-model comparisons on balanced, gold-label-guided cohorts. Cross-model test cohorts shared only 4–14 comments per pair.

## Sources

- EXP7 donor tables and manifests. [Apertus](../outputs/exp7/apertus/) · [OLMo](../outputs/exp7/olmo2/) · [Gemma](../outputs/exp7/gemma2/)
- Apertus EXP8. [Manifest](../outputs/exp8/apertus/manifest.json) · [Validation grid](../outputs/exp8/apertus/validation/gain_grid.csv) · [Frozen strengths](../outputs/exp8/apertus/selected_gains.json) · [Metrics](../outputs/exp8/apertus/metrics.csv)
- OLMo EXP8. [Manifest](../outputs/exp8/olmo2/manifest.json) · [Validation grid](../outputs/exp8/olmo2/validation/gain_grid.csv) · [Frozen strengths](../outputs/exp8/olmo2/selected_gains.json) · [Metrics](../outputs/exp8/olmo2/metrics.csv)
- Gemma EXP8. [Manifest](../outputs/exp8/gemma2/manifest.json) · [Validation grid](../outputs/exp8/gemma2/validation/gain_grid.csv) · [Frozen strengths](../outputs/exp8/gemma2/selected_gains.json) · [Metrics](../outputs/exp8/gemma2/metrics.csv)
