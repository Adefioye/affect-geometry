# EXP5 OLMo-2 neuron transfer replay results

The training top-five union reached its highest mean accuracy on both metrics at α = 1.5. The extension tested α = 2.5, 3.0, 3.5, and 4.0. Mean strict accuracy fell below the unedited baseline at all four strengths, while mean membership top-1 fell below baseline from α = 3.0 onward.

The original December 1, 2026 run saved 11,400 predictions across 57 conditions. The top-five extension processed its final comment at 23:47:50 UTC and saved 5,600 predictions across all 28 planned transfer conditions. Every condition used the same 200 GoEmotions comments. The 122-neuron community union and the 6,017-neuron training top-five union used the same seven archived donor policies. Each policy retained baseline outputs for comments without a donor. Donor coverage ranged from 5% to 64% across policies.

## Accuracy by intervention

Strict accuracy counts correct generated labels, including invalid responses in the denominator. Membership top-1 accuracy counts cases where the gold label ranks first by total log probability across 28 canonical label-plus-stop paths. Transfer rows show the unweighted mean across the seven donor policies. Values in parentheses are percentage-point changes from the unedited baseline.

| Intervention | Strength α | Strict accuracy | Membership top-1 |
| --- | ---: | ---: | ---: |
| Unedited baseline | — | 50.0% | 41.5% |
| Community union transfer | 0.5 | 50.6% (+0.6) | 42.2% (+0.7) |
| Community union transfer | 1.0 | 50.6% (+0.6) | 42.3% (+0.8) |
| Community union transfer | 1.5 | 51.1% (+1.1) | 41.3% (−0.2) |
| Community union transfer | 2.0 | 50.2% (+0.2) | 41.0% (−0.5) |
| Training top-five union transfer | 0.5 | 50.6% (+0.6) | 42.6% (+1.1) |
| Training top-five union transfer | 1.0 | 53.4% (+3.4) | 44.1% (+2.6) |
| Training top-five union transfer | 1.5 | 53.8% (+3.8) | 44.8% (+3.3) |
| Training top-five union transfer | 2.0 | 52.2% (+2.2) | 43.6% (+2.1) |
| Training top-five union transfer | 2.5 | 46.2% (−3.8) | 42.1% (+0.6) |
| Training top-five union transfer | 3.0 | 43.4% (−6.6) | 38.2% (−3.3) |
| Training top-five union transfer | 3.5 | 42.6% (−7.4) | 37.8% (−3.7) |
| Training top-five union transfer | 4.0 | 42.3% (−7.7) | 36.9% (−4.6) |
| Training top-five union mask only | — | 10.5% (−39.5) | 28.5% (−13.0) |

- **Community union.** Strict accuracy improved slightly on average at every strength. Membership top-1 improved at α = 0.5 and 1.0, then fell below baseline at higher strengths. The best individual policy reached 53.5% strict and 43.5% membership top-1 at α = 1.5.
- **Training top-five union.** At α = 1.5, the larger union beat the community union for six of seven matched policies on strict accuracy and all seven on membership top-1. Individual policy peaks were 56.0% strict and 49.0% membership top-1. Keeping the recipients’ own values inside the union and zeroing the other neurons at the final prompt position sharply reduced both metrics.

## What changed at higher strengths

From α = 2.0 to 2.5, strict accuracy dropped for all seven matched policies and membership top-1 dropped for six, with one tie. The respective mean changes were −6.0 and −1.6 percentage points. At α = 2.5, four policies still exceeded baseline on membership top-1. At α = 4.0, both metrics were below baseline for every policy.

Valid generated labels fell from 99.5% at baseline to 93.1% at α = 2.5 and 88.4% at α = 4.0. At α = 4.0, 149 policy–comment outcomes that were strictly correct at baseline became errors. Of those, 75 became invalid outputs and 74 became incorrect canonical labels. The drop in membership top-1 shows that the model also ranked the gold label first less often when scored over canonical paths.

In a paired bootstrap over comments, the mean change from α = 2.0 to 2.5 had pointwise 95% intervals of [−8.1, −4.0] percentage points for strict accuracy and [−3.1, −0.1] for membership top-1. The intervals for the smaller difference from α = 1.0 to 1.5 included zero on both metrics. The bootstrap used 20,000 resamples with seed 42 and kept all seven policy outcomes together for each sampled comment. These intervals describe uncertainty from resampling the observed comments with fixed policies. The two runs used different batching schedules, and the sweep reused previously inspected comments and gold-guided donors, so the observed peak remains exploratory.

## Sources and checks

Both manifests identify the same `allenai/OLMo-2-1124-7B-Instruct` revision, frozen inputs, and neuron sets. The prediction ledgers reproduced both accuracy columns, with all 28 finite canonical path scores per prediction. Gold labels, prompt hashes, and donor assignments matched across runs. The two unedited replay checks in each run matched generation and membership exactly, with zero path-score drift.

- Original sweep. [Manifest](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/manifest.json) · [Completion status](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/status.json) · [Combined metrics](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/metrics.csv) · [Community ledger](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/community/records.sqlite) · [Top-five ledger](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/top5/records.sqlite) · [Baseline checks](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/baseline_checks.json)
- Top-five extension. [Run log](../../logs/olmo-2__top5-strength-extension/run.log) · [Manifest](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/top5-strength-extension/manifest.json) · [Completion status](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/top5-strength-extension/status.json) · [Metrics](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/top5-strength-extension/metrics.csv) · [Prediction ledger](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/top5-strength-extension/top5/records.sqlite) · [Path scores](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/top5-strength-extension/top5/path_scores.parquet) · [Baseline predictions](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/top5-strength-extension/baseline_predictions.parquet) · [Baseline checks](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/top5-strength-extension/baseline_checks.json)
