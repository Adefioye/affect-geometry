# EXP5 OLMo-2 neuron transfer replay results

Both experiments finished on December 1, 2026. The run recorded all 11,400 predictions across 57 conditions, each with the same 200 GoEmotions comments. The 122-neuron community union and the 6,017-neuron training top-five union used the same seven archived donor policies. Each policy retained baseline outputs for comments without a donor. Donor coverage ranged from 5% to 64% across policies.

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
| Training top-five union mask only | — | 10.5% (−39.5) | 28.5% (−13.0) |

- **Community union.** Strict accuracy improved slightly on average at every strength. Membership top-1 improved at α = 0.5 and 1.0, then fell below baseline at higher strengths. The best individual policy reached 53.5% strict and 43.5% membership top-1 at α = 1.5.
- **Training top-five union.** Both metrics peaked on average at α = 1.5. At that strength, the larger union beat the community union for six of seven matched policies on strict accuracy and all seven on membership top-1. Individual policy peaks were 56.0% strict and 49.0% membership top-1. Keeping the recipients’ own values inside the union and zeroing the other neurons at the final prompt position sharply reduced both metrics.

The larger union gave the strongest gains on this cohort. The sweep reused previously inspected comments and gold-guided donor choices, so the observed peaks are exploratory and generalization remains untested.

## Sources and checks

The manifest identifies `allenai/OLMo-2-1124-7B-Instruct` and run `exp5-olmo2-v3-union-replays`. Both saved accuracy columns reproduced from the prediction ledgers. All conditions had the same 200 labeled comments, and donor assignments matched across experiments for each policy and strength. Both unedited replay checks matched generation and membership exactly, with zero path-score drift. [Manifest](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/manifest.json) · [Completion status](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/status.json) · [Combined metrics](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/metrics.csv) · [Community ledger](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/community/records.sqlite) · [Top-five ledger](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/top5/records.sqlite) · [Baseline checks](../../outputs/neuron-replays/exp5-olmo2-v3-union-replays/baseline_checks.json)
