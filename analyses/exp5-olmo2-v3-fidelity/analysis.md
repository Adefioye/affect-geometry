# EXP5 OLMo-2 v3: neuron-community fidelity and transfer

**Seven of 100 tested communities passed fidelity on a small subset of training prompts; held-out fidelity remained sparse, and the primary donor transfer improved neither accuracy metric.** Results come from `olmo-2/exp5-olmo2-v3-fidelity`.

## Run and data

Model: `allenai/OLMo-2-1124-7B-Instruct`; dataset: GoEmotions; run: `exp5-olmo2-v3-fidelity`; seed: 42. Discovery used 1,210 strictly correct training comments across 27 labels. The disjoint training-selection panel contained 210 strictly correct comments, ten for each of 21 labels. “Training” below refers to community selection, not additional model training. Attribution targeted the clean next token, retaining five neurons per layer per prompt.

The held-out panel contains 200 comments across 24 labels, deliberately sampled as 100 correct and 100 incorrect baselines. It reuses the exact `exp5-olmo2-v2` test IDs and was previously inspected, so all test findings are exploratory. Frozen communities were not revised using test fidelity. The discovery, selection, and test sample-ID sets are disjoint.

## Selected communities

Community sizes exclude hubs. The seven groups contain 126 memberships across 122 distinct neurons. Discovery support counts comments with at least two community members in the attribution set; fidelity eligibility requires only one. The 187 hubs occur in strictly more than 20% of discovery prompts' attribution sets and remain active in every fidelity condition.

| Community | Neurons | Discovery support | Training-certified label / label panel |
| --- | --- | --- | --- |
| `67f4d9e0b7b3` (primary) | 23 | 152 | desire 6/10 |
| `b91548bcf92a` | 13 | 139 | confusion 5/10 |
| `baf7550ac01e` | 24 | 75 | fear 3/10 |
| `3f7d67cd4a6a` | 16 | 131 | curiosity 2/10 |
| `f5dd7b7747d3` | 17 | 201 | excitement 2/10 |
| `facb5a7373da` | 4 | 60 | fear 3/10 |
| `1442e7200c17` | 29 | 183 | amusement 1/10 |

Each group certified on one training label, also its strongest discovery label: all 50 discovery comments of that label supported the group. Support is not label-exclusive; the primary group also supported 17 optimism and 16 curiosity comments. Greedy selection required only one passing training prompt per candidate and stopped at seven groups despite a budget of 20.

## What the three KL fidelity tests measure

All three tests use `D_KL(clean || intervened)` over the **full next-token vocabulary**, in nats; the clean self-comparison has KL = 0. Ablation zeros native MLP activations before the down projection, at the final prompt position only. C denotes community neurons in the tested member layers. Other layers, gaps, attention, and residual paths remain active.

| Test | Intervention within the tested member layers | Passing KL | Interpretation |
| --- | --- | --- | --- |
| Community necessity | Zero C; leave other neurons and hubs active. | ≥ 0.7 | Removing C substantially changes the clean distribution. |
| Community sufficiency | Keep C + hubs; zero all other MLP neurons there. | ≤ 0.2 | C + hubs preserve the clean distribution despite removing the other neurons. |
| Layer necessity | Keep only hubs; zero all non-hub MLP neurons there, including C. | ≥ 0.7 | Hubs alone cannot preserve the distribution; the non-hub computation in these layers matters. |

Training and test use identical thresholds. A community–prompt pair passes only if **all three gates hold on the same span**, with whole-community removal KL also ≥ 0.7. Every contiguous slice of ordered member layers is tested, so an “any-span” pass can occur despite full-span failure. Sufficiency is conditional on the intact rest of the network. These thresholds measure distribution fidelity, not statistical significance or emotion accuracy.

## Training and held-out fidelity

The following coverage counts refer to the seven frozen communities. A comment can qualify for multiple communities; distinct-prompt counts remove that overlap. Ineligible prompts remain in the panel denominator.

| Panel | Eligible community–prompt pairs | Passing pairs: any / full span | Distinct prompts: any-span pass | Distinct prompts: full-span pass |
| --- | ---: | ---: | ---: | ---: |
| Training selection | 341 | 22 / 5 | 20/210 (9.5%) | 3/210 (1.4%) |
| Held-out test | 310 | 13 / 6 | 11/200 (5.5%) | 5/200 (2.5%) |

Medians and IQRs below use **one full-span observation per eligible prompt**, including failures. Pass counts require all gates within that community.

### Training selection

| Community | Eligible | Passes: any / full | Remove C median [IQR] | Keep C + hubs median | Keep hubs median |
| --- | --- | --- | --- | --- | --- |
| `67f4d9e0b7b3` | 62 | 6 / 0 | 0.006845 [0.001394, 0.1855] | 10.78 | 10.63 |
| `b91548bcf92a` | 48 | 5 / 0 | 0.01811 [0.002833, 0.5891] | 7.969 | 7.869 |
| `baf7550ac01e` | 22 | 3 / 2 | 0.3023 [0.002436, 2.485] | 7.652 | 9.921 |
| `3f7d67cd4a6a` | 58 | 2 / 0 | 0.004279 [0.0005167, 0.3724] | 7.715 | 7.18 |
| `f5dd7b7747d3` | 70 | 2 / 0 | 0.01835 [0.001909, 0.1943] | 7.481 | 7.919 |
| `facb5a7373da` | 11 | 3 / 3 | 1.516 [0.8319, 1.943] | 0.573 | 14.69 |
| `1442e7200c17` | 70 | 1 / 0 | 0.06709 [0.007295, 0.2056] | 8.786 | 9.629 |

Only the four-neuron fear group meets the median removal gate (1.516 nats); its sufficiency median still fails (0.573 > 0.2), as do all six others. The two fear groups supply all five full-span passes, covering three comments. Overlapping fear certifications explain the 22 any-span passing pairs versus 20 distinct prompts.

![Training full-span fidelity KL medians and interquartile ranges](../../olmo-2/exp5-olmo2-v3-fidelity/selection/fidelity/figures/kl.png)

Panels show removal, keeping C + hubs, and keeping only hubs on symmetric log KL axes; points are medians, bars are IQRs, and dashed lines are gates. The small fear group's removal effect stands out. The primary group's 0.006845 removal and 10.78 sufficiency medians emphasize that its six desire passes are prompt- and span-dependent.

### Held-out test

| Community | Eligible | Passes: any / full | Remove C median [IQR] | Keep C + hubs median | Keep hubs median |
| --- | --- | --- | --- | --- | --- |
| `67f4d9e0b7b3` | 56 | 1 / 0 | 0.004972 [0.001372, 0.03592] | 11.37 | 9.99 |
| `b91548bcf92a` | 44 | 1 / 0 | 0.01478 [0.002124, 0.1126] | 7.013 | 7.584 |
| `baf7550ac01e` | 30 | 2 / 1 | 0.01179 [0.002641, 0.3987] | 8.821 | 10.11 |
| `3f7d67cd4a6a` | 56 | 3 / 1 | 0.02654 [0.002233, 0.3366] | 6.356 | 7.539 |
| `f5dd7b7747d3` | 55 | 0 / 0 | 0.01356 [0.002335, 0.6863] | 7.244 | 7.239 |
| `facb5a7373da` | 14 | 4 / 4 | 0.4411 [0.03233, 1.457] | 2.656 | 8.576 |
| `1442e7200c17` | 55 | 2 / 0 | 0.1767 [0.04107, 1.053] | 8.752 | 9.351 |

On test, all seven fail the median necessity and sufficiency gates but pass median layer necessity. The small fear group supplies four full-span passes, yet its removal median falls to 0.4411 and its sufficiency median rises to 2.656. The panels differ in correctness and label composition, so this is not a controlled estimate of fidelity degradation.

The primary group has one any-span desire pass and no full-span passes. The confusion group's only test pass is on disgust; the excitement group has none. Of 11 distinct passing comments, three were initially misclassified: fidelity can preserve wrong predictions. All seven test fear comments were already correct under both accuracy metrics.

![Test full-span fidelity KL medians and interquartile ranges](../../olmo-2/exp5-olmo2-v3-fidelity/test/fidelity/figures/kl.png)

Encoding matches the training figure, but row order differs. The small fear group's removal IQR (0.03233–1.457) crosses the gate. High keep-hubs and keep-C-plus-hubs KL indicate that non-hub layer computation matters, while the selected communities usually do not suffice to preserve it.

Individual necessity / sufficiency / layer-necessity gates pass in **68 / 12 / 329 of 341** eligible full-span training pairs and **59 / 11 / 305 of 310** test pairs. Sufficiency is the rarest gate; the gates need not pass together. Training coverage is descriptive because that panel also selected the groups.

## Donor transfer and accuracy

Transfer mixes recipient and donor activations at α = 0.25, separately from zero-ablation fidelity. Strict accuracy requires a valid generated gold label. Membership top-1 ranks all 28 canonical label-plus-stop paths by total log probability. Both include all 200 comments; abstentions retain baseline outputs.

| Condition (α = 0.25) | Donor coverage | Strict generated accuracy | 28-label membership top-1 | Strict repairs / damage |
| --- | --- | --- | --- | --- |
| Unedited | — | 100/200 (50.0%) | 83/200 (41.5%) | — |
| `67f4d9e0b7b3` | 128/200 | 100/200 (50.0%) | 83/200 (41.5%) | 0 / 0 |
| `b91548bcf92a` | 94/200 | 99/200 (49.5%) | 83/200 (41.5%) | 0 / 1 |
| `baf7550ac01e` | 38/200 | 100/200 (50.0%) | 83/200 (41.5%) | 0 / 0 |
| `3f7d67cd4a6a` | 110/200 | 100/200 (50.0%) | 83/200 (41.5%) | 0 / 0 |
| `f5dd7b7747d3` | 106/200 | 101/200 (50.5%) | 84/200 (42.0%) | 1 / 0 |
| `facb5a7373da` | 10/200 | 100/200 (50.0%) | 83/200 (41.5%) | 0 / 0 |
| `1442e7200c17` | 105/200 | 100/200 (50.0%) | 83/200 (41.5%) | 0 / 0 |

Five groups leave both accuracies unchanged. Confusion damages one strict prediction; excitement repairs one admiration prediction, gaining 0.5 percentage points on both metrics (descriptive 95% paired-bootstrap intervals: 0 to +1.5 points). Its wrong-label control also gains 0.5 points overall on both metrics, so donor-label specificity is unproven.

The primary edit changes no accuracy outcomes among its 128 covered comments; its mean gold-versus-rival margin shifts by +0.00521 nats. Its strict advantage over unclustered controls is +1.5 points (Bonferroni-adjusted 98.33% interval: −1.0 to +4.5), providing no clear improvement. Zero-width intervals against baseline reflect no observed paired changes, not a proven zero population effect.

## Interpretation and next steps

The evidence supports narrow fidelity, especially for fear, without reliable transfer gains. Selection on correct comments may favor preserving successful computations rather than repairing errors.

For follow-up work:

- Select or rank edits on separate calibration data using the gold-versus-rival label-path margin and actual repairs versus damage. Retain KL as a diagnostic of preservation.
- Compare α = 0.5 and 2.0 with fixed communities, donors/activations, controls, baselines, and test IDs. This archive has no strength-sweep results, so the earlier partial-replay note cannot be assessed. Fidelity is independent of donor strength. Configuration enforces α = 0.25; a sweep needs a separate validated replay path with distinct predictions/checkpoints.
- Use label-blind donor retrieval, multiple donor/control draws, and a fresh representative cohort. Gold-guided donors, reused test comments, and the forced 100-correct/100-incorrect split limit deployment claims. Controls also need norm matching: for the primary group's generation edits, averaging the saved per-layer mean norms gives 0.371 for the community, 0.0318 for random, and 0.600 for unclustered neurons.

## Label distribution retained from the community analysis

Each community cell is discovery support / training-selection eligibility, not fidelity passes. Panel sizes supply the label denominators; comments may contribute to several groups. Column IDs are shortened to eight characters.

| Gold label | Discovery panel | Selection panel | `67f4d9e0` | `b91548bc` | `baf7550a` | `3f7d67cd` | `f5dd7b77` | `facb5a73` | `1442e720` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| admiration | 50 | 10 | 11 / 6 | 0 / 0 | 0 / 0 | 0 / 2 | 18 / 10 | 0 / 0 | 5 / 7 |
| amusement | 50 | 10 | 0 / 0 | 4 / 6 | 0 / 0 | 1 / 0 | 5 / 2 | 0 / 0 | 50 / 10 |
| anger | 50 | 10 | 2 / 0 | 1 / 0 | 1 / 2 | 1 / 0 | 2 / 1 | 1 / 1 | 0 / 0 |
| annoyance | 50 | 10 | 0 / 2 | 3 / 1 | 0 / 0 | 2 / 0 | 0 / 1 | 0 / 0 | 5 / 3 |
| approval | 50 | 10 | 8 / 1 | 0 / 1 | 0 / 0 | 1 / 1 | 14 / 4 | 0 / 0 | 6 / 6 |
| caring | 7 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 6 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| confusion | 50 | 10 | 2 / 4 | 50 / 10 | 1 / 0 | 24 / 10 | 0 / 0 | 1 / 0 | 7 / 3 |
| curiosity | 50 | 10 | 16 / 6 | 26 / 8 | 0 / 0 | 50 / 10 | 1 / 6 | 0 / 0 | 6 / 6 |
| desire | 50 | 10 | 50 / 10 | 1 / 2 | 0 / 3 | 4 / 1 | 17 / 6 | 0 / 0 | 4 / 1 |
| disappointment | 50 | 10 | 3 / 3 | 1 / 1 | 1 / 0 | 1 / 0 | 0 / 1 | 1 / 0 | 0 / 1 |
| disapproval | 50 | 10 | 0 / 1 | 10 / 2 | 0 / 0 | 5 / 1 | 0 / 0 | 0 / 0 | 8 / 2 |
| disgust | 50 | 10 | 0 / 1 | 2 / 0 | 1 / 1 | 0 / 3 | 0 / 2 | 1 / 0 | 5 / 2 |
| embarrassment | 47 | 0 | 0 / 0 | 3 / 0 | 2 / 0 | 0 / 0 | 1 / 0 | 0 / 0 | 14 / 0 |
| excitement | 50 | 10 | 5 / 3 | 1 / 0 | 1 / 0 | 4 / 0 | 50 / 10 | 0 / 0 | 12 / 5 |
| fear | 50 | 10 | 1 / 4 | 0 / 1 | 50 / 10 | 8 / 8 | 0 / 1 | 50 / 10 | 1 / 1 |
| gratitude | 50 | 10 | 0 / 0 | 1 / 2 | 0 / 0 | 6 / 7 | 1 / 2 | 0 / 0 | 0 / 2 |
| grief | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| joy | 50 | 10 | 5 / 4 | 0 / 0 | 0 / 0 | 0 / 2 | 31 / 6 | 0 / 0 | 6 / 3 |
| love | 50 | 10 | 10 / 5 | 0 / 0 | 0 / 0 | 0 / 1 | 13 / 5 | 0 / 0 | 0 / 2 |
| nervousness | 16 | 0 | 0 / 0 | 0 / 0 | 11 / 0 | 0 / 0 | 1 / 0 | 4 / 0 | 0 / 0 |
| neutral | 50 | 10 | 10 / 4 | 13 / 6 | 0 / 2 | 10 / 5 | 8 / 4 | 0 / 0 | 6 / 5 |
| optimism | 50 | 10 | 17 / 6 | 0 / 0 | 3 / 3 | 2 / 1 | 26 / 6 | 0 / 0 | 0 / 0 |
| pride | 28 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| realization | 29 | 0 | 1 / 0 | 8 / 0 | 1 / 0 | 0 / 0 | 1 / 0 | 0 / 0 | 3 / 0 |
| relief | 33 | 0 | 5 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 | 0 / 0 | 9 / 0 |
| remorse | 50 | 10 | 0 / 0 | 3 / 6 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 3 / 0 |
| sadness | 50 | 10 | 5 / 0 | 1 / 0 | 1 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 0 / 1 |
| surprise | 50 | 10 | 1 / 2 | 11 / 2 | 2 / 1 | 6 / 6 | 10 / 3 | 1 / 0 | 33 / 10 |

Attribution support is broader than certification. Rare labels have limited selection coverage; grief has no discovery or selection examples. Full per-label fidelity and transfer results remain in the source tables.

## Saved sources and validation

All result links below resolve to the downloaded run, without relying on its original `outputs/` location. Checks found unique community–prompt keys, matching summary counts and raw full-span medians, finite full-span KLs, and agreement between saved span passes and the three thresholds plus the whole-community prerequisite. Transfer tables and counts match the saved predictions for all seven communities and four donor arms at α = 0.25. No model inference was rerun.

- Identity and selection: [manifest](../../olmo-2/exp5-olmo2-v3-fidelity/manifest.json), [frozen specification](../../olmo-2/exp5-olmo2-v3-fidelity/frozen.json), [shortlist](../../olmo-2/exp5-olmo2-v3-fidelity/shortlist.json), [discovery comments](../../olmo-2/exp5-olmo2-v3-fidelity/discovery.parquet), [training-selection comments](../../olmo-2/exp5-olmo2-v3-fidelity/selection.parquet), [discovery attributions](../../olmo-2/exp5-olmo2-v3-fidelity/attribution.parquet), and [hubs](../../olmo-2/exp5-olmo2-v3-fidelity/hubs.json).
- Training fidelity: [protocol](../../olmo-2/exp5-olmo2-v3-fidelity/selection/fidelity/protocol.json), [summary](../../olmo-2/exp5-olmo2-v3-fidelity/selection/fidelity/summary.csv), [prompt metrics](../../olmo-2/exp5-olmo2-v3-fidelity/selection/fidelity/prompt_metrics.parquet), [span metrics](../../olmo-2/exp5-olmo2-v3-fidelity/selection/fidelity/span_metrics.parquet), and [plot data](../../olmo-2/exp5-olmo2-v3-fidelity/selection/fidelity/plot_data/kl.csv).
- Test fidelity: [protocol](../../olmo-2/exp5-olmo2-v3-fidelity/test/fidelity/protocol.json), [summary](../../olmo-2/exp5-olmo2-v3-fidelity/test/fidelity/summary.csv), [prompt metrics](../../olmo-2/exp5-olmo2-v3-fidelity/test/fidelity/prompt_metrics.parquet), [span metrics](../../olmo-2/exp5-olmo2-v3-fidelity/test/fidelity/span_metrics.parquet), and [plot data](../../olmo-2/exp5-olmo2-v3-fidelity/test/fidelity/plot_data/kl.csv).
- Transfer: [test cohort](../../olmo-2/exp5-olmo2-v3-fidelity/test.parquet), [cohort reuse audit](../../olmo-2/exp5-olmo2-v3-fidelity/test_cohort_reuse.json), [metrics](../../olmo-2/exp5-olmo2-v3-fidelity/metrics.csv), [per-label metrics](../../olmo-2/exp5-olmo2-v3-fidelity/per_label_metrics.csv), [primary contrasts](../../olmo-2/exp5-olmo2-v3-fidelity/primary_contrasts.csv), [predictions](../../olmo-2/exp5-olmo2-v3-fidelity/predictions.parquet), [score diagnostics](../../olmo-2/exp5-olmo2-v3-fidelity/score_diagnostics.csv), and [edit norms](../../olmo-2/exp5-olmo2-v3-fidelity/edit_norm_summary.csv).
- Implementation: [fidelity gates and selection](../../src/affect_geometry/neurons/fidelity.py), [span evaluation](../../src/affect_geometry/evaluation/neuron_fidelity.py), [ablation masks](../../src/affect_geometry/interventions/neuron_ablation.py), and [transfer configuration](../../src/affect_geometry/experiments/neuron_transfer_config.py).
