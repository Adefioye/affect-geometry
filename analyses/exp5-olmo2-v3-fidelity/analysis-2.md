# Selected neuron communities in EXP5

OLMo-2-1124-7B-Instruct, `exp5-olmo2-v3-fidelity`, GoEmotions. Seven of 100 tested candidates were frozen for transfer. They covered 20 of 210 distinct training-selection prompts (9.5%). Five community–prompt pairs passed on the full span, all on fear examples. The held-out fidelity stage was still pending when this summary was prepared.

The discovery panel had 1,210 strictly correct training prompts. The disjoint selection panel had 210 strictly correct training prompts, ten for each of 21 labels. Both panels used next-token top-k attribution. Community sizes count non-hub neurons after hub removal. The seven communities contain 126 memberships across 122 distinct neurons.

## Selected communities and ablation KL

Rows follow the frozen selection order. The discovery count is the number of prompts with at least two community members in the prompt's top-k attribution set. For fidelity, one member is enough for eligibility. The counts in the label column give the number of eligible prompts that passed all fidelity gates on at least one span out of the ten training-selection prompts for that label. Each community certified on just one label.

| Community | Neurons | Discovery support | Certified label | Eligible | Full-span passes | Remove C median [IQR] | Keep C + hubs median | Keep hubs median |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `67f4d9e0b7b3` (primary) | 23 | 152 | desire 6/10 | 62 | 0 | 0.006845 [0.001394, 0.1855] | 10.78 | 10.63 |
| `b91548bcf92a` | 13 | 139 | confusion 5/10 | 48 | 0 | 0.01811 [0.002833, 0.5891] | 7.969 | 7.869 |
| `baf7550ac01e` | 24 | 75 | fear 3/10 | 22 | 2 | 0.3023 [0.002436, 2.485] | 7.652 | 9.921 |
| `3f7d67cd4a6a` | 16 | 131 | curiosity 2/10 | 58 | 0 | 0.004279 [0.0005167, 0.3724] | 7.715 | 7.18 |
| `f5dd7b7747d3` | 17 | 201 | excitement 2/10 | 70 | 0 | 0.01835 [0.001909, 0.1943] | 7.481 | 7.919 |
| `facb5a7373da` | 4 | 60 | fear 3/10 | 11 | 3 | 1.516 [0.8319, 1.943] | 0.573 | 14.69 |
| `1442e7200c17` | 29 | 183 | amusement 1/10 | 70 | 0 | 0.06709 [0.007295, 0.2056] | 8.786 | 9.629 |

KL is `D_KL(clean || intervened)` over the full next-token vocabulary, in nats. These are full-member-span summaries over eligible prompts at the final prompt position. A passing span needs removal KL ≥ 0.7, KL with the community and hubs kept ≤ 0.2, and KL with only hubs kept ≥ 0.7. The whole community must also pass the removal threshold for any smaller span to qualify.

![Training fidelity KL medians and interquartile ranges](../../../allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/selection/fidelity/figures/kl.png)

The figure shows each intervention on a symmetric log x-axis. Points are per-community medians, bars span the middle 50% of eligible prompts, and dashed lines mark the gates. Only the four-neuron fear community clears the removal gate at the median (1.516 nats, IQR 0.832–1.943). Its keep-community-plus-hubs median is 0.573, above the 0.2 gate, although three of ten fear prompts passed all three full-span tests. The 24-neuron fear community accounted for the other two full-span passes. The primary community's 0.00685 median removal KL and 10.78 median keep-community-plus-hubs KL show that its six desire certifications occur on particular prompts and smaller layer spans.

Across the seven communities there were 22 certified community–prompt pairs among 341 eligible pairs. Two fear prompts certified in both fear communities, leaving 20 distinct prompts covered. Six of the seven communities fall below the median removal gate, and all seven exceed the median sufficiency gate. The KL is encouraging for finding narrow prompt-specific effects, especially for fear. The training panel also selected the communities, so the certification rates are descriptive. Generalization depends on frozen held-out fidelity, and the separate oracle-guided transfer comparison measures whether donor edits improve emotion predictions. The held-out cohort was previously inspected and reused, so the run records the evaluation as exploratory.

## Label distribution

Each cell gives discovery support / training-selection eligibility. The panel sizes in the first two numeric columns give the denominator for each label and account for differing label coverage. A prompt can support or be eligible for multiple communities. The certified label counts are in the first table.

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

The strongest discovery label is also the certified label for all seven communities, with all 50 discovery prompts of that label contributing support in each case. Discovery support is broader than certification. For example, the primary community also has support on 17 optimism and 16 curiosity prompts.

## Varying donor-transfer strength

For a sweep of the donor mixing coefficient `alpha`, reuse the frozen communities, controls, donor choices and activations, baseline outputs and scores, and test IDs. Run edited generation, label-path scoring, and reports for each strength. Training selection and the fixed zero-ablation fidelity panels are independent of donor strength. The test stage currently also evaluates held-out fidelity and gold-versus-rival zero-ablation margins. One completed evaluation of those fixed conditions covers all donor strengths.

The current CLI enforces `alpha = 0.25`, binds its checkpoints to the whole configuration, and keys edited prediction records by community, prompt, and arm. A sweep therefore needs a separate test path that imports validated frozen inputs and keeps each strength's predictions and reports distinct. Changing `alpha` in the existing config will fail validation. [Configuration](../../../../../src/affect_geometry/experiments/neuron_transfer_config.py#L109), [test stage](../../../../../src/affect_geometry/experiments/neuron_transfer.py#L825), [checkpoint validation](../../../../../src/affect_geometry/persistence/correctness_geometry.py#L41).

## Saved sources

- Run identity and inputs [manifest](../../../allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/manifest.json), [frozen specification](../../../allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/frozen.json), [discovery prompts](../../../allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/discovery.parquet), and [discovery attributions](../../../allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/attribution.parquet).
- Training fidelity [protocol](../../../allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/selection/fidelity/protocol.json), [per-emotion and aggregate summary](../../../allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/selection/fidelity/summary.csv), [prompt metrics](../../../allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/selection/fidelity/prompt_metrics.parquet), [span metrics](../../../allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/selection/fidelity/span_metrics.parquet), and [figure data](../../../allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/selection/fidelity/plot_data/kl.csv).
