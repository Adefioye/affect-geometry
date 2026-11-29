# EXP5 neuron transfer

OLMo-2-1124-7B-Instruct selected **7 of 100** neuron communities on GoEmotions and evaluated all seven on 200 held-out comments.

## Fidelity

| Panel | Distinct prompts passing on any span | Distinct prompts passing on full span | Primary full-span median KL (nats) |
| --- | ---: | ---: | --- |
| Training selection | 20/210 (9.5%) | 3/210 | 0.00685 / 10.78 / 10.63 |
| Held-out test | 11/200 (5.5%) | 5/200 | 0.00497 / 11.37 / 9.99 |

KL measures divergence from the clean next-token distribution. The triplets give medians over eligible prompts for removing the community, keeping community plus hubs, and keeping only hubs. The same-span gates are ≥0.7 / ≤0.2 / ≥0.7 nats, with whole-community removal also ≥0.7. All seven missed the median sufficiency gate on both panels. The four-neuron fear community had median KL of 1.516 / 0.573 / 14.69 on training and 0.441 / 2.656 / 8.576 on test. It passed on the full span for 3 training and 4 test prompts. All 7 test fear comments were already classified correctly.

## Test accuracy

| Primary community | Strict generated | 28-label membership top-1 | Strict repairs / damage |
| --- | ---: | ---: | ---: |
| Unedited | 100/200 (50.0%) | 83/200 (41.5%) | — |
| α = 0.25 | 100/200 (50.0%) | 83/200 (41.5%) | 0 / 0 |

The primary edit reached 128/200 comments. Five of seven community edits left both metrics unchanged. One gained 0.5 percentage points on both, and one lost 0.5 points on strict accuracy alone. The saved α = 0.5 and 2.0 replay is partial, so the full-cohort comparison remains unresolved.

## Critique and improvements

Fidelity was rare and can preserve wrong predictions. Select communities using the gold-versus-rival label-path margin. Compare α = 0.5 and 2.0 on separate calibration data with fixed communities and donors, tracking both accuracies and paired repairs and damage. Gold-guided donors and the reused 100-correct/100-incorrect cohort limit generalization. Confirm with label-blind donor retrieval and multiple norm-matched controls on a fresh, representative cohort.

[Training KL](../../outputs/neuron-transfer/allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/selection/fidelity/report.md) · [Test KL](../../outputs/neuron-transfer/allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/test/fidelity/report.md) · [Test metrics](../../outputs/neuron-transfer/allenai--OLMo-2-1124-7B-Instruct/exp5-olmo2-v3-fidelity/metrics.csv) · [Strength replay manifest](../../outputs/neuron-transfer/exp5-olmo2-v3-fidelity/strength-sweep/manifest.json)
