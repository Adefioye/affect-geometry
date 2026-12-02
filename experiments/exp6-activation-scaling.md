# EXP6 donor-free head and neuron scaling

EXP6 uses the pinned OLMo-2-7B-Instruct checkpoint and the EXP2 single-label GoEmotions
protocol. Run from the affect-geometry project root with the classification and development
dependencies installed.

```sh
python script/run_activation_scaling.py --dry-run
python script/run_activation_scaling.py --device cuda:0
```

The runner resolves and records the EXP5 archive revision. It downloads the frozen discovery
inputs and can use the pinned EXP2 Hub dataset or an existing local EXP2 run. Pass
`--source-dir olmo-2/exp5-olmo2-v3-fidelity` to use the local archive and
`--classification-dir PATH` to use either local EXP2 layout. For a validation-only run, add
`--validation-only`, then rerun with that flag omitted to evaluate test. Use the same run ID
and settings when resuming. For a quick integration check, use a separate run ID,
`--per-outcome 2 --head-gains 1 1.25 --neuron-gains 1 1.25`. This reduces evaluation work while
preserving the full training attribution.

## Training masks

- **Neurons** use all **6,017 distinct (layer, channel) coordinates** from the frozen EXP5
  top-five union. EXP5 attributed five neurons per layer on each of the 1,210 strictly correct
  training comments.
- **Heads** use the same 1,210 rendered training prompts and the same archived next-token
  targets. For each head at the final prompt position, compute
  `dot(head_output, gradient(log p(archived top token)))`. Rank by the magnitude of this signed
  value and retain five heads per layer per comment. Save all 193,600 sparse attribution records,
  the full training union, and each head's selection frequency.
- The default uses the full head union. If most heads in a layer enter the union, uniformly
  scaling them can be largely cancelled by OLMo-2's post-attention RMSNorm. An optional
  `--heads-per-layer 5` run uses the most frequently selected training heads in each layer.
  Use a separate run ID for that comparison. The saved masks show the actual union size by
  layer and how often the newly computed argmax differs from the archived training target.

## Cohorts and interventions

Each official GoEmotions split contributes 100 strictly correct and 100 strictly incorrect
comments, defined by the current unedited model. Seeded sampling starts from archived EXP2
outcomes and verifies every candidate with the native baseline. If a candidate changes
stratum, sampling proceeds to the next candidate in the same archived stratum. The old EXP5
test IDs and their normalized text are excluded, as are discovery-text duplicates, duplicates
within a cohort, and duplicates between the validation and test cohorts. These deliberately
balanced panels estimate intervention effects on a 50/50 baseline mix.

The two gains multiply the current comment's own activations at its final prompt token.
For a selected head, one multiplier scales its entire value-mixed output vector before
`self_attn.o_proj`. For each selected neuron, the other multiplier scales its post-gating
activation before `mlp.down_proj`. On the combined arm, downstream layers compute from the
already-edited state. The generation pass applies the edits at prefill and uses the KV cache
for later tokens. The label-scoring pass edits the same prompt position. The model weights
stay frozen. Both condition and label-path batch caps default to 32.

| Arm | Head gain | Neuron gain |
| --- | --- | --- |
| Baseline | 1 | 1 |
| Heads only | tuned head gain | 1 |
| Neurons only | 1 | tuned neuron gain |
| Heads and neurons | tuned head gain | tuned neuron gain |

Validation evaluates all 49 pairs from `0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0` for each gain. Among pairs
with both gains active, select the highest equally weighted mean of strict accuracy and
membership top-1. Break ties by membership top-1, total gain distance from 1.0, then numeric
gain order. The two single-edit arms use the same gains as the combined arm, so the four-arm
comparison holds each gain fixed. The selected pair and a checksum of the validation table
are saved before running any test inference. Test evaluates exactly those four arms.

## Outputs

The default run directory is `outputs/exp6/exp6-olmo2-activation-scaling/`. It contains
`discovery/head_attribution.parquet`, `discovery/head_frequencies.csv`,
`discovery/masks.json`, the selected gains, and `metrics.csv` for the final four arms on
each split. Each split saves the exact cohort, native predictions, scores for all 28
canonical label-plus-stop paths, and SQLite checkpoints. The validation directory also
contains the full gain grid. Reports include strict accuracy, membership top-1, valid-label
rate, paired changes, repairs, and regressions.
