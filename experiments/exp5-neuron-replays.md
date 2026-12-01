# EXP5 fixed-union intervention experiments

Reuse the frozen [EXP5 Hugging Face results](https://huggingface.co/datasets/kokolamba/exp3-olmo2/tree/main/neuron-communities/exp5-olmo2-v3-fidelity)
to compare two fixed neuron sets on the original 200 test comments. The archive supplies the
model revision, prompts and menu orders, all 1,210 correct training/discovery prompts and
their top-five-per-layer attribution records, seven communities, original donor choices,
baseline generations, and all 28 baseline label paths. No original EXP2 folder is needed.

## Run on RunPod

From `affect-geometry`:

```bash
python -m pip install -e '.[classification]'
python script/run_neuron_replays.py
```

Set `HF_TOKEN` in the project's `.env` or the RunPod environment. The default command pins
the dataset commit, downloads and checksum-verifies the required inputs, and runs both
experiments in mixed-condition batches using one model. Conditions from both experiments
advance for each recipient. Generation and complete-label scoring use separate forwards.
The default condition and label-scoring batch sizes are both **32**.

```bash
# Download and validate the inputs; print the workload without loading the model.
python script/run_neuron_replays.py --dry-run

# Validate the existing local archive without contacting the dataset Hub.
python script/run_neuron_replays.py \
  --source-dir olmo-2/exp5-olmo2-v3-fidelity --dry-run

# Smaller batches for limited GPU memory; choose these settings before starting.
python script/run_neuron_replays.py \
  --run-id exp5-union-replays-small-batch \
  --condition-batch-size 1 --score-batch-size 8
```

The default run ID is `exp5-olmo2-v3-union-replays`. Repeat the same command to resume
committed conditions and donor activation captures. A resumed Hub run keeps its first pinned
commit even if `main` advances. Changed settings, scientific inputs, code, or software require
a new run ID. Earlier runs that used individual communities or individual donors' top-five
sets cannot be resumed as this corrected experiment.

`--experiments community` or `--experiments top5` runs one experiment under a separate run ID.
`--alphas 0.5 1 1.5 2` is the default. Dtype and model revision come from the original run.

## Fixed neuron sets and interventions

Neuron identities are `(layer, channel)` pairs. Repeated appearances contribute only once
to a union. Both donor and recipient always use the same fixed coordinates.

| Experiment | Fixed set | Conditions | Other neurons at the edited position |
| --- | --- | --- | --- |
| Community transfer | **122 distinct neurons**, union of all seven communities | Strengths 0.5, 1, 1.5, 2 | Unchanged |
| Training top-five masking alone | **6,017 distinct neurons**, union across all 1,210 training prompts and 32 layers | One mask condition per test comment | Zeroed; retain the recipient's own values within the union |
| Training top-five transfer | Same **6,017-neuron training union** | Strengths 0.5, 1, 1.5, 2 | Unchanged |

The training union comes from `attribution.parquet`: 193,600 records, five neurons in each
layer for each training prompt. These are the original neurons selected by absolute
activation-times-gradient attribution to the preferred next token. It includes neurons
selected by **any** training prompt, rather than the donor's own 160 neurons or the recipient's
top five. The 122 community neurons form a subset of this 6,017-neuron union. The test set
does not determine either neuron set.

For each selected coordinate, transfer uses
`a' = (1 - alpha) * a_recipient + alpha * a_donor`.
The recipient value is its current native activation, including upstream edit effects.
Strength 1 replaces it with the donor value; strengths above 1 extrapolate beyond that value.
Only masking alone suppresses nonmembers. The mask is recorded as `alpha=0` and
`donor_policy_id=global_mask`; it runs once on every recipient, including those without donors.

Edits occur at the **final prompt position on the initial forward**, before the native MLP
down projection. Other prompt positions and later generated positions remain active.

## Donor reuse and missing activations

The original run saved a separate donor choice for each community–recipient pair, not one
universal donor per test comment. To preserve these choices, the original seven community IDs
now identify **donor policies only**. Every policy patches the entire fixed union, never just
that policy's original community. Results remain separate by policy so different donor choices
and coverage are visible. Identical donor/recipient/strength conditions across policies share
one inference result.

The archived donor coordinate files contain all 122 community coordinates, but only 158 of
the 6,017 training-union coordinates. When any required coordinate is missing, a clean forward
captures the donor's activations at the entire requested union under the saved recipient menu.
The new run caches these values with checksums for resume. Missing activations are never set
to zero or borrowed from another training example. This needs no new attribution gradients.

Transfers without an original verified donor retain baseline predictions and remain in the
200-comment denominator. No donor search, community selection, or fidelity testing is run.
Original results and donor caches remain read-only. Original alpha=0.25 results edited
individual communities, so they are saved separately rather than treated as union references.

## Compute and outputs

For the saved run, 591 of 1,400 policy–recipient pairs have donors, representing 358 unique
covered recipient/donor/rendering combinations. With the four default strengths:

| Arm | Prediction records | Distinct edited generation-plus-scoring conditions | Reused abstentions | Duplicate covered conditions reused |
| --- | ---: | ---: | ---: | ---: |
| Community union | 5,600 | 1,432 | 3,236 | 932 |
| Training top-five union, including masking | 5,800 | 1,632 | 3,236 | 932 |

Up to 358 additional clean donor forwards collect full-union values when both arms run.
Two unedited test prompts are checked by default across the configured condition batch size:
generated tokens and membership rank must match exactly, and label-path scores must stay
within the archived numerical tolerance. If this check fails, use a new run ID with condition
batch size 1 and match the original software/GPU environment.

Both accuracy metrics use all 200 comments, including invalid generated responses. Strict
accuracy uses the original generated-response parser. Membership top-1 ranks total log
probabilities of all 28 canonical label-plus-native-stop paths. Reports also show baseline
deltas, repairs, damage, and donor coverage for each strength and donor policy.

Outputs are under `outputs/neuron-replays/exp5-olmo2-v3-union-replays/`:

- `manifest.json`, `plan.json`, `neuron_sets.json`, `baseline_checks.json`: provenance,
  workload, exact fixed neuron coordinates, and model replay checks.
- `donor_union_coordinates.sqlite`, `donor_union_activations/`: resumable full-union donor values.
- `community/`, `top5/`: resumable prediction ledgers, prediction/path-score Parquets, and metrics.
- `metrics.csv`, `status.json`, `report.md`: combined summaries and completion status.
- `baseline_predictions.parquet`, `baseline_path_scores.parquet`, `reference_predictions.parquet`:
  imported comparisons; individual-community references remain separate.

Reports refresh every ten prompts and on interruption. Partial results show completed
denominators and `complete=false`; compare full-cohort strengths after completion. Logs go to
`logs/olmo-2__<run-id>/` and downloaded inputs to `outputs/hub-downloads/`.

This sweep tests whether the fixed unions repair errors on the reused test cohort. Strong
results on these previously inspected, gold-guided examples need a fresh evaluation to establish
generalization. No model fine-tuning or automatic upload is performed.
