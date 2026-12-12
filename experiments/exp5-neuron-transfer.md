# Run EXP5: neuron-community fidelity and oracle-guided transfer

Start with **OLMo-2-1124-7B-Instruct on the A40**, on git branch **`circuits`**.
The default run is `exp5-olmo2-v3-fidelity`. It uses Goodfire fidelity selection with learned
hub neurons, then evaluates frozen communities in the existing donor-transfer experiment.
See [docs/exp5.md](../docs/exp5.md) for the scientific specification.

## Setup

```bash
git switch circuits
pip install -e '.[neurons,dev]'
```

Edit [configs/neuron_transfer.json](../configs/neuron_transfer.json). `classification_dir`
must contain the completed EXP2 `manifest.json` and `dataset/{train,validation,test}.parquet`.
Validation is checked for source integrity; it is not used to discover or select communities.
Model/tokenizer/dataset revisions and prompting come from EXP2. Match its dtype.

| Setting | Default |
| --- | --- |
| Selection / attribution | `goodfire_fidelity` / `next_token` |
| Discovery and donor bank | Up to 50 unique strict-correct train comments per emotion |
| Selection panel | Up to 10 additional strict-correct train comments per emotion, disjoint from discovery |
| Hubs | Top-k presence on strictly more than 20% of discovery comments |
| Candidate / transfer budgets | Up to 100 / 20 communities |
| Necessity / sufficiency / layer-necessity KL thresholds | >= 0.7 / <= 0.2 / >= 0.7 nats |
| Held-out evaluation | The exact v2 cohort: 100 correct and 100 incorrect comments |
| Transfer strength / inference batch size | 0.25 / 32 |

`score_batch_size=32` batches fidelity masks and label-path scoring. Attribution and generation
process one comment at a time. Run smoke checks on the target GPU. Any changed configuration,
source, or code requires a new run identity. Set `test_previously_inspected=true` when past test
inspection informed the method; the provided config does so. `allow_partial_source` is for fixtures.

`test_cohort_run=olmo-2/exp5-olmo2-v2` pins v3 to v2's exact 200 test IDs. On the GPU host,
point this setting to the saved v2 run directory. Cohort import needs its `manifest.json`,
`frozen.json`, `test.parquet`, and `checkpoints/freeze.json`; prior predictions are not imported.
The loader checks frozen-file hashes, EXP2 provenance, labels, prompts, and 100/100 balance.
V3 recomputes unedited baselines and all 28 membership paths. Correctness drift stops the run
with an audit instead of replacing a comment. Reused test cohorts are marked exploratory.
Setting `test_cohort_run=null` explicitly restores seeded screening for a new cohort.

## Fidelity selection

Discovery differentiates the clean model's preferred next-token log probability, over the full
vocabulary. It saves absolute activation-times-gradient top-five neurons per layer. A hub is a
neuron selected on strictly more than 20% of distinct discovery prompts. Hubs participate in the
graph, then are removed from each Leiden group **before** applying the 2–128 nonhub-member cap.
They are estimated for this checkpoint; no Llama-specific hub IDs are reused.

For every eligible selection prompt and candidate, test every contiguous slice of its ordered
member layers. If member layers are `[2,5,9]`, slices include `[2]`, `[2,5]`, `[2,5,9]`, `[5]`,
`[5,9]`, and `[9]`. Layers in gaps stay active. All masks apply only at the final prompt position.

| Test | Intervention within the slice | Pass criterion |
| --- | --- | --- |
| Necessity | Zero community members; keep hubs and other neurons | KL >= 0.7 |
| Sufficiency | Keep community members plus hubs; zero other MLP channels | KL <= 0.2 |
| Layer necessity | Keep hubs only; zero other MLP channels | KL >= 0.7 |

KL means `D_KL(clean || intervened)` over the **full native next-token vocabulary**, in nats.
A prompt–community pair passes only when all three tests pass on the **same slice** and the
whole community also meets the necessity threshold, preserving the upstream necessary-pair
prerequisite. Failed whole-community pairs are still measured and retained for diagnostics. Eligibility
requires at least one nonhub member in that prompt's top-k attribution. Attention, residuals,
other prompt positions, and nonintervened layers stay active. Zero ablation is used, not means.

A candidate needs at least one certified training prompt (`fidelity_min_prompts`). Greedy selection
covers the most previously uncovered certified prompts, then total coverage, then stable ID;
it stops when no candidate adds coverage or the 20-community budget is reached. The first is the
prespecified primary community. Test results never revise selection. No qualifying groups is a
valid completed finding. The old margin selector requires explicit `selection_method=margin_legacy`;
use `attribution_target=gold_label_path` as well to reproduce that historical target.

This adapts the pinned Goodfire method to the bounded emotion study. It does not reproduce the
original discovery-corpus scale or cached-tail acceleration. All member-layer slices are tested,
without the reference's 24-layer runtime cutoff. Fidelity of a community does not establish that
another comment's activations will repair an emotion prediction.

## Run and resume

```bash
python -m affect_geometry.neurons --config configs/neuron_transfer.json --stage all
```

Stages can also be run individually with `--stage prepare`, `smoke`, `attribute`, `graph`,
`select`, `freeze`, `test`, and `report`, in that order. `prepare`, `graph`, and `report` do not
load model weights. `select` writes the training fidelity report. `test` evaluates donor transfer,
then repeats fidelity tests on the frozen test cohort without reselection. Existing gold/rival
margin ablations remain additional diagnostics.

Outputs are under `outputs/neuron-transfer/<model-slug>/<run_id>/`; logs are under
`logs/<model-slug>__<run_id>/run.log`. SQLite conditions are transactional and resumable; completed
stage artifacts are checksummed. Reuse cannot mix changed code, configuration, sources, or inputs.

**Do not resume v1/v2 into this protocol.** Their gold-label attribution, overlapping training
selection panel, and margin selection do not supply these fidelity measurements. Recompute the
stages with the new run ID. Downloaded historical results under `olmo-2/` are preserved.

## Reports and measurements

`hub_frequencies.csv` and `hubs.json` record hub identities, counts, denominator, and threshold.
`communities.json`, `shortlist.json`, `controls.json`, and `frozen.json` record selection and controls.
`test_cohort_reuse.json` records the source run, exact sample IDs, and input checksums.
Both `selection/fidelity/` and `test/fidelity/` contain:

- `protocol.json`: pinned reference hashes, mask semantics, thresholds, and population sizes.
- `span_metrics.parquet`: all three KLs on each eligible prompt/slice, whole-community necessity
  KL and prerequisite status; both differences
  `KL(remove C) - KL(keep C+H)` and `KL(keep H) - KL(keep C+H)`; clean-top-token probability
  change, top-1 agreement, and simultaneous pass status.
- `prompt_metrics.parquet`: eligibility, certified-slice count, widest certified slice, and pair pass.
- `summary.csv`: per-community and per-emotion coverage, full-span KL/difference means and quartiles.
  Ineligible comments remain in panel coverage denominators. Full-span summaries use exactly one
  observation per eligible prompt; any-slice pass coverage is reported separately.
- `report.md`, `figures/kl.png`, and standalone `plot_data/kl.csv` consumed by the figure.

The KL differences are descriptive; they do not replace the three individual threshold gates.
Fidelity KL is separate from generated strict accuracy and 28-way membership top-1 accuracy.
The transfer stage scores all 28 complete label-plus-stop paths under each arm. Invalid outputs
remain in both metrics; abstentions reuse unedited outcomes. `metrics.csv`, `primary_contrasts.csv`,
`predictions.parquet`, `path_scores.parquet`, and the root `report.md` retain the oracle qualifier,
paired comparisons, donor coverage, edit norms, and CSV-driven accuracy figure.
`metrics.csv` includes `membership_top1_accuracy`, `baseline_membership_top1_accuracy`,
`membership_top1_accuracy_delta`, and paired `membership_top1_ci_low` / `membership_top1_ci_high`.
The root report shows the primary community's baseline and edited membership accuracies and interval;
the accuracy figure and per-label tables include membership results for the other arms as well.

`compute_budget.json` includes a bound of three fidelity conditions per prompt/member-layer slice,
plus transfer and score work. Eligibility, shared layer-only conditions, and donor caches reduce
actual work. Smoke timing excludes full fidelity execution and is not a GPU-hour estimate.

## Verification

```bash
pytest -q tests/test_neuron_fidelity.py tests/test_neuron_transfer_native.py tests/test_neuron_transfer_graph.py tests/test_neuron_transfer_pipeline.py
```

Tests cover tiny native Llama/OLMo2 models, gradients, hub-preserving batched masks, prompt/decode
boundaries, full-vocabulary KL direction, same-slice gating, source-blob identity, graph/null parity,
post-Leiden hub removal, independent training selection, no-community findings, and resume behavior.
These tests do not measure GoEmotions repair. Unmodified reference files and MIT notice are under
`third_party/goodfire-neuron-communities/`.
