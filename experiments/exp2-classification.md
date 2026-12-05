# Independent single-label classification

Run commands from `affect-geometry`. Install the project with `pip install -e '.[classification,dev]'`
in the target GPU environment. Supply Hugging Face access through the standard environment or
login mechanism; LLaMA/Gemma checkpoint access must already be granted. No secrets go in config
or output files. This pipeline has no dependency on the local Choi–Weber code.

## Pilot and complete runs

```sh
python -m affect_geometry.classification run --model gemma2 --pilot-limit 12 --run-dir outputs/exp2_classification/gemma2/pilot
python -m affect_geometry.classification run --model gemma2 --run-dir outputs/exp2_classification/gemma2/full
```

Other model keys: `llama2`, `apertus`, `olmo2`. Run each in a separate process/run directory.
`--model-revision` and `--dataset-revision` resolve to immutable Hub commit hashes; omitted values
resolve the current default branch on the first run, and resume reuses stored commits.
`--dtype` defaults to bfloat16; `--device` defaults to auto. The per-model configs use batch size 8 with left padding and attention masks.
Override with `--batch-size`; direct runs without a config default to 1. Each response is
checkpointed separately. Failed batches fall back to individual inference with retries. Generation uses greedy decoding with a ten-token cap. Overlength inputs fail
visibly rather than being silently truncated. Validate GPU compatibility and native templates in
the training-only pilot before committing to full runs.

Rerun the same command/directory to resume. Completed sample IDs are skipped, failures are retried,
and altered settings or implementation hashes cannot silently mix into the run. A SQLite ledger
commits each attempt transactionally; Parquet snapshots are written at the end of processing.
Interruptions retain committed attempts; rerun to finish and export. Exhausted failures produce
partial reports and a nonzero exit. Each full dataset should contain 45,446 single-label rows,
including neutral, with original split sizes 36,308 / 4,548 / 4,590.

## Reports and comparisons

```sh
python -m affect_geometry.classification report --run-dir outputs/exp2_classification/gemma2/full
python -m affect_geometry.classification compare --run-dir outputs/exp2_classification/comparison --compare-runs outputs/exp2_classification/gemma2/full outputs/exp2_classification/llama2/full
```

`analyses/summary.csv` contains all dataset/split/emotion combinations, counts, explicit denominator
rates, Wilson intervals, and compatibility diagnostics. `sample_outcomes.csv` supports inspecting
raw failures. `sample_indexes.json` includes every split/emotion/Boolean outcome group, including
empty groups. Confusion counts include an INVALID column; label metrics use zero for undefined
precision/recall/F1 and macro averages cover all 28 labels. Figures read their source CSVs from
`plot_data/`. Comparisons require identical completed source populations and generate paired
bootstrap differences, grouping identical texts together. No causal claims follow from these
four architecturally different models.

## Publish a separate dataset per model

```sh
python -m affect_geometry.classification publish --run-dir outputs/exp2_classification/gemma2/full --repo-id YOUR_NAMESPACE/exp2-goemotions-single-label-gemma2
```

Publication defaults to private; add `--public` deliberately when appropriate. Pilot and partial
runs cannot be published as complete releases. Original splits are retained. The publisher saves
a model-specific card, manifest, and reports and verifies the exact remote revision against the
local records. `publication.json` records the verified revision. Choose distinct repositories for
different models; never repurpose another model's existing repository.

`correct`/`valid_label` are primary strict outcomes; `compat_correct`/`compat_valid_label` are
complementary first-word outcomes. Raw outputs, rendered prompts, token IDs and finish reasons
remain available regardless of parser acceptance. Infrastructure errors retain null correctness
until resolved. No activation extraction, geometry analysis, probe training, or model fine-tuning
runs in this pipeline.

## Verification boundary

Offline tests exercise filtering, all parser examples, scoring, denominator arithmetic, persisted
error recovery, resume rejection, Parquet types, sample reports, and plots with injected model
responses. Real checkpoint generation and authenticated Hub publication require separate target-
environment integration validation; unit tests are not a claim that either has been performed.

## Per-model configurations: local evaluation first, upload later

Run from the `affect-geometry` project root after installing the project. Each JSON selects
exactly one model; there is no all-model inference launcher:

| Model | Config | Local run directory |
| --- | --- | --- |
| LLaMA-2-7B | `configs/classification/llama2.json` | `outputs/exp2_classification/llama2/full` |
| Gemma-2-9B | `configs/classification/gemma2.json` | `outputs/exp2_classification/gemma2/full` |
| Apertus | `configs/classification/apertus.json` | `outputs/exp2_classification/apertus/full` |
| OLMo-2 | `configs/classification/olmo2.json` | `outputs/exp2_classification/olmo2/full` |

Select one configuration:

```sh
python -m affect_geometry.classification run --config configs/classification/gemma2.json
```

Explicit CLI flags override config values. For a separate pilot:

```sh
python -m affect_geometry.classification run --config configs/classification/gemma2.json --pilot-limit 12 --run-dir outputs/exp2_classification/gemma2/pilot
```

Paths in configs are relative to the working directory (use the project root). Defaults resolve
Hub revisions on first run and store immutable commits for resumption. Use a new run directory
when changing settings. Evaluation downloads source data/checkpoints as needed but **never uploads
predictions or reports**. Each attempted response is committed to the local SQLite checkpoint;
after processing, train/validation/test Parquet files are saved in `dataset/`, metrics and example
indexes in `analyses/`, plot source tables in `plot_data/`, and figures in `plots/`.

Only after reviewing local outputs, invoke the dedicated uploader:

```sh
python script/upload_classification.py --config configs/classification/gemma2.json --repo-id YOUR_NAMESPACE/exp2-goemotions-single-label-gemma2
```

Or select a previously saved run directly:

```sh
python script/upload_classification.py --run-dir outputs/exp2_classification/gemma2/full --repo-id YOUR_NAMESPACE/exp2-goemotions-single-label-gemma2
```

The uploader loads no model and performs no inference. It uploads the split datasets (including
raw model responses and rendered prompts), metrics, sample outcome tables/indexes, plot-ready
CSVs, figures, manifest and available audit files. It rejects pilot/partial runs, missing required
metrics, mismatched model configs, and repositories belonging to a different run. Default
visibility is private; `--public` explicitly selects public visibility. It verifies the remote
dataset records and stores the verified Hub revision locally in `publication.json`.

Batch size is recorded in the manifest; changing it requires a new run directory. Existing
batch-size-1 runs are not silently merged with batch-size-8 predictions. Validate batched
versus single-example predictions on the target GPU during the pilot.

## Repeat the Gemma 2, OLMo 2, and Apertus test runs

From the project root, preview the commands or execute and upload the repeats:

```sh
python script/run_classification_repeats.py --plan
python script/run_classification_repeats.py
```

Use `--model gemma2`, `--model olmo2`, or `--model apertus` to select one model. Install the
package versions listed under `versions` in the original Hub manifest in the intended inference
environment. The launcher checks those versions, pins the published model and dataset
revisions, and reuses the original seed, greedy decoding, dtype, and device setting. All
three fresh passes use `--split test` and the same 4,590 single-label GoEmotions test samples.
Each uses batch size 16 with a final batch of 14. Validation checks the repeat code hash,
actual batch sizes, and the test sample IDs and prompt hashes against the published records.

Each pass writes `dataset/test.parquet` and its reports in a separate local run directory.
After all three pass validation, one Hub commit adds `runs/repeat-01/`, `runs/repeat-02/`, and
`runs/repeat-03/` to the model's existing `exp2-goemotions-single-label-*` dataset. The launcher
rejects a collision with any destination folder. Use `--model` to resume a model whose repeats
are still local. Upload requires a write token for the existing public dataset.

The local `repeat-comparison/` directory holds accuracy by pass, all three strict and relaxed
correctness flags per sample, and counts for 0 through 3 correct answers. These counts use
the three new passes. The published batch-size-32 run supplies the reference test records.

## Full EXP2 reproduction with membership top-1

```sh
python script/run_classification_membership.py --plan
python script/run_classification_membership.py
```

The launcher reuses the original classification generator for **Gemma 2, OLMo 2, and Apertus**,
one model at a time. Each model regenerates all **45,446** original single-label comments:
36,308 train, 4,548 validation, and 4,590 test. This is one full reproduction per model,
separate from the three test-only repeats above. Generation uses the archived **batch size 32**,
original cross-split batch order, greedy ten-token decoding, seed, dtype, model and dataset revisions.

| Model | Published reference | Pinned dataset commit |
| --- | --- | --- |
| Gemma 2 | [kokolamba/exp2-goemotions-single-label-gemma2](https://huggingface.co/datasets/kokolamba/exp2-goemotions-single-label-gemma2) | `cbe0b8e3dd8df548fac272246f70a291a2c74e1a` |
| OLMo 2 | [kokolamba/exp2-goemotions-single-label-olmo2](https://huggingface.co/datasets/kokolamba/exp2-goemotions-single-label-olmo2) | `04c26868cb2b16ab127d9182e8d06264e13dd698` |
| Apertus | [kokolamba/exp2-goemotions-single-label-apertus](https://huggingface.co/datasets/kokolamba/exp2-goemotions-single-label-apertus) | `d61972e561c168e9be9fb55b29208999acf2c00f` |

The pinned reference Parquets supply the exact rendered prompts, including the historical date
inserted by Apertus's native template. Fresh generation re-tokenizes those prompts and checks their
hashes and input lengths. It never substitutes archived answers for fresh generations. Resume keeps
the original batch companions, including companions whose results were already committed.

Membership scoring follows generation in a separate resumable stage. For each prompt it scores
all 28 canonical continuations (`" " + emotion + native_stop`) by their **summed token log
probability**, including multi-token labels and the native stop token. The label with the highest
complete-path score wins; ties follow the canonical emotion order. There is no length normalization
or restriction on generation. All 28 label and stop scores are retained as ordered vectors;
`membership_paths.json` defines their labels, token IDs, prefix, and chosen native stop.

Membership candidate sequences use batches of 32 by default (`--score-batch-size` overrides only
this scoring stage). Adding the metric does not modify generated responses or either parser.
Scoring failures remain missing and have explicit coverage rather than counting as wrong labels.

```sh
# Run or resume one model.
python script/run_classification_membership.py --model olmo2

# Reproduce only the 4,590 test comments for each model.
python script/run_classification_membership.py --split test

# Validate existing reference snapshots without network access or model loading.
python script/run_classification_membership.py --plan --offline
```

The test-only run reads the pinned manifest and test Parquets, then writes to
`outputs/exp2_classification_membership/<model>/membership-top1-test-v1/`. It keeps the archived
generation batch boundaries. The first batch contains its eight test comments, with the archived
validation companions omitted. The matched strict and relaxed accuracy comparison is available
after generation, while membership top-1 scoring continues.

Use `HF_TOKEN` through the project's `.env` or environment. The launcher requires the package
versions saved in each archived manifest (printed by `--plan`); `--allow-version-drift` explicitly
permits a different environment when needed. A new run directory is required after changing
settings or code. Exact numerical reproducibility must be evaluated on the target GPU.

Fresh outputs go to `outputs/exp2_classification_membership/<model>/membership-top1-v1/`:

- `dataset/{train,validation,test}.parquet`: fresh strict/relaxed outcomes and membership scores.
- `analyses/summary.csv`: strict, relaxed (`compat_correct_pct`), and membership top-1 accuracy
  by split and emotion, with completed denominators and membership coverage.
- `comparison/accuracy_comparison.csv`: archived versus fresh strict/relaxed accuracies,
  percentage-point differences, exact count equality, and changed sample outcomes.
- `comparison/sample_comparison.csv`: paired strict/relaxed outcomes and response/token/batch changes.
- `comparison/status.json`: completion and overall equality checks.
- `checkpoints/` and `membership/checkpoints/`: independent generation and membership resume ledgers.
- `manifest.json` and `membership_paths.json`: source commits/checksums, settings, versions, and paths.

The comparison checks both totals and individual outcomes: equal accuracies can hide different
correct samples. Incomplete comparisons show their completed denominators and do not claim full
equality. Reference snapshots and the existing Hub datasets are unchanged; **this launcher only
saves locally and does not upload**.

## Upload the completed membership runs

```sh
python script/upload_classification_membership.py --dry-run
python script/upload_classification_membership.py
```

The uploader defaults to the completed test-only run at
`outputs/exp2_classification_membership/<model>/membership-top1-test-v1/` for all three models.
Select one with `--model gemma2`, `--model olmo2`, or `--model apertus`. Use `--split all` for
the full run at `membership-top1-v1`. `--output-root` and `--run-id` match the evaluation
launcher's options. Authentication uses `HF_TOKEN` from the environment or `.env`, or the
existing Hugging Face login.

| Model | New folder in its existing dataset repository |
| --- | --- |
| Gemma 2 | [exp2-goemotions-single-label-gemma2/runs/membership-top1-test-v1/](https://huggingface.co/datasets/kokolamba/exp2-goemotions-single-label-gemma2/tree/main/runs/membership-top1-test-v1) |
| OLMo 2 | [exp2-goemotions-single-label-olmo2/runs/membership-top1-test-v1/](https://huggingface.co/datasets/kokolamba/exp2-goemotions-single-label-olmo2/tree/main/runs/membership-top1-test-v1) |
| Apertus | [exp2-goemotions-single-label-apertus/runs/membership-top1-test-v1/](https://huggingface.co/datasets/kokolamba/exp2-goemotions-single-label-apertus/tree/main/runs/membership-top1-test-v1) |

Each test-only folder contains `dataset/test.parquet`, `analyses/`, `comparison/`, `plot_data/`,
`plots/`, `manifest.json`, `membership_paths.json`, and `upload_manifest.json` with artifact
checksums. The `all` aggregate in these reports covers the test examples. Runtime SQLite
checkpoints stay local.

The uploader validates all selected models before publishing any: complete generation and
membership predictions, all 28 finite path scores, correct model/source identities, and metrics
matching the Parquets. Strict/relaxed accuracy differences are valid results and remain in the
uploaded comparisons. Each model uses one commit under its new folder. Existing root datasets,
cards, and other runs are preserved. Repeating an identical upload verifies the existing files;
a different release at the same folder is rejected. Uploaded files are checksum-verified at the
published commit, and `hf_publication.json` records the verified revision locally.
