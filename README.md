# Affect Geometry

Code and experiment notes for [Similarity-Guided Sparse Activation Transfer Enhances Zero-Shot Emotion Classification](analyses/paper/Neuron_Transfer.pdf).

The paper studies zero-shot emotion classification on GoEmotions with Gemma 2 9B, OLMo 2 7B Instruct, and Apertus 8B Instruct. It measures classification accuracy, compares the geometry of correctly and incorrectly classified comments, and tests two interventions: transfer along a valence direction and sparse transfer of neuron activations.

## Setup

From the repository root, with Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[classification]'
```

## Run the paper experiments

### 1. Zero-shot classification

```bash
python script/run_classification_membership.py --split test
```

This runs all three paper models on the 4,590 test comments and compares fresh generation accuracy with the pinned archived run. Top-1 membership accuracy comes from the fresh label-scoring pass. Use `--plan` to inspect reference revisions and required package versions before inference.

### 2. Affective geometry

```bash
python script/run_exp3_geometry.py run --config configs/exp3/gemma2.json --no-upload
```

Run once per model with `gemma2.json`, `olmo2.json`, or `apertus.json`. This stage reads a saved activation bundle. Use the local bundle described in the [geometry guide](experiments/exp3-implementation.md), or copy the model's `repo_id`, `revision`, and `path_in_repo` from its activation source in [the valence-transfer configuration](configs/valence_transfer.json) into `activation_source` in the geometry configuration. Add `--skip-permutations` for descriptive metrics and plots.

### 3. Valence-direction transfer

```bash
python experiments/04_run_valence_transfer.py select --config configs/valence_transfer.json
python experiments/04_run_valence_transfer.py evaluate --config configs/valence_transfer.json
```

Fit and freeze the valence directions first, then evaluate them on SST, IMDb, and DynaSent Rounds 1 and 2. The configuration pins the GoEmotions activation bundles and the sentiment candidate snapshots.

### 4. Donor retrieval and sparse activation transfer

```bash
python script/run_donor_retrieval.py --model gemma2
python script/run_donor_transfer.py --model gemma2
```

Run retrieval before transfer for each of `gemma2`, `olmo2`, and `apertus`. The runners use archived classification data, balanced validation and test panels, and saved neuron selections. Retrieval uses the recipient's gold emotion to select eligible donors. Transfer strength is selected on validation before test evaluation. The [donor-transfer guide](experiments/exp7-exp8-donor-transfer.md) lists the archive and local-input options.


## Supporting experiments

- [Neuron-community discovery](experiments/exp5-neuron-transfer.md) and [top-five neuron replays](experiments/exp5-neuron-replays.md) document the attribution work that supplied OLMo 2's neuron set. Install `.[neurons]` to rerun community discovery.
- [Donor-free activation scaling](experiments/exp6-activation-scaling.md) documents the balanced panels and saved neuron sets used by the later transfer experiments.
