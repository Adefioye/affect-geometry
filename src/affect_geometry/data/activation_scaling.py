"""Pinned EXP2 population and candidate ordering for donor-free EXP6."""

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from affect_geometry.classification.environment import PROJECT_ROOT
from affect_geometry.classification.protocol import MODELS, digest, parse_strict
from affect_geometry.data.classification_source import read_classification
from affect_geometry.data.neuron_transfer import (
    capped_by_label,
    child_seed,
    normalize_text,
    strict_correct_training_bank,
)
from affect_geometry.persistence.correctness_geometry import checksum

CLASSIFICATION_REVISIONS = {
    "olmo2": "04c26868cb2b16ab127d9182e8d06264e13dd698",
    "gemma2": "cbe0b8e3dd8df548fac272246f70a291a2c74e1a",
    "apertus": "d61972e561c168e9be9fb55b29208999acf2c00f",
}
EXP3_REPOS = {"gemma2": "kokolamba/exp3-gemma2", "apertus": "kokolamba/exp3-apertus"}
EXP3_FOLDER = "activations/rq3-activations-v1"
DISCOVERY_PER_EMOTION = 50


def classification_directory(cache, token, model="olmo2"):
    from huggingface_hub import snapshot_download

    revision = CLASSIFICATION_REVISIONS[model]
    full = PROJECT_ROOT / "outputs/exp2_classification" / model / "full"
    for root in (full, full / "hf_snapshot" / revision):
        if (root / "manifest.json").is_file():
            return root
    return snapshot_download(
        f"kokolamba/rq2-goemotions-single-label-{model}",
        repo_type="dataset",
        revision=revision,
        token=token,
        local_dir=cache / "exp6-exp2" / revision,
        allow_patterns=["manifest.json", "data/*.parquet"],
    )


def download_exp3_source(cache, repo, folder, revision, token):
    from huggingface_hub import HfApi, hf_hub_download

    folder_path = PurePosixPath(folder)
    if folder_path.is_absolute() or ".." in folder_path.parts or not folder_path.parts:
        raise ValueError("Use a relative EXP3 Hub folder without parent traversal")
    sha = HfApi(token=token).dataset_info(repo, revision=revision).sha
    path = hf_hub_download(
        repo,
        str(folder_path / "manifest.json"),
        repo_type="dataset",
        revision=sha,
        token=token,
        local_dir=cache / repo.replace("/", "--") / sha,
    )
    return Path(path).parent, dict(repo_id=repo, folder=folder, revision=sha)


@dataclass(frozen=True)
class Exp3ScalingSource:
    discovery: pd.DataFrame
    source_manifest: dict
    provenance: dict
    layer_count: int

    @property
    def config(self):
        if self.source_manifest.get("model_id") == MODELS["apertus"][0]:
            # The archived strict-correct generations use bare labels and <|assistant_end|>.
            return dict(
                dtype=self.source_manifest["dtype"],
                stop_token_id=68,
                label_prefix="",
                use_archived_prompts=True,
            )
        return dict(dtype=self.source_manifest["dtype"], stop_token_id=None, label_prefix=" ")


def load_exp3_scaling_source(root, hub, classification_dir, seed, model):
    path = Path(root) / "manifest.json"
    exp3 = json.loads(path.read_text())
    model_id = MODELS[model][0]
    rows, manifest, audit = read_classification(classification_dir, model_id)
    metadata = exp3["prompt_metadata"]
    if (
        exp3["model_id"] != model_id
        or metadata["model_revision"] != manifest["model_revision"]
        or metadata["tokenizer_revision"] != manifest["model_revision"]
        or metadata["classification_manifest"] != manifest
        or exp3["n_layers"] != metadata["n_layers"]
    ):
        raise ValueError(f"EXP3 and EXP2 differ in the {model_id} checkpoint or prompt protocol")

    _verify_strict_outcomes(rows)
    rows["normalized_text_hash"] = rows.text.map(normalize_text).map(digest)
    train = rows.loc[rows.source_split.eq("train")].assign(
        duplicate_group=lambda frame: frame.normalized_text_hash
    )
    bank = strict_correct_training_bank(train)
    discovery = capped_by_label(bank, DISCOVERY_PER_EMOTION, seed, "discovery")
    if discovery.empty:
        raise ValueError(f"No eligible strict-correct {model_id} training prompts")
    provenance = dict(
        hub=hub,
        artifacts={"manifest.json": checksum(path)},
        discovery_per_emotion=DISCOVERY_PER_EMOTION,
        discovery_ids_sha256=digest("\n".join(discovery.sample_id)),
        attribution_target="native final-prompt next-token argmax",
    )
    source = Exp3ScalingSource(
        discovery.set_index("sample_id"), manifest, provenance, exp3["n_layers"]
    )
    return source, _eligible_population(rows, source.discovery.index), audit


def load_population(classification_dir, source):
    frozen = source.source_manifest
    rows, manifest, audit = read_classification(classification_dir, frozen["model_id"])
    if any(
        manifest[key] != frozen[key]
        for key in (
            "model_revision",
            "dataset_revision",
            "sample_ids_hash",
            "seed",
            "chat",
            "chat_template",
            "max_new_tokens",
            "dtype",
        )
    ):
        raise ValueError("EXP2 population differs from the EXP5 model and prompt protocol")
    discovery = source.discovery
    if not discovery.source_split.eq("train").all():
        raise ValueError("EXP6 discovery requires the frozen training split")
    original = rows.set_index("sample_id").loc[discovery.index]
    for column in ("prompt_hash", "emotion", "source_split"):
        if not original[column].eq(discovery[column]).all():
            raise ValueError(f"Frozen training {column} differs from EXP2")
    old_ids = set(source.frozen["test_ids"])
    if not old_ids <= set(rows.loc[rows.source_split.eq("test"), "sample_id"]):
        raise ValueError("Prior EXP5 test IDs were not found in the EXP2 test split")
    rows["normalized_text_hash"] = rows.text.map(normalize_text).map(digest)
    eligible = _eligible_population(rows, old_ids.union(discovery.index))
    _verify_strict_outcomes(eligible)
    return eligible, audit


def _eligible_population(rows, exclude_ids):
    excluded_text = set(rows.loc[rows.sample_id.isin(exclude_ids), "normalized_text_hash"])
    return rows.loc[
        ~rows.sample_id.isin(exclude_ids)
        & ~rows.normalized_text_hash.isin(excluded_text)
        & rows.source_split.isin(("validation", "test"))
    ]


def _verify_strict_outcomes(rows):
    for row in rows[["raw_response", "emotion", "correct"]].to_dict("records"):
        if (parse_strict(row["raw_response"]) == row["emotion"]) != bool(row["correct"]):
            raise ValueError("Archived EXP2 strict outcome disagrees with its response")


def ordered_stratum(rows, split, outcome, seed):
    stratum = rows.loc[rows.source_split.eq(split) & rows.correct.eq(outcome)].sort_values(
        "sample_id"
    )
    rng = np.random.default_rng(child_seed(seed, "exp6", split, outcome))
    return stratum.iloc[rng.permutation(len(stratum))].to_dict("records")
