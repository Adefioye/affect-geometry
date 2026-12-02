"""Pinned EXP2 population and candidate ordering for donor-free EXP6."""

import numpy as np

from affect_geometry.classification.environment import PROJECT_ROOT
from affect_geometry.classification.protocol import digest, parse_strict
from affect_geometry.data.classification_source import read_classification
from affect_geometry.data.neuron_transfer import child_seed, normalize_text

CLASSIFICATION_REPO = "kokolamba/rq2-goemotions-single-label-olmo2"
CLASSIFICATION_REVISION = "04c26868cb2b16ab127d9182e8d06264e13dd698"


def classification_directory(cache, token):
    from huggingface_hub import snapshot_download

    full = PROJECT_ROOT / "outputs/exp2_classification/olmo2/full"
    for root in (full, full / "hf_snapshot" / CLASSIFICATION_REVISION):
        if (root / "manifest.json").is_file():
            return root
    return snapshot_download(
        CLASSIFICATION_REPO,
        repo_type="dataset",
        revision=CLASSIFICATION_REVISION,
        token=token,
        local_dir=cache / "exp6-exp2" / CLASSIFICATION_REVISION,
        allow_patterns=["manifest.json", "data/*.parquet"],
    )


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
    exclude_ids = old_ids.union(discovery.index)
    excluded_text = set(rows.loc[rows.sample_id.isin(exclude_ids), "normalized_text_hash"])
    eligible = rows.loc[
        ~rows.sample_id.isin(exclude_ids)
        & ~rows.normalized_text_hash.isin(excluded_text)
        & rows.source_split.isin(("validation", "test"))
    ]
    for row in eligible.to_dict("records"):
        if (parse_strict(row["raw_response"]) == row["emotion"]) != bool(row["correct"]):
            raise ValueError("Archived EXP2 strict outcome disagrees with its response")
    return eligible, audit


def ordered_stratum(rows, split, outcome, seed):
    stratum = rows.loc[rows.source_split.eq(split) & rows.correct.eq(outcome)].sort_values(
        "sample_id"
    )
    rng = np.random.default_rng(child_seed(seed, "exp6", split, outcome))
    return stratum.iloc[rng.permutation(len(stratum))].to_dict("records")
