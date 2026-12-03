"""Load the original top-five neuron union for each EXP8 model."""

import json
from dataclasses import dataclass

from affect_geometry.classification.environment import PROJECT_ROOT
from affect_geometry.data.donor_retrieval import MASK_FILES
from affect_geometry.data.neuron_replay import (
    DEFAULT_FOLDER,
    DEFAULT_REPO,
    ReplayDiscoverySource,
    download_replay_source,
)
from affect_geometry.persistence.correctness_geometry import checksum


@dataclass(frozen=True)
class TransferMask:
    members: tuple
    widths: dict
    label_paths: dict
    native_config: dict
    provenance: dict


def load_transfer_mask(population, cache, token, exp5_dir=None, exp5_revision="main"):
    model = population.model
    if model == "olmo2":
        hub = None
        local = PROJECT_ROOT / "olmo-2" / "exp5-olmo2-v3-fidelity"
        if exp5_dir is None and exp5_revision == "main" and local.is_dir():
            exp5_dir = local
        if exp5_dir is None:
            exp5_dir, hub = download_replay_source(
                cache, DEFAULT_REPO, DEFAULT_FOLDER, exp5_revision, token, discovery_only=True
            )
        source = ReplayDiscoverySource(exp5_dir, hub)
        if source.source_manifest != population.source_model:
            raise ValueError("OLMo EXP5 attribution belongs to a different model or protocol")
        return TransferMask(
            source.neuron_sets["top5"],
            source.widths,
            source.label_paths,
            {k: source.config[k] for k in ("dtype", "label_prefix", "stop_token_id")},
            dict(experiment="exp5", **source.provenance),
        )

    root = population.exp6_root
    mask, architecture, label_paths = (json.loads((root / name).read_text()) for name in MASK_FILES)
    widths = {int(k): v for k, v in architecture["mlp_widths"].items()}
    members = tuple(sorted(tuple(pair) for pair in mask["training_neuron_union"]))
    if (
        not members
        or len(set(members)) != len(members)
        or any(
            layer not in widths or not 0 <= channel < widths[layer] for layer, channel in members
        )
        or {layer for layer, _ in members} != set(widths)
    ):
        raise ValueError("Invalid EXP6 training neuron union")
    apertus = model == "apertus"
    return TransferMask(
        members,
        widths,
        label_paths,
        dict(
            dtype=population.source_model["dtype"],
            stop_token_id=68 if apertus else None,
            label_prefix="" if apertus else " ",
            use_archived_prompts=apertus,
        ),
        dict(
            experiment="exp6",
            hub=population.exp6_hub,
            artifacts={name: checksum(root / name) for name in MASK_FILES},
        ),
    )
