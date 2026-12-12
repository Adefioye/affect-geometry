"""Run EXP6 donor-free activation scaling for OLMo 2, Gemma 2 9B, or Apertus 8B."""

import argparse
import json
from pathlib import Path

from affect_geometry.classification.environment import (
    PROJECT_ROOT,
    load_hf_token,
    require_model_access,
)
from affect_geometry.data.activation_scaling import (
    EXP3_FOLDER,
    EXP3_REPOS,
    classification_directory,
    download_exp3_source,
    load_exp3_scaling_source,
    load_population,
)
from affect_geometry.data.neuron_replay import (
    DEFAULT_FOLDER,
    DEFAULT_REPO,
    ReplayDiscoverySource,
    download_replay_source,
)
from affect_geometry.experiments.activation_scaling import (
    GAINS,
    ActivationScalingExperiment,
    ScalingConfig,
    workload,
)
from affect_geometry.logging import configure_file_logging

MODEL_SLUGS = {"olmo2": "olmo-2", "gemma2": "gemma2-9b", "apertus": "apertus-8b"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_SLUGS, default="olmo2")
    parser.add_argument("--source-dir", type=Path, help="Local EXP5 or EXP3 source archive")
    parser.add_argument("--classification-dir", type=Path, help="Local or published EXP2 snapshot")
    parser.add_argument("--repo-id")
    parser.add_argument("--source-folder")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "outputs/hub-downloads")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs/exp6")
    parser.add_argument("--run-id")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-outcome", type=int, default=100, help="Per split and strict outcome")
    parser.add_argument("--head-gains", type=float, nargs="+", help="Grid for OLMo 2 and Gemma 2")
    parser.add_argument("--neuron-gains", type=float, nargs="+", default=GAINS)
    parser.add_argument(
        "--heads-per-layer", type=int, help="Cap the head union by training top-five frequency"
    )
    parser.add_argument("--condition-batch-size", type=int, default=32)
    parser.add_argument("--score-batch-size", type=int, default=32)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Audit inputs without loading weights"
    )
    args = parser.parse_args(argv)
    apertus = args.model == "apertus"
    if apertus and (args.head_gains is not None or args.heads_per_layer is not None):
        parser.error("Apertus uses neuron-only scaling; omit --head-gains and --heads-per-layer")
    if args.head_gains == [1.0]:
        parser.error("--head-gains requires at least one non-baseline gain")
    from_exp3 = args.model in EXP3_REPOS
    slug = MODEL_SLUGS[args.model]
    repo_id = args.repo_id or EXP3_REPOS.get(args.model, DEFAULT_REPO)
    folder = args.source_folder or (EXP3_FOLDER if from_exp3 else DEFAULT_FOLDER)
    config = ScalingConfig(
        output_root=args.output_root,
        run_id=args.run_id
        or (f"exp6-{slug}-activation-scaling" if from_exp3 else ScalingConfig.run_id),
        device=args.device,
        seed=args.seed,
        per_outcome=args.per_outcome,
        head_gains=(1.0,) if apertus else tuple(args.head_gains or GAINS),
        neuron_gains=tuple(args.neuron_gains),
        heads_per_layer=args.heads_per_layer,
        condition_batch_size=args.condition_batch_size,
        score_batch_size=args.score_batch_size,
    )
    token = load_hf_token()
    if not args.dry_run:
        require_model_access(args.model, token)
        configure_file_logging(
            PROJECT_ROOT / "logs" / f"{slug}__{config.run_id}",
            "exp6",
            model=args.model,
            run_id=config.run_id,
            output=config.root,
        )
    source_dir, hub = args.source_dir, None
    if source_dir is None:
        revision = args.revision
        previous = config.root / "manifest.json"
        if previous.is_file() and revision == "main":
            archived = json.loads(previous.read_text())["source"]["hub"]
            if archived:
                if (archived["repo_id"], archived["folder"]) != (repo_id, folder):
                    raise ValueError("EXP6 Hub source changed; use a new run ID")
                revision = archived["revision"]
        if from_exp3:
            source_dir, hub = download_exp3_source(args.cache_dir, repo_id, folder, revision, token)
        else:
            source_dir, hub = download_replay_source(
                args.cache_dir, repo_id, folder, revision, token, discovery_only=True
            )
    classification = args.classification_dir or classification_directory(
        args.cache_dir, token, args.model
    )
    if from_exp3:
        source, population, audit = load_exp3_scaling_source(
            source_dir, hub, classification, config.seed, args.model
        )
    else:
        source = ReplayDiscoverySource(source_dir, hub)
        population, audit = load_population(classification, source)
    print(json.dumps(workload(source, population, config), indent=2), flush=True)
    if not args.dry_run:
        experiment = ActivationScalingExperiment(source, population, audit, config)
        root = experiment.run(validation_only=args.validation_only)
        print(f"EXP6 metrics: {root / 'metrics.csv'}", flush=True)
