"""Run EXP6 donor-free activation scaling on frozen OLMo-2 inputs."""

import argparse
import json
from pathlib import Path

from affect_geometry.classification.environment import PROJECT_ROOT, load_hf_token
from affect_geometry.data.activation_scaling import classification_directory, load_population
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Local frozen EXP5 archive")
    parser.add_argument("--classification-dir", type=Path, help="Local or published EXP2 snapshot")
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--source-folder", default=DEFAULT_FOLDER)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "outputs/hub-downloads")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs/exp6")
    parser.add_argument("--run-id", default=ScalingConfig.run_id)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-outcome", type=int, default=100, help="Per split and strict outcome")
    parser.add_argument("--head-gains", type=float, nargs="+", default=GAINS)
    parser.add_argument("--neuron-gains", type=float, nargs="+", default=GAINS)
    parser.add_argument(
        "--heads-per-layer", type=int, help="Cap the head union by training top-five frequency"
    )
    parser.add_argument("--condition-batch-size", type=int, default=32)
    parser.add_argument("--score-batch-size", type=int, default=32)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Audit inputs without loading OLMo-2"
    )
    args = parser.parse_args(argv)
    config = ScalingConfig(
        output_root=args.output_root,
        run_id=args.run_id,
        device=args.device,
        seed=args.seed,
        per_outcome=args.per_outcome,
        head_gains=tuple(args.head_gains),
        neuron_gains=tuple(args.neuron_gains),
        heads_per_layer=args.heads_per_layer,
        condition_batch_size=args.condition_batch_size,
        score_batch_size=args.score_batch_size,
    )
    token = load_hf_token()
    source_dir, hub = args.source_dir, None
    if source_dir is None:
        revision = args.revision
        previous = config.root / "manifest.json"
        if previous.is_file() and revision == "main":
            archived = json.loads(previous.read_text())["source"]["hub"]
            if archived:
                if (archived["repo_id"], archived["folder"]) != (args.repo_id, args.source_folder):
                    raise ValueError("EXP5 Hub source changed; use a new run ID")
                revision = archived["revision"]
        source_dir, hub = download_replay_source(
            args.cache_dir, args.repo_id, args.source_folder, revision, token, discovery_only=True
        )
    source = ReplayDiscoverySource(source_dir, hub)
    classification = args.classification_dir or classification_directory(args.cache_dir, token)
    population, audit = load_population(classification, source)
    print(json.dumps(workload(source, population, config), indent=2), flush=True)
    if not args.dry_run:
        configure_file_logging(PROJECT_ROOT / "logs" / f"olmo-2__{config.run_id}", "exp6")
        experiment = ActivationScalingExperiment(source, population, audit, config)
        root = experiment.run(validation_only=args.validation_only)
        print(f"EXP6 metrics: {root / 'metrics.csv'}", flush=True)
