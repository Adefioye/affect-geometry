"""Run community-union and training-top-five-union replays from a frozen Hub archive."""

import argparse
import json
from pathlib import Path

from affect_geometry.classification.environment import PROJECT_ROOT, load_hf_token
from affect_geometry.data.neuron_replay import (
    DEFAULT_FOLDER,
    DEFAULT_REPO,
    ReplaySource,
    download_replay_source,
)
from affect_geometry.experiments.neuron_replay import (
    NeuronReplayExperiment,
    ReplayConfig,
    replay_plan,
)
from affect_geometry.logging import configure_file_logging, get_logger


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--source-folder", default=DEFAULT_FOLDER)
    parser.add_argument("--revision", default="main", help="Resolved and pinned on the first run")
    parser.add_argument("--source-dir", type=Path, help="Use an already downloaded archive offline")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "outputs/hub-downloads")
    parser.add_argument("--run-id", default=ReplayConfig.run_id)
    parser.add_argument("--output-root", default=str(PROJECT_ROOT / "outputs/neuron-replays"))
    parser.add_argument("--experiments", choices=("both", "community", "top5"), default="both")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1, 1.5, 2])
    parser.add_argument(
        "--transfer-only", action="store_true", help="Skip the training top-five mask condition"
    )
    parser.add_argument(
        "--condition-batch-size", type=int, default=ReplayConfig.condition_batch_size
    )
    parser.add_argument("--score-batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--baseline-checks", type=int, default=2)
    parser.add_argument("--report-every", type=int, default=10)
    parser.add_argument(
        "--dry-run", action="store_true", help="Download/verify inputs and print workload"
    )
    args = parser.parse_args(argv)
    config = ReplayConfig(
        run_id=args.run_id,
        output_root=args.output_root,
        alphas=tuple(args.alphas),
        experiments=("community", "top5") if args.experiments == "both" else (args.experiments,),
        transfer_only=args.transfer_only,
        condition_batch_size=args.condition_batch_size,
        score_batch_size=args.score_batch_size,
        device=args.device,
        baseline_checks=args.baseline_checks,
        report_every=args.report_every,
    )
    configure_file_logging(PROJECT_ROOT / "logs" / f"olmo-2__{config.run_id}", "neuron_replays")
    token = load_hf_token()
    try:
        hub = None
        if args.source_dir is not None:
            source_dir = args.source_dir
        else:
            revision = args.revision
            previous = config.root / "manifest.json"
            if previous.exists() and revision == "main":
                prior_hub = json.loads(previous.read_text())["source"]["hub"]
                if prior_hub is not None:
                    if (prior_hub["repo_id"], prior_hub["folder"]) != (
                        args.repo_id,
                        args.source_folder,
                    ):
                        raise ValueError("Replay source changed; choose a new run ID")
                    revision = prior_hub["revision"]
            source_dir, hub = download_replay_source(
                args.cache_dir,
                args.repo_id,
                args.source_folder,
                revision,
                token,
            )
        source = ReplaySource(source_dir, hub)
        print(json.dumps(replay_plan(source, config), indent=2), flush=True)
        if args.dry_run:
            print(f"Verified source: {source.root}\nPlanned outputs: {config.root}", flush=True)
            return
        experiment = NeuronReplayExperiment(source, config)
        experiment.run()
        print(f"Completed requested replay experiments: {config.root / 'metrics.csv'}", flush=True)
        print(f"Report: {config.root / 'report.md'}", flush=True)
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        if token:
            message = message.replace(token, "[REDACTED]")
        get_logger().error("replay.failed %s", message)
        raise SystemExit(message) from None


if __name__ == "__main__":
    main()
