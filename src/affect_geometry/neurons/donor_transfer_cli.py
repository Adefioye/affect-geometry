"""Command line entry points for EXP7 retrieval and EXP8 activation transfer."""

import argparse
import json
from functools import partial
from pathlib import Path

from affect_geometry.classification.environment import (
    PROJECT_ROOT,
    load_hf_token,
    require_model_access,
)
from affect_geometry.data.activation_scaling import classification_directory
from affect_geometry.data.donor_retrieval import (
    EXP6_RUNS,
    DonorPopulation,
    exp6_directory,
    load_donors,
    save_donors,
)
from affect_geometry.logging import configure_file_logging


def _parser(description, stage):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", choices=EXP6_RUNS, required=True)
    parser.add_argument("--classification-dir", type=Path, help="Full EXP2 prediction snapshot")
    parser.add_argument("--exp6-dir", type=Path, help="Completed local EXP6 archive")
    parser.add_argument("--exp6-revision", default="main", help="EXP6 dataset commit or branch")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "outputs/hub-downloads")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs" / stage)
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without inference")
    return parser


def _inputs(args, token, *, with_mask=False):
    classification = args.classification_dir or classification_directory(
        args.cache_dir, token, args.model
    )
    exp6, hub = exp6_directory(
        args.model, args.cache_dir, token, args.exp6_dir, args.exp6_revision, with_mask=with_mask
    )
    return DonorPopulation(args.model, classification, exp6, hub)


def retrieval_main(argv=None):
    from affect_geometry.embeddings.donor_retrieval import (
        MAX_LENGTH,
        MODEL_ID,
        REVISION,
        encode_comments,
    )

    parser = _parser("EXP7 same-gold training donor selection", "exp7")
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    if args.embedding_batch_size < 1:
        parser.error("--embedding-batch-size must be positive")
    token = load_hf_token()
    population = _inputs(args, token)
    print(json.dumps(population.provenance, indent=2), flush=True)
    if args.dry_run:
        return
    root = args.output_root / args.model
    embedding = dict(
        model_id=MODEL_ID,
        revision=REVISION,
        max_length=MAX_LENGTH,
        pooling="attention-mask mean with L2 normalization",
        device=args.embedding_device,
        batch_size=args.embedding_batch_size,
    )
    configure_file_logging(
        PROJECT_ROOT / "logs" / f"{args.model}__exp7", "exp7", model=args.model, output=root
    )
    path = save_donors(
        root,
        population,
        embedding,
        partial(
            encode_comments, batch_size=args.embedding_batch_size, device=args.embedding_device
        ),
    )
    print(f"EXP7 donor mappings: {path}", flush=True)


def transfer_main(argv=None):
    from affect_geometry.data.donor_transfer import load_transfer_mask
    from affect_geometry.experiments.donor_transfer import DonorTransferExperiment

    parser = _parser("EXP8 donor-based neuron activation transfer", "exp8")
    parser.add_argument("--exp7-dir", type=Path, help="Completed EXP7 run for this model")
    parser.add_argument("--exp5-dir", type=Path, help="Local OLMo EXP5 discovery archive")
    parser.add_argument(
        "--exp5-revision", default="main", help="OLMo EXP5 dataset commit or branch"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--condition-batch-size", type=int, default=32)
    parser.add_argument("--score-batch-size", type=int, default=32)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args(argv)
    token = load_hf_token()
    exp7 = args.exp7_dir or PROJECT_ROOT / "outputs/exp7" / args.model
    previous = exp7 / "manifest.json"
    # Use the EXP7 archive commit by default even if the Hub branch has advanced.
    if args.exp6_dir is None and args.exp6_revision == "main" and previous.is_file():
        hub = json.loads(previous.read_text()).get("exp6_hub")
        if hub:
            args.exp6_revision = hub["revision"]
    population = _inputs(args, token, with_mask=True)
    mask = load_transfer_mask(population, args.cache_dir, token, args.exp5_dir, args.exp5_revision)
    if args.dry_run:
        pairs, provenance = load_donors(exp7, population)
        print(
            json.dumps(
                dict(donor_rows=len(pairs), neurons=len(mask.members), **provenance), indent=2
            )
        )
        return
    require_model_access(args.model, token)
    root = args.output_root / args.model
    configure_file_logging(
        PROJECT_ROOT / "logs" / f"{args.model}__exp8", "exp8", model=args.model, output=root
    )
    experiment = DonorTransferExperiment(
        root,
        population,
        mask,
        exp7,
        device=args.device,
        condition_batch_size=args.condition_batch_size,
        score_batch_size=args.score_batch_size,
    )
    print(f"EXP8 metrics: {experiment.run(validation_only=args.validation_only) / 'metrics.csv'}")
