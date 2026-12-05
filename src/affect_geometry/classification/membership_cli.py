"""Re-run EXP2 with membership top-1 and compare generation against pinned Hub results."""

import argparse
import json
import re
from pathlib import Path

from affect_geometry.logging import configure_file_logging, get_logger

from .data import EXPECTED
from .environment import PROJECT_ROOT, load_hf_token, require_model_access
from .reference import BASELINES, ClassificationReference, download_reference, reference_directory
from .reproduction import reproduce


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=BASELINES, action="append", help="Default: all three")
    parser.add_argument("--split", choices=EXPECTED, help="Reproduce a single split. Default: all")
    parser.add_argument("--plan", action="store_true", help="Verify inputs and print run settings")
    parser.add_argument("--offline", action="store_true", help="Use existing reference snapshots")
    parser.add_argument(
        "--reference-cache", type=Path, default=PROJECT_ROOT / "outputs/exp2_classification"
    )
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "outputs/exp2_classification_membership"
    )
    parser.add_argument("--run-id", help="Default: membership-top1[-SPLIT]-v1")
    parser.add_argument("--score-batch-size", type=int, default=32)
    parser.add_argument("--device", help="Default: original archived device setting")
    parser.add_argument(
        "--allow-version-drift",
        action="store_true",
        help="Explicitly permit different installed package versions",
    )
    args = parser.parse_args(argv)
    split_suffix = f"-{args.split}" if args.split else ""
    args.run_id = args.run_id or f"membership-top1{split_suffix}-v1"
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.run_id) or args.score_batch_size < 1:
        parser.error("Use a lowercase filesystem-safe run ID and positive score batch size")
    token = load_hf_token()
    models = list(dict.fromkeys(args.model or BASELINES))
    for model in models:
        configure_file_logging(PROJECT_ROOT / "logs" / f"{model}-{args.run_id}", "exp2_membership")
        try:
            root = (
                reference_directory(args.reference_cache, model)
                if args.offline
                else download_reference(args.reference_cache, model, token, split=args.split)
            )
            source = ClassificationReference(root, model, split=args.split)
            destination = args.output_root / model / args.run_id
            print(
                json.dumps(
                    dict(
                        model=model,
                        reference=source.provenance,
                        samples=len(source.rows),
                        splits=source.splits,
                        generation_batch_size=source.manifest["batch_size"],
                        generation_batch_start_offset=source.batch_start_offset,
                        score_batch_size=args.score_batch_size,
                        labels_per_prompt=28,
                        expected_versions=source.manifest["versions"],
                        output=str(destination),
                        archived_prompts=True,
                        upload=False,
                    ),
                    indent=2,
                ),
                flush=True,
            )
            if args.plan:
                continue
            require_model_access(model, token)
            reproduce(
                source,
                destination,
                token=token,
                score_batch_size=args.score_batch_size,
                device=args.device,
                allow_version_drift=args.allow_version_drift,
            )
            print(f"Completed {model}: {destination / 'analyses/summary.csv'}", flush=True)
            print(
                f"Strict/relaxed comparison: {destination / 'comparison/accuracy_comparison.csv'}",
                flush=True,
            )
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            if token:
                message = message.replace(token, "[REDACTED]")
            get_logger().error("classification.membership.failed %s", message)
            raise SystemExit(message) from None


if __name__ == "__main__":
    main()
