"""Upload completed EXP2 membership outputs to each model's existing Hugging Face dataset."""

import argparse
import re
from pathlib import Path

from affect_geometry.classification.data import EXPECTED
from affect_geometry.classification.environment import PROJECT_ROOT, load_hf_token
from affect_geometry.classification.reference import BASELINES
from affect_geometry.logging import configure_file_logging, get_logger
from affect_geometry.persistence.classification_membership import (
    preflight_membership_upload,
    prepare_membership_upload,
    publish_membership_upload,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=BASELINES, action="append", help="Default: all three")
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "outputs/exp2_classification_membership"
    )
    parser.add_argument(
        "--split",
        choices=("all", *EXPECTED),
        help="Default: test, or use the selected run's manifest when --run-id is supplied",
    )
    parser.add_argument("--run-id", help="Default: membership-top1-test-v1 for the test split")
    parser.add_argument("--dry-run", action="store_true", help="Validate locally; no Hub requests")
    args = parser.parse_args(argv)
    if args.run_id is None:
        args.split = args.split or "test"
        suffix = "" if args.split == "all" else f"-{args.split}"
        args.run_id = f"membership-top1{suffix}-v1"
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.run_id):
        parser.error("Use a lowercase filesystem-safe run ID")
    configure_file_logging(
        PROJECT_ROOT / "logs" / f"exp2-membership-upload-{args.run_id}",
        "upload_classification_membership",
    )
    token = load_hf_token()
    try:
        # Validate ALL selected models before publishing any of them.
        plans = [
            prepare_membership_upload(
                args.output_root / model / args.run_id, model, expected_split=args.split
            )
            for model in dict.fromkeys(args.model or BASELINES)
        ]
        for plan in plans:
            size = sum(p.stat().st_size for p in plan.files)
            print(
                f"{plan.model}: {plan.root}\n  -> {plan.url}\n"
                f"  {len(plan.files)} result files + upload_manifest.json; "
                f"{size / 1024**2:.1f} MiB",
                flush=True,
            )
        if args.dry_run:
            print("Dry run complete: no Hugging Face requests or uploads.", flush=True)
            return
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi(token=token)
        remotes = [preflight_membership_upload(plan, api, hf_hub_download) for plan in plans]
        for plan, remote in zip(plans, remotes, strict=True):
            result = publish_membership_upload(plan, api, hf_hub_download, remote)
            print(f"Verified upload: {result['url']}", flush=True)
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        if token:
            message = message.replace(token, "[REDACTED]")
        get_logger().error("classification.membership.upload_failed %s", message)
        raise SystemExit(message) from None


if __name__ == "__main__":
    main()
