"""Reproduce EXP2 generation, then add independently checkpointed membership."""

import importlib.metadata
import json
from pathlib import Path

from affect_geometry.logging import get_logger

from .inference import Generator
from .membership import MembershipScorer, add_membership
from .pipeline import classify
from .protocol import EMOTIONS, digest
from .reporting import report
from .storage import atomic_json


def compare_reference(reference, rows, root):
    """Report aggregate equality and paired outcome changes, including partial runs."""
    import pandas as pd

    current = {r["sample_id"]: r for r in rows}
    if len(current) != len(rows) or set(current) != {r["sample_id"] for r in reference.records}:
        raise ValueError("Fresh and reference source populations differ")
    pairs = []
    for old in reference.records:
        new = current[old["sample_id"]]
        if any(new[k] != old[k] for k in ("source_split", "source_row", "emotion", "text_hash")):
            raise ValueError("Fresh and reference source attributes differ")
        done = new["status"] == "completed"
        if done and (
            new["prompt_hash"] != old["prompt_hash"]
            or new["rendered_prompt"] != old["rendered_prompt"]
        ):
            raise ValueError("Fresh prompt differs from archived prompt")
        pairs.append(
            dict(
                sample_id=old["sample_id"],
                split=old["source_split"],
                emotion=old["emotion"],
                completed=done,
                reference_strict=old["correct"],
                fresh_strict=new.get("correct"),
                reference_relaxed=old["compat_correct"],
                fresh_relaxed=new.get("compat_correct"),
                strict_changed=(new["correct"] != old["correct"]) if done else None,
                relaxed_changed=(new["compat_correct"] != old["compat_correct"]) if done else None,
                response_changed=(new["raw_response"] != old["raw_response"]) if done else None,
                tokens_changed=(new["generated_token_ids"] != old["generated_token_ids"])
                if done
                else None,
                batch_size_changed=(new["inference_batch_size"] != old["inference_batch_size"])
                if done
                else None,
            )
        )
    frame = pd.DataFrame(pairs)
    destination = Path(root) / "comparison"
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination / "sample_comparison.csv", index=False)
    summaries = []
    for split in ("all", *reference.splits):
        for emotion in ("all", *EMOTIONS):
            group = frame
            if split != "all":
                group = group[group.split.eq(split)]
            if emotion != "all":
                group = group[group.emotion.eq(emotion)]
            paired = group[group.completed]
            complete = len(paired) == len(group)
            for metric in ("strict", "relaxed"):
                before = int(paired[f"reference_{metric}"].sum())
                after = int(paired[f"fresh_{metric}"].sum())
                summaries.append(
                    dict(
                        model=reference.model,
                        split=split,
                        emotion=emotion,
                        metric=metric,
                        n_expected=len(group),
                        n_completed=len(paired),
                        complete=complete,
                        reference_correct=before,
                        fresh_correct=after,
                        reference_accuracy_pct=100 * before / len(paired) if len(paired) else None,
                        fresh_accuracy_pct=100 * after / len(paired) if len(paired) else None,
                        delta_percentage_points=100 * (after - before) / len(paired)
                        if len(paired)
                        else None,
                        same_accuracy=(before == after) if complete and len(group) else None,
                        changed_sample_outcomes=int(paired[f"{metric}_changed"].sum()),
                    )
                )
    pd.DataFrame(summaries).to_csv(destination / "accuracy_comparison.csv", index=False)
    atomic_json(
        destination / "status.json",
        dict(
            generation_complete=bool(frame.completed.all()),
            membership_completed=sum(r.get("membership_status") == "completed" for r in rows),
            membership_complete=all(r.get("membership_status") == "completed" for r in rows),
            strict_same_accuracy=sum(r.get("correct") is True for r in rows)
            == sum(r["correct"] for r in reference.records)
            if frame.completed.all()
            else None,
            relaxed_same_accuracy=sum(r.get("compat_correct") is True for r in rows)
            == sum(r["compat_correct"] for r in reference.records)
            if frame.completed.all()
            else None,
            strict_changed_samples=int(frame.strict_changed.sum()),
            relaxed_changed_samples=int(frame.relaxed_changed.sum()),
            changed_responses=int(frame.response_changed.sum()),
            changed_token_sequences=int(frame.tokens_changed.sum()),
            changed_batch_sizes=int(frame.batch_size_changed.sum()),
        ),
    )
    return summaries


def reproduce(
    reference,
    root,
    *,
    token=None,
    score_batch_size=32,
    device=None,
    allow_version_drift=False,
    generator_factory=Generator,
    scorer_factory=MembershipScorer,
):
    root = Path(root)
    baseline = reference.manifest
    versions = {name: importlib.metadata.version(name) for name in baseline["versions"]}
    if versions != baseline["versions"] and not allow_version_drift:
        raise ValueError(
            f"Install the archived versions first: {baseline['versions']}. "
            "Use --allow-version-drift only for an explicitly different environment."
        )
    source = Path(__file__).parent
    manifest = dict(
        baseline,
        run_id=root.name,
        code_hash=digest("".join(p.read_text() for p in sorted(source.glob("*.py")))),
        versions=versions,
        device=device or baseline["device"],
        reference=reference.provenance,
        experiment="exp2_membership_reproduction_v1",
        preserve_batch_context=True,
        reuse_archived_rendered_prompts=True,
        membership_top1=True,
        score_batch_size=score_batch_size,
        allow_version_drift=allow_version_drift,
    )
    if reference.split:
        manifest.update(
            split=reference.split,
            sample_ids_hash=reference.sample_ids_hash,
            batch_start_offset=reference.batch_start_offset,
        )
    previous = root / "manifest.json"
    if previous.exists() and json.loads(previous.read_text()) != manifest:
        raise ValueError("Reproduction settings changed; choose a new run directory")
    generator = generator_factory(
        baseline["model_id"],
        baseline["model_revision"],
        baseline["chat"],
        dtype=baseline["dtype"],
        device=manifest["device"],
        max_new_tokens=baseline["max_new_tokens"],
        token=token,
        use_saved_prompts=True,
    )
    if generator.template != baseline["chat_template"]:
        raise ValueError("Native tokenizer chat template differs from archived template")
    scorer = scorer_factory(generator, batch_size=score_batch_size)
    metadata = scorer.metadata()
    paths = root / "membership_paths.json"
    if paths.exists() and json.loads(paths.read_text()) != metadata:
        raise ValueError("Canonical membership paths changed")
    atomic_json(paths, metadata)
    generated = classify(reference.rows, generator, root, manifest)
    if reference.split:
        compare_reference(reference, generated, root)
        get_logger().info(
            "classification.comparison.ready model=%s split=%s", reference.model, reference.split
        )
    try:
        rows = add_membership(generated, scorer, root, manifest)
    finally:
        # add_membership exports all committed scores, including on interruption.
        import pyarrow.parquet as pq

        rows = [
            row
            for split in reference.splits
            for row in pq.read_table(root / "dataset" / f"{split}.parquet").to_pylist()
        ]
        compare_reference(reference, rows, root)
        report(root, rows, baseline["model_id"], root.name, split=reference.split)
    if any(r["status"] != "completed" or r["membership_status"] != "completed" for r in rows):
        raise RuntimeError("Partial generation or membership run; resume with the same command")
    get_logger().info(
        "classification.membership.complete model=%s samples=%d", reference.model, len(rows)
    )
    return rows
