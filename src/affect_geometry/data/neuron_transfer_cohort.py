"""Import only a prior EXP5 frozen test cohort, without reusing experimental outcomes."""

import json
from pathlib import Path

import pandas as pd

from affect_geometry.persistence.correctness_geometry import checksum, fingerprint


def read_frozen_test_cohort(root, source, source_manifest, config):
    root = Path(root)
    names = ("manifest.json", "frozen.json", "test.parquet", "checkpoints/freeze.json")
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise ValueError(f"Frozen test cohort is missing files: {missing}")
    hashes = {name: checksum(root / name) for name in names}
    manifest = json.loads((root / "manifest.json").read_text())
    frozen = json.loads((root / "frozen.json").read_text())
    checkpoint = json.loads((root / "checkpoints/freeze.json").read_text())
    for name in ("frozen.json", "test.parquet"):
        if checkpoint.get("artifacts", {}).get(name) != hashes[name]:
            raise ValueError(f"Frozen test cohort checksum mismatch: {name}")
    payload = frozen["payload"]
    if frozen.get("fingerprint") != fingerprint(payload):
        raise ValueError("Frozen test cohort fingerprint mismatch")
    if manifest.get("source_manifest") != source_manifest:
        raise ValueError("Frozen test cohort EXP2 source/model/protocol differs")
    previous_config = payload["config"]
    if previous_config != manifest.get("config"):
        raise ValueError("Frozen test cohort configuration differs from its manifest")
    if any(previous_config.get(key) != getattr(config, key) for key in ("model_id", "dtype")):
        raise ValueError("Frozen test cohort model/dtype differs")

    ids = payload["test_ids"]
    saved = pd.read_parquet(root / "test.parquet")
    required = {
        "sample_id",
        "source_split",
        "text",
        "text_hash",
        "emotion",
        "prompt_hash",
        "rendered_prompt",
        "correct",
        "raw_response",
        "generated_token_ids",
    }
    if required - set(saved):
        raise ValueError(f"Frozen test cohort missing columns: {sorted(required - set(saved))}")
    if (
        not ids
        or len(set(ids)) != len(ids)
        or saved.sample_id.isna().any()
        or saved.sample_id.duplicated().any()
        or set(saved.sample_id) != set(ids)
        or len(saved) != len(ids)
    ):
        raise ValueError("Frozen test cohort IDs are empty, duplicated, or inconsistent")
    if not saved.source_split.eq("test").all() or saved.correct.isna().any():
        raise ValueError("Frozen test cohort contains non-test rows or missing correctness")
    cap = config.test_per_outcome
    if saved.correct.value_counts().to_dict() != {True: cap, False: cap}:
        raise ValueError(f"Frozen test cohort must contain exactly {cap} rows per outcome")
    lookup = source.set_index("sample_id")
    if not set(ids).issubset(lookup.index):
        raise ValueError("Frozen test cohort IDs are absent from the current EXP2 source")
    for row in saved.to_dict("records"):
        current = lookup.loc[row["sample_id"]]
        for key in sorted(required - {"sample_id", "generated_token_ids"}):
            if row[key] != current[key]:
                raise ValueError(f"Frozen test cohort source mismatch: {row['sample_id']} {key}")
        if list(row["generated_token_ids"]) != list(current.generated_token_ids):
            raise ValueError(f"Frozen test cohort token mismatch: {row['sample_id']}")
    return ids, dict(
        source_run_id=previous_config["run_id"],
        source_directory=str(root),
        files_sha256=hashes,
        test_ids=ids,
        correct=cap,
        incorrect=cap,
        policy="exact prior cohort; recheck native baselines; never replace IDs",
    )
