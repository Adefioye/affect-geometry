"""Pinned EXP2 result inputs, kept separate from fresh inference outputs."""

import hashlib
import json
import re
from pathlib import Path

from .data import EXPECTED
from .protocol import MODELS, PROTOCOL, digest, prompt, score

BASELINES = {
    "gemma2": "cbe0b8e3dd8df548fac272246f70a291a2c74e1a",
    "olmo2": "04c26868cb2b16ab127d9182e8d06264e13dd698",
    "apertus": "d61972e561c168e9be9fb55b29208999acf2c00f",
}
SOURCE_COLUMNS = (
    "id",
    "text",
    "labels",
    "sample_id",
    "source_split",
    "source_row",
    "text_hash",
    "label_id",
    "emotion",
)


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def reference_directory(cache, model):
    return Path(cache) / model / "full/hf_snapshot" / BASELINES[model]


def download_reference(cache, model, token):
    from huggingface_hub import snapshot_download

    root = reference_directory(cache, model)
    snapshot_download(
        f"kokolamba/exp2-goemotions-single-label-{model}",
        repo_type="dataset",
        revision=BASELINES[model],
        token=token,
        local_dir=root,
        allow_patterns=["manifest.json", "data/*.parquet"],
    )
    return root


class ClassificationReference:
    def __init__(self, root, model):
        import pyarrow.parquet as pq

        self.root, self.model = Path(root), model
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        manifest = self.manifest
        if (
            (manifest["model_id"], manifest["chat"]) != MODELS[model]
            or manifest["protocol"] != PROTOCOL
            or manifest["pilot_limit"]
            or manifest.get("split")
            or manifest["do_sample"]
            or manifest["num_beams"] != 1
            or manifest["max_new_tokens"] != 10
            or manifest["batch_size"] != 32
            or not all(
                re.fullmatch(r"[a-f0-9]{40}", manifest[k])
                for k in ("model_revision", "dataset_revision")
            )
        ):
            raise ValueError("Reference is not the original complete EXP2 protocol")
        paths = [self.root / "manifest.json"]
        self.records = []
        for split, n in EXPECTED.items():
            files = sorted((self.root / "data").glob(f"{split}-*.parquet"))
            if not files:
                raise ValueError(f"Missing reference {split} Parquet files")
            rows = [row for path in files for row in pq.read_table(path).to_pylist()]
            if len(rows) != n or any(r["source_split"] != split for r in rows):
                raise ValueError(f"Incomplete reference {split} population")
            if len({r["source_row"] for r in rows}) != n:
                raise ValueError("Duplicate reference source rows")
            self.records.extend(sorted(rows, key=lambda r: r["source_row"]))
            paths.extend(files)
        ids = [r["sample_id"] for r in self.records]
        if len(set(ids)) != len(ids) or digest("\n".join(ids)) != manifest["sample_ids_hash"]:
            raise ValueError("Reference population/order differs from original run")
        for index, row in enumerate(self.records):
            parsed = score(row["raw_response"], row["emotion"])
            payload, order = prompt(row, manifest["seed"])
            if (
                row["status"] != "completed"
                or any(row[k] != parsed[k] for k in ("correct", "compat_correct"))
                or row["text_hash"] != digest(row["text"])
                or row["prompt_hash"] != digest(row["rendered_prompt"])
                or row["label_order"] != order
                or payload not in row["rendered_prompt"]
                or row["inference_batch_size"] != min(32, len(ids) - (index // 32) * 32)
            ):
                raise ValueError("Reference outcomes or rendered prompts are inconsistent")
        self.rows = [
            dict(
                **{k: row[k] for k in SOURCE_COLUMNS},
                reference_rendered_prompt=row["rendered_prompt"],
                reference_prompt_hash=row["prompt_hash"],
                reference_label_order=row["label_order"],
                reference_input_token_count=row["input_token_count"],
            )
            for row in self.records
        ]
        self.provenance = dict(
            repo_id=f"kokolamba/exp2-goemotions-single-label-{model}",
            revision=BASELINES[model],
            files_sha256={str(path.relative_to(self.root)): file_hash(path) for path in paths},
        )
