"""Read-only, checksum-verified inputs for replays of a frozen EXP5 Hub archive."""

import json
import re
import sqlite3
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from affect_geometry.classification.protocol import parse_strict
from affect_geometry.evaluation.emotion_labels import membership_top1
from affect_geometry.persistence.correctness_geometry import checksum, fingerprint

DEFAULT_REPO = "kokolamba/exp3-olmo2"
DEFAULT_FOLDER = "neuron-communities/exp5-olmo2-v3-fidelity"
DISCOVERY_FILES = (
    "manifest.json",
    "frozen.json",
    "architecture.json",
    "label_paths.json",
    "discovery.parquet",
    "attribution.parquet",
)
INPUT_FILES = (
    *DISCOVERY_FILES,
    "test.parquet",
    "donor_pairs.parquet",
    "predictions.parquet",
    "path_scores.parquet",
    "test/donors.sqlite",
    "smoke_profile.json",
)


def download_replay_source(cache, repo_id, folder, revision, token, *, discovery_only=False):
    """Pin one Hub commit; omit graph tiles, fidelity conditions, and old prediction ledgers."""
    from huggingface_hub import HfApi, snapshot_download

    folder_path = PurePosixPath(folder)
    if folder_path.is_absolute() or ".." in folder_path.parts or folder in {"", "."}:
        raise ValueError("Use a relative Hub folder without parent traversal")
    sha = HfApi(token=token).repo_info(repo_id, repo_type="dataset", revision=revision).sha
    if not re.fullmatch(r"[a-fA-F0-9]{40}", sha or ""):
        raise ValueError("The Hub did not resolve an immutable dataset commit")
    destination = Path(cache) / repo_id.replace("/", "--") / sha
    files = DISCOVERY_FILES if discovery_only else INPUT_FILES
    patterns = [f"{folder}/{name}" for name in (*files, "checkpoints/run.json")]
    if not discovery_only:
        patterns.append(f"{folder}/donor_activations/*.npz")
    snapshot_download(
        repo_id,
        repo_type="dataset",
        revision=sha,
        token=token,
        local_dir=destination,
        allow_patterns=patterns,
        max_workers=8,
    )
    return destination / folder, dict(repo_id=repo_id, folder=folder, revision=sha)


def ledger_records(path):
    """Never open archived SQLite inputs with write permissions."""
    connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        return [json.loads(value) for (value,) in connection.execute("SELECT payload FROM records")]
    finally:
        connection.close()


class ReplayDiscoverySource:
    def __init__(self, root, hub=None):
        self.root = Path(root).resolve()
        checkpoint = self.root / "checkpoints/run.json"
        self.expected = json.loads(checkpoint.read_text())["artifacts"]
        self.hashes = {"checkpoints/run.json": checksum(checkpoint)}
        for name in DISCOVERY_FILES:
            self.verify(name)
        self.manifest = self.read_json("manifest.json")
        frozen = self.read_json("frozen.json")
        if fingerprint(frozen["payload"]) != frozen["fingerprint"]:
            raise ValueError("Frozen source specification checksum mismatch")
        self.frozen = frozen["payload"]
        self.config = self.manifest["config"]
        if self.config != self.frozen["config"]:
            raise ValueError("Source config does not match the frozen specification")
        if self.config["top_k"] != 5 or self.config["attribution_target"] != "next_token":
            raise ValueError("Replay requires frozen next-token, top-five attribution")
        self.source_manifest = self.manifest["source_manifest"]
        if not re.fullmatch(r"[a-fA-F0-9]{40}", self.source_manifest["model_revision"]):
            raise ValueError("Source model revision is not immutable")
        self.widths = {int(k): v for k, v in self.read_json("architecture.json")["widths"].items()}
        self.label_paths = self.read_json("label_paths.json")
        self.communities = self.frozen["shortlist"]["communities"]
        self.members = {
            c["community_id"]: {tuple(v) for v in c["members"]} for c in self.communities
        }
        if not self.communities or len(self.members) != len(self.communities):
            raise ValueError("Missing or duplicate frozen communities")
        self.discovery = pd.read_parquet(self.root / "discovery.parquet").set_index("sample_id")
        if (
            not self.discovery.index.is_unique
            or not self.discovery.correct.all()
            or set(self.discovery.index) & set(self.frozen["test_ids"])
        ):
            raise ValueError("Invalid or overlapping frozen discovery population")
        self._load_neuron_unions()
        self.provenance = dict(hub=hub, artifacts=self.hashes)

    def _load_neuron_unions(self):
        """Fix neuron identities from ALL original correct discovery prompts, before test replay."""
        attrs = pd.read_parquet(self.root / "attribution.parquet")
        expected = len(self.discovery) * len(self.widths) * 5
        if (
            len(attrs) != expected
            or set(attrs.sample_id) != set(self.discovery.index)
            or set(attrs.layer) != set(self.widths)
            or attrs.duplicated(["sample_id", "layer", "channel"]).any()
            or not attrs.groupby(["sample_id", "layer"]).size().eq(5).all()
            or not attrs.attribution_target.eq("next_token").all()
            or not attrs.channel.ge(0).all()
            or not attrs.channel.lt(attrs.layer.map(self.widths)).all()
        ):
            raise ValueError(
                "Discovery attribution is not complete top-five-per-layer training data"
            )
        training = {tuple(map(int, v)) for v in attrs[["layer", "channel"]].to_numpy()}
        community = set().union(*self.members.values())
        if not community <= training:
            raise ValueError("A selected community neuron is absent from training attribution")
        self.neuron_sets = dict(community=tuple(sorted(community)), top5=tuple(sorted(training)))
        self.target_tokens = (
            attrs.groupby("sample_id").target_token_id.first().to_dict()
            if "target_token_id" in attrs
            else {}
        )

    def verify(self, relative):
        relative_path = PurePosixPath(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError("Archive path traversal")
        path = self.root / relative
        if not path.resolve().is_relative_to(self.root) or path.is_symlink():
            raise ValueError("Source artifact escapes the archive")
        digest = checksum(path)
        if self.expected.get(relative) != digest:
            raise ValueError(f"Source artifact checksum mismatch: {relative}")
        self.hashes[relative] = digest
        return path

    def read_json(self, relative):
        return json.loads((self.root / relative).read_text())


class ReplaySource(ReplayDiscoverySource):
    def __init__(self, root, hub=None):
        super().__init__(root, hub)
        for name in INPUT_FILES:
            if name not in self.hashes:
                self.verify(name)
        self.tolerance = float(self.read_json("smoke_profile.json")["score_tolerance"])
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("Invalid archived score tolerance")
        self.test = pd.read_parquet(self.root / "test.parquet").sort_values("sample_id")
        expected_n = 2 * self.config["test_per_outcome"]
        if (
            len(self.test) != expected_n
            or self.test.sample_id.duplicated().any()
            or set(self.test.sample_id) != set(self.frozen["test_ids"])
        ):
            raise ValueError("Test cohort differs from the frozen IDs/count")
        pairs = pd.read_parquet(self.root / "donor_pairs.parquet")
        if pairs.duplicated(["sample_id", "community_id"]).any():
            raise ValueError("Duplicate saved donor pair")
        self.pairs = {(r.community_id, r.sample_id): r.same_label for r in pairs.itertuples()}
        expected_pairs = {(cid, sid) for cid in self.members for sid in self.test.sample_id}
        if set(self.pairs) != expected_pairs:
            raise ValueError("Missing/extra frozen community–recipient pairs")
        self._load_predictions()
        cache = ledger_records(self.root / "test/donors.sqlite")
        donor_index = {(d["donor_id"], d["prompt_hash"]): d for d in cache}
        if len(donor_index) != len(cache):
            raise ValueError("Duplicate donor/rendering records")
        self.donors, self._coordinate_cache = {}, {}
        golds = self.test.set_index("sample_id").emotion
        for (cid, sid), pair in self.pairs.items():
            if pair["donor_id"] is None:
                if not pair["abstention"]:
                    raise ValueError("Missing donor without an explicit archived abstention")
                continue
            key = pair["donor_id"], pair["donor_prompt_hash"]
            if key not in self.donors:
                self.donors[key] = self._load_donor(donor_index[key])
            donor = self.donors[key]
            if not self.members[cid] <= donor["coordinates"].keys():
                raise ValueError(f"Donor cache lacks frozen community coordinates: {cid}")
            if self.discovery.loc[key[0], "emotion"] != golds[sid]:
                raise ValueError("Saved same-label donor does not match recipient gold")

    def _load_predictions(self):
        predictions = pd.read_parquet(self.root / "predictions.parquet")
        baseline = predictions[predictions.arm.eq("baseline")].copy()
        if baseline.sample_id.duplicated().any() or set(baseline.sample_id) != set(
            self.test.sample_id
        ):
            raise ValueError("Incomplete archived baseline predictions")
        self.references = predictions[
            predictions.arm.eq("community") & predictions.community_id.isin(self.members)
        ].copy()
        if (
            self.references.duplicated(["community_id", "sample_id"]).any()
            or set(zip(self.references.community_id, self.references.sample_id)) != set(self.pairs)
            or not self.references.alpha.eq(self.config["alpha"]).all()
        ):
            raise ValueError("Incomplete archived community reference")
        paths = pd.read_parquet(
            self.root / "path_scores.parquet", filters=[("arm", "==", "baseline")]
        )
        if paths.duplicated(["sample_id", "label"]).any():
            raise ValueError("Duplicate baseline label paths")
        grouped = {sid: frame for sid, frame in paths.groupby("sample_id")}
        if set(grouped) != set(self.test.sample_id):
            raise ValueError("Missing/extra archived baseline path population")
        self.baselines = {}
        columns = [
            "raw_response",
            "generated_token_ids",
            "predicted_emotion",
            "correct",
            "valid_label",
            "outcome",
            "generation_finish_reason",
        ]
        golds = self.test.set_index("sample_id").emotion
        for row in baseline.to_dict("records"):
            sid = row["sample_id"]
            if row["emotion"] != golds[sid] or row["correct"] != (
                parse_strict(row["raw_response"]) == golds[sid]
            ):
                raise ValueError("Archived baseline label/correctness mismatch")
            scores = {
                p["label"]: {
                    k: p[k]
                    for k in ("total", "label_score", "stop_score", "label_tokens", "token_ids")
                }
                for p in grouped[sid].to_dict("records")
            }
            if membership_top1(scores) != row["membership_top1_prediction"]:
                raise ValueError("Archived membership top-1 does not match complete paths")
            if row["membership_top1_correct"] != (row["membership_top1_prediction"] == golds[sid]):
                raise ValueError("Archived membership correctness mismatch")
            self.baselines[sid] = dict(
                generation={k: row[k] for k in columns},
                scores=scores,
                membership_top1_prediction=row["membership_top1_prediction"],
                rival=row["rival"],
                prompt_hash=row["prompt_hash"],
            )
        for row in self.test.itertuples():
            if self.baselines[row.sample_id]["prompt_hash"] != row.prompt_hash:
                raise ValueError("Baseline prompt rendering differs from frozen test")
        self.baseline_predictions, self.baseline_paths = baseline, paths

    def _load_donor(self, record):
        if not record["generation"]["correct"] or record["donor_id"] not in self.discovery.index:
            raise ValueError("Donor was not verified correct in the frozen archive")
        name = record["coordinates_path"]
        if name not in self._coordinate_cache:
            path = self.verify(name)
            if self.hashes[name] != record["coordinates_sha256"]:
                raise ValueError("Donor coordinate checksum differs from its ledger")
            with np.load(path, allow_pickle=False) as arrays:
                coordinates = {
                    tuple(map(int, m)): float(v)
                    for m, v in zip(arrays["members"], arrays["values"], strict=True)
                }
            if not np.isfinite(list(coordinates.values())).all():
                raise ValueError("Nonfinite donor coordinates")
            self._coordinate_cache[name] = coordinates
        top = pd.DataFrame(record["attribution"])
        if (
            top.duplicated(["layer", "channel"]).any()
            or set(top.layer) != set(self.widths)
            or not top.groupby("layer").size().eq(5).all()
            or not top.attribution_target.eq("next_token").all()
            or not np.isfinite(top.activation).all()
        ):
            raise ValueError("Donor does not have complete cached top-five activations")
        top_values = {(int(r.layer), int(r.channel)): float(r.activation) for r in top.itertuples()}
        coordinates = self._coordinate_cache[name]
        for layer, channel in set(top_values) | set(coordinates):
            if layer not in self.widths or not 0 <= channel < self.widths[layer]:
                raise ValueError("Donor contains an invalid native neuron")
        return dict(
            top_values=top_values,
            coordinates=coordinates,
            prompt_hash=record["prompt_hash"],
            donor_id=record["donor_id"],
        )
