"""EXP6 donor-free attention-head and MLP activation scaling."""

from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import product
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from affect_geometry.data.activation_scaling import Exp3ScalingSource, ordered_stratum
from affect_geometry.evaluation.activation_scaling import NativeScalingRunner
from affect_geometry.evaluation.emotion_labels import membership_top1
from affect_geometry.logging import get_logger, progress
from affect_geometry.persistence.correctness_geometry import checksum, fingerprint, jsonable
from affect_geometry.persistence.neuron_transfer import NeuronStore, RecordLedger
from affect_geometry.reporting.activation_scaling import (
    choose_gains,
    export_split,
    final_metrics,
    named_arms,
)

GAINS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
BASELINE = (1.0, 1.0)


@dataclass(frozen=True)
class ScalingConfig:
    output_root: Path
    run_id: str = "exp6-olmo2-activation-scaling"
    seed: int = 42
    per_outcome: int = 100
    head_gains: tuple = GAINS
    neuron_gains: tuple = GAINS
    heads_per_layer: int | None = None
    condition_batch_size: int = 32
    score_batch_size: int = 32
    device: str = "auto"

    def __post_init__(self):
        if not self.run_id or Path(self.run_id).name != self.run_id or self.run_id in {".", ".."}:
            raise ValueError("Choose a single directory name for the run ID")
        for gains in (self.head_gains, self.neuron_gains):
            if (
                len(set(gains)) != len(gains)
                or 1 not in gains
                or any(not isfinite(gain) or gain <= 0 for gain in gains)
            ):
                raise ValueError("Each gain grid needs distinct positive gains and a 1.0 baseline")
        if len(self.neuron_gains) < 2:
            raise ValueError("The neuron grid needs at least one non-baseline gain")
        if min(self.per_outcome, self.condition_batch_size, self.score_batch_size) < 1:
            raise ValueError("Cohort and batch sizes must be positive")
        if self.heads_per_layer is not None and (not self.scale_heads or self.heads_per_layer < 1):
            raise ValueError("A positive per-layer head cap requires a head gain grid")

    @property
    def scale_heads(self):
        return len(self.head_gains) > 1

    @property
    def root(self):
        return Path(self.output_root) / self.run_id

    @property
    def grid(self):
        return tuple(
            product(sorted(map(float, self.head_gains)), sorted(map(float, self.neuron_gains)))
        )


def workload(source, population, config):
    discover_neurons = isinstance(source, Exp3ScalingSource)
    layer_count = source.layer_count if discover_neurons else len(source.widths)
    attribution_rows = len(source.discovery) * layer_count * 5
    return dict(
        training_prompts=len(source.discovery),
        training_neurons=None if discover_neurons else len(source.neuron_sets["top5"]),
        training_head_attribution_rows=attribution_rows if config.scale_heads else 0,
        **({"training_neuron_attribution_rows": attribution_rows} if discover_neurons else {}),
        candidates={
            f"{split}_{'correct' if outcome else 'incorrect'}": len(
                ordered_stratum(population, split, outcome, config.seed)
            )
            for split, outcome in product(("validation", "test"), (True, False))
        },
        comments_per_split=2 * config.per_outcome,
        validation_conditions=len(config.grid),
        test_conditions=4 if config.scale_heads else 2,
    )


class ActivationScalingExperiment:
    def __init__(self, source, population, population_audit, config, runner_factory=None):
        self.source, self.population, self.config = source, population, config
        self.factory = runner_factory or NativeScalingRunner
        self._runner = None
        self.attribute_neurons = isinstance(source, Exp3ScalingSource)
        self.neurons = None if self.attribute_neurons else source.neuron_sets["top5"]
        package = Path(__file__).resolve().parents[1]
        self.store = NeuronStore(
            config.root,
            dict(
                experiment="exp6_activation_scaling",
                config=asdict(config),
                source=source.provenance,
                source_model=source.source_manifest,
                classification=population_audit,
                code={
                    str(p.relative_to(package)): checksum(p) for p in sorted(package.rglob("*.py"))
                },
                software={
                    name: version(name) for name in ("torch", "transformers", "pandas", "pyarrow")
                },
                **(
                    {"neuron_set_sha256": fingerprint(self.neurons)}
                    if not self.attribute_neurons
                    else {}
                ),
                selection="validation mean of strict accuracy and membership top-1",
            ),
        )

    @property
    def runner(self):
        if self._runner is None:
            native = SimpleNamespace(
                **(
                    self.source.config
                    | dict(
                        device=self.config.device,
                        score_batch_size=self.config.score_batch_size,
                        scale_heads=self.config.scale_heads,
                    )
                )
            )
            runner = self.factory(native, self.source.source_manifest)
            if self.attribute_neurons:
                if len(runner.widths) != self.source.layer_count:
                    raise ValueError("Native model layer count differs from EXP3")
                self.store.json("discovery/label_paths.json", runner.scorer.metadata())
                architecture = dict(mlp_widths=runner.widths)
                if self.config.scale_heads:
                    architecture.update(
                        heads_per_layer=runner.heads_per_layer,
                        head_widths=runner.head_widths,
                    )
                self.store.json("discovery/architecture.json", architecture)
            else:
                if runner.widths != self.source.widths:
                    raise ValueError("Native model architecture differs from EXP5")
                if jsonable(runner.scorer.metadata()) != self.source.label_paths:
                    raise ValueError("Canonical label paths differ from the EXP5 archive")
            self._runner = runner
        return self._runner

    def _ledger(self, path, **extra):
        return RecordLedger(self.store.root / path, dict(run=self.store.manifest, **extra))

    def discover_masks(self):
        source = self.source
        scale_heads = self.config.scale_heads
        training = source.discovery.reset_index().sort_values("sample_id")
        if self.attribute_neurons:
            self.store.parquet("discovery/cohort.parquet", training)
            targets = "attention heads and MLP neurons" if scale_heads else "MLP neurons"
            layer_count = source.layer_count
        else:
            if scale_heads and set(source.target_tokens) != set(source.discovery.index):
                raise ValueError("Frozen training attribution is missing next-token targets")
            targets = "attention heads"
            layer_count = len(source.widths)
        top_k = 5
        expected_rows = top_k * layer_count
        heads, head_metadata = [], {}
        with self._ledger("discovery/records.sqlite") as ledger:
            if scale_heads or self.attribute_neurons:
                for row in progress(
                    training.to_dict("records"),
                    description=f"Attributing {targets}",
                    unit="comment",
                ):
                    sample_id = row["sample_id"]
                    if ledger.get(sample_id) is not None:
                        continue
                    info = self.runner.encode(row)
                    record = dict(sample_id=sample_id)
                    if scale_heads and self.attribute_neurons:
                        record["rows"], record["neurons"] = self.runner.attribute_heads_and_neurons(
                            info, top_k=top_k
                        )
                    elif scale_heads:
                        target = int(source.target_tokens[sample_id])
                        record["rows"] = self.runner.attribute_heads(info, target, top_k=top_k)
                    else:
                        record["neurons"] = self.runner.attribute_neurons(info, top_k=top_k)
                    if scale_heads and len(record["rows"]) != expected_rows:
                        raise ValueError("Expected five heads per layer per training prompt")
                    if self.attribute_neurons and len(record["neurons"]) != expected_rows:
                        raise ValueError("Expected five neurons per layer per training prompt")
                    ledger.put(sample_id, record)
            if scale_heads:
                heads, head_metadata = self._save_head_union(ledger, len(training))
            if self.attribute_neurons:
                self.neurons = self._save_neuron_union(ledger, len(training))
        self.store.json(
            "discovery/masks.json", dict(training_neuron_union=self.neurons, **head_metadata)
        )
        self.runner.set_members(heads, self.neurons)
        hashes = {"head_mask_sha256": fingerprint(heads)} if scale_heads else {}
        if self.attribute_neurons:
            hashes["neuron_mask_sha256"] = fingerprint(self.neurons)
        return hashes

    def _save_head_union(self, ledger, training_count):
        table = pd.DataFrame(
            dict(sample_id=record["sample_id"], **row)
            for record in ledger.rows()
            for row in record["rows"]
        )
        frequency = table.groupby(["layer", "head"], as_index=False).size()
        frequency = frequency.sort_values(["layer", "size", "head"], ascending=[True, False, True])
        frequency["top5_frequency"] = frequency["size"] / training_count
        cap = self.config.heads_per_layer
        selected = frequency if cap is None else frequency.groupby("layer", sort=False).head(cap)
        members = list(selected[["layer", "head"]].itertuples(index=False, name=None))
        frequency["selected"] = frequency.index.isin(selected.index)
        self.store.parquet("discovery/head_attribution.parquet", table)
        self.store.csv("discovery/head_frequencies.csv", frequency)
        return members, dict(
            training_head_union=list(
                frequency[["layer", "head"]].itertuples(index=False, name=None)
            ),
            selected_heads=members,
            available_heads_per_layer=self.runner.heads_per_layer,
            head_union_count_by_layer=frequency.groupby("layer").size().to_dict(),
            native_argmax_mismatches=table.loc[
                table.target_token_id.ne(table.native_top_token_id), "sample_id"
            ].nunique(),
        )

    def _save_neuron_union(self, ledger, training_count):
        table = pd.DataFrame(
            dict(sample_id=record["sample_id"], **row)
            for record in ledger.rows()
            for row in record["neurons"]
        )
        frequency = table.groupby(["layer", "channel"], as_index=False).size()
        frequency["top5_frequency"] = frequency["size"] / training_count
        self.store.parquet("discovery/neuron_attribution.parquet", table)
        self.store.csv("discovery/neuron_frequencies.csv", frequency)
        return tuple(frequency[["layer", "channel"]].itertuples(index=False, name=None))

    def _result(self, row, pair, result):
        generation, scores = result["generation"], result["scores"]
        best = membership_top1(scores)
        return dict(
            sample_id=row["sample_id"],
            emotion=row["emotion"],
            prompt_hash=row["prompt_hash"],
            head_gain=pair[0],
            neuron_gain=pair[1],
            **{
                field: generation[field]
                for field in (
                    "raw_response",
                    "generated_token_ids",
                    "predicted_emotion",
                    "correct",
                    "valid_label",
                    "generation_finish_reason",
                )
            },
            membership_prediction=best,
            membership_correct=best == row["emotion"],
            scores=scores,
        )

    def _cohort(self, split, used_texts):
        cohort, baselines = [], []
        with self._ledger(f"{split}/baseline.sqlite") as ledger:
            for outcome in (True, False):
                candidates = ordered_stratum(self.population, split, outcome, self.config.seed)
                accepted = 0
                description = f"{split} baseline ({'correct' if outcome else 'incorrect'})"
                available = iter(candidates)
                for _ in progress(
                    range(self.config.per_outcome), description=description, unit="comment"
                ):
                    for row in available:
                        text_hash = row["normalized_text_hash"]
                        if text_hash in used_texts:
                            continue
                        sample_id = row["sample_id"]
                        baseline = ledger.get(sample_id)
                        if baseline is None:
                            info = self.runner.encode(row)
                            (result,) = self.runner.evaluate(info, row["emotion"], [BASELINE])
                            baseline = self._result(row, BASELINE, result)
                            ledger.put(sample_id, baseline)
                        if baseline["correct"] != outcome:
                            get_logger().info(
                                "exp6.baseline_stratum_changed split=%s sample=%s", split, sample_id
                            )
                            continue
                        cohort.append(row)
                        baselines.append(baseline)
                        used_texts.add(text_hash)
                        accepted += 1
                        break
                    else:
                        raise ValueError(
                            f"{split} has only {accepted} eligible native correct={outcome}"
                        )
        self.store.parquet(f"{split}/cohort.parquet", pd.DataFrame(cohort))
        return cohort, baselines

    def _evaluate(self, split, pairs, used_texts, mask_hashes):
        cohort, baseline = self._cohort(split, used_texts)
        excluded_baseline = tuple(pair for pair in pairs if pair != BASELINE)
        with self._ledger(
            f"{split}/edits.sqlite",
            pairs=pairs,
            cohort=[row["sample_id"] for row in cohort],
            **{name.removesuffix("_sha256"): value for name, value in mask_hashes.items()},
        ) as ledger:
            for row in progress(
                cohort, description=f"EXP6 {split} gain conditions", unit="comment"
            ):
                sample_id = row["sample_id"]
                batch_size = self.config.condition_batch_size
                for start in range(0, len(excluded_baseline), batch_size):
                    batch = excluded_baseline[start : start + batch_size]
                    keys = [fingerprint((sample_id, pair)) for pair in batch]
                    if all(ledger.get(key) is not None for key in keys):
                        continue
                    info = self.runner.encode(row)
                    # A partially committed batch is replayed with exactly the same packing.
                    results = self.runner.evaluate(info, row["emotion"], batch)
                    for pair, key, result in zip(batch, keys, results, strict=True):
                        ledger.put(key, self._result(row, pair, result))
            return export_split(self.store, split, baseline + list(ledger.rows()), baseline, pairs)

    def run(self, validation_only=False):
        status_path = self.store.root / "status.json"
        if status_path.is_file() and (self.store.root / "metrics.csv").is_file():
            previous = self.store.read_json("status.json")
            if previous["complete"] or (
                validation_only and previous["stage"] == "validation_complete"
            ):
                return self.store.root
        if self.config.scale_heads:
            stage = "head_and_neuron_attribution" if self.attribute_neurons else "head_attribution"
        else:
            stage = "neuron_attribution"
        self.store.json("status.json", dict(stage=stage, complete=False))
        mask_hashes = self.discover_masks()
        used_texts = set()
        self.store.json("status.json", dict(stage="validation", complete=False))
        validation = self._evaluate("validation", self.config.grid, used_texts, mask_hashes)
        self.store.csv("validation/gain_grid.csv", validation)
        pair = choose_gains(validation, scale_heads=self.config.scale_heads)
        arms = named_arms(pair)
        # Freeze the pair and the validation digest before any native test inference.
        selection = jsonable(
            dict(
                head_gain=pair[0],
                neuron_gain=pair[1],
                arms=arms,
                validation_sha256=checksum(self.store.root / "validation/gain_grid.csv"),
                **mask_hashes,
            )
        )
        path = self.store.root / "selected_gains.json"
        if path.exists() and self.store.read_json("selected_gains.json") != selection:
            raise ValueError("Validation selection changed; use a new run ID")
        self.store.json("selected_gains.json", selection)
        metrics = validation
        if not validation_only:
            self.store.json("status.json", dict(stage="test", complete=False))
            test = self._evaluate("test", tuple(arms.values()), used_texts, mask_hashes)
            metrics = pd.concat([validation, test], ignore_index=True)
        self.store.csv("metrics.csv", final_metrics(metrics, arms))
        self.store.json(
            "status.json",
            dict(
                stage="validation_complete" if validation_only else "complete",
                complete=not validation_only,
            ),
        )
        return self.store.root
