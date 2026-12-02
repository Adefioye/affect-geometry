"""EXP6 donor-free attention-head and MLP activation scaling."""

from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import product
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from affect_geometry.data.activation_scaling import ordered_stratum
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
                or len(gains) < 2
                or any(not isfinite(gain) or gain <= 0 for gain in gains)
            ):
                raise ValueError("Each gain grid needs distinct positive gains and a 1.0 baseline")
        if min(self.per_outcome, self.condition_batch_size, self.score_batch_size) < 1:
            raise ValueError("Cohort and batch sizes must be positive")
        if self.heads_per_layer is not None and self.heads_per_layer < 1:
            raise ValueError("The per-layer head cap must be positive")

    @property
    def root(self):
        return Path(self.output_root) / self.run_id

    @property
    def grid(self):
        return tuple(
            product(sorted(map(float, self.head_gains)), sorted(map(float, self.neuron_gains)))
        )


def workload(source, population, config):
    return dict(
        training_prompts=len(source.discovery),
        training_neurons=len(source.neuron_sets["top5"]),
        training_head_attribution_rows=len(source.discovery) * len(source.widths) * 5,
        candidates={
            f"{split}_{'correct' if outcome else 'incorrect'}": len(
                ordered_stratum(population, split, outcome, config.seed)
            )
            for split, outcome in product(("validation", "test"), (True, False))
        },
        comments_per_split=2 * config.per_outcome,
        validation_conditions=len(config.grid),
        test_conditions=4,
    )


class ActivationScalingExperiment:
    def __init__(self, source, population, population_audit, config, runner_factory=None):
        self.source, self.population, self.config = source, population, config
        self.factory = runner_factory or NativeScalingRunner
        self._runner = None
        self.neurons = source.neuron_sets["top5"]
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
                neuron_set_sha256=fingerprint(self.neurons),
                selection="validation mean of strict accuracy and membership top-1",
            ),
        )

    @property
    def runner(self):
        if self._runner is None:
            native = SimpleNamespace(
                **(
                    self.source.config
                    | dict(device=self.config.device, score_batch_size=self.config.score_batch_size)
                )
            )
            runner = self.factory(native, self.source.source_manifest)
            if runner.widths != self.source.widths:
                raise ValueError("Native model architecture differs from EXP5")
            if jsonable(runner.scorer.metadata()) != self.source.label_paths:
                raise ValueError("Canonical label paths differ from the EXP5 archive")
            self._runner = runner
        return self._runner

    def _ledger(self, path, **extra):
        return RecordLedger(self.store.root / path, dict(run=self.store.manifest, **extra))

    def discover_heads(self):
        source = self.source
        if set(source.target_tokens) != set(source.discovery.index):
            raise ValueError("Frozen training attribution is missing next-token targets")
        with self._ledger("discovery/records.sqlite") as ledger:
            training = source.discovery.reset_index().sort_values("sample_id").to_dict("records")
            for row in progress(
                training, description="Attributing attention heads", unit="comment"
            ):
                sample_id = row["sample_id"]
                if ledger.get(sample_id) is None:
                    info = self.runner.encode(row)
                    target = int(source.target_tokens[sample_id])
                    rows = self.runner.attribute_heads(info, target, top_k=5)
                    if len(rows) != 5 * len(source.widths):
                        raise ValueError(
                            "Expected exactly five heads per layer per training prompt"
                        )
                    ledger.put(sample_id, dict(sample_id=sample_id, rows=rows))
            table = pd.DataFrame(
                dict(sample_id=record["sample_id"], **row)
                for record in ledger.rows()
                for row in record["rows"]
            )
        frequency = table.groupby(["layer", "head"], as_index=False).size()
        frequency = frequency.sort_values(["layer", "size", "head"], ascending=[True, False, True])
        frequency["top5_frequency"] = frequency["size"] / len(training)
        cap = self.config.heads_per_layer
        selected = frequency if cap is None else frequency.groupby("layer", sort=False).head(cap)
        members = list(selected[["layer", "head"]].itertuples(index=False, name=None))
        frequency["selected"] = frequency.index.isin(selected.index)
        self.store.parquet("discovery/head_attribution.parquet", table)
        self.store.csv("discovery/head_frequencies.csv", frequency)
        self.store.json(
            "discovery/masks.json",
            dict(
                training_neuron_union=self.neurons,
                training_head_union=list(
                    frequency[["layer", "head"]].itertuples(index=False, name=None)
                ),
                selected_heads=members,
                available_heads_per_layer=self.runner.heads_per_layer,
                head_union_count_by_layer=frequency.groupby("layer").size().to_dict(),
                native_argmax_mismatches=table.loc[
                    table.target_token_id.ne(table.native_top_token_id), "sample_id"
                ].nunique(),
            ),
        )
        self.runner.set_members(members, self.neurons)
        return fingerprint(members)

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

    def _evaluate(self, split, pairs, used_texts, mask_hash):
        cohort, baseline = self._cohort(split, used_texts)
        excluded_baseline = tuple(pair for pair in pairs if pair != BASELINE)
        with self._ledger(
            f"{split}/edits.sqlite",
            pairs=pairs,
            head_mask=mask_hash,
            cohort=[row["sample_id"] for row in cohort],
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
        self.store.json("status.json", dict(stage="head_attribution", complete=False))
        mask_hash = self.discover_heads()
        used_texts = set()
        self.store.json("status.json", dict(stage="validation", complete=False))
        validation = self._evaluate("validation", self.config.grid, used_texts, mask_hash)
        self.store.csv("validation/gain_grid.csv", validation)
        pair = choose_gains(validation)
        arms = named_arms(pair)
        # Freeze the pair and the validation digest before any native test inference.
        selection = jsonable(
            dict(
                head_gain=pair[0],
                neuron_gain=pair[1],
                arms=arms,
                validation_sha256=checksum(self.store.root / "validation/gain_grid.csv"),
                head_mask_sha256=mask_hash,
            )
        )
        path = self.store.root / "selected_gains.json"
        if path.exists() and self.store.read_json("selected_gains.json") != selection:
            raise ValueError("Validation selection changed; use a new run ID")
        self.store.json("selected_gains.json", selection)
        metrics = validation
        if not validation_only:
            self.store.json("status.json", dict(stage="test", complete=False))
            test = self._evaluate("test", tuple(arms.values()), used_texts, mask_hash)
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
