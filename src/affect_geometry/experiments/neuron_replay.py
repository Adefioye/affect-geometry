"""Two frozen-donor EXP5 replays, interleaved in shared-model inference batches."""

import importlib.metadata
import re
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from affect_geometry.evaluation.emotion_labels import membership_top1
from affect_geometry.evaluation.neuron_replay import NativeReplayRunner
from affect_geometry.interventions.neuron_replay import ReplayEdit
from affect_geometry.logging import get_logger, progress
from affect_geometry.persistence.correctness_geometry import checksum, fingerprint, jsonable
from affect_geometry.persistence.neuron_transfer import NeuronStore, RecordLedger
from affect_geometry.reporting.neuron_replay import write_replay_report


@dataclass(frozen=True)
class ReplayConfig:
    run_id: str = "exp5-olmo2-v3-union-replays"
    output_root: str = "outputs/neuron-replays"
    alphas: tuple = (0.5, 1.0, 1.5, 2.0)
    experiments: tuple = ("community", "top5")
    condition_batch_size: int = 32
    score_batch_size: int = 32
    device: str = "auto"
    baseline_checks: int = 2
    report_every: int = 10
    transfer_only: bool = False

    def __post_init__(self):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", self.run_id):
            raise ValueError("Use a lowercase filesystem-safe replay run ID")
        if (
            not self.alphas
            or len(set(self.alphas)) != len(self.alphas)
            or any(not isfinite(a) or a <= 0 for a in self.alphas)
        ):
            raise ValueError("Replay strengths must be distinct positive finite numbers")
        if (
            not self.experiments
            or len(set(self.experiments)) != len(self.experiments)
            or set(self.experiments) - {"community", "top5"}
        ):
            raise ValueError("Unknown or duplicate replay experiment")
        for name in ("condition_batch_size", "score_batch_size", "baseline_checks", "report_every"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")

    @property
    def root(self):
        return Path(self.output_root) / self.run_id

    @property
    def run_mask_only(self):
        return "top5" in self.experiments and not self.transfer_only


def condition_key(donor_policy_id, sample_id, alpha):
    return f"{donor_policy_id}:{sample_id}:{float(alpha).hex()}"


def replay_tasks(source, config, row):
    """Every donor policy edits the same fixed union; masking alone needs no donor."""
    if config.run_mask_only:
        members = source.neuron_sets["top5"]
        yield dict(
            experiment="top5",
            donor_policy_id="global_mask",
            alpha=0.0,
            condition="mask_only",
            members=members,
            pair=dict(donor_id=None, donor_prompt_hash=None, abstention=None),
            edit=ReplayEdit(dict.fromkeys(members, 0.0), 0.0, mask_others=True),
            needs_capture=False,
        )
    for community in source.communities:
        cid = community["community_id"]
        pair = source.pairs[(cid, row["sample_id"])]
        donor = (
            None
            if pair["donor_id"] is None
            else source.donors[(pair["donor_id"], pair["donor_prompt_hash"])]
        )
        conditions = [
            (experiment, alpha) for alpha in config.alphas for experiment in config.experiments
        ]
        for experiment, alpha in conditions:
            edit = None
            members = source.neuron_sets[experiment]
            needs_capture = False
            if donor is not None:
                needs_capture = not set(members) <= donor["coordinates"].keys()
                if not needs_capture:
                    edit = ReplayEdit({key: donor["coordinates"][key] for key in members}, alpha)
            yield dict(
                experiment=experiment,
                donor_policy_id=cid,
                alpha=alpha,
                pair=pair,
                edit=edit,
                condition="donor_transfer",
                members=members,
                needs_capture=needs_capture,
            )


def replay_plan(source, config):
    covered = sum(pair["donor_id"] is not None for pair in source.pairs.values())
    unique_pairs = {
        (sid, pair["donor_id"], pair["donor_prompt_hash"])
        for (_, sid), pair in source.pairs.items()
        if pair["donor_id"] is not None
    }
    conditions = len(source.pairs) * len(config.alphas)
    mask_conditions = len(source.test) if config.run_mask_only else 0
    capture_members = set().union(*(source.neuron_sets[name] for name in config.experiments))
    missing = sum(
        not capture_members <= donor["coordinates"].keys() for donor in source.donors.values()
    )
    plan = dict(
        test_prompts=len(source.test),
        communities=len(source.communities),
        donor_policies=len(source.communities),
        neuron_counts={name: len(source.neuron_sets[name]) for name in config.experiments},
        training_prompts=len(source.discovery),
        donor_coordinate_forwards_up_to=missing,
        covered_pairs=covered,
        unique_donor_recipient_pairs=len(unique_pairs),
        abstaining_pairs=len(source.pairs) - covered,
        experiments={
            name: dict(
                conditions=conditions + (mask_conditions if name == "top5" else 0),
                inference_conditions=len(unique_pairs) * len(config.alphas)
                + (mask_conditions if name == "top5" else 0),
                reused_abstentions=(len(source.pairs) - covered) * len(config.alphas),
                reused_duplicate_donors=(covered - len(unique_pairs)) * len(config.alphas),
            )
            for name in config.experiments
        },
        strengths=list(config.alphas),
        patch_position="final_prompt_position_only",
        fidelity=False,
        scheduling=(
            "mixed_experiment_batches_one_shared_model"
            if len(config.experiments) > 1
            else "single_experiment_batches_one_shared_model"
        ),
    )
    if "top5" in config.experiments:
        plan["top5_nonmember_policy"] = dict(donor_transfer="unchanged")
    if config.run_mask_only:
        plan.update(mask_only_alpha=0.0, mask_only_donor_policy="global_mask")
        plan["top5_nonmember_policy"]["mask_only"] = "zero"
    return plan


class NeuronReplayExperiment:
    def __init__(self, source, config, runner_factory=NativeReplayRunner):
        self.source, self.config = source, config
        self.factory, self._runner = runner_factory, None
        package = Path(__file__).resolve().parents[1]
        self.store = NeuronStore(
            config.root,
            dict(
                experiment="exp5_frozen_union_replays_v3",
                config=asdict(config),
                source=source.provenance,
                source_model=source.source_manifest,
                code={
                    str(p.relative_to(package)): checksum(p) for p in sorted(package.rglob("*.py"))
                },
                software={
                    name: importlib.metadata.version(name)
                    for name in ("torch", "transformers", "numpy", "pandas", "pyarrow")
                },
                inference_scope="exploratory_reused_test_cohort_gold_guided_donors",
                neuron_sets={
                    name: dict(count=len(members), fingerprint=fingerprint(members))
                    for name, members in source.neuron_sets.items()
                },
                top5_policy=dict(
                    selection="union of top-five records across ALL correct discovery prompts",
                    recipient_coordinates="same layer/channel indices as donor",
                    mask_only_nonmembers="zero; no extra hubs",
                    donor_transfer_nonmembers="unchanged",
                ),
            ),
        )
        self.donor_infos, self.captured_donors = {}, {}

    @property
    def runner(self):
        if self._runner is None:
            values = dict(
                self.source.config,
                device=self.config.device,
                score_batch_size=self.config.score_batch_size,
            )
            self._runner = self.factory(SimpleNamespace(**values), self.source.source_manifest)
            if self._runner.widths != self.source.widths:
                raise ValueError("Native model architecture differs from the frozen archive")
            if jsonable(self._runner.scorer.metadata()) != self.source.label_paths:
                raise ValueError("Canonical label paths differ from the frozen archive")
        return self._runner

    def check_baselines(self):
        provenance = self.store.manifest
        if self.store.valid("baseline_checks", provenance):
            return
        # Include both saved correctness outcomes when available.
        rows = self.source.test
        order = []
        for correct in (True, False):
            order.extend(rows[rows.correct.eq(correct)].head(1).sample_id.tolist())
        order.extend(sid for sid in rows.sample_id if sid not in order)
        selected = rows.set_index("sample_id").loc[order[: self.config.baseline_checks]]
        results = []
        for row in selected.reset_index().to_dict("records"):
            info = self.runner.encode(row)
            original = self.source.baselines[row["sample_id"]]
            values = self.runner.evaluate(
                info, row["emotion"], [None] * self.config.condition_batch_size
            )
            max_delta = 0.0
            for result in values:
                generated = result["generation"]
                if generated["raw_response"] != original["generation"]["raw_response"] or list(
                    generated["generated_token_ids"]
                ) != list(original["generation"]["generated_token_ids"]):
                    raise ValueError(
                        "Baseline generation drift; try condition batch size 1 with "
                        "a new run ID, matching the source GPU/software/dtype"
                    )
                if membership_top1(result["scores"]) != original["membership_top1_prediction"]:
                    raise ValueError("Baseline membership top-1 drift")
                delta = max(
                    abs(result["scores"][label]["total"] - score["total"])
                    for label, score in original["scores"].items()
                )
                if not np.isfinite(delta) or delta > self.source.tolerance:
                    raise ValueError("Baseline label-path scores exceed archived smoke tolerance")
                max_delta = max(delta, max_delta)
            results.append(dict(sample_id=row["sample_id"], max_score_delta=max_delta))
        path = self.store.json(
            "baseline_checks.json",
            dict(
                checks=results,
                score_tolerance=self.source.tolerance,
                generation_and_membership="exact",
                condition_batch_size=self.config.condition_batch_size,
            ),
        )
        self.store.complete("baseline_checks", provenance, [path])

    def _check_donor_rendering(self, task, row):
        pair = task["pair"]
        key = pair["donor_id"], pair["donor_prompt_hash"]
        if key in self.donor_infos:
            return self.donor_infos[key]
        donor_row = self.source.discovery.loc[key[0]].to_dict()
        donor_row["sample_id"] = key[0]
        info = self.runner.encode(donor_row, menu=row["label_order"])
        if info["prompt_hash"] != key[1]:
            raise ValueError("Donor cache does not match the recipient's label-menu rendering")
        self.donor_infos[key] = info
        return info

    def _resolve_edit(self, task, row, coordinate_ledger):
        if task["condition"] == "mask_only":
            return task["edit"]
        info = self._check_donor_rendering(task, row)
        if not task["needs_capture"]:
            return task["edit"]
        # Capture the complete requested union, not just that donor's own top-five values.
        members = sorted(
            set().union(*(self.source.neuron_sets[name] for name in self.config.experiments))
        )
        key = fingerprint(
            dict(donor=task["pair"]["donor_id"], prompt=info["prompt_hash"], members=members)
        )
        if key not in self.captured_donors:
            record = coordinate_ledger.get(key)
            if record is None:
                coordinates = self.runner.coordinates(info, members)
                if set(coordinates) != set(members):
                    raise ValueError("Donor forward did not return the entire fixed neuron union")
                values = np.array([coordinates[tuple(m)] for m in members], dtype=np.float32)
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite donor union activations")
                path = self.store.arrays(
                    f"donor_union_activations/{key}.npz",
                    members=np.array(members, dtype=np.int64),
                    values=values,
                )
                record = dict(path=str(path.relative_to(self.store.root)), sha256=checksum(path))
                coordinate_ledger.put(key, record)
                get_logger().info(
                    "replay.donor_union.captured donor=%s neurons=%d",
                    task["pair"]["donor_id"],
                    len(members),
                )
            path = self.store.root / record["path"]
            if checksum(path) != record["sha256"]:
                raise ValueError("Corrupt resumed donor union activation cache")
            with np.load(path, allow_pickle=False) as arrays:
                coordinates = {
                    tuple(map(int, m)): float(v)
                    for m, v in zip(arrays["members"], arrays["values"], strict=True)
                }
            if (
                set(coordinates) != set(members)
                or not np.isfinite(list(coordinates.values())).all()
            ):
                raise ValueError("Invalid resumed donor union coordinates")
            self.captured_donors[key] = coordinates
        return ReplayEdit(
            {key_: self.captured_donors[key][key_] for key_ in task["members"]}, task["alpha"]
        )

    def _record(self, task, row, result):
        pair = task["pair"]
        return dict(
            experiment=task["experiment"],
            donor_policy_id=task["donor_policy_id"],
            condition=task["condition"],
            neuron_count=len(task["members"]),
            alpha=task["alpha"],
            sample_id=row["sample_id"],
            emotion=row["emotion"],
            prompt_hash=row["prompt_hash"],
            donor_id=pair["donor_id"],
            donor_prompt_hash=pair["donor_prompt_hash"],
            abstention=pair["abstention"],
            mask_others=task["edit"] is not None and task["edit"].mask_others,
            generation=result["generation"],
            scores=result["scores"],
            membership_top1_prediction=membership_top1(result["scores"]),
        )

    def run(self):
        self.store.json("plan.json", replay_plan(self.source, self.config))
        self.store.json(
            "neuron_sets.json",
            dict(
                community_union=self.source.neuron_sets["community"],
                training_top5_union=self.source.neuron_sets["top5"],
                training_prompts=len(self.source.discovery),
            ),
        )
        # Keep the imported comparison data self-contained in the new run.
        self.store.parquet("baseline_predictions.parquet", self.source.baseline_predictions)
        self.store.parquet("baseline_path_scores.parquet", self.source.baseline_paths)
        experiment_names = {"community": "community union", "top5": "training top-five union"}
        description = "Replaying " + " and ".join(
            experiment_names[name] for name in self.config.experiments
        )
        with ExitStack() as stack:
            coordinate_ledger = stack.enter_context(
                RecordLedger(
                    self.store.root / "donor_union_coordinates.sqlite",
                    self.store.manifest,
                )
            )
            ledgers = {
                name: stack.enter_context(
                    RecordLedger(
                        self.store.root / name / "records.sqlite",
                        self.store.manifest,
                    )
                )
                for name in self.config.experiments
            }
            try:
                for index, row in enumerate(
                    progress(
                        self.source.test.to_dict("records"),
                        description=description,
                        unit="prompt",
                    ),
                    1,
                ):
                    pending = []
                    for task in replay_tasks(self.source, self.config, row):
                        key = condition_key(
                            task["donor_policy_id"], row["sample_id"], task["alpha"]
                        )
                        ledger = ledgers[task["experiment"]]
                        if ledger.get(key) is not None:
                            continue
                        if task["condition"] != "mask_only" and task["pair"]["donor_id"] is None:
                            ledger.put(
                                key,
                                self._record(
                                    task,
                                    row,
                                    self.source.baselines[row["sample_id"]],
                                ),
                            )
                        else:
                            pending.append((key, task))
                    if pending:
                        self.check_baselines()
                        info = self.runner.encode(row)
                        for _, task in pending:
                            task["edit"] = self._resolve_edit(task, row, coordinate_ledger)
                        # Original policies can choose the same donor for this recipient.
                        # The fixed union makes these identical edits; infer them once.
                        aliases = {}
                        for key, task in pending:
                            identity = (
                                task["experiment"],
                                task["alpha"],
                                task["pair"]["donor_id"],
                                task["pair"]["donor_prompt_hash"],
                            )
                            aliases.setdefault(identity, []).append((key, task))
                        groups = list(aliases.values())
                        for start in range(0, len(groups), self.config.condition_batch_size):
                            batch = groups[start : start + self.config.condition_batch_size]
                            results = self.runner.evaluate(
                                info,
                                row["emotion"],
                                [group[0][1]["edit"] for group in batch],
                            )
                            for group, result in zip(batch, results, strict=True):
                                for key, task in group:
                                    ledgers[task["experiment"]].put(
                                        key, self._record(task, row, result)
                                    )
                    if index % self.config.report_every == 0:
                        write_replay_report(self.store, self.source, self.config, ledgers)
                    get_logger().info(
                        "replay.prompt.complete sample=%s completed=%d total=%d",
                        row["sample_id"],
                        index,
                        len(self.source.test),
                    )
            finally:
                write_replay_report(self.store, self.source, self.config, ledgers)
        self.store.finish()
