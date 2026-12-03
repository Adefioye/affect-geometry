"""EXP8 uses frozen donors and tunes transfer strength on validation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from affect_geometry.data.donor_retrieval import RETRIEVERS, load_donors
from affect_geometry.evaluation.emotion_labels import membership_top1
from affect_geometry.evaluation.neuron_replay import NativeReplayRunner
from affect_geometry.experiments.activation_scaling import GAINS
from affect_geometry.interventions.neuron_replay import ReplayEdit
from affect_geometry.logging import progress
from affect_geometry.persistence.correctness_geometry import checksum, fingerprint, jsonable
from affect_geometry.persistence.neuron_transfer import NeuronStore, RecordLedger
from affect_geometry.reporting.activation_scaling import summarize

BASELINE = ("baseline", 0.0)
CONDITION = ("retriever", "alpha")


class DonorTransferRunner(NativeReplayRunner):
    generation_options = {"use_cache": True}


def choose_strengths(validation):
    """Treat alpha 1.0 as full transfer and use it as the tie-break reference."""
    candidates = validation.loc[validation.retriever.isin(RETRIEVERS)].copy()
    candidates["mean_accuracy"] = (
        candidates.strict_accuracy + candidates.membership_top1_accuracy
    ) / 2
    candidates["distance_from_replacement"] = (candidates.alpha - 1).abs()
    ranked = candidates.sort_values(
        ["mean_accuracy", "membership_top1_accuracy", "distance_from_replacement", "alpha"],
        ascending=[False, False, True, True],
    )
    return {
        method: float(ranked.loc[ranked.retriever.eq(method), "alpha"].iloc[0])
        for method in RETRIEVERS
    }


class DonorTransferExperiment:
    def __init__(
        self,
        root,
        population,
        mask,
        exp7_root,
        device="auto",
        condition_batch_size=32,
        score_batch_size=32,
        runner_factory=DonorTransferRunner,
    ):
        self.population, self.mask = population, mask
        pairs, donor_provenance = load_donors(exp7_root, population)
        self.pairs = {
            (row.split, row.recipient_id, row.retriever): row.donor_id
            for row in pairs.itertuples(index=False)
        }
        self.bank = population.bank.set_index("sample_id", drop=False)
        if min(condition_batch_size, score_batch_size) < 1:
            raise ValueError("Batch sizes must be positive")
        self.condition_batch_size = condition_batch_size
        self.native_config = SimpleNamespace(
            **mask.native_config, device=device, score_batch_size=score_batch_size
        )
        self.factory, self._runner = runner_factory, None
        self.store = NeuronStore(
            root,
            dict(
                experiment="exp8_donor_transfer",
                population=population.provenance,
                exp7=donor_provenance,
                mask=mask.provenance,
                neuron_mask_sha256=fingerprint(mask.members),
                neuron_count=len(mask.members),
                runtime=vars(self.native_config),
                condition_batch_size=condition_batch_size,
                validation_strengths=GAINS,
                donor_policy="frozen same-gold ID, revalidate in recipient label order",
                selection="validation mean of strict accuracy and membership top-1",
            ),
        )

    @property
    def runner(self):
        if self._runner is None:
            runner = self.factory(self.native_config, self.population.source_model)
            if (
                runner.widths != self.mask.widths
                or jsonable(runner.scorer.metadata()) != self.mask.label_paths
            ):
                raise ValueError("Native architecture or label paths differ from the mask source")
            self._runner = runner
        return self._runner

    def _donor(self, donor_id, recipient_info, ledger):
        if pd.isna(donor_id):
            return dict(donor_id=None, abstention="no_eligible_donor"), {}
        donor = self.bank.loc[donor_id].to_dict()
        info = self.runner.encode(donor, menu=recipient_info["label_order"])
        key = fingerprint((donor_id, info["prompt_hash"]))
        saved = ledger.get(key)
        if saved is None:
            prediction = self.runner.generate(info, donor["emotion"])
            saved = dict(donor_prediction=prediction["predicted_emotion"], values=[])
            if prediction["correct"]:
                coordinates = self.runner.coordinates(info, self.mask.members)
                if set(coordinates) != set(self.mask.members):
                    raise ValueError("Donor forward did not capture the full neuron union")
                saved["values"] = [coordinates[member] for member in self.mask.members]
                if not np.isfinite(saved["values"]).all():
                    raise ValueError("Nonfinite donor coordinates")
            ledger.put(key, saved)
        values = saved["values"]
        metadata = dict(donor_id=donor_id, donor_prompt_hash=info["prompt_hash"])
        if not values:
            return dict(**metadata, abstention="donor_failed_strict_revalidation"), {}
        return dict(**metadata, abstention=None), dict(zip(self.mask.members, values, strict=True))

    @staticmethod
    def _record(row, condition, result, donor):
        generation, scores = result["generation"], result["scores"]
        best = membership_top1(scores)
        return dict(
            sample_id=row["sample_id"],
            prompt_hash=row["prompt_hash"],
            emotion=row["emotion"],
            retriever=condition[0],
            alpha=condition[1],
            **donor,
            **{
                name: generation[name]
                for name in (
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

    def _evaluate_recipient(self, split, row, conditions, donors):
        info = self.runner.encode(row)
        (baseline,) = self.runner.evaluate(info, row["emotion"], [None])
        if baseline["generation"]["correct"] != row["correct"]:
            raise ValueError(f"Native baseline no longer matches EXP6 for {row['sample_id']}")
        records = [self._record(row, BASELINE, baseline, dict(donor_id=None, abstention=None))]
        selected = {
            method: self._donor(self.pairs[split, row["sample_id"], method], info, donors)
            for method in RETRIEVERS
        }
        for start in range(0, len(conditions), self.condition_batch_size):
            batch = conditions[start : start + self.condition_batch_size]
            active = [(method, alpha) for method, alpha in batch if selected[method][1]]
            edits = [ReplayEdit(selected[method][1], alpha) for method, alpha in active]
            evaluated = self.runner.evaluate(info, row["emotion"], edits) if edits else []
            results = dict(zip(active, evaluated, strict=True))
            for condition in batch:
                metadata, _ = selected[condition[0]]
                records.append(
                    self._record(row, condition, results.get(condition, baseline), metadata)
                )
        return records

    def _evaluate(self, split, conditions, donors):
        cohort = self.population.cohorts[split]
        with RecordLedger(
            self.store.root / split / "records.sqlite",
            dict(run=self.store.manifest, conditions=conditions),
        ) as ledger:
            for row in progress(
                cohort.to_dict("records"), description=f"EXP8 {split} transfer", unit="comment"
            ):
                sid = row["sample_id"]
                if ledger.get(sid) is None:
                    ledger.put(sid, self._evaluate_recipient(split, row, conditions, donors))
            records = [record for result in ledger.rows() for record in result]
        baseline = pd.DataFrame(row for row in records if row["retriever"] == BASELINE[0])
        predictions, metrics = summarize(records, baseline, split, CONDITION)
        if set(zip(metrics.retriever, metrics.alpha)) != {BASELINE, *conditions}:
            raise ValueError(f"Incomplete {split} condition grid")
        coverage = (
            predictions.assign(
                applied=predictions.retriever.ne(BASELINE[0]) & predictions.abstention.isna()
            )
            .groupby(list(CONDITION), as_index=False)
            .applied.sum()
        )
        metrics = metrics.merge(
            coverage.rename(columns={"applied": "donors_applied"}),
            on=list(CONDITION),
            validate="one_to_one",
        )
        self.store.parquet(f"{split}/predictions.parquet", predictions)
        self.store.parquet(
            f"{split}/path_scores.parquet",
            pd.DataFrame(
                dict(
                    sample_id=row["sample_id"],
                    retriever=row["retriever"],
                    alpha=row["alpha"],
                    label=label,
                    **scores,
                )
                for row in records
                for label, scores in row["scores"].items()
            ),
        )
        return metrics

    def run(self, validation_only=False):
        if self.store.valid("run", self.store.manifest):
            return self.store.root
        with RecordLedger(self.store.root / "donors.sqlite", self.store.manifest) as donors:
            self.store.json("status.json", dict(stage="validation", complete=False))
            grid = tuple((method, alpha) for method in RETRIEVERS for alpha in GAINS)
            validation = self._evaluate("validation", grid, donors)
            path = self.store.csv("validation/gain_grid.csv", validation)
            strengths = choose_strengths(validation)
            selection = dict(strengths=strengths, validation_sha256=checksum(path))
            if (self.store.root / "selected_gains.json").is_file() and (
                self.store.read_json("selected_gains.json") != selection
            ):
                raise ValueError("Frozen validation strengths changed; use a new EXP8 run")
            self.store.json("selected_gains.json", selection)
            keys = [BASELINE, *strengths.items()]
            metrics = validation.set_index(list(CONDITION)).loc[keys].reset_index()
            if not validation_only:
                self.store.json("status.json", dict(stage="test", complete=False))
                test = self._evaluate("test", tuple(strengths.items()), donors)
                metrics = pd.concat([metrics, test], ignore_index=True)
            self.store.csv("metrics.csv", metrics)
            self.store.json(
                "status.json",
                dict(
                    stage="validation_complete" if validation_only else "complete",
                    complete=not validation_only,
                ),
            )
        if not validation_only:
            self.store.finish()
        return self.store.root
