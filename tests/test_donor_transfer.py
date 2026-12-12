from types import SimpleNamespace

import numpy as np
import pandas as pd

from affect_geometry.classification.protocol import EMOTIONS
from affect_geometry.data.donor_retrieval import full_donor_bank, save_donors
from affect_geometry.data.donor_transfer import TransferMask
from affect_geometry.experiments.activation_scaling import GAINS
from affect_geometry.experiments.donor_transfer import DonorTransferExperiment


def test_frozen_same_gold_donors_and_validation_only_tuning(tmp_path):
    training = [
        ("a", "train", "joy", "the happy bright afternoon", "joy"),
        ("b", "train", "joy", "a wonderful day to celebrate", "joy"),
        ("c", "train", "joy", "the happy bright afternoon today", "neutral"),
        ("d", "train", "sadness", "the happy bright afternoon today", "sadness"),
        ("e", "train", "joy", "the happy bright afternoon today", "joy"),
    ]
    heldout = [
        ("v", "validation", "joy", "the happy bright afternoon today", "neutral"),
        ("t", "test", "joy", "the happy bright afternoon today", "neutral"),
    ]
    rows = pd.DataFrame(
        training + heldout, columns=["sample_id", "source_split", "emotion", "text", "raw_response"]
    ).assign(
        correct=lambda frame: frame.emotion.eq(frame.raw_response),
        prompt_hash=lambda frame: frame.sample_id,
        id=lambda frame: "comment-" + frame.sample_id,
    )
    population = SimpleNamespace(
        bank=full_donor_bank(rows),
        cohorts={split: rows.loc[rows.source_split.eq(split)] for split in ("validation", "test")},
        provenance={"fixture": True},
        source_model={},
        exp6_hub=None,
    )
    assert set(population.bank.sample_id) == {"a", "b", "d", "e"}

    def encode(texts):
        return np.array(
            [[0, 1] if text == training[0][3] else [1, 0] for text in texts],
            dtype=np.float32,
        )

    root7 = tmp_path / "exp7"
    path = save_donors(root7, population, {"fixture": True}, encode)
    pairs = pd.read_parquet(path)
    assert pairs.donor_id.tolist() == ["a", "b", "a", "b"]
    assert pairs.donor_comment_id.tolist() == ["comment-a", "comment-b"] * 2

    observed = []

    class Runner:
        widths = {0: 1}
        scorer = SimpleNamespace(metadata=lambda: {})

        def encode(self, row, menu=None):
            return dict(label_order=EMOTIONS, prompt_hash=row["sample_id"])

        def generate(self, info, gold):
            assert info["prompt_hash"] in {"a", "b"}
            return dict(correct=True, predicted_emotion=gold)

        def coordinates(self, info, members):
            assert members == ((0, 0),)
            return {(0, 0): {"a": 1.0, "b": 2.0}[info["prompt_hash"]]}

        def evaluate(self, info, gold, edits):
            results = []
            for edit in edits:
                prediction = "neutral"
                if edit:
                    donor_value = edit.values[0, 0]
                    observed.append((info["prompt_hash"], donor_value, edit.alpha))
                    if edit.alpha == {1.0: 1.5, 2.0: 0.75}[donor_value]:
                        prediction = gold
                results.append(
                    dict(
                        generation=dict(
                            raw_response=prediction,
                            predicted_emotion=prediction,
                            correct=prediction == gold,
                            valid_label=True,
                            generated_token_ids=[1],
                            generation_finish_reason="eos",
                        ),
                        scores={
                            label: dict(total=float(label == prediction)) for label in EMOTIONS
                        },
                    )
                )
            return results

    mask = TransferMask(((0, 0),), {0: 1}, {}, {}, {"fixture": True})
    experiment = DonorTransferExperiment(
        tmp_path / "exp8", population, mask, root7, runner_factory=lambda *_: Runner()
    )
    experiment.run(validation_only=True)
    assert set(observed) == {("v", donor, alpha) for donor in (1.0, 2.0) for alpha in GAINS}
    selection = experiment.store.read_json("selected_gains.json")
    assert selection["strengths"] == {"tfidf": 1.5, "semantic": 0.75}
    observed.clear()
    root8 = experiment.run()
    assert observed == [("t", 1.0, 1.5), ("t", 2.0, 0.75)]
    test = pd.read_csv(root8 / "metrics.csv").query("split == 'test'")
    assert test.set_index("retriever").strict_accuracy.to_dict() == {
        "baseline": 0.0,
        "tfidf": 1.0,
        "semantic": 1.0,
    }
    assert experiment.store.read_json("selected_gains.json") == selection
