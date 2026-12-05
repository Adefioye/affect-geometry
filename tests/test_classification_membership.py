"""Complete-path mathematics, frozen prompt replay, paired comparisons, and score-only resume."""

import importlib.metadata
import json
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from affect_geometry.classification.data import EXPECTED
from affect_geometry.classification.inference import Generator
from affect_geometry.classification.membership import (
    MembershipScorer,
    add_membership,
    membership_top1,
)
from affect_geometry.classification.pipeline import classify
from affect_geometry.classification.protocol import (
    EMOTIONS,
    MODELS,
    PROTOCOL,
    digest,
    prompt,
    score,
)
from affect_geometry.classification.reference import (
    BASELINES,
    ClassificationReference,
    download_reference,
    file_hash,
)
from affect_geometry.classification.reporting import summarize
from affect_geometry.classification.reproduction import compare_reference, reproduce
from affect_geometry.classification.storage import Ledger


class Tokenizer:
    pad_token_id, eos_token_id, all_special_ids = 0, 2, [0, 1, 2]

    def encode(self, text, **_):
        if text in {"short", "long"}:
            return [1, 90] if text == "short" else [1, 91, 92, 93]
        label = text.strip()
        return [3, EMOTIONS.index(label) + 10] + ([80] if label == "disappointment" else [])

    def decode(self, ids, **_):
        pieces = {
            0: "",
            1: "BOS",
            2: "",
            3: " ",
            80: "ment",
            90: "short",
            91: "long",
            92: "er",
            93: "prompt",
        }
        pieces.update(
            {
                i + 10: label if label != "disappointment" else "disappoint"
                for i, label in enumerate(EMOTIONS)
            }
        )
        return "".join(pieces[int(i)] for i in ids)


@pytest.mark.parametrize("architecture", ["olmo2", "gemma2", "apertus"])
def test_native_membership_matches_manual_complete_path_likelihoods(architecture):
    import transformers

    names = dict(
        olmo2=("Olmo2Config", "Olmo2ForCausalLM"),
        gemma2=("Gemma2Config", "Gemma2ForCausalLM"),
        apertus=("ApertusConfig", "ApertusForCausalLM"),
    )
    config_name, model_name = names[architecture]
    if not hasattr(transformers, model_name):
        pytest.skip(f"Local Transformers does not provide {model_name}")
    torch.manual_seed(5)
    config = getattr(transformers, config_name)(
        vocab_size=100,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = getattr(transformers, model_name)(config).eval()
    tokenizer = Tokenizer()
    scorer = MembershipScorer(
        SimpleNamespace(model=model, tokenizer=tokenizer, chat=False, limit=10), batch_size=32
    )
    rows = [
        dict(rendered_prompt=text, prompt_hash=digest(text), input_token_count=n, emotion=gold)
        for text, n, gold in (("short", 2, "joy"), ("long", 4, "disappointment"))
    ]
    result = scorer.score_batch(rows)
    for row, actual in zip(rows, result, strict=True):
        manual = []
        prefix = tokenizer.encode(row["rendered_prompt"])
        for j, label in enumerate(EMOTIONS):
            path = scorer.paths[label]
            ids = torch.tensor([prefix + path[:-1]])
            with torch.no_grad():
                logits = model(ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
            logp = logits[0, len(prefix) - 1 :].float().log_softmax(-1)
            values = logp[torch.arange(len(path)), torch.tensor(path)]
            manual.append(float(values.sum()))
            assert actual["membership_label_scores"][j] == pytest.approx(
                float(values[:-1].sum()), abs=5e-6
            )
            assert actual["membership_stop_scores"][j] == pytest.approx(float(values[-1]), abs=5e-6)
            assert actual["membership_log_scores"][j] == pytest.approx(manual[-1], abs=5e-6)
        assert actual["membership_top1_prediction"] == membership_top1(manual)
    scorer.batch_size = 1
    singles = scorer.score_batch(rows)
    for a, b in zip(result, singles, strict=True):
        assert a["membership_log_scores"] == pytest.approx(b["membership_log_scores"], abs=5e-6)


def test_membership_rejects_partial_or_nonfinite_paths_and_ties_use_canonical_order():
    assert membership_top1([0.0] * 28) == EMOTIONS[0]
    with pytest.raises(ValueError, match="all 28"):
        membership_top1([0.0] * 27)
    with pytest.raises(ValueError, match="finite"):
        membership_top1([float("nan")] * 28)


def test_saved_prompt_generation_never_calls_dynamic_chat_template():
    class SavedTokenizer(Tokenizer):
        def __call__(self, texts, **kwargs):
            assert texts == ["short", "long"] and kwargs["padding"]
            return dict(
                input_ids=torch.tensor([[0, 0, 1, 90], [1, 91, 92, 93]]),
                attention_mask=torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]]),
            )

        def apply_chat_template(self, *_args, **_kwargs):
            raise AssertionError("Apertus must keep the date in the archived rendered prompt")

    def generate(input_ids, **_):
        return torch.cat([input_ids, torch.tensor([[10, 2], [10, 2]])], dim=1)

    generator = Generator.__new__(Generator)
    generator.tokenizer = SavedTokenizer()
    generator.model = SimpleNamespace(
        config=SimpleNamespace(max_position_embeddings=64),
        device="cpu",
        generation_config=SimpleNamespace(eos_token_id=2),
        generate=generate,
    )
    generator.chat, generator.limit, generator.use_saved_prompts = True, 10, True
    rows = [
        dict(
            sample_id=str(i),
            text="x",
            reference_rendered_prompt=text,
            reference_prompt_hash=digest(text),
            reference_input_token_count=n,
            reference_label_order=EMOTIONS,
        )
        for i, (text, n) in enumerate((("short", 2), ("long", 4)))
    ]
    actual = generator.batch(rows, 42)
    assert [r["rendered_prompt"] for r in actual] == ["short", "long"]
    assert all(r["raw_response"] == "admiration" for r in actual)
    rows[0]["reference_input_token_count"] = 3
    with pytest.raises(ValueError, match="tokenization differs"):
        generator.batch(rows, 42)


@pytest.fixture
def reference(tmp_path, monkeypatch):
    for split, count in dict(train=2, validation=1, test=2).items():
        monkeypatch.setitem(EXPECTED, split, count)
    root = tmp_path / "reference"
    (root / "data").mkdir(parents=True)
    records = []
    for split, n in EXPECTED.items():
        rows = []
        for i in range(n):
            row = dict(
                id=f"{split}-{i}",
                sample_id=f"{split}-{i}",
                text=f"example {i}",
                source_split=split,
                source_row=i,
                text_hash=digest(f"example {i}"),
                labels=[17],
                label_id=17,
                emotion="joy",
            )
            payload, order = prompt(row, 42)
            rendered = "Archived system date: 2026-10-22\n" + payload
            row.update(
                rendered_prompt=rendered,
                prompt_hash=digest(rendered),
                label_order=order,
                input_token_count=3,
                inference_batch_size=5,
                status="completed",
                generated_token_ids=[10, 2],
                raw_response="joy",
                **score("joy", "joy"),
            )
            rows.append(row)
        records.extend(rows)
        pq.write_table(pa.Table.from_pylist(rows[::-1]), root / "data" / f"{split}-00000.parquet")
    manifest = dict(
        model_id=MODELS["apertus"][0],
        model_revision="a" * 40,
        dataset_id="google-research-datasets/go_emotions",
        dataset_revision="b" * 40,
        seed=42,
        batch_size=32,
        run_id="full",
        pilot_limit=0,
        dtype="float32",
        device="cpu",
        protocol=PROTOCOL,
        chat=True,
        chat_template="native template",
        max_new_tokens=10,
        do_sample=False,
        num_beams=1,
        code_hash="old-code",
        sample_ids_hash=digest("\n".join(r["sample_id"] for r in records)),
        versions={"torch": importlib.metadata.version("torch")},
    )
    (root / "manifest.json").write_text(json.dumps(manifest))
    return ClassificationReference(root, "apertus")


class FakeGenerator:
    calls = []
    template = "native template"

    def __init__(self, *_args, **kwargs):
        assert kwargs["use_saved_prompts"] is True

    def batch(self, rows, seed):
        type(self).calls.append([r["sample_id"] for r in rows])
        return [
            dict(
                raw_response="joy",
                generated_token_ids=[10, 2],
                rendered_prompt=r["reference_rendered_prompt"],
                prompt_hash=r["reference_prompt_hash"],
                label_order=r["reference_label_order"],
                input_token_count=3,
                inference_batch_size=len(rows),
                generation_finish_reason="eos",
            )
            for r in rows
        ]


class FakeScorer:
    calls = []

    def __init__(self, generator=None, batch_size=32):
        self.batch_size = batch_size

    def metadata(self):
        return dict(labels=EMOTIONS, score_batch_size=self.batch_size)

    def score_batch(self, rows):
        type(self).calls.append([r["sample_id"] for r in rows])
        return [
            dict(
                membership_log_scores=[1.0 if label == "joy" else -2.0 for label in EMOTIONS],
                membership_label_scores=[0.0] * 28,
                membership_stop_scores=[0.0] * 28,
            )
            for _ in rows
        ]


def test_full_reproduction_matches_original_and_membership_resumes_independently(
    reference, tmp_path
):
    FakeGenerator.calls, FakeScorer.calls = [], []
    before = {p: file_hash(p) for p in reference.root.rglob("*") if p.is_file()}
    output = tmp_path / "fresh"
    rows = reproduce(reference, output, generator_factory=FakeGenerator, scorer_factory=FakeScorer)
    assert all(r["correct"] and r["compat_correct"] and r["membership_top1_correct"] for r in rows)
    assert FakeGenerator.calls == [[r["sample_id"] for r in reference.rows]]
    assert all("2026-10-22" in r["rendered_prompt"] for r in rows)
    compared = pd.read_csv(output / "comparison/accuracy_comparison.csv")
    nonempty = compared[compared.n_expected.gt(0)]
    assert nonempty.same_accuracy.all() and nonempty.changed_sample_outcomes.eq(0).all()
    summary = pd.read_csv(output / "analyses/summary.csv")
    assert summary.iloc[0].membership_top1_accuracy_pct == 100
    assert all(
        pq.read_table(output / "dataset" / f"{split}.parquet")
        .schema.field("membership_top1_correct")
        .type
        == pa.bool_()
        for split in EXPECTED
    )
    calls = len(FakeScorer.calls)
    reproduce(reference, output, generator_factory=FakeGenerator, scorer_factory=FakeScorer)
    assert len(FakeGenerator.calls) == 1 and len(FakeScorer.calls) == calls
    assert before == {p: file_hash(p) for p in before}


def test_equal_accuracy_can_hide_changed_sample_outcomes(reference, tmp_path):
    rows = [dict(r) for r in reference.records]
    reference.records[0].update(score("anger", "joy"), raw_response="anger")
    rows[1].update(score("anger", "joy"), raw_response="anger")
    metrics = compare_reference(reference, rows, tmp_path)
    strict = next(
        r for r in metrics if (r["split"], r["emotion"], r["metric"]) == ("all", "all", "strict")
    )
    assert strict["same_accuracy"] and strict["changed_sample_outcomes"] == 2


def test_test_split_reproduction_only_reads_scores_and_compares_test_samples(reference, tmp_path):
    for path in (reference.root / "data").glob("*.parquet"):
        if not path.name.startswith("test-"):
            path.unlink()
    test_reference = ClassificationReference(reference.root, reference.model, split="test")
    output = tmp_path / "fresh-test"

    class CheckComparison(FakeScorer):
        calls = []

        def score_batch(self, rows):
            assert (output / "comparison/accuracy_comparison.csv").is_file()
            return super().score_batch(rows)

    FakeGenerator.calls = []
    rows = reproduce(
        test_reference, output, generator_factory=FakeGenerator, scorer_factory=CheckComparison
    )

    ids = [row["sample_id"] for row in test_reference.rows]
    assert FakeGenerator.calls == [ids] and CheckComparison.calls == [ids]
    assert {row["source_split"] for row in rows} == {"test"}
    assert {path.name for path in (output / "dataset").iterdir()} == {"test.parquet"}
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["split"] == "test" and manifest["batch_start_offset"] == 3
    assert manifest["sample_ids_hash"] == digest("\n".join(ids))
    comparison = pd.read_csv(output / "comparison/accuracy_comparison.csv")
    test_totals = comparison[comparison.split.eq("test") & comparison.emotion.eq("all")]
    assert set(comparison.split) == {"all", "test"}
    assert set(test_totals.metric) == {"strict", "relaxed"}
    assert test_totals.n_completed.eq(len(ids)).all() and test_totals.same_accuracy.all()


def test_full_resume_preserves_original_companions_across_split_boundaries(reference, tmp_path):
    manifest = dict(reference.manifest, preserve_batch_context=True)
    ledger = Ledger(tmp_path, manifest)
    ledger.put(dict(reference.records[0], attempt_count=1))
    ledger.close()
    FakeGenerator.calls = []
    generator = FakeGenerator(use_saved_prompts=True)
    actual = classify(reference.rows, generator, tmp_path, manifest)
    assert FakeGenerator.calls == [[r["sample_id"] for r in reference.rows]]
    assert all(r["inference_batch_size"] == 5 for r in actual)


def test_membership_interruption_keeps_generated_results_and_committed_scores(reference, tmp_path):
    rows = [dict(r) for r in reference.records]
    manifest = dict(reference.manifest, batch_size=1)

    class Interrupted(FakeScorer):
        def score_batch(self, batch):
            if batch[0]["sample_id"] == rows[1]["sample_id"]:
                raise KeyboardInterrupt
            return super().score_batch(batch)

    with pytest.raises(KeyboardInterrupt):
        add_membership(rows, Interrupted(), tmp_path, manifest)
    exported = pq.read_table(tmp_path / "dataset/train.parquet").to_pylist()
    assert all(r["correct"] for r in exported)
    assert sum(r["membership_status"] == "completed" for r in exported) == 1
    assert exported[1]["membership_top1_correct"] is None
    FakeScorer.calls = []
    completed = add_membership(rows, FakeScorer(), tmp_path, manifest)
    assert all(r["membership_status"] == "completed" for r in completed)
    assert [rows[0]["sample_id"]] not in FakeScorer.calls


def test_missing_membership_is_not_an_incorrect_prediction():
    result = summarize([dict(status="completed", **score("joy", "joy"))], "test", "joy")
    assert result["correct_pct"] == 100
    assert result["n_membership_completed"] == 0
    assert result["membership_top1_accuracy_pct"] is None


def test_reference_rejects_an_altered_archived_prompt(reference):
    path = next((reference.root / "data").glob("train-*.parquet"))
    records = pq.read_table(path).to_pylist()
    records[0]["rendered_prompt"] += " changed date"
    pq.write_table(pa.Table.from_pylist(records), path)
    with pytest.raises(ValueError, match="inconsistent"):
        ClassificationReference(reference.root, "apertus")


def test_downloads_only_pinned_reference_inputs(monkeypatch, tmp_path):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: calls.append((a, k)))
    for model in BASELINES:
        download_reference(tmp_path, model, "private-token")
        args, kwargs = calls[-1]
        assert args == (f"kokolamba/exp2-goemotions-single-label-{model}",)
        assert kwargs["revision"] == BASELINES[model]
        assert kwargs["allow_patterns"] == ["manifest.json", "data/*.parquet"]
    download_reference(tmp_path, "gemma2", "private-token", split="test")
    assert calls[-1][1]["allow_patterns"] == ["manifest.json", "data/test-*.parquet"]
