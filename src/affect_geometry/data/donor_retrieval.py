"""Archived EXP6 recipients and the full model-specific EXP2 donor population."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from affect_geometry.classification.environment import PROJECT_ROOT
from affect_geometry.classification.protocol import EMOTIONS, MODELS, parse_strict
from affect_geometry.data.classification_source import read_classification
from affect_geometry.data.neuron_transfer import DonorRetriever
from affect_geometry.logging import progress
from affect_geometry.persistence.correctness_geometry import checksum, fingerprint
from affect_geometry.persistence.neuron_transfer import NeuronStore

SPLITS = ("validation", "test")
RETRIEVERS = ("tfidf", "semantic")
EXP6_RUNS = {
    "gemma2": "exp6-gemma2-9b-activation-scaling",
    "olmo2": "exp6-olmo2-activation-scaling",
    "apertus": "exp6-apertus-8b-activation-scaling",
}
COHORT_FILES = tuple(f"{split}/cohort.parquet" for split in SPLITS)
EXP6_FILES = ("manifest.json", "status.json", *COHORT_FILES)
MASK_FILES = (
    "discovery/masks.json",
    "discovery/architecture.json",
    "discovery/label_paths.json",
)
JACCARD_THRESHOLD = 0.90


def exp6_directory(model, cache, token, local=None, revision="main", *, with_mask=False):
    if local is not None:
        return Path(local), None
    run = EXP6_RUNS[model]
    files = (*EXP6_FILES, *MASK_FILES) if with_mask and model != "olmo2" else EXP6_FILES
    local = PROJECT_ROOT / "outputs/exp6" / run
    if revision == "main" and all((local / name).is_file() for name in files):
        return local, None

    from huggingface_hub import HfApi, snapshot_download

    repo = f"kokolamba/exp3-{model}"
    folder = f"neuron-communities/{run}"
    sha = HfApi(token=token).dataset_info(repo, revision=revision).sha
    if not re.fullmatch(r"[a-fA-F0-9]{40}", sha or ""):
        raise ValueError("The Hub did not resolve an immutable EXP6 dataset commit")
    destination = Path(cache) / repo.replace("/", "--") / sha
    snapshot_download(
        repo,
        repo_type="dataset",
        revision=sha,
        token=token,
        local_dir=destination,
        allow_patterns=[f"{folder}/{name}" for name in files],
    )
    return destination / folder, dict(repo_id=repo, folder=folder, revision=sha)


def full_donor_bank(rows):
    if rows.correct.isna().any() or not rows.emotion.isin(EMOTIONS).all():
        raise ValueError("EXP2 must contain resolved strict outcomes and canonical gold labels")
    strict = rows.raw_response.map(parse_strict).eq(rows.emotion)
    if not strict.eq(rows.correct).all():
        raise ValueError("Saved EXP2 strict correctness disagrees with its generated labels")
    bank = rows.loc[rows.source_split.eq("train") & strict].sort_values("sample_id")
    if bank.empty:
        raise ValueError("Expected a nonempty bank of strictly correct training donors")
    return bank


def archived_recipients(rows, root):
    population = rows.set_index("sample_id", drop=False)
    cohorts = {}
    for split, filename in zip(SPLITS, COHORT_FILES, strict=True):
        archived = pd.read_parquet(root / filename)
        if (
            len(archived) != 200
            or archived.sample_id.duplicated().any()
            or not archived.sample_id.isin(population.index).all()
        ):
            raise ValueError(f"Expected 200 unique archived EXP6 {split} IDs in EXP2")
        cohort = population.loc[archived.sample_id].reset_index(drop=True)
        identity_fields = ["source_split", "emotion", "prompt_hash", "correct"]
        if (
            not cohort.source_split.eq(split).all()
            or cohort.correct.value_counts().to_dict() != {True: 100, False: 100}
            or not cohort[identity_fields].equals(archived[identity_fields].reset_index(drop=True))
        ):
            raise ValueError(f"Archived EXP6 {split} cohort differs from EXP2")
        cohorts[split] = cohort
    return cohorts


class DonorPopulation:
    def __init__(self, model, classification_root, exp6_root, hub):
        rows, self.source_model, audit = read_classification(classification_root, MODELS[model][0])
        if "id" not in rows or rows.id.isna().any():
            raise ValueError("The EXP2 snapshot must preserve the GoEmotions comment IDs")
        self.model = model
        self.exp6_root = Path(exp6_root)
        self.exp6_hub = hub
        self.exp6_manifest = json.loads((self.exp6_root / "manifest.json").read_text())
        status = json.loads((self.exp6_root / "status.json").read_text())
        if (
            self.exp6_manifest["experiment"] != "exp6_activation_scaling"
            or self.exp6_manifest["config"]["run_id"] != EXP6_RUNS[model]
            or self.exp6_manifest["source_model"] != self.source_model
            or status != {"complete": True, "stage": "complete"}
        ):
            raise ValueError(
                f"Expected the completed EXP6 run and matching EXP2 inputs for {model}"
            )
        self.bank = full_donor_bank(rows)
        self.cohorts = archived_recipients(rows, self.exp6_root)
        self.provenance = dict(
            model=model,
            source_model=self.source_model,
            # File paths may differ between the retrieval and GPU hosts.
            classification={Path(p).name: sha for p, sha in audit["checksums"].items()},
            exp6={name: checksum(self.exp6_root / name) for name in EXP6_FILES},
            strict_correct_train=len(self.bank),
            donors_per_gold=self.bank.emotion.value_counts().to_dict(),
        )


def select_donors(population, encode):
    """Pick the highest scoring eligible donor for each frozen recipient and method."""
    retriever = DonorRetriever(population.bank[["sample_id", "emotion", "text"]], JACCARD_THRESHOLD)
    recipients = pd.concat(population.cohorts.values(), ignore_index=True)
    # Encode each distinct raw comment once for this model's run.
    texts = list(dict.fromkeys([*retriever.bank.text, *recipients.text]))
    vectors = np.asarray(encode(texts), dtype=np.float32)
    if (
        vectors.ndim != 2
        or len(vectors) != len(texts)
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    ):
        raise ValueError("Semantic retrieval requires one finite unit embedding per comment")
    indices = {text: i for i, text in enumerate(texts)}
    bank_vectors = vectors[[indices[text] for text in retriever.bank.text]]
    comment_ids = population.bank.set_index("sample_id").id
    mappings = []
    for row in progress(
        recipients.to_dict("records"), description="Selecting same-gold donors", unit="comment"
    ):
        eligible, _ = retriever.eligible_indices(row, row["emotion"])
        winners = dict.fromkeys(RETRIEVERS)
        if eligible:
            lexical = retriever.lexical_scores(row["text"])[eligible]
            semantic = bank_vectors[eligible] @ vectors[indices[row["text"]]]
            for method, scores in zip(RETRIEVERS, (lexical, semantic), strict=True):
                # Eligible indices follow sample-ID order, so the first maximum wins ties.
                winners[method] = retriever.bank.at[eligible[int(scores.argmax())], "sample_id"]
        mappings.extend(
            dict(
                split=row["source_split"],
                retriever=m,
                recipient_id=row["sample_id"],
                recipient_comment_id=row["id"],
                donor_id=d,
                donor_comment_id=comment_ids[d] if d is not None else None,
            )
            for m, d in winners.items()
        )
    return pd.DataFrame(mappings)


def load_donors(root, population):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    checkpoint = json.loads((root / "checkpoints/run.json").read_text())
    path = root / "donors.parquet"
    sha = checksum(path)
    if (
        manifest["experiment"] != "exp7_donor_retrieval"
        or manifest["population"] != population.provenance
        or checkpoint["provenance"] != fingerprint(manifest)
        or checkpoint["artifacts"]["donors.parquet"] != sha
    ):
        raise ValueError("EXP7 donor artifact or archived source provenance differs")
    pairs = pd.read_parquet(path)
    expected = {
        (split, sample_id, method)
        for split, cohort in population.cohorts.items()
        for sample_id in cohort.sample_id
        for method in RETRIEVERS
    }
    actual = set(pairs[["split", "recipient_id", "retriever"]].itertuples(index=False, name=None))
    if actual != expected or len(pairs) != len(expected):
        raise ValueError("EXP7 must cover every recipient and each retrieval method exactly once")
    recipients = pd.concat(population.cohorts.values()).set_index("sample_id")
    donors = population.bank.set_index("sample_id")
    paired = pairs.loc[pairs.donor_id.notna()]
    if (
        not paired.donor_id.map(donors.emotion)
        .eq(paired.recipient_id.map(recipients.emotion))
        .all()
    ):
        raise ValueError("An EXP7 donor is absent from the same-gold strictly correct bank")
    if (
        not pairs.recipient_id.map(recipients.id).eq(pairs.recipient_comment_id).all()
        or not paired.donor_id.map(donors.id).eq(paired.donor_comment_id).all()
        or not pairs.donor_id.isna().eq(pairs.donor_comment_id.isna()).all()
    ):
        raise ValueError("EXP7 comment IDs disagree with the frozen GoEmotions rows")
    return pairs, dict(manifest=fingerprint(manifest), donors_sha256=sha)


def save_donors(root, population, embedding, encode):
    store = NeuronStore(
        root,
        dict(
            experiment="exp7_donor_retrieval",
            population=population.provenance,
            exp6_hub=population.exp6_hub,
            eligibility="strict-correct train, same gold label",
            exclusion=dict(character_ngram=5, jaccard_at_least=JACCARD_THRESHOLD),
            retrievers=dict(tfidf="word unigram/bigram cosine", semantic=embedding),
        ),
    )
    if not store.valid("run", store.manifest):
        path = store.parquet("donors.parquet", select_donors(population, encode))
        store.complete("run", store.manifest, [path])
    return store.root / "donors.parquet"
