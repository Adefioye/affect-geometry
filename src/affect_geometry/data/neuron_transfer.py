"""EXP5 cohort sampling and deterministic text-only donor retrieval."""

import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from affect_geometry.classification.protocol import EMOTIONS, digest, parse_strict


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def child_seed(seed, *parts):
    return int(digest(":".join(map(str, (seed, *parts))))[:16], 16)


def capped_by_label(frame, cap, seed, purpose):
    selected = []
    for label in EMOTIONS:
        group = frame[frame.emotion.eq(label)].sort_values("sample_id")
        rng = np.random.default_rng(child_seed(seed, purpose, label))
        selected.extend(group.iloc[rng.permutation(len(group))[:cap]].to_dict("records"))
    return (
        pd.DataFrame(selected, columns=frame.columns)
        .sort_values("sample_id")
        .reset_index(drop=True)
    )


def strict_correct_training_bank(train):
    counts = train.groupby("duplicate_group").emotion.nunique()
    conflict = set(counts[counts.gt(1)].index)
    bank = train[train.correct & ~train.duplicate_group.isin(conflict)]
    return bank.sort_values("sample_id").drop_duplicates("duplicate_group")


def order_heldout_candidates(rows, config):
    heldout = rows[rows.source_split.eq("test")].sort_values("sample_id")
    strata = []
    for correct in (True, False):
        stratum = heldout[heldout.correct.eq(correct)]
        cap = config.test_per_outcome
        if len(stratum) < cap and not config.allow_partial_source:
            raise ValueError(
                f"Held-out test needs {cap} rows with saved correct={correct}; found {len(stratum)}"
            )
        rng = np.random.default_rng(child_seed(config.seed, "test", correct))
        strata.append(stratum.iloc[rng.permutation(len(stratum))])
    return pd.concat(strata, ignore_index=True)


def build_cohorts(rows, config):
    rows = rows.copy()
    if rows.sample_id.isna().any() or rows.sample_id.duplicated().any():
        raise ValueError("Missing/duplicate sample IDs")
    if set(rows.emotion) - set(EMOTIONS):
        raise ValueError("Unknown gold labels")
    if not rows.status.eq("completed").all() or rows.correct.isna().any():
        raise ValueError("Resolve source inference failures before EXP5")
    for row in rows.to_dict("records"):
        if (parse_strict(row["raw_response"]) == row["emotion"]) != bool(row["correct"]):
            raise ValueError("Saved strict correctness disagrees with EXP2 parsing")
    rows["duplicate_group"] = rows.text.map(normalize_text).map(digest)
    train = rows[rows.source_split.eq("train")].copy()
    bank = strict_correct_training_bank(train)
    discovery = capped_by_label(bank, config.discovery_per_emotion, config.seed, "discovery")
    selection_bank = discovery
    if config.selection_method == "goodfire_fidelity":
        selection_bank = bank[~bank.duplicate_group.isin(discovery.duplicate_group)]
    selection = capped_by_label(
        selection_bank, config.selection_per_emotion, config.seed, "selection"
    )
    test = order_heldout_candidates(rows, config)
    audit = rows[["sample_id", "source_split", "emotion", "duplicate_group"]].copy()
    all_counts = rows.groupby("duplicate_group").emotion.nunique()
    audit["conflicting_labels"] = audit.duplicate_group.isin(
        set(all_counts[all_counts.gt(1)].index)
    )
    audit["cross_split"] = audit.duplicate_group.isin(
        set(rows.groupby("duplicate_group").source_split.nunique().loc[lambda s: s.gt(1)].index)
    )
    mapping = {}
    errors = train[~train.correct & train.predicted_emotion.isin(EMOTIONS)]
    for index, label in enumerate(EMOTIONS):
        frequencies = errors.loc[errors.emotion.eq(label), "predicted_emotion"].value_counts()
        choices = [v for v in EMOTIONS if v != label and frequencies.get(v, 0) > 0]
        mapping[label] = (
            min(choices, key=lambda v: (-frequencies[v], EMOTIONS.index(v)))
            if choices
            else EMOTIONS[(index + 1) % len(EMOTIONS)]
        )
    return discovery, selection, test, audit, mapping


def grams(text):
    text = normalize_text(text)
    return {text} if len(text) < 5 else {text[i : i + 5] for i in range(len(text) - 4)}


class DonorRetriever:
    def __init__(self, bank, duplicate_threshold=0.90):
        self.bank = bank.sort_values("sample_id").reset_index(drop=True)
        self.threshold = duplicate_threshold
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words=None,
            min_df=1,
            max_df=1.0,
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=False,
            norm="l2",
        )
        self.matrix = None
        if len(bank):
            try:
                self.matrix = self.vectorizer.fit_transform(self.bank.text)
            except ValueError as error:
                if "empty vocabulary" not in str(error):
                    raise
        self.gram_sets = [grams(v) for v in self.bank.text]
        self._cached_recipient = None
        self._rankings = {}

    def lexical_scores(self, text):
        if self.matrix is None:
            return np.zeros(len(self.bank))
        return (self.matrix @ self.vectorizer.transform([text]).T).toarray().ravel()

    def eligible_indices(self, recipient, label):
        recipient_grams = grams(recipient["text"])
        eligible, excluded = [], []
        for i in self.bank.index[self.bank.emotion.eq(label)]:
            donor_id = self.bank.at[i, "sample_id"]
            union = recipient_grams | self.gram_sets[i]
            similarity = len(recipient_grams & self.gram_sets[i]) / max(1, len(union))
            if donor_id == recipient["sample_id"] or similarity >= self.threshold:
                excluded.append(dict(donor_id=donor_id, reason="self_or_near_duplicate"))
                continue
            eligible.append(i)
        return eligible, excluded

    def ranked(self, recipient, label):
        identity = (recipient["sample_id"], digest(recipient["text"]))
        if identity != self._cached_recipient:
            self._cached_recipient, self._rankings = identity, {}
        if label in self._rankings:
            return self._rankings[label]
        similarities = self.lexical_scores(recipient["text"])
        indices, excluded = self.eligible_indices(recipient, label)
        indices.sort(key=lambda i: -similarities[i])  # The bank is sorted by sample ID.
        eligible = [
            dict(donor=self.bank.loc[i].to_dict(), similarity=float(similarities[i]))
            for i in indices
        ]
        self._rankings[label] = (eligible, excluded)
        return eligible, excluded
