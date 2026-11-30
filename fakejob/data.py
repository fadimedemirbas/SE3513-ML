"""Load, clean and split the dataset exactly as in fake_job_detection.ipynb.

The grouping and split logic is copied from the main notebook so that every
experiment uses the same held-out test set (2,597 postings, 131 fake).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors

DATASET_HANDLE = "shivamb/real-or-fake-fake-jobposting-prediction/versions/1"
TARGET = "fraudulent"


def load_raw() -> pd.DataFrame:
    """Download (or reuse the cached copy of) version 1 of the dataset."""
    import kagglehub

    dataset_dir = kagglehub.dataset_download(DATASET_HANDLE)
    return pd.read_csv(Path(dataset_dir) / "fake_job_postings.csv")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates (ignoring job_id) and rows without a description."""
    comparison_columns = df.columns.drop("job_id")
    clean_df = df.drop_duplicates(subset=comparison_columns)
    return clean_df.dropna(subset=["description"]).copy()


def description_groups(model_df: pd.DataFrame, radius: float = 0.10) -> pd.Series:
    """Group postings whose descriptions are near-duplicates.

    Two postings are linked when the cosine distance between their TF-IDF
    description vectors is at most `radius`; groups are the connected
    components of that graph. Postings in one group never cross a split.
    """
    normalized = (
        model_df["description"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    )
    matrix = TfidfVectorizer().fit_transform(normalized)
    graph = NearestNeighbors(radius=radius, metric="cosine", algorithm="brute").fit(
        matrix
    ).radius_neighbors_graph(matrix, mode="connectivity")
    _, labels = connected_components(graph, directed=False)
    return pd.Series(labels, index=model_df.index, name="group")


@dataclass
class Split:
    model_df: pd.DataFrame
    groups: pd.Series
    train_index: pd.Index
    val_index: pd.Index
    test_index: pd.Index

    @property
    def dev_index(self) -> pd.Index:
        """Training + validation rows: everything except the held-out test set."""
        return self.train_index.append(self.val_index)

    @property
    def y(self) -> pd.Series:
        return self.model_df[TARGET]


def make_split(model_df: pd.DataFrame, groups: pd.Series, random_state: int = 42) -> Split:
    """Reproduce the notebook's 20-fold grouped assignment (14 train / 3 val / 3 test)."""
    splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=random_state)
    fold_ids = pd.Series(-1, index=model_df.index)
    for fold_number, (_, positions) in enumerate(
        splitter.split(model_df, model_df[TARGET], groups=groups)
    ):
        fold_ids.iloc[positions] = fold_number

    split = Split(
        model_df=model_df,
        groups=groups,
        train_index=fold_ids.index[fold_ids < 14],
        val_index=fold_ids.index[(fold_ids >= 14) & (fold_ids < 17)],
        test_index=fold_ids.index[fold_ids >= 17],
    )
    _check_no_group_overlap(split)
    return split


def _check_no_group_overlap(split: Split) -> None:
    parts = {
        "train": set(split.groups.loc[split.train_index]),
        "val": set(split.groups.loc[split.val_index]),
        "test": set(split.groups.loc[split.test_index]),
    }
    for first, second in [("train", "val"), ("train", "test"), ("val", "test")]:
        shared = parts[first] & parts[second]
        assert not shared, f"{len(shared)} groups shared between {first} and {second}"


def load_split() -> Split:
    """One call that returns the cleaned data, the groups and the fixed split."""
    model_df = clean(load_raw())
    return make_split(model_df, description_groups(model_df))


# --- Company-aware grouping (company_aware_evaluation.ipynb) --------------------

def normalized_profiles(model_df: pd.DataFrame) -> pd.Series:
    """Lower-cased company profiles with collapsed whitespace; empty string when missing."""
    profile = model_df["company_profile"].fillna("").str.lower()
    return profile.str.replace(r"\s+", " ", regex=True).str.strip()


def company_groups(model_df: pd.DataFrame, groups: pd.Series) -> pd.Series:
    """Merge description groups that share an identical, non-empty company profile.

    The description groups and the distinct profiles form a bipartite graph; its
    connected components are the new groups. Postings without a profile do not link
    anything, otherwise all of them would end up in one group. A company that posts
    several different ads therefore stays on one side of every split.
    """
    group_codes, group_values = pd.factorize(groups)
    profiles = normalized_profiles(model_df)
    profile_codes, profile_values = pd.factorize(profiles.where(profiles != ""))
    linked = profile_codes >= 0
    n_nodes = len(group_values) + len(profile_values)
    edges = coo_matrix(
        (np.ones(linked.sum()), (group_codes[linked], len(group_values) + profile_codes[linked])),
        shape=(n_nodes, n_nodes),
    )
    _, labels = connected_components(edges, directed=False)
    return pd.Series(labels[group_codes], index=model_df.index, name="company_group")


# Large company groups make StratifiedGroupKFold's class balance depend on the seed
# (seed 2026 put 9.6% fake postings in the test set). The seed is therefore the smallest
# one whose test set has 2,300-2,900 postings and a fake share of 4.5-5.5%, a rule that
# looks only at labels and sizes, never at model scores. The original split keeps seed 42.
COMPANY_SPLIT_SEED = 1


def _check_no_shared_profiles(split: Split) -> None:
    profiles = normalized_profiles(split.model_df)
    parts = {name: set(profiles.loc[index]) - {""} for name, index in
             [("train", split.train_index), ("val", split.val_index), ("test", split.test_index)]}
    for first, second in [("train", "val"), ("train", "test"), ("val", "test")]:
        shared = parts[first] & parts[second]
        assert not shared, f"{len(shared)} company profiles shared between {first} and {second}"


def load_company_split() -> Split:
    """Cleaned data split so that neither similar descriptions nor identical company
    profiles cross the train / validation / test boundaries.

    This is a new split (seed COMPANY_SPLIT_SEED) with its own test set; the original
    split from `load_split()` is unchanged.
    """
    model_df = clean(load_raw())
    groups = company_groups(model_df, description_groups(model_df))
    split = make_split(model_df, groups, random_state=COMPANY_SPLIT_SEED)
    _check_no_shared_profiles(split)
    return split


# --- Feature frame used by the current final model (Experiment 3) ---------------

REFERENCE_TEXT_COLUMNS = ["title", "company_profile", "description"]
REFERENCE_CATEGORICAL_COLUMNS = ["employment_type", "required_experience"]
REFERENCE_BINARY_COLUMNS = ["telecommuting", "has_company_logo"]


def reference_features(model_df: pd.DataFrame) -> pd.DataFrame:
    """Build the input frame expected by the saved Experiment 3 pipeline."""
    features = model_df[REFERENCE_CATEGORICAL_COLUMNS + REFERENCE_BINARY_COLUMNS].copy()
    features["combined_text"] = (
        model_df[REFERENCE_TEXT_COLUMNS].fillna("").agg(" ".join, axis=1)
    )
    features[REFERENCE_CATEGORICAL_COLUMNS] = features[REFERENCE_CATEGORICAL_COLUMNS].fillna(
        "Unknown"
    )
    return features
