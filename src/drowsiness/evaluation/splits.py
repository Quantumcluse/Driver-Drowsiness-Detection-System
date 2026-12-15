"""Evaluation protocols and the guard that keeps subjects from leaking."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold

from drowsiness.config import Config

Split = tuple[np.ndarray, np.ndarray]

PROTOCOLS: dict[str, dict[str, Any]] = {
    "loso": {
        "name": "Leave-one-subject-out",
        "short": "LOSO",
        "subject_independent": True,
        "description": "Train on 10 people, test on the 11th, for every person. "
        "Estimates performance on a driver the model has never seen. Primary protocol.",
    },
    "group_kfold": {
        "name": "Grouped 5-fold",
        "short": "Group 5-fold",
        "subject_independent": True,
        "description": "Whole subjects are assigned to folds, repeated with three different "
        "groupings. Checks that the LOSO result does not hinge on one partition.",
    },
    "loso_subject_norm": {
        "name": "LOSO with unlabelled calibration",
        "short": "LOSO + calibration",
        "subject_independent": True,
        "description": "LOSO, but each person's data is standardised using their own unlabelled "
        "recording. Needs a full session from the new driver first, and benefits from that "
        "session being class-balanced, so it is an optimistic bound.",
    },
    "window_kfold": {
        "name": "Random window 5-fold",
        "short": "Random windows",
        "subject_independent": False,
        "description": "Windows are shuffled regardless of who they came from, as in V1. The same "
        "person is in training and test, so this overstates performance on new drivers.",
    },
}


def assert_disjoint(subjects: np.ndarray, train: np.ndarray, test: np.ndarray) -> None:
    shared = set(subjects[train].tolist()) & set(subjects[test].tolist())
    if shared:
        raise AssertionError(f"Subject leakage: {sorted(shared)} in both train and test")


def outer_splits(
    protocol: str, y: np.ndarray, subjects: np.ndarray, config: Config, repeat: int
) -> list[Split]:
    seed = config["seed"] + repeat
    if protocol in ("loso", "loso_subject_norm"):
        splits = list(LeaveOneGroupOut().split(y, y, subjects))
    elif protocol == "group_kfold":
        k = config["protocols"][protocol]["folds"]
        splits = list(GroupKFold(k, shuffle=True, random_state=seed).split(y, y, subjects))
    elif protocol == "window_kfold":
        k = config["protocols"][protocol]["folds"]
        splits = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(y, y))
    else:
        raise ValueError(f"Unknown protocol: {protocol!r}")
    if PROTOCOLS[protocol]["subject_independent"]:
        for train, test in splits:
            assert_disjoint(subjects, train, test)
    return splits


def inner_splits(
    y: np.ndarray, subjects: np.ndarray, folds: int, grouped: bool, seed: int
) -> list[Split]:
    """Splits of the training set for tuning and calibration, grouped like the outer ones."""
    if grouped:
        splits = list(GroupKFold(folds, shuffle=True, random_state=seed).split(y, y, subjects))
        for train, test in splits:
            assert_disjoint(subjects, train, test)
        return splits
    return list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y))


def early_stopping_split(
    y: np.ndarray, subjects: np.ndarray, n_val: int, grouped: bool, seed: int
) -> Split:
    """(train, validation) indices for early stopping, drawn only from the training set."""
    if grouped:
        rng = np.random.default_rng(seed)
        held = rng.choice(np.unique(subjects), size=n_val, replace=False)
        mask = np.isin(subjects, held)
        train, val = np.flatnonzero(~mask), np.flatnonzero(mask)
        assert_disjoint(subjects, train, val)
        return train, val
    return next(iter(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)))
