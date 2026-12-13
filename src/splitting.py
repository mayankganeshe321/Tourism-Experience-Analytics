"""Deterministic, dependency-free dataset splitting helpers."""

from __future__ import annotations

import numpy as np


def _group_indices(values: np.ndarray) -> dict:
    groups: dict = {}
    for idx, value in enumerate(values):
        groups.setdefault(value, []).append(idx)
    return groups


def stratified_split_indices(values, test_size: float = 0.2, seed: int = 42):
    """Return (train_idx, test_idx) preserving the class distribution."""
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []

    for value, idxs in _group_indices(values).items():
        idxs = np.asarray(idxs)
        rng.shuffle(idxs)
        n_test = max(1, int(round(len(idxs) * test_size)))
        test_parts.append(idxs[:n_test])
        train_parts.append(idxs[n_test:])

    train_idx = np.concatenate(train_parts)
    test_idx = np.concatenate(test_parts)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def stratified_kfold_indices(values, n_splits: int = 5, seed: int = 42):
    """Yield (train_idx, val_idx) folds with a roughly stratified assignment."""
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    fold_assignment = np.empty(len(values), dtype=int)

    for value, idxs in _group_indices(values).items():
        idxs = np.asarray(idxs)
        rng.shuffle(idxs)
        fold_assignment[idxs] = np.arange(len(idxs)) % n_splits

    all_idx = np.arange(len(values))
    for fold in range(n_splits):
        val_idx = all_idx[fold_assignment == fold]
        train_idx = all_idx[fold_assignment != fold]
        yield train_idx, val_idx
