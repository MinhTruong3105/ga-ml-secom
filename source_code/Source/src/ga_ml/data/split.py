from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def make_outer_splits(y, mode: str, seed: int, outer_folds: int, development_test_size: float, shuffle: bool = True):
    if mode == "development":
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=development_test_size, random_state=seed)
        return list(splitter.split(np.zeros(len(y)), y))
    splitter = StratifiedKFold(
        n_splits=outer_folds,
        shuffle=shuffle,
        random_state=seed if shuffle else None,
    )
    return list(splitter.split(np.zeros(len(y)), y))


def make_inner_splits(y, folds: int, seed: int, shuffle: bool = True):
    splitter = StratifiedKFold(
        n_splits=folds,
        shuffle=shuffle,
        random_state=seed if shuffle else None,
    )
    return list(splitter.split(np.zeros(len(y)), y))
