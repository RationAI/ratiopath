import numpy as np
import pytest

from ratiopath.model_selection.split import (
    StratifiedGroupShuffleSplit,
    train_test_split,
)


def test_train_test_split_with_groups_and_stratify():
    x = np.arange(12).reshape(6, 2)
    y = np.array([0, 0, 1, 1, 0, 1])
    groups = np.array([1, 1, 2, 2, 3, 3])

    # include groups as one of the arrays so we can inspect split groups
    _, _, _, y_test, g_train, g_test = train_test_split(
        x, y, groups, test_size=0.33, random_state=0, stratify=y, groups=groups
    )

    # ensure groups do not overlap between train and test
    assert set(g_train).isdisjoint(set(g_test))

    # ensure stratification roughly preserved in the test set
    prop_full = (y == 0).sum() / len(y)
    prop_test = (y_test == 0).sum() / len(y_test)
    assert abs(prop_full - prop_test) <= 0.34


def test_train_test_split_with_groups_no_stratify():
    x = np.arange(10).reshape(5, 2)
    y = np.array([0, 1, 0, 1, 0])
    groups = np.array([1, 1, 2, 2, 3])

    _, _, _, _, g_train, g_test = train_test_split(
        x, y, groups, test_size=0.4, random_state=1, groups=groups
    )

    assert set(g_train).isdisjoint(set(g_test))


def test_stratified_group_shuffle_split_splits():
    x = np.arange(12).reshape(6, 2)
    y = np.array([0, 0, 1, 1, 0, 1])
    groups = np.array([1, 1, 2, 2, 3, 3])

    sgss = StratifiedGroupShuffleSplit(n_splits=5, test_size=0.33, random_state=42)

    for train_idx, test_idx in sgss.split(x, y, groups=groups):
        # groups should be non-overlapping
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        assert train_groups.isdisjoint(test_groups)

        # indices should cover all samples
        assert len(train_idx) + len(test_idx) == len(x)

        # test must contain at least one sample
        assert len(test_idx) > 0


@pytest.mark.parametrize("use_groups", [True, False])
@pytest.mark.parametrize("use_stratify", [True, False])
@pytest.mark.parametrize(
    ("n_groups", "rows_per_group", "train_size"),
    [
        (60, 3, 0.7),  # 0.7 * 180 = 125.99999999999999 -> 125 / 55
        (60, 1, 0.15 / (1.0 - 0.7)),  # 0.4999999999999999
        (83, 1, 0.7),
        (29, 1, 0.5),
    ],
)
def test_train_test_split_float_rounding(
    n_groups, rows_per_group, train_size, use_groups, use_stratify
):
    # Converting the sample counts back to fractions used to round one side up,
    # so the splitter raised "The sum of train_size and test_size = n + 1".
    groups = np.repeat(np.arange(n_groups), rows_per_group)
    y = np.repeat(np.arange(n_groups) % 3, rows_per_group)
    x = np.arange(len(groups))

    x_train, x_test = train_test_split(
        x,
        train_size=train_size,
        random_state=0,
        stratify=y if use_stratify else None,
        groups=groups if use_groups else None,
    )

    assert len(x_train) + len(x_test) == len(x)
    assert set(x_train).isdisjoint(x_test)
    if use_groups:
        assert set(groups[x_train]).isdisjoint(groups[x_test])
