import numpy as np
import pytest

from anzu.ids import duplicated_ids, make_cell_keys, split_cell_key, validate_sample_id

AWKWARD = ["aaaabbbb-1", "aaaabbbb", "aaaabbbb-1-1", "cell:7", "12", "a b", "aaaabbbb-2"]


def test_keys_are_unique_for_awkward_ids():
    keys = make_cell_keys("s1", AWKWARD)
    assert len(set(keys)) == len(AWKWARD)
    assert keys[0] == "s1:aaaabbbb-1"  # the platform ID is kept unchanged


def test_same_ids_in_two_samples_stay_distinct():
    a, b = make_cell_keys("A", AWKWARD), make_cell_keys("B", AWKWARD)
    assert not set(a) & set(b)


@pytest.mark.parametrize("cell_id", AWKWARD)
def test_split_recovers_both_parts(cell_id):
    (key,) = make_cell_keys("s-1.x", [cell_id])
    assert split_cell_key(key) == ("s-1.x", cell_id)


def test_split_rejects_non_keys():
    with pytest.raises(ValueError):
        split_cell_key("no-separator")


@pytest.mark.parametrize("bad", ["a:b", "", " a", "_a"])
def test_invalid_sample_ids(bad):
    with pytest.raises(ValueError):
        validate_sample_id(bad)


def test_duplicated_ids():
    assert duplicated_ids(["a", "b", "a", "c", "b", "a"]) == ["a", "b"]
    assert duplicated_ids(np.array(["x", "y"])) == []
