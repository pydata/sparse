import sparse

import pytest

import numpy as np


@pytest.mark.parametrize("name", ["max", "min", "nanmax", "nanmin"])
@pytest.mark.parametrize("axis", [None, 0, (0, 1)])
@pytest.mark.parametrize("cls", [sparse.COO, sparse.GCXS])
def test_min_max_over_empty_axis_raises(name, axis, cls):
    x = np.zeros((0, 3))
    s = cls.from_numpy(x)
    with pytest.raises(ValueError):
        getattr(np, name)(x, axis=axis)
    with pytest.raises(ValueError, match="no identity"):
        getattr(sparse, name)(s, axis=axis)


@pytest.mark.parametrize("name", ["max", "min"])
@pytest.mark.parametrize("cls", [sparse.COO, sparse.GCXS])
def test_min_max_over_non_empty_axis_of_empty_array(name, cls):
    x = np.zeros((0, 3))
    actual = getattr(sparse, name)(cls.from_numpy(x), axis=1)
    assert actual.shape == getattr(np, name)(x, axis=1).shape
