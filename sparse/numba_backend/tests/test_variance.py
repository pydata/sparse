import sparse
from sparse.numba_backend import _umath
from sparse.numba_backend._utils import assert_eq

import pytest

import numpy as np


@pytest.mark.parametrize("format", ["coo", "gcxs"])
def test_row_variance_preserves_sparsity(format, monkeypatch):
    # Broadcasting the means over the implicit zeros would turn n entries into n**2.
    n = 512
    x = sparse.eye(n, format=format)

    def reject_expansion(*args, **kwargs):
        pytest.fail("Row variance should not expand the means across columns")

    monkeypatch.setattr(_umath, "_get_expanded_coords_data", reject_expansion)
    assert_eq(x.var(axis=1), np.full(n, (n - 1) / n**2))


@pytest.mark.parametrize("format", ["coo", "gcxs"])
@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.float32, np.complex64])
@pytest.mark.parametrize("operation", ["var", "std"])
def test_partial_variance(format, dtype, operation):
    # Empty, partially stored, and fully stored slices in one reduction.
    x = np.array([[0, 0, 0, 0], [0, 2, 0, 6], [1, 2, 3, 4]], dtype=dtype).reshape(3, 2, 2)
    if np.iscomplexobj(x):
        x[1, 0, 1] += 3j
    s = sparse.asarray(x, format=format)
    kwargs = {"axis": (1, -1), "ddof": 1, "keepdims": True}
    assert_eq(getattr(s, operation)(**kwargs), getattr(x, operation)(**kwargs))
    assert_eq(s, x)


@pytest.mark.parametrize("format", ["coo", "gcxs"])
def test_variance_no_rows(format):
    x = np.zeros((0, 3))
    assert_eq(sparse.asarray(x, format=format).var(axis=1), x.var(axis=1))


@pytest.mark.parametrize("format", ["coo", "gcxs"])
def test_variance_large_offset(format):
    x = np.array([[1e12 - 1, 1e12, 1e12 + 1], [1e155, 1e155, 1e155]])
    with np.errstate(over="raise"):
        assert_eq(sparse.asarray(x, format=format).var(axis=1), x.var(axis=1))
