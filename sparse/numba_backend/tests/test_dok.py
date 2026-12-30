import sparse
from sparse import DOK
from sparse.numba_backend._utils import assert_eq

import pytest

import numpy as np


@pytest.mark.parametrize(
    "ufunc, index, args",
    [
        (np.add, [1, 1, -2], ([[1], [2], [3]],)),
        (np.subtract, ([0, 0, -1], [1, 1, 2]), ([3, 1, 5],)),
        (np.multiply, (slice(None, None, -1), [2, 2]), ([2, 3],)),
        (np.negative, ([1, 1, 0], [2, 2, 1]), ()),
        (np.add, np.array([[True, False, True], [False, True, False]]), (2,)),
        (np.add, (1, 1), (1.75,)),
        (np.add, ([0, 0], [0, 0]), ([0.75, 0.75],)),
        (np.add, (Ellipsis, [True, False, True]), ([1, 2],)),
        (np.add, (None, [0, 1], 1), (1,)),
        (np.add, (np.array([[1], [1]]), [0, 1]), (np.arange(4).reshape(2, 2),)),
        (np.add, [], (1,)),
        (np.add, (Ellipsis, slice(2, -1, -1)), (1,)),
        (np.add, (Ellipsis, slice(None, -2, -2)), (1,)),
        (np.add, (Ellipsis, slice(None, None, -1)), (1,)),
    ],
)
def test_ufunc_at(ufunc, index, args):
    dense = np.array([[0, 4, 2], [3, 0, 5]])
    x = DOK.from_numpy(dense)
    ufunc.at(dense, index, *args)
    assert ufunc.at(x, index, *args) is None
    assert_eq(x, dense)


def test_ufunc_at_sparse_updates():
    x = DOK((10**10,), dtype=np.int64, fill_value=3)
    np.add.at(x, np.array([1, 1, -1, 2], dtype=np.int8), [1, -1, 3, 4])
    assert x.data == {(10**10 - 1,): 6, (2,): 7}
    with pytest.raises(IndexError):
        np.add.at(x, [2, 10**10], 1)
    with pytest.raises(IndexError):
        np.add.at(x, np.array([True, False]), 1)
    with pytest.raises(IndexError):
        np.add.at(x, False, 1)
    with pytest.raises(ValueError):
        np.add.at(x, [2, 2], [1, 2, 3])
    with pytest.raises(TypeError):
        np.add.at(x, [2], DOK((1,)))
    assert x.data == {(10**10 - 1,): 6, (2,): 7}


def test_ufunc_at_separated_indices():
    dense = np.zeros((2, 3, 4, 5))
    x = DOK.from_numpy(dense)
    key = (slice(None), [1, 2, 1], slice(None), [2, 3, 2])
    updates = np.arange(24).reshape(3, 2, 4)
    np.add.at(dense, key, updates)
    np.add.at(x, key, updates)
    assert_eq(x, dense)


@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4)])
@pytest.mark.parametrize("density", [0.1, 0.3, 0.5, 0.7])
def test_random_shape_nnz(shape, density):
    s = sparse.random(shape, density, format="dok")

    assert isinstance(s, DOK)

    assert s.shape == shape
    expected_nnz = density * np.prod(shape)
    assert np.floor(expected_nnz) <= s.nnz <= np.ceil(expected_nnz)


def test_convert_to_coo():
    s1 = sparse.random((2, 3, 4), 0.5, format="dok")
    s2 = sparse.COO(s1)

    assert_eq(s1, s2)


def test_convert_from_coo():
    s1 = sparse.random((2, 3, 4), 0.5, format="coo")
    s2 = DOK(s1)

    assert_eq(s1, s2)


def test_convert_from_numpy(rng):
    x = rng.random((2, 3, 4))
    s = DOK(x)

    assert_eq(x, s)


@pytest.mark.parametrize("constructor", [DOK, DOK.from_numpy])
@pytest.mark.parametrize("value", [np.int16(0), np.int8(4), np.float32(np.nan), np.complex64(1 + 2j), np.bool_(True)])
def test_convert_scalar_from_numpy(constructor, value):
    dense = np.asarray(value)
    result = constructor(dense)
    assert_eq(result, dense)
    assert result.nnz == int(value != 0)
    assert result.fill_value == 0


@pytest.mark.parametrize("convert", [sparse.COO, DOK.to_coo, lambda x: x.asformat("coo")])
@pytest.mark.parametrize(
    "value, fill_value",
    [
        (np.int8(-3), 0),
        (np.int16(0), 0),
        (np.int16(0), 5),
        (np.float32(0.5), 0),
        (np.float64(np.nan), np.nan),
        (np.float64(np.nan), 0),
        (np.complex64(1 + 2j), 0),
        (np.bool_(True), False),
    ],
)
def test_scalar_coo_roundtrip(convert, value, fill_value):
    original = sparse.COO.from_numpy(np.asarray(value), fill_value=fill_value)
    dok = DOK.from_coo(original)
    result = convert(dok)
    assert_eq(result, original)
    np.testing.assert_equal(result.fill_value, original.fill_value)
    assert result.nnz == original.nnz


def test_convert_to_numpy():
    s = sparse.random((2, 3, 4), 0.5, format="dok")
    x = s.todense()

    assert_eq(x, s)


def test_convert_from_scipy_sparse():
    import scipy.sparse

    x = scipy.sparse.rand(6, 3, density=0.2)
    s = DOK(x)

    assert_eq(x, s)


@pytest.mark.parametrize(
    "shape, data",
    [
        (2, {0: 1}),
        ((2, 3), {(0, 1): 3, (1, 2): 4}),
        ((2, 3, 4), {(0, 1): 3, (1, 2, 3): 4, (1, 1): [6, 5, 4, 1]}),
    ],
)
def test_construct(shape, data):
    s = DOK(shape, data)
    x = np.zeros(shape, dtype=s.dtype)

    for c, d in data.items():
        x[c] = d

    assert_eq(x, s)


@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4)])
@pytest.mark.parametrize("density", [0.1, 0.3, 0.5, 0.7])
def test_getitem_single(shape, density, rng):
    s = sparse.random(shape, density, format="dok")
    x = s.todense()

    for _ in range(s.nnz):
        idx = rng.integers(np.prod(shape))
        idx = np.unravel_index(idx, shape)
        assert np.isclose(s[idx], x[idx])


@pytest.mark.parametrize(
    "shape, density, indices",
    [
        ((2, 3), 0.5, (slice(1),)),
        ((5, 5), 0.2, (slice(0, 4, 2),)),
        ((10, 10), 0.2, (slice(5), slice(0, 10, 3))),
        ((5, 5), 0.5, (slice(0, 4, 4), slice(0, 4, 4))),
        ((5, 5), 0.4, (1, slice(0, 4, 1))),
        ((10, 10), 0.8, ([0, 4, 5], [3, 2, 4])),
        ((10, 10), 0, (slice(10), slice(10))),
    ],
)
def test_getitem(shape, density, indices):
    s = sparse.random(shape, density, format="dok")
    x = s.todense()

    sparse_sliced = s[indices]
    dense_sliced = x[indices]

    assert_eq(sparse_sliced.todense(), dense_sliced)


@pytest.mark.parametrize(
    "array",
    [np.array(0), np.array(4), np.arange(3), np.arange(6).reshape(2, 3)],
    ids=["scalar-fill", "scalar-stored", "vector", "matrix"],
)
def test_getitem_empty_tuple(array):
    result = DOK(array)[()]

    if array.ndim == 0:
        assert np.isscalar(result)
    else:
        assert isinstance(result, DOK)
    assert_eq(result, array[()])


@pytest.mark.parametrize(
    "array",
    [np.array(4), np.arange(3), np.arange(6).reshape(2, 3)],
    ids=["scalar", "vector", "matrix"],
)
@pytest.mark.parametrize("value", [0, 7])
def test_setitem_empty_tuple(array, value):
    dense = array.copy()
    dok = DOK(array)

    dok[()] = value
    dense[()] = value

    assert_eq(dok, dense)
    assert dok.nnz == np.count_nonzero(dense)


@pytest.mark.parametrize(
    "shape, density, indices",
    [
        ((10, 10), 0.8, ([0, 4, 5],)),
        ((5, 5, 5), 0.5, ([1, 2, 3], [0, 2, 2])),
    ],
)
def test_getitem_notimplemented_error(shape, density, indices):
    s = sparse.random(shape, density, format="dok")

    with pytest.raises(NotImplementedError):
        s[indices]


@pytest.mark.parametrize(
    "shape, density, indices",
    [
        ((10, 10), 0.8, ([0, 4, 5], [0, 2])),
        ((5, 5, 5), 0.5, ([1, 2, 3], [0], [2, 3, 4])),
        ((10,), 0.5, (5, 6)),
    ],
)
def test_getitem_index_error(shape, density, indices):
    s = sparse.random(shape, density, format="dok")

    with pytest.raises(IndexError):
        s[indices]


@pytest.mark.parametrize(
    "shape, index, value_shape",
    [
        ((2,), slice(None), ()),
        ((2,), slice(1, 2), ()),
        ((2,), slice(0, 2), (2,)),
        ((2,), 1, ()),
        ((2, 3), (0, slice(None)), ()),
        ((2, 3), (0, slice(1, 3)), ()),
        ((2, 3), (1, slice(None)), (3,)),
        ((2, 3), (0, slice(1, 3)), (2,)),
        ((2, 3), (0, slice(2, 0, -1)), (2,)),
        ((2, 3), (slice(None), 1), ()),
        ((2, 3), (slice(None), 1), (2,)),
        ((2, 3), (slice(1, 2), 1), ()),
        ((2, 3), (slice(1, 2), 1), (1,)),
        ((2, 3), (0, 2), ()),
        ((2, 3), (...,), (3,)),
        ((2, 3), (...,), (2, 1)),
        ((2, 3), ([0, 1], [1, 2]), (2,)),
        ((2, 3), ([0, 1], [1, 2]), ()),
        ((4,), ([1, 3]), ()),
    ],
)
def test_setitem(shape, index, value_shape, rng):
    s = sparse.random(shape, 0.5, format="dok")
    x = s.todense()

    value = rng.random(value_shape)

    s[index] = value
    x[index] = value

    assert_eq(x, s)


@pytest.mark.parametrize(
    "index, value_shape",
    [
        ((0, slice(None)), (2,)),
        ((0, slice(None)), (4,)),
        ((slice(None), slice(None)), (2, 2)),
        ((slice(None), slice(None, None, 2)), (3,)),
        ((slice(None), slice(1, 1)), (2,)),
    ],
)
def test_setitem_incompatible_shape_leaves_data_unchanged(index, value_shape):
    x = np.arange(6).reshape(2, 3)
    s = DOK.from_numpy(x)

    with pytest.raises(ValueError):
        s[index] = np.zeros(value_shape)

    assert_eq(x, s)


def test_setitem_delete():
    shape = (2, 3)
    index = [0, 1], [1, 2]
    value = 0
    s = sparse.random(shape, 1.0, format="dok")
    x = s.todense()

    s[index] = value
    x[index] = value

    assert_eq(x, s)
    assert s.nnz < s.size


@pytest.mark.parametrize(
    "shape, index, value_shape",
    [
        ((2, 3), ([0, 1.5], [1, 2]), ()),
        ((2, 3), ([0, 1], [1]), ()),
        ((2, 3), ([[0], [1]], [1, 2]), ()),
    ],
)
def test_setitem_index_error(shape, index, value_shape, rng):
    s = sparse.random(shape, 0.5, format="dok")
    value = rng.random(value_shape)

    with pytest.raises(IndexError):
        s[index] = value


@pytest.mark.parametrize(
    "shape, index, value_shape",
    [
        ((2, 3), ([0, 1],), ()),
    ],
)
def test_setitem_notimplemented_error(shape, index, value_shape, rng):
    s = sparse.random(shape, 0.5, format="dok")
    value = rng.random(value_shape)
    with pytest.raises(NotImplementedError):
        s[index] = value


@pytest.mark.parametrize(
    "shape, index, value_shape",
    [
        ((2, 3), ([0, 1], [1, 2]), (1, 2)),
        ((2, 3), ([0, 1], [1, 2]), (3,)),
        ((2,), 1, (2,)),
    ],
)
def test_setitem_value_error(shape, index, value_shape, rng):
    s = sparse.random(shape, 0.5, format="dok")
    value = rng.random(value_shape)

    with pytest.raises(ValueError):
        s[index] = value


def test_default_dtype():
    s = DOK((5,))

    assert s.dtype == np.float64


def test_int_dtype():
    data = {1: np.uint8(1), 2: np.uint16(2)}

    s = DOK((5,), data)

    assert s.dtype == np.uint16


def test_float_dtype():
    data = {1: np.uint8(1), 2: np.float32(2)}

    s = DOK((5,), data)

    assert s.dtype == np.float32


def test_set_zero():
    s = DOK((1,), dtype=np.uint8)
    s[0] = 1
    s[0] = 0

    assert s[0] == 0
    assert s.nnz == 0


@pytest.mark.parametrize("format", ["coo", "dok"])
def test_asformat(format):
    s = sparse.random((2, 3, 4), density=0.5, format="dok")
    s2 = s.asformat(format)

    assert_eq(s, s2)


def test_coo_fv_interface(rng):
    s1 = sparse.full((5, 5), fill_value=1 + rng.random())
    s2 = sparse.DOK(s1)
    assert_eq(s1, s2)
    s3 = sparse.COO(s2)
    assert_eq(s1, s3)


def test_empty_dok_dtype():
    d = sparse.DOK(5, dtype=np.uint8)
    s = sparse.COO(d)
    assert s.dtype == d.dtype


def test_zeros_like():
    s = sparse.random((2, 3, 4), density=0.5)
    s2 = sparse.zeros_like(s, format="dok")
    assert s.shape == s2.shape
    assert s.dtype == s2.dtype
    assert isinstance(s2, sparse.DOK)


@pytest.mark.parametrize(
    "pad_width",
    [
        2,
        (2, 1),
        ((2), (1)),
        ((1, 2), (4, 5), (7, 8)),
    ],
)
@pytest.mark.parametrize("constant_values", [0, 1, 150, np.nan])
def test_pad_valid(pad_width, constant_values):
    y = sparse.random((50, 50, 3), density=0.15, fill_value=constant_values, format="dok")
    x = y.todense()
    xx = np.pad(x, pad_width=pad_width, constant_values=constant_values)
    yy = np.pad(y, pad_width=pad_width, constant_values=constant_values)
    assert_eq(xx, yy)


@pytest.mark.parametrize(
    "pad_width",
    [
        ((2, 1), (5, 7)),
    ],
)
@pytest.mark.parametrize("constant_values", [150, 2, (1, 2)])
def test_pad_invalid(pad_width, constant_values, fill_value=0):
    y = sparse.random((50, 50, 3), density=0.15, format="dok")
    with pytest.raises(ValueError):
        np.pad(y, pad_width, constant_values=constant_values)


@pytest.mark.parametrize("func", [np.concatenate, np.stack])
def test_dok_concat_stack(func):
    s1 = sparse.random((4, 4), density=0.25, format="dok")
    s2 = sparse.random((4, 4), density=0.25, format="dok")

    x1 = s1.todense()
    x2 = s2.todense()

    assert_eq(func([s1, s2]), func([x1, x2]))


def test_dok_indexing():
    s = sparse.DOK((3, 3))
    s[1, 2] = 0.5
    x = s.todense()
    assert_eq(x[1::-1], s[1::-1])


@pytest.mark.parametrize("format", ["dok", "coo", "gcxs"])
@pytest.mark.parametrize(
    "shape, index, value_shape",
    [
        ((4, 4), (slice(None, 2), slice(None, 2)), (2, 2)),
        ((4, 4), (slice(None), 1), (4,)),
        ((4, 4), (slice(None, None, -1), slice(1, None, 2)), (4, 2)),
        ((4, 4), (slice(-1, -1, -1), slice(None)), (0, 4)),
        ((3, 4, 5), (1, Ellipsis), (4, 5)),
        ((3, 4, 5), (Ellipsis, -2), (3, 4)),
        ((3, 4, 5), (slice(1, 3),), (5,)),
        ((3, 4, 5), (slice(None), slice(None), slice(None)), (3, 1, 5)),
        ((5,), slice(1, 4), (3,)),
    ],
)
def test_setitem_sparse_value(shape, index, value_shape, format, rng):
    x = rng.random(shape) * (rng.random(shape) < 0.5)
    value = rng.random(value_shape) * (rng.random(value_shape) < 0.5)
    s = sparse.DOK.from_numpy(x)

    s[index] = sparse.COO.from_numpy(value).asformat(format)
    x[index] = value

    assert_eq(x, s.asformat("coo"))
    assert all(v != 0 for v in s.data.values())


def test_setitem_sparse_value_does_not_densify(monkeypatch):
    s = sparse.DOK((1000, 1000))
    s[0, 0] = 1
    value = sparse.DOK((500, 500))
    value[1, 2] = 3

    monkeypatch.setattr(sparse.DOK, "todense", None)
    s[:500, :500] = value

    assert s.data == {(1, 2): 3}


def test_setitem_sparse_value_different_fill_value(monkeypatch):
    s = sparse.DOK((3, 3))
    s[0, 0] = 5

    monkeypatch.setattr(sparse.COO, "todense", None)
    s[:2, :] = sparse.COO.from_numpy(np.ones((2, 3)), fill_value=1.0)

    assert_eq(s.asformat("coo"), sparse.COO.from_numpy(np.array([[1.0, 1, 1], [1, 1, 1], [0, 0, 0]])))


def test_setitem_sparse_value_error():
    s = sparse.DOK((3, 3))

    with pytest.raises(ValueError, match="setting an array element with a sequence"):
        s[0] = sparse.COO.from_numpy(np.ones((3, 3)))
    with pytest.raises(ValueError, match="could not be broadcast"):
        s[:2] = sparse.COO.from_numpy(np.ones((2, 2)))
    assert s.nnz == 0


def test_setitem_sparse_value_fancy_index(monkeypatch):
    s = sparse.DOK((4, 4))
    s[0, 1] = 5
    s[3, 3] = 7

    monkeypatch.setattr(sparse.COO, "todense", None)
    s[[0, 1, 2], [1, 2, 3]] = sparse.COO(np.array([[1]]), np.array([2.0]), shape=(3,))

    assert s.data == {(1, 2): 2.0, (3, 3): 7}


def test_setitem_sparse_value_fancy_index_fill_value():
    s = sparse.DOK((3, 3))

    s[[0, 1], [0, 1]] = sparse.COO(np.array([[1]]), np.array([0.0]), shape=(2,), fill_value=4.0)
    s[[2], [2]] = sparse.COO(np.empty((0, 1), dtype=np.intp), np.array([3.0]), shape=())

    assert s.data == {(0, 0): 4.0, (2, 2): 3.0}


def test_setitem_sparse_value_fancy_index_error():
    s = sparse.DOK((3, 3))

    with pytest.raises(ValueError, match="must be 0 or 1"):
        s[[0, 1], [0, 1]] = sparse.COO.from_numpy(np.ones((2, 2)))
    with pytest.raises(ValueError, match="Shape mismatch"):
        s[[0, 1], [0, 1]] = sparse.COO.from_numpy(np.ones(3))
    assert s.nnz == 0


@pytest.mark.parametrize("index", [(Ellipsis, Ellipsis), (0, 0, 0), (slice(None), 3), -4])
def test_setitem_sparse_value_index_error(index, monkeypatch):
    s = sparse.DOK((3, 3))

    monkeypatch.setattr(sparse.COO, "todense", None)
    with pytest.raises(IndexError):
        s[index] = sparse.COO.from_numpy(np.ones(3))
    assert s.nnz == 0


@pytest.mark.parametrize("index", [(None, slice(None)), (slice(None), [0, 1]), np.array([True, False, True])])
def test_setitem_sparse_value_unsupported_index(index, monkeypatch):
    s = sparse.DOK((3, 3))

    monkeypatch.setattr(sparse.COO, "todense", None)
    with pytest.raises(NotImplementedError, match="Assigning a sparse array"):
        s[index] = sparse.COO.from_numpy(np.ones(3))
    assert s.nnz == 0


def test_setitem_sparse_value_explicit_fill_value():
    value = sparse.COO(np.array([[0, 1]]), np.array([0.0, 2.0]), shape=(2,))
    s = sparse.DOK((2, 2))
    s[0, 0] = 1

    s[0] = value

    assert s.data == {(0, 1): 2.0}


def test_setitem_sparse_value_0d():
    s = sparse.DOK((2, 2))
    s[0, 0] = 1

    s[0, 0] = sparse.COO(np.empty((0, 1), dtype=np.intp), np.array([3.0]), shape=())
    s[1, 1] = sparse.COO.from_numpy(np.array(2.0))

    assert s.data == {(0, 0): 3.0, (1, 1): 2.0}
