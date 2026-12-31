import operator

import sparse
from sparse import COO, DOK
from sparse.numba_backend._compressed import GCXS
from sparse.numba_backend._utils import assert_eq, random_value_array

import pytest

import numpy as np


@pytest.mark.parametrize(
    "func",
    [
        np.expm1,
        np.log1p,
        np.sin,
        np.tan,
        np.sinh,
        np.tanh,
        np.floor,
        np.ceil,
        np.sqrt,
        np.conj,
        np.round,
        np.rint,
        lambda x: x.astype("int32"),
        np.conjugate,
        np.conj,
        lambda x: x.round(decimals=2),
        abs,
    ],
)
@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_elemwise(func, format):
    s = sparse.random((2, 3, 4), density=0.5, format=format)
    x = s.todense()

    fs = func(s)
    assert isinstance(fs, format)
    assert fs.nnz <= s.nnz

    assert_eq(func(x), fs)


@pytest.mark.parametrize(
    "func",
    [
        np.expm1,
        np.log1p,
        np.sin,
        np.tan,
        np.sinh,
        np.tanh,
        np.floor,
        np.ceil,
        np.sqrt,
        np.conj,
        np.round,
        np.rint,
        np.conjugate,
        np.conj,
        lambda x, out: x.round(decimals=2, out=out),
    ],
)
@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_elemwise_inplace(func, format):
    s = sparse.random((2, 3, 4), density=0.5, format=format)
    x = s.todense()

    func(s, out=s)
    func(x, out=x)
    assert isinstance(s, format)

    assert_eq(x, s)


@pytest.mark.parametrize(
    "shape1, shape2",
    [
        ((2, 3, 4), (3, 4)),
        ((3, 4), (2, 3, 4)),
        ((3, 1, 4), (3, 2, 4)),
        ((1, 3, 4), (3, 4)),
        ((3, 4, 1), (3, 4, 2)),
        ((1, 5), (5, 1)),
        ((3, 1), (3, 4)),
        ((3, 1), (1, 4)),
        ((1, 4), (3, 4)),
        ((2, 2, 2), (1, 1, 1)),
    ],
)
@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_elemwise_mixed(shape1, shape2, format, rng):
    s1 = sparse.random(shape1, density=0.5, format=format)
    x2 = rng.random(shape2)

    x1 = s1.todense()

    assert_eq(s1 * x2, x1 * x2)


@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_elemwise_mixed_empty(format, rng):
    s1 = sparse.random((2, 0, 4), density=0.5, format=format)
    x2 = rng.random((2, 0, 4))

    x1 = s1.todense()

    assert_eq(s1 * x2, x1 * x2)


@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_elemwise_unsupported(format):
    class A:
        pass

    s1 = sparse.random((2, 3, 4), density=0.5, format=format)
    x2 = A()

    with pytest.raises(TypeError):
        s1 + x2

    assert sparse.elemwise(operator.add, s1, x2) is NotImplemented


@pytest.mark.parametrize(
    "func, args",
    [
        (np.modf, ()),
        (np.frexp, ()),
        (np.divmod, (3.0,)),
        (divmod, (2.0,)),
    ],
)
@pytest.mark.parametrize("format", [COO, GCXS])
def test_elemwise_multiple_outputs(func, args, format):
    s = sparse.random((2, 3, 4), density=0.5, format=format, data_rvs=lambda n: np.linspace(-5, 5, n))
    x = s.todense()

    actual = func(s, *args)
    expected = func(x, *args)

    assert isinstance(actual, tuple)
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        assert isinstance(a, format)
        assert_eq(a, e)


@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_elemwise_mixed_broadcast(format, rng):
    s1 = sparse.random((2, 3, 4), density=0.5, format=format)
    s2 = sparse.random(4, density=0.5)
    x3 = rng.random((3, 4))

    x1 = s1.todense()
    x2 = s2.todense()

    def func(x1, x2, x3):
        return x1 * x2 * x3

    assert_eq(sparse.elemwise(func, s1, s2, x3), func(x1, x2, x3))


@pytest.mark.parametrize(
    "func",
    [operator.mul, operator.add, operator.sub, operator.gt, operator.lt, operator.ne],
)
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_elemwise_binary(func, shape, format):
    xs = sparse.random(shape, density=0.5, format=format)
    ys = sparse.random(shape, density=0.5, format=format)

    x = xs.todense()
    y = ys.todense()

    assert_eq(func(xs, ys), func(x, y))


@pytest.mark.parametrize("func", [operator.imul, operator.iadd, operator.isub])
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_elemwise_binary_inplace(func, shape, format):
    xs = sparse.random(shape, density=0.5, format=format)
    ys = sparse.random(shape, density=0.5, format=format)

    x = xs.todense()
    y = ys.todense()

    xs = func(xs, ys)
    x = func(x, y)

    assert_eq(xs, x)


@pytest.mark.parametrize(
    "func",
    [
        lambda x, y, z: x + y + z,
        lambda x, y, z: x * y * z,
        lambda x, y, z: x + y * z,
        lambda x, y, z: (x + y) * z,
    ],
)
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
@pytest.mark.parametrize(
    "formats",
    [
        [COO, COO, COO],
        [GCXS, GCXS, GCXS],
        [COO, GCXS, GCXS],
    ],
)
def test_elemwise_trinary(func, shape, formats):
    xs = sparse.random(shape, density=0.5, format=formats[0])
    ys = sparse.random(shape, density=0.5, format=formats[1])
    zs = sparse.random(shape, density=0.5, format=formats[2])

    x = xs.todense()
    y = ys.todense()
    z = zs.todense()

    fs = sparse.elemwise(func, xs, ys, zs)
    assert_eq(fs, func(x, y, z))


@pytest.mark.parametrize("func", [operator.add, operator.mul])
@pytest.mark.parametrize(
    "shape1,shape2",
    [
        ((2, 3, 4), (3, 4)),
        ((3, 4), (2, 3, 4)),
        ((3, 1, 4), (3, 2, 4)),
        ((1, 3, 4), (3, 4)),
        ((3, 4, 1), (3, 4, 2)),
        ((1, 5), (5, 1)),
        ((3, 1), (3, 4)),
        ((3, 1), (1, 4)),
        ((1, 4), (3, 4)),
        ((2, 2, 2), (1, 1, 1)),
    ],
)
def test_binary_broadcasting(func, shape1, shape2):
    density1 = 1 if np.prod(shape1) == 1 else 0.5
    density2 = 1 if np.prod(shape2) == 1 else 0.5

    xs = sparse.random(shape1, density=density1)
    x = xs.todense()

    ys = sparse.random(shape2, density=density2)
    y = ys.todense()

    expected = func(x, y)
    actual = func(xs, ys)

    assert isinstance(actual, COO)
    assert_eq(expected, actual)

    assert np.count_nonzero(expected) == actual.nnz


@pytest.mark.parametrize(
    "shape1,shape2",
    [((3, 4), (2, 3, 4)), ((3, 1, 4), (3, 2, 4)), ((3, 4, 1), (3, 4, 2))],
)
def test_broadcast_to(shape1, shape2):
    a = sparse.random(shape1, density=0.5)
    x = a.todense()

    assert_eq(np.broadcast_to(x, shape2), a.broadcast_to(shape2))


@pytest.mark.parametrize("shape, target", [((2, 3), (3,)), ((1, 3), (3,)), ((1,), ())])
def test_broadcast_to_fewer_dimensions(shape, target):
    a = sparse.zeros(shape)
    with pytest.raises(ValueError, match="could not be broadcast"):
        sparse.broadcast_to(a, target)


@pytest.mark.parametrize(
    "shapes",
    [
        [(2,), (3, 2), (4, 3, 2)],
        [(3,), (2, 3), (2, 2, 3)],
        [(2,), (2, 2), (2, 2, 2)],
        [(4,), (4, 4), (4, 4, 4)],
        [(4,), (4, 4), (4, 4, 4)],
        [(4,), (4, 4), (4, 4, 4)],
        [(1, 1, 2), (1, 3, 1), (4, 1, 1)],
        [(2,), (2, 1), (2, 1, 1)],
    ],
)
@pytest.mark.parametrize(
    "func",
    [
        lambda x, y, z: (x + y) * z,
        lambda x, y, z: x * (y + z),
        lambda x, y, z: x * y * z,
        lambda x, y, z: x + y + z,
        lambda x, y, z: x + y - z,
        lambda x, y, z: x - y + z,
    ],
)
def test_trinary_broadcasting(shapes, func):
    args = [sparse.random(s, density=0.5) for s in shapes]
    dense_args = [arg.todense() for arg in args]

    fs = sparse.elemwise(func, *args)
    assert isinstance(fs, COO)

    assert_eq(fs, func(*dense_args))


@pytest.mark.parametrize(
    "shapes, func",
    [
        ([(2,), (3, 2), (4, 3, 2)], lambda x, y, z: (x + y) * z),
        ([(3,), (2, 3), (2, 2, 3)], lambda x, y, z: x * (y + z)),
        ([(2,), (2, 2), (2, 2, 2)], lambda x, y, z: x * y * z),
        ([(4,), (4, 4), (4, 4, 4)], lambda x, y, z: x + y + z),
    ],
)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75, 1.0])
@pytest.mark.filterwarnings("ignore:invalid value")
def test_trinary_broadcasting_pathological(shapes, func, value, fraction):
    args = [sparse.random(s, density=0.5, data_rvs=random_value_array(value, fraction)) for s in shapes]
    dense_args = [arg.todense() for arg in args]

    fs = sparse.elemwise(func, *args)
    assert isinstance(fs, COO)

    assert_eq(fs, func(*dense_args))


def test_sparse_broadcasting(monkeypatch):
    orig_unmatch_coo = sparse.numba_backend._umath._Elemwise._get_func_coords_data

    state = {"num_matches": 0}

    xs = sparse.random((3, 4), density=0.5)
    ys = sparse.random((3, 4), density=0.5)

    def mock_unmatch_coo(*args, **kwargs):
        result = orig_unmatch_coo(*args, **kwargs)
        if result is not None:
            state["num_matches"] += 1
        return result

    monkeypatch.setattr(sparse.numba_backend._umath._Elemwise, "_get_func_coords_data", mock_unmatch_coo)

    xs * ys

    # Less than in case there's absolutely no overlap in some cases.
    assert state["num_matches"] <= 1


def test_dense_broadcasting(monkeypatch):
    orig_unmatch_coo = sparse.numba_backend._umath._Elemwise._get_func_coords_data

    state = {"num_matches": 0}

    xs = sparse.random((3, 4), density=0.5)
    ys = sparse.random((3, 4), density=0.5)

    def mock_unmatch_coo(*args, **kwargs):
        result = orig_unmatch_coo(*args, **kwargs)
        if result is not None:
            state["num_matches"] += 1
        return result

    monkeypatch.setattr(sparse.numba_backend._umath._Elemwise, "_get_func_coords_data", mock_unmatch_coo)

    xs + ys

    # Less than in case there's absolutely no overlap in some cases.
    assert state["num_matches"] <= 3


@pytest.mark.parametrize("format", ["coo", "dok", "gcxs"])
def test_sparsearray_elemwise(format):
    xs = sparse.random((3, 4), density=0.5, format=format)
    ys = sparse.random((3, 4), density=0.5, format=format)

    x = xs.todense()
    y = ys.todense()

    fs = sparse.elemwise(operator.add, xs, ys)
    if format == "gcxs":
        assert isinstance(fs, GCXS)
    elif format == "dok":
        assert isinstance(fs, DOK)
    else:
        assert isinstance(fs, COO)

    assert_eq(fs, x + y)


def test_ndarray_densification_fails(rng):
    xs = sparse.random((2, 3, 4), density=0.5)
    y = rng.random((3, 4))

    with pytest.raises(ValueError):
        xs + y


def test_elemwise_noargs():
    def func():
        return np.float64(5.0)

    with pytest.raises(ValueError, match=r"None of the args is sparse:"):
        sparse.elemwise(func)


@pytest.mark.parametrize(
    "func",
    [
        operator.pow,
        operator.truediv,
        operator.floordiv,
        operator.ge,
        operator.le,
        operator.eq,
        operator.mod,
    ],
)
@pytest.mark.filterwarnings("ignore:divide by zero")
@pytest.mark.filterwarnings("ignore:invalid value")
@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_nonzero_outout_fv_ufunc(func, format):
    xs = sparse.random((2, 3, 4), density=0.5, format=format)
    ys = sparse.random((2, 3, 4), density=0.5, format=format)

    x = xs.todense()
    y = ys.todense()

    f = func(x, y)
    fs = func(xs, ys)
    assert isinstance(fs, format)

    assert_eq(f, fs)


@pytest.mark.parametrize("shape", [(2, 3), (1, 3), (2, 1, 3)])
def test_elemwise_gcxs_1d_broadcasts_with_dense(shape):
    x = np.array([1, 0, 2])
    y = np.arange(np.prod(shape)).reshape(shape)
    s = GCXS.from_numpy(x)

    assert_eq(s * y, x * y)
    assert_eq(y * s, y * x)


@pytest.mark.parametrize(
    "func, scalar",
    [
        (operator.mul, 5),
        (operator.add, 0),
        (operator.sub, 0),
        (operator.pow, 5),
        (operator.truediv, 3),
        (operator.floordiv, 4),
        (operator.gt, 5),
        (operator.lt, -5),
        (operator.ne, 0),
        (operator.ge, 5),
        (operator.le, -3),
        (operator.eq, 1),
        (operator.mod, 5),
    ],
)
@pytest.mark.parametrize("convert_to_np_number", [True, False])
@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_elemwise_scalar(func, scalar, convert_to_np_number, format):
    xs = sparse.random((2, 3, 4), density=0.5, format=format)
    if convert_to_np_number:
        scalar = np.float32(scalar)
    y = scalar

    x = xs.todense()
    fs = func(xs, y)

    assert isinstance(fs, format)
    assert xs.nnz >= fs.nnz

    assert_eq(fs, func(x, y))


@pytest.mark.parametrize(
    "func, scalar",
    [
        (operator.mul, 5),
        (operator.add, 0),
        (operator.sub, 0),
        (operator.gt, -5),
        (operator.lt, 5),
        (operator.ne, 0),
        (operator.ge, -5),
        (operator.le, 3),
        (operator.eq, 1),
    ],
)
@pytest.mark.parametrize("convert_to_np_number", [True, False])
def test_leftside_elemwise_scalar(func, scalar, convert_to_np_number):
    xs = sparse.random((2, 3, 4), density=0.5)
    if convert_to_np_number:
        scalar = np.float32(scalar)
    y = scalar

    x = xs.todense()
    fs = func(y, xs)

    assert isinstance(fs, COO)
    assert xs.nnz >= fs.nnz

    assert_eq(fs, func(y, x))


@pytest.mark.parametrize(
    "func, scalar",
    [
        (operator.add, 5),
        (operator.sub, -5),
        (operator.pow, -3),
        (operator.truediv, 0),
        (operator.floordiv, 0),
        (operator.gt, -5),
        (operator.lt, 5),
        (operator.ne, 1),
        (operator.ge, -3),
        (operator.le, 3),
        (operator.eq, 0),
    ],
)
@pytest.mark.filterwarnings("ignore:divide by zero")
@pytest.mark.filterwarnings("ignore:invalid value")
def test_scalar_output_nonzero_fv(func, scalar):
    xs = sparse.random((2, 3, 4), density=0.5)
    y = scalar

    x = xs.todense()

    f = func(x, y)
    fs = func(xs, y)

    assert isinstance(fs, COO)
    assert fs.nnz <= xs.nnz

    assert_eq(f, fs)


@pytest.mark.parametrize("func", [operator.and_, operator.or_, operator.xor])
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_bitwise_binary(func, shape, format):
    # Small arrays need high density to have nnz entries
    # Casting floats to int will result in all zeros, hence the * 100
    xs = (sparse.random(shape, density=0.5, format=format) * 100).astype(np.int64)
    ys = (sparse.random(shape, density=0.5, format=format) * 100).astype(np.int64)

    x = xs.todense()
    y = ys.todense()

    assert_eq(func(xs, ys), func(x, y))


@pytest.mark.parametrize("func", [operator.iand, operator.ior, operator.ixor])
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_bitwise_binary_inplace(func, shape, format):
    # Small arrays need high density to have nnz entries
    # Casting floats to int will result in all zeros, hence the * 100
    xs = (sparse.random(shape, density=0.5, format=format) * 100).astype(np.int64)
    ys = (sparse.random(shape, density=0.5, format=format) * 100).astype(np.int64)

    x = xs.todense()
    y = ys.todense()

    xs = func(xs, ys)
    x = func(x, y)

    assert_eq(xs, x)


@pytest.mark.parametrize("func", [operator.lshift, operator.rshift])
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
def test_bitshift_binary(func, shape):
    # Small arrays need high density to have nnz entries
    # Casting floats to int will result in all zeros, hence the * 100
    xs = (sparse.random(shape, density=0.5) * 100).astype(np.int64)

    # Can't merge into test_bitwise_binary because left/right shifting
    # with something >= 64 isn't defined.
    ys = (sparse.random(shape, density=0.5) * 64).astype(np.int64)

    x = xs.todense()
    y = ys.todense()

    assert_eq(func(xs, ys), func(x, y))


@pytest.mark.parametrize("func", [operator.ilshift, operator.irshift])
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
def test_bitshift_binary_inplace(func, shape):
    # Small arrays need high density to have nnz entries
    # Casting floats to int will result in all zeros, hence the * 100
    xs = (sparse.random(shape, density=0.5) * 100).astype(np.int64)

    # Can't merge into test_bitwise_binary because left/right shifting
    # with something >= 64 isn't defined.
    ys = (sparse.random(shape, density=0.5) * 64).astype(np.int64)

    x = xs.todense()
    y = ys.todense()

    xs = func(xs, ys)
    x = func(x, y)

    assert_eq(xs, x)


@pytest.mark.parametrize("func", [operator.and_])
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
def test_bitwise_scalar(func, shape, rng):
    # Small arrays need high density to have nnz entries
    # Casting floats to int will result in all zeros, hence the * 100
    xs = (sparse.random(shape, density=0.5) * 100).astype(np.int64)
    y = rng.integers(100)

    x = xs.todense()

    assert_eq(func(xs, y), func(x, y))
    assert_eq(func(y, xs), func(y, x))


@pytest.mark.parametrize("func", [operator.lshift, operator.rshift])
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
def test_bitshift_scalar(func, shape, rng):
    # Small arrays need high density to have nnz entries
    # Casting floats to int will result in all zeros, hence the * 100
    xs = (sparse.random(shape, density=0.5) * 100).astype(np.int64)

    # Can't merge into test_bitwise_binary because left/right shifting
    # with something >= 64 isn't defined.
    y = rng.integers(64)

    x = xs.todense()

    assert_eq(func(xs, y), func(x, y))


@pytest.mark.parametrize("func", [operator.invert])
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
def test_unary_bitwise_nonzero_output_fv(func, shape):
    # Small arrays need high density to have nnz entries
    # Casting floats to int will result in all zeros, hence the * 100
    xs = (sparse.random(shape, density=0.5) * 100).astype(np.int64)
    x = xs.todense()

    f = func(x)
    fs = func(xs)

    assert isinstance(fs, COO)
    assert fs.nnz <= xs.nnz

    assert_eq(f, fs)


@pytest.mark.parametrize("func", [operator.or_, operator.xor])
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
def test_binary_bitwise_nonzero_output_fv(func, shape, rng):
    # Small arrays need high density to have nnz entries
    # Casting floats to int will result in all zeros, hence the * 100
    xs = (sparse.random(shape, density=0.5) * 100).astype(np.int64)
    y = rng.integers(1, 100)

    x = xs.todense()

    f = func(x, y)
    fs = func(xs, y)

    assert isinstance(fs, COO)
    assert fs.nnz <= xs.nnz

    assert_eq(f, fs)


@pytest.mark.parametrize(
    "func",
    [operator.mul, operator.add, operator.sub, operator.gt, operator.lt, operator.ne],
)
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
def test_elemwise_nonzero_input_fv(func, shape, rng):
    xs = sparse.random(shape, density=0.5, fill_value=rng.random())
    ys = sparse.random(shape, density=0.5, fill_value=rng.random())

    x = xs.todense()
    y = ys.todense()

    assert_eq(func(xs, ys), func(x, y))


@pytest.mark.parametrize("func", [operator.lshift, operator.rshift])
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
def test_binary_bitshift_densification_fails(func, shape, rng):
    # Small arrays need high density to have nnz entries
    # Casting floats to int will result in all zeros, hence the * 100
    x = rng.integers(1, 100)
    ys = (sparse.random(shape, density=0.5) * 64).astype(np.int64)

    y = ys.todense()

    f = func(x, y)
    fs = func(x, ys)

    assert isinstance(fs, COO)
    assert fs.nnz <= ys.nnz

    assert_eq(f, fs)


@pytest.mark.parametrize("func", [operator.and_, operator.or_, operator.xor])
@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
def test_bitwise_binary_bool(func, shape):
    # Small arrays need high density to have nnz entries
    xs = sparse.random(shape, density=0.5).astype(bool)
    ys = sparse.random(shape, density=0.5).astype(bool)

    x = xs.todense()
    y = ys.todense()

    assert_eq(func(xs, ys), func(x, y))


def test_elemwise_binary_empty():
    x = COO({}, shape=(10, 10))
    y = sparse.random((10, 10), density=0.5)

    for z in [x * y, y * x]:
        assert z.nnz == 0
        assert z.coords.shape == (2, 0)
        assert z.data.shape == (0,)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_nanmean_regression(dtype):
    array = np.array([0.0 + 0.0j, 0.0 + np.nan * 1j], dtype=dtype)
    sparray = sparse.COO.from_numpy(array)
    assert_eq(array, sparray)


@pytest.mark.parametrize("func", [sparse.isposinf, sparse.isneginf, np.isposinf, np.isneginf])
@pytest.mark.parametrize("format", [COO, GCXS, DOK])
def test_signed_inf_out(func, format):
    dense = np.array([[np.inf, -np.inf, 0.0], [np.nan, 1.0, np.inf]])
    x = COO.from_numpy(dense, fill_value=np.inf)
    kwargs = {"compressed_axes": (1,)} if format is GCXS else {}
    out = sparse.zeros(x.shape, dtype=np.int16, format=format, **kwargs)
    reference = getattr(np, func.__name__)
    expected = reference(dense, out=np.empty_like(dense, dtype=out.dtype))

    assert_eq(func(x), reference(dense))
    assert func(x, out=out) is out
    assert_eq(out, expected)
    assert_eq(x, dense)
    if format is GCXS:
        assert out.compressed_axes == (1,)


@pytest.mark.parametrize("func", [np.isposinf, np.isneginf])
def test_signed_inf_inplace(func):
    dense = np.array([np.inf, -np.inf, np.nan, 0.0])
    x = COO.from_numpy(dense, fill_value=-np.inf)
    assert func(x, out=x) is x
    assert_eq(x, func(dense, out=dense))


@pytest.mark.parametrize("dtype", [np.dtype(np.int16).newbyteorder("S"), "U5", object])
def test_signed_inf_out_dtype(dtype):
    dense = np.array([np.inf, -np.inf, 0.0])
    x = COO.from_numpy(dense, fill_value=np.inf)
    out = sparse.zeros(x.shape, dtype=dtype)
    expected = np.isposinf(dense, out=np.empty_like(dense, dtype=dtype))

    assert sparse.isposinf(x, out=out) is out
    assert out.dtype == expected.dtype
    np.testing.assert_array_equal(out.todense(), expected)


def test_signed_inf_invalid_out():
    x = sparse.zeros((2, 3))
    with pytest.raises(ValueError, match="non-broadcastable output operand"):
        sparse.isposinf(x, out=sparse.zeros((2, 1)))
    with pytest.raises(TypeError, match="sparse array"):
        sparse.isneginf(x, out=np.empty(x.shape))


# Regression test for gh-580
@pytest.mark.filterwarnings("error")
def test_no_deprecation_warning():
    a = np.array([1, 2])
    s = sparse.COO(a, a, shape=(3,))
    assert_eq(s == s, np.broadcast_to(True, s.shape))


# Regression test for gh-587
def test_no_out_upcast():
    a = sparse.COO([[0, 1], [0, 1]], [1, 1], shape=(2, 2))
    with pytest.raises(TypeError):
        a *= 0.5


@pytest.mark.parametrize("arity", [2, 3])
@pytest.mark.parametrize("reuse", [0, -1])
@pytest.mark.parametrize("readonly", [False, True])
def test_elemwise_aligned_callable_preserves_inputs(arity, reuse, readonly):
    arrays = [COO([[0, 1]], [2.0 * i + 1, 2.0 * i + 2], shape=(3,)) for i in range(arity)]
    expected_inputs = [array.todense() for array in arrays]
    if readonly:
        for array in arrays:
            array.data.flags.writeable = False

    def add_reusing_operand(*operands, dtype=None):
        if any(np.shape(arg) != np.shape(operands[0]) for arg in operands[1:]):
            return sum(operands)
        index = reuse % len(operands)
        result = operands[index]
        for i, arg in enumerate(operands):
            if i != index:
                result[...] += arg
        return result

    result = sparse.elemwise(add_reusing_operand, *arrays)

    np.testing.assert_array_equal(result.todense(), sum(expected_inputs))
    for array, expected in zip(arrays, expected_inputs, strict=True):
        np.testing.assert_array_equal(array.todense(), expected)


@pytest.mark.parametrize("arg", [2, np.float64(2), np.array(2), np.array([2]), np.array([[2]])])
def test_elemwise_dense_operand_large_shape(arg):
    # The logical COO shape is indexable, but a dense broadcast view of that
    # shape would exceed NumPy's byte-size limit even without allocating it.
    shape = (2_000_000_000, 2_000_000_000)
    array = COO([[0, 1], [0, 1]], [3.0, 4.0], shape=shape)
    result = array * arg
    assert result.shape == shape
    np.testing.assert_array_equal(result.coords, array.coords)
    np.testing.assert_array_equal(result.data, [6.0, 8.0])
    assert result.fill_value == 0

    # Different supports exercise the general coordinate-matching route.
    condition = COO([[0], [0]], [True], shape=shape)
    result = sparse.where(condition, array, arg)
    assert result.shape == shape
    np.testing.assert_array_equal(result.coords, [[0], [0]])
    np.testing.assert_array_equal(result.data, [3.0])
    assert result.fill_value == 2

    # Three distinct nonempty supports select the bounded coordinate-union
    # route, which must not form a full logical dense broadcast view either.
    second = COO([[1], [2]], [5.0], shape=shape)
    third = COO([[2], [3]], [7.0], shape=shape)
    result = sparse.elemwise(lambda a, b, c, scale: (a + b + c) * scale, array, second, third, arg)
    assert result.shape == shape
    np.testing.assert_array_equal(result.coords, [[0, 1, 1, 2], [0, 1, 2, 3]])
    np.testing.assert_array_equal(result.data, [6.0, 8.0, 10.0, 14.0])
    assert result.fill_value == 0

    # A dtype-aware callable can return its dense operand directly. That
    # operand must have one value per stored coordinate, including when it
    # comes from a scalar or singleton array. Exercise all three routes.
    def project_dense(*operands, dtype=None):
        return np.asarray(operands[-1])

    for sparse_operands in [(array,), (array, second), (array, second, third)]:
        result = sparse.elemwise(project_dense, *sparse_operands, arg)
        assert result.shape == shape
        assert result.nnz == 0
        assert result.fill_value == 2
        assert result.dtype == np.asarray(arg).dtype


def test_elemwise_union_rejects_index_overflow():
    from sparse.numba_backend._umath import _Elemwise

    # A logical shape may exceed intp's range without allocating dense storage.
    # The union shortcut must decline before flattening such coordinates.
    shape = (2**32, 2**32)
    arrays = [COO([[0], [i]], [i + 1], shape=shape, sorted=True, has_duplicates=False) for i in range(3)]
    evaluator = _Elemwise(lambda a, b, c: a + b + c, *arrays)
    assert evaluator.shape == shape
    assert evaluator._get_union_coords_data() is None


@pytest.mark.parametrize("format", [COO, GCXS, DOK])
@pytest.mark.parametrize("position", range(4))
def test_elemwise_union_includes_empty_constant_operand(format, position):
    dense = [np.zeros((3, 4), dtype=np.int64) for _ in range(3)]
    for i, array in enumerate(dense):
        array[i, i] = 3 * (i + 1)
    operands = [format.from_numpy(array) for array in dense]
    constant = COO(np.empty((2, 0), dtype=np.intp), np.empty(0, dtype=np.int64), shape=(3, 4), fill_value=2)
    operands.insert(position, constant.asformat(format))
    expected = sum(dense) + 2
    result = sparse.elemwise(lambda a, b, c, d: a + b + c + d, *operands)
    assert isinstance(result, format)
    assert result.fill_value == 2
    np.testing.assert_array_equal(result.todense(), expected)


@pytest.mark.parametrize("cancel", [False, True])
def test_elemwise_union_spans_multiple_evaluation_blocks(cancel):
    size = 2**16 + 5
    coordinates = np.arange(size, dtype=np.intp)[None, :]
    first = COO(coordinates, np.ones(size, dtype=np.int64), shape=(size,), sorted=True, has_duplicates=False)
    second = COO([[0]], [-3 if cancel else 2], shape=(size,))
    third = COO([[size - 1]], [2], shape=(size,))
    result = sparse.elemwise(lambda a, b, c: a + b + c, first, second, third)
    expected = np.ones(size, dtype=np.int64)
    expected[0] += -3 if cancel else 2
    expected[-1] += 2
    np.testing.assert_array_equal(result.todense(), expected)
    np.testing.assert_array_equal(result.coords, coordinates)
    assert result.fill_value == 0


def test_elemwise_union_prunes_cancelled_final_block():
    size = 2**16 + 1
    first = COO(np.arange(size)[None, :], np.ones(size, dtype=np.int64), shape=(size,))
    second = COO([[0]], [2], shape=(size,))
    third = COO([[size - 1]], [-1], shape=(size,))
    result = sparse.elemwise(lambda a, b, c: a + b + c, first, second, third)
    assert result.nnz == size - 1
    np.testing.assert_array_equal(result.coords, np.arange(size - 1)[None, :])
    np.testing.assert_array_equal(result.data, np.r_[3, np.ones(size - 2, dtype=np.int64)])


@pytest.mark.parametrize("format", ["coo", "gcxs", "dok"])
@pytest.mark.parametrize("func", [operator.eq, operator.ne, operator.gt, operator.ge, operator.lt, operator.le])
def test_elemwise_python_scalar_compares_in_array_dtype(format, func):
    x = np.array([0.1, 0, 0.7], dtype=np.float32)
    s = sparse.COO.from_numpy(x).asformat(format)

    assert_eq(func(s, 0.1), func(x, 0.1))


def test_elemwise_python_int_keeps_uint64_exact():
    x = np.array([0, 2**53 + 1, 2**64 - 2], dtype=np.uint64)
    s = COO.from_numpy(x)

    assert_eq(s * 1, x * 1)
    assert_eq(s & 1, x & 1)


@pytest.mark.parametrize("func, scalar", [(operator.eq, 300), (operator.gt, -1)])
def test_elemwise_python_int_out_of_dtype_range(func, scalar):
    x = np.array([0, 1, 3], dtype=np.uint8)
    s = COO.from_numpy(x)

    assert_eq(func(s, scalar), func(x, scalar))


@pytest.mark.parametrize("func", [operator.eq, lambda x, y: x == y, lambda x, y: x + y > 1])
@pytest.mark.parametrize("scalar", [True, 0.1, 1])
def test_elemwise_python_scalar_with_any_callable(func, scalar):
    x = np.array([0.1, 0, 0.9, 1], dtype=np.float32)

    assert_eq(sparse.elemwise(func, COO.from_numpy(x), scalar), func(x, scalar))


def test_elemwise_callable_reusing_operand_with_python_scalar():
    def add(x, y):
        if np.shape(x) != np.shape(y):
            return x + y
        y[...] += x
        return y

    x = np.array([0, 1.0, 2.0])

    assert_eq(sparse.elemwise(add, COO.from_numpy(x), 2.5), x + 2.5)


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (2, 0, 3)])
@pytest.mark.parametrize("format", ["coo", "dok", "gcxs"])
def test_elemwise_empty_preserves_format(format, shape):
    x = sparse.zeros(shape, format=format)
    for result in (x + 1, x * 2, -x, np.sin(x), x + x):
        assert type(result) is type(x)
        assert result.shape == shape
        if format == "gcxs":
            assert result.compressed_axes == x.compressed_axes


def test_ufunc_out_empty_gcxs():
    x = sparse.zeros((0, 3), format="gcxs")
    np.divide(x, 3, out=x)
    assert isinstance(x, GCXS)
    assert x.compressed_axes == (0,)


@pytest.mark.parametrize("func", [np.var, np.std])
@pytest.mark.parametrize("shape, axis", [((0, 3), 1), ((3, 0), 0), ((2, 0, 3), 2)])
def test_var_std_empty_gcxs(func, shape, axis):
    x = sparse.zeros(shape, format="gcxs")
    assert_eq(func(x, axis=axis), func(np.zeros(shape), axis=axis))
