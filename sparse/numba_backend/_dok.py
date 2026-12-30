import copy as _copy
from collections.abc import Iterable
from numbers import Integral

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin

from ._slicing import advanced_index_axis, normalize_index
from ._sparse_array import SparseArray
from ._umath import _get_broadcast_shape
from ._utils import equivalent


class DOK(SparseArray, NDArrayOperatorsMixin):
    """
    A class for building sparse multidimensional arrays.

    Parameters
    ----------
    shape : tuple[int] (DOK.ndim,)
        The shape of the array.
    data : dict, optional
        The key-value pairs for the data in this array.
    dtype : np.dtype, optional
        The data type of this array. If left empty, it is inferred from
        the first element.
    fill_value : scalar, optional
        The fill value of this array.

    Attributes
    ----------
    dtype : numpy.dtype
        The datatype of this array. Can be `None` if no elements
        have been set yet.
    shape : tuple[int]
        The shape of this array.
    data : dict
        The keys of this dictionary contain all the indices and the values
        contain the nonzero entries.

    See Also
    --------
    [`sparse.COO`][] : A read-only sparse array.

    Examples
    --------
    You can create [`sparse.DOK`][] objects from Numpy arrays.

    >>> x = np.eye(5, dtype=np.uint8)
    >>> x[2, 3] = 5
    >>> s = DOK.from_numpy(x)
    >>> s
    <DOK: shape=(5, 5), dtype=uint8, nnz=6, fill_value=0>

    You can also create them from just shapes, and use slicing assignment.

    >>> s2 = DOK((5, 5), dtype=np.int64)
    >>> s2[1:3, 1:3] = [[4, 5], [6, 7]]
    >>> s2
    <DOK: shape=(5, 5), dtype=int64, nnz=4, fill_value=0>

    Use a NumPy ufunc's `at` method to apply repeated updates to the same entry.
    Indices and update values should be scalars or dense arrays. Temporary
    storage scales with the selection, so avoid selecting very large slices.

    >>> counts = DOK((5,), dtype=np.int64)
    >>> np.add.at(counts, [1, 1, 3], [2, 3, 4])
    >>> counts.todense()
    array([0, 5, 0, 4, 0])

    You can convert [`sparse.DOK`][] arrays to [`sparse.COO`][] arrays, or [`numpy.ndarray`][]
    objects.

    >>> from sparse import COO
    >>> s3 = COO(s2)
    >>> s3
    <COO: shape=(5, 5), dtype=int64, nnz=4, fill_value=0>
    >>> s2.todense()  # doctest: +NORMALIZE_WHITESPACE
    array([[0, 0, 0, 0, 0],
           [0, 4, 5, 0, 0],
           [0, 6, 7, 0, 0],
           [0, 0, 0, 0, 0],
           [0, 0, 0, 0, 0]])

    >>> s4 = COO.from_numpy(np.eye(4, dtype=np.uint8))
    >>> s4
    <COO: shape=(4, 4), dtype=uint8, nnz=4, fill_value=0>
    >>> s5 = DOK.from_coo(s4)
    >>> s5
    <DOK: shape=(4, 4), dtype=uint8, nnz=4, fill_value=0>

    You can also create [`sparse.DOK`][] arrays from a shape and a dict of
    values. Zeros are automatically ignored.

    >>> values = {
    ...     (1, 2, 3): 4,
    ...     (3, 2, 1): 0,
    ... }
    >>> s6 = DOK((5, 5, 5), values)
    >>> s6
    <DOK: shape=(5, 5, 5), dtype=int64, nnz=1, fill_value=0.0>
    """

    def __init__(self, shape, data=None, dtype=None, fill_value=None):
        from ._common import _is_scipy_sparse_obj
        from ._coo import COO

        self.data = {}

        if isinstance(shape, COO):
            ar = DOK.from_coo(shape)
            self._make_shallow_copy_of(ar)
            return

        if isinstance(shape, np.ndarray):
            ar = DOK.from_numpy(shape)
            self._make_shallow_copy_of(ar)
            return

        if _is_scipy_sparse_obj(shape):
            ar = DOK.from_scipy_sparse(shape)
            self._make_shallow_copy_of(ar)
            return

        self.dtype = np.dtype(dtype)

        if not data:
            data = {}

        super().__init__(shape, fill_value=fill_value)

        if isinstance(data, dict):
            if not dtype:
                if not len(data):
                    self.dtype = np.dtype("float64")
                else:
                    self.dtype = np.result_type(*(np.asarray(x).dtype for x in data.values()))

            for c, d in data.items():
                self[c] = d
        else:
            raise ValueError("data must be a dict.")

    @classmethod
    def from_scipy_sparse(cls, x, /, *, fill_value=None):
        """
        Create a [`sparse.DOK`][] array from a [`scipy.sparse.spmatrix`][].

        Parameters
        ----------
        x : scipy.sparse.spmatrix
            The matrix to convert.
        fill_value : scalar
            The fill-value to use when converting.

        Returns
        -------
        DOK
            The equivalent [`sparse.DOK`][] array.

        Examples
        --------
        >>> import scipy.sparse
        >>> x = scipy.sparse.rand(6, 3, density=0.2)
        >>> s = DOK.from_scipy_sparse(x)
        >>> np.array_equal(x.todense(), s.todense())
        True
        """
        from sparse import COO

        return COO.from_scipy_sparse(x, fill_value=fill_value).asformat(cls)

    @classmethod
    def from_coo(cls, x):
        """
        Get a [`sparse.DOK`][] array from a [`sparse.COO`][] array.

        Parameters
        ----------
        x : COO
            The array to convert.

        Returns
        -------
        DOK
            The equivalent [`sparse.DOK`][] array.

        Examples
        --------
        >>> from sparse import COO
        >>> s = COO.from_numpy(np.eye(4))
        >>> s2 = DOK.from_coo(s)
        >>> s2
        <DOK: shape=(4, 4), dtype=float64, nnz=4, fill_value=0.0>
        """
        ar = cls(x.shape, dtype=x.dtype, fill_value=x.fill_value)

        for c, d in zip(x.coords.T, x.data, strict=True):
            ar.data[tuple(c)] = d

        return ar

    def to_coo(self):
        """
        Convert this [`sparse.DOK`][] array to a [`sparse.COO`][] array.

        Returns
        -------
        COO
            The equivalent [`sparse.COO`][] array.

        Examples
        --------
        >>> s = DOK((5, 5))
        >>> s[1:3, 1:3] = [[4, 5], [6, 7]]
        >>> s
        <DOK: shape=(5, 5), dtype=float64, nnz=4, fill_value=0.0>
        >>> s2 = s.to_coo()
        >>> s2
        <COO: shape=(5, 5), dtype=float64, nnz=4, fill_value=0.0>
        """
        from ._coo import COO

        return COO(self)

    @classmethod
    def from_numpy(cls, x):
        """
        Get a [`sparse.DOK`][] array from a Numpy array.

        Parameters
        ----------
        x : np.ndarray
            The array to convert.

        Returns
        -------
        DOK
            The equivalent [`sparse.DOK`][] array.

        Examples
        --------
        >>> s = DOK.from_numpy(np.eye(4))
        >>> s
        <DOK: shape=(4, 4), dtype=float64, nnz=4, fill_value=0.0>
        """
        ar = cls(x.shape, dtype=x.dtype)

        if x.ndim == 0:
            if x != ar.fill_value:
                ar.data[()] = x[()]
            return ar

        coords = np.nonzero(x)
        data = x[coords]

        for c in zip(data, *coords, strict=True):
            d, c = c[0], c[1:]
            ar.data[c] = d

        return ar

    @property
    def nnz(self):
        """
        The number of nonzero elements in this array.

        Returns
        -------
        int
            The number of nonzero elements.

        See Also
        --------
        - [`sparse.COO.nnz`][] : Equivalent [`sparse.COO`][] array property.
        - [`numpy.count_nonzero`][] : A similar Numpy function.
        - [`scipy.sparse.coo_array.nnz`][] : The Scipy equivalent property.

        Examples
        --------
        >>> values = {
        ...     (1, 2, 3): 4,
        ...     (3, 2, 1): 0,
        ... }
        >>> s = DOK((5, 5, 5), values)
        >>> s.nnz
        1
        """
        return len(self.data)

    @property
    def format(self):
        """
        The storage format of this array.
        Returns
        -------
        str
            The storage format of this array.
        See Also
        -------
        [`scipy.sparse.dok_matrix.format`][] : The Scipy equivalent property.
        Examples
        -------
        >>> import sparse
        >>> s = sparse.random((5, 5), density=0.2, format="dok")
        >>> s.format
        'dok'
        >>> t = sparse.random((5, 5), density=0.2, format="coo")
        >>> t.format
        'coo'
        """
        return "dok"

    def get_nodes(self):
        raise TypeError("DOK arrays cannot be serialized to npz format.")

    @classmethod
    def from_nodes(cls, nodes):
        raise TypeError("DOK arrays cannot be loaded from npz format.")

    @property
    def nbytes(self):
        """
        The number of bytes taken up by this object. Note that for small arrays,
        this may undercount the number of bytes due to the large constant overhead.

        Returns
        -------
        int
            The approximate bytes of memory taken by this object.

        See Also
        --------
        [`numpy.ndarray.nbytes`][] : The equivalent Numpy property.

        Examples
        --------
        >>> import sparse
        >>> x = sparse.random((100, 100), density=0.1, format="dok")
        >>> x.nbytes
        8000
        """
        return self.nnz * self.dtype.itemsize

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)

        if len(key) != 0 and all(isinstance(k, Iterable) for k in key):
            if len(key) != self.ndim:
                raise NotImplementedError(f"Index sequences for all {self.ndim} array dimensions needed!")
            if not all(len(key[0]) == len(k) for k in key):
                raise IndexError("Unequal length of index sequences!")
            return self._fancy_getitem(key)

        key = normalize_index(key, self.shape)

        ret = self.asformat("coo")[key]
        if isinstance(ret, SparseArray):
            ret = ret.asformat("dok")

        return ret

    def _fancy_getitem(self, key):
        """Subset of fancy indexing, when all dimensions are accessed"""
        new_data = {}
        for i, k in enumerate(zip(*key, strict=True)):
            if k in self.data:
                new_data[i] = self.data[k]
        return DOK(
            shape=(len(key[0])),
            data=new_data,
            dtype=self.dtype,
            fill_value=self.fill_value,
        )

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "at":
            return super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
        if inputs[0] is not self or any(isinstance(arg, SparseArray) for arg in inputs[1:]):
            return NotImplemented

        # Map each selected coordinate to a slot, keeping repeated indices in
        # order. NumPy handles broadcasting and casts after each update.
        coords, shape = self._at_coordinates(inputs[1])
        slots = {}
        indices = np.fromiter((slots.setdefault(c, len(slots)) for c in coords), dtype=np.intp)
        values = np.array([self.data.get(c, self.fill_value) for c in slots], dtype=self.dtype)
        args = [arg if np.isscalar(arg) else np.broadcast_to(arg, shape).ravel() for arg in inputs[2:]]
        ufunc.at(values, indices, *args, **kwargs)
        for coord, value, remove in zip(slots, values, equivalent(values, self.fill_value), strict=True):
            if remove:
                self.data.pop(coord, None)
            else:
                self.data[coord] = value
        return None

    def _at_coordinates(self, key):
        """Iterate over selected coordinates without constructing a dense grid."""
        if not isinstance(key, tuple):
            key = (key,)
        key = tuple(np.asarray(i) if isinstance(i, list) and i else i for i in key)
        # A boolean mask consumes one source axis per mask dimension.
        widths = [
            i.ndim if isinstance(i, np.ndarray) and i.dtype == np.bool_ else int(i is not None and i is not Ellipsis)
            for i in key
        ]
        expanded = []
        axis = 0
        for i, width in zip(key, widths, strict=True):
            if i is Ellipsis:
                axis += self.ndim - sum(widths)
                expanded.append(i)
            elif isinstance(i, slice):
                # Resolve explicit negative stops before normalize_index uses
                # -1 for the omitted stop of a reverse slice.
                start, stop, step = i.indices(self.shape[axis])
                expanded.append(slice(start, stop, step) if start >= 0 else slice(0, 0))
            elif isinstance(i, bool | np.bool_) or (isinstance(i, np.ndarray) and i.dtype == np.bool_):
                if np.ndim(i) == 0:
                    raise IndexError("scalar boolean indices are not supported")
                if i.shape != self.shape[axis : axis + i.ndim]:
                    raise IndexError("boolean index did not match array shape")
                expanded.extend(i.nonzero())
            elif isinstance(i, np.ndarray) and np.can_cast(i.dtype, np.intp, casting="safe"):
                # Negative indices are normalized by adding the full axis size.
                expanded.append(i.astype(np.intp, copy=False))
            else:
                expanded.append(i)
            axis += width
        key = tuple(expanded)

        index = normalize_index(key, self.shape)
        arrays = [i for i in index if isinstance(i, np.ndarray)]
        advanced_shape = np.broadcast_shapes(*(i.shape for i in arrays))
        basic_shape = [
            len(range(i.start, i.stop, i.step)) if isinstance(i, slice) else 1
            for i in index
            if i is None or isinstance(i, slice)
        ]
        # Separated advanced indices contribute their dimensions at the front.
        axis = 0
        if arrays and advanced_index_axis(key, index) is None:
            first = next(j for j, i in enumerate(index) if isinstance(i, np.ndarray))
            axis = sum(not isinstance(i, Integral) for i in index[:first])
        shape = (*basic_shape[:axis], *advanced_shape, *basic_shape[axis:])
        if 0 in shape:
            return (), shape
        coords = []
        basic = 0
        for i in index:
            if isinstance(i, np.ndarray):
                i = i.reshape(i.shape + (1,) * (len(basic_shape) - axis))
            elif isinstance(i, slice):
                dim = basic if basic < axis else basic + len(advanced_shape)
                i = np.arange(i.start, i.stop, i.step).reshape((-1,) + (1,) * (len(shape) - dim - 1))
                basic += 1
            elif i is None:
                basic += 1
                continue
            coords.append(np.broadcast_to(i, shape).flat)
        return zip(*coords, strict=True) if coords else [()], shape

    def __setitem__(self, key, value):
        if not isinstance(value, SparseArray):
            value = np.asarray(value, dtype=self.dtype)

        if isinstance(key, tuple) and not key:
            key = Ellipsis

        # 1D fancy indexing
        if self.ndim == 1 and isinstance(key, Iterable) and all(isinstance(i, int | np.integer) for i in key):
            key = (key,)

        if isinstance(key, tuple) and all(isinstance(k, Iterable) for k in key):
            if len(key) != self.ndim:
                raise NotImplementedError(f"Index sequences for all {self.ndim} array dimensions needed!")
            if not all(len(key[0]) == len(k) for k in key):
                raise IndexError("Unequal length of index sequences!")
            self._fancy_setitem(key, value)
            return

        if isinstance(value, SparseArray):
            self._setitem_sparse(key, value)
            return

        key = normalize_index(key, self.shape)

        key_list = [int(k) if isinstance(k, Integral) else k for k in key]

        # Validate before the recursive assignment can modify any entries.
        if value.ndim and all(isinstance(k, int | slice) for k in key_list):
            target_shape = tuple(len(range(k.start, k.stop, k.step)) for k in key_list if isinstance(k, slice))
            _get_broadcast_shape(value.shape, target_shape, is_result=True)

        self._setitem(key_list, value)

    def _setitem_sparse(self, key, value):
        """
        Assign a sparse ``value`` to the slices and integers in ``key``.

        ``value`` is never densified. When its fill value matches this array's,
        only its stored entries are written.
        """
        if not isinstance(key, tuple):
            key = (key,)
        if not all(isinstance(k, slice | Integral) or k is Ellipsis for k in key):
            raise NotImplementedError(
                "Assigning a sparse array is only supported with integers, slices and `...`, "
                "or with index sequences for all dimensions."
            )
        if Ellipsis in key:
            pos = key.index(Ellipsis)
            if Ellipsis in key[pos + 1 :]:
                raise IndexError("an index can only have a single ellipsis ('...')")
            key = key[:pos] + (slice(None),) * (self.ndim - len(key) + 1) + key[pos + 1 :]
        if len(key) > self.ndim:
            raise IndexError(
                f"too many indices for array: array is {self.ndim}-dimensional, but {len(key)} were indexed"
            )
        key = key + (slice(None),) * (self.ndim - len(key))

        ranges = []
        for axis, (k, n) in enumerate(zip(key, self.shape, strict=True)):
            if isinstance(k, slice):
                ranges.append(range(*k.indices(n)))
            elif -n <= k < n:
                ranges.append(range(int(k) % n, int(k) % n + 1))
            else:
                raise IndexError(f"index {k} is out of bounds for axis {axis} with size {n}")
        slice_axes = [i for i, k in enumerate(key) if isinstance(k, slice)]
        if value.ndim > len(slice_axes):
            raise ValueError("setting an array element with a sequence.")

        target_shape = tuple(len(ranges[i]) for i in slice_axes)
        value = value.asformat("coo").broadcast_to(target_shape)

        data = self.data
        idx = [r[0] if len(r) else 0 for r in ranges]

        if not equivalent(value.fill_value, self.fill_value):
            # Every element of the region differs from this array's fill value
            # unless ``value`` stores it, so walk the region and look up the
            # stored entries instead of densifying ``value``.
            default = np.asarray(value.fill_value, dtype=self.dtype)[()]
            stored = dict(zip(map(tuple, value.coords.T.tolist()), value.data.astype(self.dtype), strict=True))
            for coord in np.ndindex(target_shape):
                for axis, c in zip(slice_axes, coord, strict=True):
                    idx[axis] = ranges[axis][c]
                v = stored.get(coord, default)
                if not equivalent(v, self.fill_value):
                    data[tuple(idx)] = v
                else:
                    data.pop(tuple(idx), None)
            return

        for i in [i for i in data if all(j in r for j, r in zip(i, ranges, strict=True))]:
            del data[i]

        values = value.data.astype(self.dtype)
        # Skip explicitly stored fill values.
        keep = ~equivalent(values, self.fill_value)
        for coord, v in zip(value.coords.T[keep], values[keep], strict=True):
            for axis, c in zip(slice_axes, coord, strict=True):
                idx[axis] = ranges[axis][c]
            data[tuple(idx)] = v

    def _fancy_setitem(self, idxs, values):
        idxs = tuple(np.asanyarray(idxs) for idxs in idxs)
        if not all(np.issubdtype(k.dtype, np.integer) for k in idxs):
            raise IndexError("Indices must be sequences of integer types!")
        if idxs[0].ndim != 1:
            raise IndexError("Indices are not 1d sequences!")
        if isinstance(values, SparseArray):
            self._fancy_setitem_sparse(idxs, values)
            return
        if values.ndim == 0:
            values = np.full(idxs[0].size, values, self.dtype)
        elif values.ndim > 1:
            raise ValueError(f"Dimension of values ({values.ndim}) must be 0 or 1!")
        if not idxs[0].shape == values.shape:
            raise ValueError(f"Shape mismatch of indices ({idxs[0].shape}) and values ({values.shape})!")
        fill_value = self.fill_value
        data = self.data
        for idx, value in zip(zip(*idxs, strict=True), values, strict=True):
            if value != fill_value:
                data[idx] = value
            elif idx in data:
                del data[idx]

    def _fancy_setitem_sparse(self, idxs, values):
        """Like ``_fancy_setitem``, but looks up the stored entries of a sparse ``values``."""
        if values.ndim > 1:
            raise ValueError(f"Dimension of values ({values.ndim}) must be 0 or 1!")
        if values.ndim == 1 and idxs[0].shape != values.shape:
            raise ValueError(f"Shape mismatch of indices ({idxs[0].shape}) and values ({values.shape})!")
        values = values.asformat("coo")
        default = np.asarray(values.fill_value, dtype=self.dtype)[()]
        stored = dict(zip(map(tuple, values.coords.T.tolist()), values.data.astype(self.dtype).tolist(), strict=True))
        fill_value = self.fill_value
        data = self.data
        for i, idx in enumerate(zip(*idxs, strict=True)):
            value = stored.get((i,) if values.ndim else (), default)
            if not equivalent(value, fill_value):
                data[idx] = value
            elif idx in data:
                del data[idx]

    def _setitem(self, key_list, value):
        value_missing_dims = len([ind for ind in key_list if isinstance(ind, slice)]) - value.ndim

        if value_missing_dims < 0:
            raise ValueError("setting an array element with a sequence.")

        for i, ind in enumerate(key_list):
            if isinstance(ind, slice):
                step = ind.step if ind.step is not None else 1
                if step > 0:
                    start = ind.start if ind.start is not None else 0
                    start = max(start, 0)
                    stop = ind.stop if ind.stop is not None else self.shape[i]
                    stop = min(stop, self.shape[i])
                    if start > stop:
                        start = stop
                else:
                    start = ind.start or self.shape[i] - 1
                    stop = ind.stop if ind.stop is not None else -1
                    start = min(start, self.shape[i] - 1)
                    stop = max(stop, -1)
                    if start < stop:
                        start = stop

                key_list_temp = key_list[:]
                for v_idx, ki in enumerate(range(start, stop, step)):
                    key_list_temp[i] = ki
                    vi = value if value_missing_dims > 0 else (value[0] if value.shape[0] == 1 else value[v_idx])
                    self._setitem(key_list_temp, vi)

                return
            if not isinstance(ind, Integral):
                raise IndexError("All indices must be slices or integers when setting an item.")

        key = tuple(key_list)
        if not equivalent(value, self.fill_value):
            self.data[key] = value[()]
        elif key in self.data:
            del self.data[key]

    def __str__(self):
        summary = f"<DOK: shape={self.shape!s}, dtype={self.dtype!s}, nnz={self.nnz:d}, fill_value={self.fill_value!s}>"
        return self._str_impl(summary)

    __repr__ = __str__

    def todense(self):
        """
        Convert this [`sparse.DOK`][] array into a Numpy array.

        Returns
        -------
        numpy.ndarray
            The equivalent dense array.

        See Also
        --------
        - [`sparse.COO.todense`][] : Equivalent `COO` array method.
        - [`scipy.sparse.coo_array.todense`][] : Equivalent Scipy method.

        Examples
        --------
        >>> s = DOK((5, 5))
        >>> s[1:3, 1:3] = [[4, 5], [6, 7]]
        >>> s.todense()  # doctest: +SKIP
        array([[0., 0., 0., 0., 0.],
               [0., 4., 5., 0., 0.],
               [0., 6., 7., 0., 0.],
               [0., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.]])
        """
        result = np.full(self.shape, self.fill_value, self.dtype)

        for c, d in self.data.items():
            result[c] = d

        return result

    def asformat(self, format, **kwargs):
        """
        Convert this sparse array to a given format.

        Parameters
        ----------
        format : str
            A format string.

        Returns
        -------
        out : SparseArray
            The converted array.

        Raises
        ------
        NotImplementedError
            If the format isn't supported.
        """
        from ._utils import convert_format

        format = convert_format(format)

        if format == "dok":
            return self

        if format == "coo":
            from ._coo import COO

            if len(kwargs) != 0:
                raise ValueError(f"Extra kwargs found: {kwargs}")
            return COO.from_iter(
                self.data,
                shape=self.shape,
                fill_value=self.fill_value,
                dtype=self.dtype,
            )

        return self.asformat("coo").asformat(format, **kwargs)

    def reshape(self, shape, order="C"):
        """
        Returns a new [`sparse.DOK`][] array that is a reshaped version of this array.

        Parameters
        ----------
        shape : tuple[int]
            The desired shape of the output array.

        Returns
        -------
        DOK
            The reshaped output array.

        See Also
        --------
        [`numpy.ndarray.reshape`][] : The equivalent Numpy function.

        Notes
        -----
        The `order` parameter is provided just for compatibility with
        Numpy and isn't actually supported.

        Examples
        --------
        >>> s = DOK.from_numpy(np.arange(25))
        >>> s2 = s.reshape((5, 5))
        >>> s2.todense()  # doctest: +NORMALIZE_WHITESPACE
        array([[ 0,  1,  2,  3,  4],
               [ 5,  6,  7,  8,  9],
               [10, 11, 12, 13, 14],
               [15, 16, 17, 18, 19],
               [20, 21, 22, 23, 24]])
        """
        if order not in {"C", None}:
            raise NotImplementedError("The 'order' parameter is not supported")

        return DOK.from_coo(self.to_coo().reshape(shape))

    def copy(self, deep=True):
        """Return a copy of the array.

        Parameters
        ----------
        deep : boolean, optional
            If True (default), the internal data dict and arrays are also
            copied. Set to ``False`` to only make a shallow copy.
        """
        return _copy.deepcopy(self) if deep else _copy.copy(self)


def to_slice(k):
    """Convert integer indices to one-element slices for consistency"""
    if isinstance(k, Integral):
        return slice(k, k + 1, 1)
    return k
