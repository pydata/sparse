# Compare sparse and dense arrays

An array can save space in COO and still multiply faster in NumPy. The two
examples below show how to check storage and speed separately.

## When does COO save space?

Compare the `nbytes` of your COO array with `size * dtype.itemsize` for the
equivalent dense array. For COO, each stored entry costs one value plus one
coordinate per dimension. For example, with `float64` values and `int64`
coordinates, a three-dimensional COO array uses 32 bytes per stored entry.
A dense array uses 8 bytes per element, so COO saves space below 25% density
(`nnz / size`).

![COO breaks even at 50%, 33.3%, 25% and 20% density in one through four dimensions. SciPy CSR breaks even near 66% in one and two dimensions.](assets/images/storage.png)

Each example has 4,096 elements, with equal lengths along all axes. SciPy
CSR uses one 32-bit column index per entry here, plus a row pointer array.
The comparison counts array buffers only. Different value and index sizes
change these thresholds.

## How fast is matrix multiplication?

At 5% input density in this example, COO uses just 15% of the dense input
storage. Yet multiplying the dense matrices is faster. The product itself
is about 63% nonzero, so storing its coordinates is expensive.

![Times for multiplying two 400 by 400 matrices. At 5% density NumPy is faster than COO, while at 0.1% density COO is faster.](assets/images/matmul.png)

At each density, all formats use the same pair of independently sampled
400 × 400 `float64` matrices. We convert the inputs, warm up each implementation
and check the product against NumPy before timing `a @ b`. The plot shows
the median of seven batches of five products, divided by five. Both axes
use logarithmic scales.

These timings depend on the machine, the shape and the distribution of
nonzeros. Try your own inputs and include conversion costs if you need to
change formats for each multiplication.

## Reproduce the figures

Run [the plotting script](https://github.com/pydata/sparse/blob/main/scripts/plot_comparison.py)
from a checkout with `sparse` installed. The 1D CSR example requires SciPy
1.14 or later. The script uses a fixed random seed and limits BLAS to one
thread. It runs separately from the docs build.

```bash
python -m pip install "scipy>=1.14" matplotlib threadpoolctl
python scripts/plot_comparison.py
```

The figures above used an Intel Core Ultra 9 275HX on Windows, Python 3.12,
Sparse [6d3a07f](https://github.com/pydata/sparse/tree/6d3a07f412312756bc3ea55bf89803eb464d0416)
with the Numba backend (0.68.1), NumPy 2.5.5, OpenBLAS and SciPy 1.18.1.
