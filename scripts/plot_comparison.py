"""Regenerate the figures in docs/performance.md outside the documentation build."""

from functools import partial
from operator import matmul
from pathlib import Path
from timeit import repeat

import sparse

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, PercentFormatter
from threadpoolctl import threadpool_limits

import numpy as np
from scipy.sparse import csr_array

IMAGES = Path(__file__).resolve().parents[1] / "docs" / "assets" / "images"
COO_COLOR, CSR_COLOR = "#0072b2", "#c54c00"


def coo_bytes(x):
    """Count the data and coordinate buffers."""
    return sparse.COO.from_numpy(x, idx_dtype=np.int64).nbytes


def csr_bytes(x):
    """Include the row pointers even when every value is zero."""
    a = csr_array(x)
    return a.data.nbytes + a.indices.nbytes + a.indptr.nbytes


def break_even(shape, nbytes):
    """Find and check the density at which sparse and dense buffers cost the same."""
    x = np.zeros(shape)
    fixed = nbytes(x)
    x.flat[0] = 1
    per_entry = nbytes(x) - fixed
    count = (x.nbytes - fixed) / per_entry

    # Check the nearest attainable densities on either side of the threshold.
    first = int(np.ceil(count))
    x.flat[: first - 1] = 1
    assert nbytes(x) < x.nbytes
    x.flat[first - 1] = 1
    assert nbytes(x) >= x.nbytes
    return count / x.size


def plot_storage():
    """Compare arrays of the same size across ranks."""
    shapes = [(4096,), (64, 64), (16,) * 3, (8,) * 4]
    limits = [break_even(shape, coo_bytes) for shape in shapes]
    limits.extend(break_even(shape, csr_bytes) for shape in shapes[:2])

    fig, ax = plt.subplots(figsize=(7.2, 3.1), layout="constrained")
    labels = ["COO  1D", "COO  2D", "COO  3D", "COO  4D", "SciPy CSR  1D", "SciPy CSR  2D"]
    bars = ax.barh(labels, limits, height=0.65, color=[COO_COLOR] * 4 + [CSR_COLOR] * 2)
    ax.bar_label(bars, labels=[f"{limit:.1%}" for limit in limits], padding=5)
    ax.invert_yaxis()
    ax.set(xlim=(0, 0.8), xlabel="Density at equal storage cost")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(IMAGES / "storage.png", dpi=180)


def plot_matmul():
    """Time products of two independent matrices with the same density."""
    rng = np.random.default_rng(879)
    densities = [0.1, 0.2, 0.5, 1, 2, 5, 10]
    formats = {
        "NumPy": (np.asarray, "#414452", "o"),
        "COO": (sparse.COO.from_numpy, COO_COLOR, "s"),
        "GCXS": (sparse.GCXS.from_numpy, "#008361", "^"),
        "SciPy CSR": (csr_array, CSR_COLOR, "D"),
    }
    times = {name: [] for name in formats}
    for density in densities:
        a, b = np.zeros((2, 400, 400))
        count = round(a.size * density / 100)
        for x in (a, b):
            x.flat[rng.choice(x.size, count, replace=False)] = rng.uniform(0.5, 1.5, count)

        expected = a @ b
        for name, (convert, _, _) in formats.items():
            left, right = convert(a), convert(b)
            # Warm up each implementation and verify the result before timing.
            result = left @ right
            if hasattr(result, "todense"):
                result = result.todense()
            np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
            samples = repeat(partial(matmul, left, right), repeat=7, number=5)
            times[name].append(np.median(samples) * 1000 / 5)

    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    for name, (_, color, marker) in formats.items():
        ax.loglog(densities, times[name], marker=marker, color=color, label=name)
    ax.set_xticks(densities, [f"{d}%" for d in densities])
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter("{x:g}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlabel="Density of each input", ylabel="Time per product (ms)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    fig.savefig(IMAGES / "matmul.png", dpi=180)


if __name__ == "__main__":
    plot_storage()
    with threadpool_limits(limits=1, user_api="blas"):
        plot_matmul()
