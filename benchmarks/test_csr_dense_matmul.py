import sparse

import pytest


@pytest.mark.parametrize("columns", [None, 1, 8], ids=["vector", "one-column", "eight-columns"])
@pytest.mark.parametrize("density", [0.001, 0.01])
def test_csr_dense_matmul(benchmark, rng, columns, density):
    a = sparse.random((1000, 1000), density=density, random_state=rng, format="gcxs", compressed_axes=(0,))
    b = rng.random(1000 if columns is None else (1000, columns))
    a @ b  # Compile before measuring.

    @benchmark
    def bench():
        a @ b
