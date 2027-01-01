"""Sparse row products for the Python Tanimoto backend."""

try:
    from spmv import spsubmatxvec
except ModuleNotFoundError as exc:
    if exc.name != "spmv":
        raise

    from scipy.sparse import csr_matrix

    def spsubmatxvec(values, indptr, indices, start, stop, vector, out):
        """Use SciPy when running directly from an uncompiled checkout."""
        rows = csr_matrix((values, indices, indptr), shape=(len(indptr) - 1, len(vector)))
        out[:] = rows[start:stop] @ vector
