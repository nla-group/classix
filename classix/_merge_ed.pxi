# Shared Euclidean distance kernel. The platform wrappers retain their
# original input buffers and output label dtypes.
from .merge_ed import _finish_distance_merge, _initial_components, _neighborhood_cache


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline Py_ssize_t _root(np.intp_t[::1] parent, Py_ssize_t i) noexcept nogil:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


cdef tuple _merge_distance(double[:, :] data, object labels, object splist,
                           double radius, int min_pts, double scale,
                           double[:] sort_vals, double[:] half_nrm2,
                           bint exclude_tiny):
    starts = splist[:, 0]
    sizes = splist[:, 1]
    centers = data.base[starts]
    scores = sort_vals.base[starts]
    norms = np.asarray(half_nrm2)
    codes, canonical = _initial_components(labels[starts])
    cdef np.intp_t[::1] ids = codes
    cdef Py_ssize_t n = len(starts)
    cdef np.intp_t[::1] parent = np.arange(n, dtype=np.intp)
    cdef const np.npy_bool[:] active = sizes >= min_pts if exclude_tiny else None
    cdef Py_ssize_t i, j, stop, root, other
    cdef double[:] eucl
    cdef double cutoff
    radius *= scale
    cdef double radius_sq_half = radius**2 / 2

    for i in range(n):
        if exclude_tiny and not active[i]:
            continue
        stop = np.searchsorted(scores, radius + scores[i], side='right')
        # Keep the original BLAS window and threshold expression. Rounding
        # near the radius can change the graph, including self-membership.
        eucl = norms[i:stop] - np.matmul(centers[i:stop], centers[i])
        cutoff = radius_sq_half - half_nrm2[i]
        root = -1
        for j in range(i, stop):
            if exclude_tiny and not active[j]:
                continue
            if eucl[j - i] <= cutoff:
                other = _root(parent, ids[j])
                if root < 0:
                    root = other
                elif other < root:
                    parent[root] = other
                    root = other
                elif root < other:
                    parent[other] = root
        if root < 0:
            # Match the old np.min on an empty selection.
            raise ValueError("zero-size array to reduction operation minimum which has no identity")

    for i in range(n):
        ids[i] = _root(parent, ids[i])
    return _finish_distance_merge(codes, canonical, labels, sizes, centers, norms, min_pts)
