# -*- coding: utf-8 -*-
#
# CLASSIX: Fast and explainable clustering based on sorting
#
# MIT License
#
# Copyright (c) 2026 Stefan Güttel, Xinye Chen

# Python implementation for group merging

import collections
from functools import lru_cache
import numpy as np
from scipy.special import betainc, gamma


class _Components:
    """Disjoint sets with path halving and the minimum label as root."""

    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        parent = self.parent
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(self, indices):
        # Merge only selected labels. The search anchor can be absent.
        if len(indices) < 2:
            return
        root = self.find(indices[0])
        for i in indices[1:]:
            other = self.find(i)
            if other < root:
                self.parent[root] = other
                root = other
            elif root < other:
                self.parent[other] = root

    def roots(self):
        return np.fromiter(map(self.find, range(len(self.parent))), dtype=np.intp)


def _initial_components(start_labels):
    """Map even nonstandard group labels to ordered, bounded parent indices."""
    ids = np.arange(len(start_labels), dtype=np.intp)
    if np.array_equal(start_labels, ids):
        return ids, True
    return np.unique(start_labels, return_inverse=True)[1].reshape(-1), False


def _finish_distance_merge(roots, canonical, labels, sizes, centers, norms, min_pts):
    """Compress component IDs, count samples and redistribute small clusters."""
    unique, inverse = np.unique(roots, return_inverse=True)
    merged = inverse.reshape(-1).astype(labels.dtype, copy=False)
    counts = np.zeros(len(unique), dtype=np.int64)
    np.add.at(counts, merged, sizes.astype(np.int64, copy=False))

    # Aggregation numbers groups by first appearance. Minimum-label roots
    # preserve that order, including Counter iteration for verbose output.
    if canonical:
        keys = np.arange(len(counts), dtype=labels.dtype)
        old_counts = collections.Counter(dict(zip(keys, counts.tolist())))
    else:
        old_counts = collections.Counter(merged[labels])

    small = counts < min_pts
    noise_count = int(np.count_nonzero(small))
    if 0 < noise_count < len(counts):
        frozen = merged.copy()
        eligible = ~small[frozen]
        for i in np.flatnonzero(~eligible):
            dist = norms - np.matmul(centers, centers[i]) + norms[i]
            # The original default argsort is not stable. Keep its ordering
            # on equal distances, even when the nearest groups are tiny.
            order = np.argsort(dist)
            target = order[np.argmax(eligible[order])]
            merged[i] = frozen[target]
        merged = np.unique(merged, return_inverse=True)[1].reshape(-1).astype(
            labels.dtype, copy=False
        )
    return merged[labels], old_counts, noise_count


def _merge_distance(data, labels, splist, radius, min_pts, scale, sort_vals,
                    half_nrm2, exclude_tiny):
    starts = splist[:, 0]
    sizes = splist[:, 1]
    centers = data[starts]
    scores = sort_vals[starts]
    # NumPy 1.x on Windows infers int32 for Python integer lists.
    labels = np.asarray(labels, dtype=np.int64 if isinstance(labels, list) else None)
    ids, canonical = _initial_components(labels[starts])
    components = _Components(len(starts))
    active = sizes >= min_pts if exclude_tiny else None
    radius = scale * radius
    radius_sq_half = radius**2 / 2

    for i in range(len(starts)):
        if exclude_tiny and not active[i]:
            continue
        stop = np.searchsorted(scores, radius + scores[i], side='right')
        eucl = half_nrm2[i:stop] - np.matmul(centers[i:stop], centers[i])
        keep = eucl <= radius_sq_half - half_nrm2[i]
        if exclude_tiny:
            keep &= active[i:stop]
        selected = ids[i:stop][keep]
        if not selected.size:
            raise ValueError("zero-size array to reduction operation minimum which has no identity")
        components.join(selected)

    return _finish_distance_merge(
        components.roots()[ids], canonical, labels, sizes, centers, half_nrm2, min_pts
    )


def distance_merge_mtg(data, labels, splist, radius, minPts, scale, sort_vals, half_nrm2):
    """Merge Euclidean groups while preventing tiny groups from initiating edges.
    
    Parameters
    ----------
    data : ndarray of shape (n_samples, n_features)
        Preprocessed and sorted training data.
    
    labels : array-like of shape (n_samples,)
        Aggregation group labels in sorted-data order.

    splist : ndarray of shape (n_groups, 2)
        Starting-point index and group size for each aggregation group.

    radius : float
        Base aggregation radius.

    minPts : int
        Minimum valid cluster size.

    scale : float
        Multiplicative factor for the merge radius.

    sort_vals : ndarray of shape (n_samples,)
        Sorting values in sorted-data order.
        
    half_nrm2 : ndarray of shape (n_groups,)
        Half squared norms of the group starting points.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Cluster labels in sorted-data order.
    
    old_cluster_count : collections.Counter
        Cluster sizes before small-cluster reassignment.
    
    SIZE_NOISE_LABELS : int
        Number of clusters smaller than ``minPts`` before reassignment.
    """
    return _merge_distance(
        data, labels, splist, radius, minPts, scale, sort_vals, half_nrm2, True
    )


def distance_merge(data, labels, splist, radius, minPts, scale, sort_vals, half_nrm2):
    """Merge Euclidean groups by distance between starting points.
    
    Parameters
    ----------
    data : ndarray of shape (n_samples, n_features)
        Preprocessed and sorted training data.
    
    labels : array-like of shape (n_samples,)
        Aggregation group labels in sorted-data order.

    splist : ndarray of shape (n_groups, 2)
        Starting-point index and group size for each aggregation group.

    radius : float
        Base aggregation radius.

    minPts : int
        Minimum valid cluster size.

    scale : float
        Multiplicative factor for the merge radius.

    sort_vals : ndarray of shape (n_samples,)
        Sorting values in sorted-data order.
        
    half_nrm2 : ndarray of shape (n_groups,)
        Half squared norms of the group starting points.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Cluster labels in sorted-data order.
    
    old_cluster_count : collections.Counter
        Cluster sizes before small-cluster reassignment.
    
    SIZE_NOISE_LABELS : int
        Number of clusters smaller than ``minPts`` before reassignment.
    """
    return _merge_distance(
        data, labels, splist, radius, minPts, scale, sort_vals, half_nrm2, False
    )


def _neighborhood_cache(distance, data, centers, half_nrm2, radius_sq):
    """Reuse masks within one density merge, allowing up to 8 MiB of masks."""
    max_masks = min(1024, (8 * 1024**2) // max(1, len(data)))
    squared_norms = 2 * half_nrm2

    @lru_cache(maxsize=max_masks)
    def neighbors(i):
        mask = distance(squared_norms, data, centers[i]) <= radius_sq
        return mask, np.count_nonzero(mask)

    return neighbors


def density_merge(data, splist, radius, sort_vals, half_nrm2):
    """Merge Euclidean groups with the density-overlap criterion.
    
    Parameters
    ----------
    data : ndarray of shape (n_samples, n_features)
        Preprocessed and sorted training data.
    
    splist : ndarray of shape (n_groups, 2)
        Starting-point index and group size for each aggregation group.

    radius : float
        Base aggregation radius.

    sort_vals : ndarray of shape (n_samples,)
        Sorting values in sorted-data order.

    half_nrm2 : ndarray of shape (n_samples,)
        Half squared norms of sorted samples.

        
    Returns
    -------
    labels_set : list of list of int
        Connected components of the group-overlap graph.
    
    connected_pairs_store : list of list of int
        Pairwise group connections used to build explanations.
    """
    
    connected_pairs = [SET(i) for i in range(splist.shape[0])]
    connected_pairs_store = []
    splist_indices = splist[:, 0]
    sort_vals_sp = sort_vals[splist_indices]
    spdata = data[splist_indices]
    half_nrm2_sp = half_nrm2[splist_indices]

    volume = np.pi**(data.shape[1]/2) * radius**data.shape[1] / gamma(data.shape[1]/2+1)

    radius_2 = (2*radius)**2
    neighbors = _neighborhood_cache(euclid, data, spdata, half_nrm2, radius**2)

    for i in range(splist.shape[0]):
        sp1 = spdata[i]
        last_j = np.searchsorted(sort_vals_sp, 2*radius + sort_vals_sp[i], side='right')
        
        neigbor_sp = spdata[i+1:last_j]
        
        # A single matrix-vector product evaluates the sorted candidate window.
        # Combining the dot products with the half norms gives half the squared
        # distance between centers. The exact overlap check runs only for
        # candidates that pass this filter.

        index_overlap = half_nrm2_sp[i+1:last_j] - np.matmul(neigbor_sp, sp1) <= radius_2 - half_nrm2_sp[i]
        
        select_stps = i+1 + np.where(index_overlap)[0]
        # Skip the neighborhood lookup when the candidate set is empty.
        # Otherwise the same neighborhood is reused for all candidates.
        if not np.any(index_overlap):
            continue

        c1, count = neighbors(i)
        den1 = count / volume
        
        for j in select_stps:
            sp2 = spdata[j]

            c2, count = neighbors(j)
            den2 = count / volume

            if check_if_overlap(sp1, sp2, radius=radius): 
                internum = np.count_nonzero(c1 & c2)
                cid = cal_inter_density(sp1, sp2, radius=radius, num=internum)
                if cid >= den1 or cid >= den2: 
                    merge(connected_pairs[i], connected_pairs[j])
                    connected_pairs_store.append([i, j])

        
    labels = [findParent(i).data for i in connected_pairs]
    labels_set = list()
    for i in np.unique(labels):
        labels_set.append(np.where(labels == i)[0].tolist())

    return labels_set, connected_pairs_store 




def euclid(xxt, X, v):
    """Compute squared Euclidean distances from rows of ``X`` to ``v``.

    Parameters
    ----------
    xxt : ndarray of shape (n_samples,)
        Precomputed squared norms for rows of ``X``.

    X : ndarray of shape (n_samples, n_features)
        Input data.

    v : ndarray of shape (n_features,)
        Reference vector.

    Returns
    -------
    distances : ndarray of shape (n_samples,)
        Squared Euclidean distances.
    """
    return (xxt + np.inner(v,v).ravel() -2*X.dot(v)).astype(float)
    


class SET:
    """Node in the disjoint-set data structure used for group merging.

    Parameters
    ----------
    data : int
        Group identifier stored by this node.
    """
    def __init__( self, data):
        """Initialize a disjoint-set node."""
        self.data = data
        self.parent = self

        
        
def findParent(s):
    """Return the root node of a disjoint-set component.

    Parameters
    ----------
    s : SET
        Node whose component root is requested.

    Returns
    -------
    parent : SET
        Root node after path compression.
    """
    if (s.data != s.parent.data) :
        s.parent = findParent((s.parent))
    return s.parent



def merge(s1, s2):
    """Merge two disjoint-set components.

    Parameters
    ----------
    s1, s2 : SET
        Nodes whose components should be merged.

    Returns
    -------
    None
        The parent pointer of one component is updated in place.
    """
    parent_of_s1 = findParent(s1)
    parent_of_s2 = findParent(s2)

    if (parent_of_s1.data != parent_of_s2.data) :
        findParent(s1).parent = parent_of_s2
        
        

def check_if_overlap(starting_point, spo, radius, scale = 1):
    """Return whether two aggregation balls overlap.

    Parameters
    ----------
    starting_point : ndarray of shape (n_features,)
        Center of the first aggregation ball.

    spo : ndarray of shape (n_features,)
        Center of the second aggregation ball.

    radius : float
        Ball radius.

    scale : float, default=1
        Additional multiplicative scale.

    Returns
    -------
    overlap : bool
        ``True`` if the centers are at most ``2 * scale * radius`` apart.
    """
    return np.linalg.norm(starting_point - spo, ord=2, axis=-1) <= 2 * scale * radius

    

def cal_inter_density(starting_point, spo, radius, num):
    """Calculate sample density in the intersection of two balls.

    Parameters
    ----------
    starting_point : ndarray of shape (n_features,)
        Center of the first ball.

    spo : ndarray of shape (n_features,)
        Center of the second ball.

    radius : float
        Common ball radius.

    num : int
        Number of samples in the intersection.

    Returns
    -------
    density : float
        ``num`` divided by the intersection volume.
    """
    in_volume = cal_inter_volume(starting_point, spo, radius)
    return num / in_volume



def cal_inter_volume(starting_point, spo, radius):
    """Return the intersection volume of two equal-radius hyperspheres.

    Parameters
    ----------
    starting_point : ndarray of shape (n_features,)
        Center of the first hypersphere.

    spo : ndarray of shape (n_features,)
        Center of the second hypersphere.

    radius : float
        Common hypersphere radius.

    Returns
    -------
    volume : float
        Volume of the intersection. If the centers are farther than
        ``2 * radius`` apart, the volume is zero.

    Notes
    -----
    The formula follows the standard hypersphere lens-volume expression using
    the regularized incomplete beta function.
    """
    
    dim =starting_point.shape[0]
    dist = np.linalg.norm(starting_point - spo, ord=2, axis=-1) # the distance between the two groups
    
    if dist > 2*radius:
        return 0
    c = dist / 2
    return np.pi**(dim/2)/gamma(dim/2 + 1)*(radius**dim)*betainc((dim + 1)/2, 1/2, 1 - c**2/radius**2)

