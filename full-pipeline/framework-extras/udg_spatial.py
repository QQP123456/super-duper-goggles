"""Optional SciPy cKDTree helper for bridge.py (read-only, no install).

SciPy is optional.  ``scipy_available()`` never imports at module import time;
constructing ``SpatialIndex`` raises if SciPy is absent.  The bridge then falls
back to its pairwise implementation.  There is no stdlib reimplementation of
the tree here.
"""
from __future__ import annotations


def scipy_present() -> bool:
    """Cheap availability check that does not import SciPy."""
    import importlib.util
    return importlib.util.find_spec("scipy") is not None


def scipy_available() -> bool:
    try:
        from scipy.spatial import cKDTree  # noqa: F401
        return True
    except Exception:
        return False


class SpatialIndex:
    def __init__(self, points):
        from scipy.spatial import cKDTree
        self.points = list(points)
        self.tree = cKDTree(self.points)

    def query_pairs(self, radius: float):
        """Sorted (i,j) pairs with Euclidean distance <= radius."""
        pairs = self.tree.query_pairs(float(radius), output_type="ndarray")
        return sorted((int(min(i, j)), int(max(i, j))) for i, j in pairs)

    def knn(self, i: int, k: int):
        """Indices of the k nearest points to point i (includes i itself)."""
        import numpy as np
        _, idx = self.tree.query(self.points[i], k=int(k))
        return [int(x) for x in np.atleast_1d(idx)]
