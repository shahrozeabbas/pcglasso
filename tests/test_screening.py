"""Block screening: the R-step splits into connected components of
{|S'_ij| > alpha}. These tests check the split is exact."""

from __future__ import annotations

import numpy as np

from pcglasso import pcglasso

from conftest import make_spd_cov


def _block_diag(a, b):
    p, q = a.shape[0], b.shape[0]
    out = np.zeros((p + q, p + q))
    out[:p, :p] = a
    out[p:, p:] = b
    return out


def test_block_diagonal_matches_separate_fits(method):
    """Independent blocks give exactly the fits of each block on its own."""
    s1 = make_spd_cov(p=6, n=200, seed=1)
    s2 = make_spd_cov(p=5, n=200, seed=2)
    full = pcglasso(_block_diag(s1, s2), alpha=0.1, method=method, tol=1e-7)
    a = pcglasso(s1, alpha=0.1, method=method, tol=1e-7)
    b = pcglasso(s2, alpha=0.1, method=method, tol=1e-7)
    assert np.allclose(full.precision_[:6, :6], a.precision_, atol=1e-6)
    assert np.allclose(full.precision_[6:, 6:], b.precision_, atol=1e-6)
    assert not full.adjacency_[:6, 6:].any()
    assert np.all(full.precision_[:6, 6:] == 0.0)


def test_warm_start_across_partition_change(method):
    """A dense warm state (edges across the later components) is pruned to
    the high-alpha solution, matching a cold start."""
    s = make_spd_cov(p=15, n=200, seed=5)
    dense = pcglasso(s, alpha=0.02, method=method)
    cold = pcglasso(s, alpha=0.3, method=method, tol=1e-7)
    warm = pcglasso(s, alpha=0.3, method=method, tol=1e-7, init=dense.state_)
    assert dense.adjacency_.sum() > cold.adjacency_.sum()
    assert np.array_equal(cold.adjacency_, warm.adjacency_)
    assert np.allclose(cold.precision_, warm.precision_, atol=1e-5)


def test_weak_cross_links_are_cut(method):
    """Cross-block correlations below alpha produce no cross edges."""
    s1 = make_spd_cov(p=5, n=300, seed=3)
    s2 = make_spd_cov(p=5, n=300, seed=4)
    s = _block_diag(s1, s2)
    sd = np.sqrt(np.diag(s))
    s[:5, 5:] = 0.02 * np.outer(sd[:5], sd[5:])
    s[5:, :5] = s[:5, 5:].T
    res = pcglasso(s, alpha=0.2, method=method)
    assert not res.adjacency_[:5, 5:].any()
