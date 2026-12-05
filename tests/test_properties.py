"""Mathematical invariants of the PCGLASSO estimate (tolerance-based)."""

from __future__ import annotations

import numpy as np

from conftest import fit_cov, make_spd_cov


def test_precision_symmetric(spd_cov, method):
    res = fit_cov(spd_cov, alpha=0.1, method=method)
    assert np.allclose(res.precision_, res.precision_.T, atol=1e-8)


def test_precision_positive_definite(spd_cov, method):
    res = fit_cov(spd_cov, alpha=0.1, method=method)
    evals = np.linalg.eigvalsh(res.precision_)
    assert evals.min() > 0.0


def test_partial_correlation_unit_diagonal(spd_cov, method):
    res = fit_cov(spd_cov, alpha=0.1, method=method)
    assert np.allclose(np.diag(res.partial_correlation_), 1.0, atol=1e-8)


def test_covariance_is_precision_inverse(spd_cov, method):
    res = fit_cov(spd_cov, alpha=0.1, method=method)
    identity = res.precision_ @ res.covariance_
    assert np.allclose(identity, np.eye(spd_cov.shape[0]), atol=1e-6)


def test_adjacency_consistency(spd_cov, method):
    res = fit_cov(spd_cov, alpha=0.1, method=method)
    assert res.adjacency_.dtype == bool
    assert not np.any(np.diag(res.adjacency_))
    off = ~np.eye(spd_cov.shape[0], dtype=bool)
    expected = (res.partial_correlation_ != 0.0) & off
    assert np.array_equal(res.adjacency_, expected)


def test_scale_invariance(spd_cov):
    """Scaling variables leaves the partial correlations unchanged."""
    p = spd_cov.shape[0]
    rng = np.random.default_rng(99)
    scales = rng.uniform(0.5, 5.0, size=p)
    d = np.diag(scales)
    scaled = d @ spd_cov @ d

    base = fit_cov(spd_cov, alpha=0.1, c=1.0)
    rescaled = fit_cov(scaled, alpha=0.1, c=1.0)
    assert np.allclose(
        base.partial_correlation_, rescaled.partial_correlation_, atol=1e-4
    )


def test_sparsity_increases_with_alpha():
    s = make_spd_cov(p=20, n=400, seed=2024)
    low = fit_cov(s, alpha=0.02)
    high = fit_cov(s, alpha=0.4)
    n_low = int(np.sum(low.adjacency_))
    n_high = int(np.sum(high.adjacency_))
    assert n_high <= n_low


def test_high_alpha_is_diagonal():
    """A very strong penalty drives the graph empty (diagonal precision)."""
    s = make_spd_cov(p=10, n=300, seed=55)
    res = fit_cov(s, alpha=5.0)
    assert int(np.sum(res.adjacency_)) == 0


def _r(model):
    """The solver's R (-partial correlations, unit diagonal)."""
    R = -model.partial_correlation_
    np.fill_diagonal(R, 1.0)
    return R


def test_partial_correlation_exactly_symmetric(spd_cov, method):
    """The solver returns an exactly symmetric R for both methods."""
    pc = fit_cov(spd_cov, alpha=0.1, method=method).partial_correlation_
    assert np.array_equal(pc, pc.T)


def test_state_w_is_inverse_of_r(spd_cov, method):
    """The warm-start W is refreshed to the exact inverse of R."""
    model = fit_cov(spd_cov, alpha=0.1, method=method, warm_start=True)
    W, _ = model._state
    assert np.allclose(_r(model) @ W, np.eye(W.shape[0]), atol=1e-8)


def test_no_state_kept_without_warm_start(spd_cov):
    """Without warm_start no warm-start state is held (saves p x p memory)."""
    assert fit_cov(spd_cov, alpha=0.1)._state is None
    model = fit_cov(spd_cov, alpha=0.1, warm_start=True)
    assert model._state is not None
    model.set_params(warm_start=False).fit(spd_cov)
    assert model._state is None
