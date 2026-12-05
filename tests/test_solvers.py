"""Solver behaviour: primal/dual agreement, c defaults, convergence."""

from __future__ import annotations

import numpy as np

from pcglasso import pcglasso

from conftest import make_spd_cov


def test_primal_dual_agree(spd_cov):
    primal = pcglasso(spd_cov, alpha=0.15, method="primal", tol=1e-6, max_iter=5000)
    dual = pcglasso(spd_cov, alpha=0.15, method="dual", tol=1e-6, max_iter=5000)
    assert np.allclose(
        primal.precision_, dual.precision_, atol=1e-2, rtol=1e-2
    )


def test_primal_dual_objective_close(spd_cov):
    primal = pcglasso(spd_cov, alpha=0.15, method="primal", tol=1e-6, max_iter=5000)
    dual = pcglasso(spd_cov, alpha=0.15, method="dual", tol=1e-6, max_iter=5000)
    assert abs(primal.objective_ - dual.objective_) < 1e-2


def test_c_default_pd_is_one(spd_cov):
    res = pcglasso(spd_cov, alpha=0.1, c=None)
    assert res.c_ == 1.0


def test_c_default_rank_deficient(rank_deficient_cov):
    res = pcglasso(rank_deficient_cov, alpha=0.1, c=None)
    # Uncentred n=12 < p=20 gives rank 12, so k = 8 and c = 0.9 * (1 - 8/20).
    assert np.isclose(res.c_, 0.9 * (1 - 8 / 20))


def test_converges_within_max_iter(spd_cov, method):
    res = pcglasso(spd_cov, alpha=0.2, method=method, tol=1e-4, max_iter=5000)
    assert res.converged_
    assert res.n_iter_ <= 5000


def test_zero_penalty_runs(spd_cov, method):
    """alpha = 0 is the unpenalised problem; it must still solve."""
    res = pcglasso(spd_cov, alpha=0.0, method=method)
    assert np.all(np.isfinite(res.precision_))
    assert np.allclose(res.precision_, res.precision_.T, atol=1e-8)


def test_larger_problem_converges(method):
    s = make_spd_cov(p=40, n=120, seed=321)
    res = pcglasso(s, alpha=0.15, method=method, max_iter=5000)
    assert res.converged_


def test_dual_survives_collinear_data():
    """Regression: on exactly collinear data the dual R-step can turn R
    indefinite; it must recover (primal fallback) instead of collapsing to the
    empty graph and reporting convergence."""
    rng = np.random.default_rng(12)
    X = rng.standard_normal((60, 6))
    X[:, 5] = X[:, 0] + X[:, 1]
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / 60
    primal = pcglasso(S, alpha=0.15, method="primal", max_iter=20000)
    dual = pcglasso(S, alpha=0.15, method="dual", max_iter=20000)
    assert primal.converged_ and dual.converged_
    assert np.array_equal(dual.adjacency_, primal.adjacency_)
    assert abs(dual.objective_ - primal.objective_) < 0.05
    assert np.linalg.eigvalsh(dual.state_[0]).min() > 0.0
