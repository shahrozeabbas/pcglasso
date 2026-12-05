"""Solver behaviour: primal/dual agreement, c defaults, convergence."""

from __future__ import annotations

import numpy as np
import pytest

from pcglasso import ConvergenceWarning

from conftest import fit_cov, make_collinear_data, make_spd_cov


def test_primal_dual_agree(spd_cov):
    primal = fit_cov(spd_cov, alpha=0.15, method="primal", tol=1e-6, max_iter=5000)
    dual = fit_cov(spd_cov, alpha=0.15, method="dual", tol=1e-6, max_iter=5000)
    assert np.allclose(
        primal.precision_, dual.precision_, atol=1e-2, rtol=1e-2
    )


def test_primal_dual_objective_close(spd_cov):
    primal = fit_cov(spd_cov, alpha=0.15, method="primal", tol=1e-6, max_iter=5000)
    dual = fit_cov(spd_cov, alpha=0.15, method="dual", tol=1e-6, max_iter=5000)
    assert abs(primal.objective_ - dual.objective_) < 1e-2


def test_c_default_pd_is_one(spd_cov):
    res = fit_cov(spd_cov, alpha=0.1, c=None)
    assert res.c_ == 1.0


def test_c_default_rank_deficient(rank_deficient_cov):
    res = fit_cov(rank_deficient_cov, alpha=0.1, c=None)
    # Uncentred n=12 < p=20 gives rank 12, so k = 8 and c = 0.9 * (1 - 8/20).
    assert np.isclose(res.c_, 0.9 * (1 - 8 / 20))


def test_converges_within_max_iter(spd_cov, method):
    res = fit_cov(spd_cov, alpha=0.2, method=method, tol=1e-4, max_iter=5000)
    assert res.converged_
    assert res.n_iter_ <= 5000


def test_zero_penalty_runs(spd_cov, method):
    """alpha = 0 is the unpenalised problem; it must still solve."""
    res = fit_cov(spd_cov, alpha=0.0, method=method)
    assert np.all(np.isfinite(res.precision_))
    assert np.allclose(res.precision_, res.precision_.T, atol=1e-8)


def test_larger_problem_converges(method):
    s = make_spd_cov(p=40, n=120, seed=321)
    res = fit_cov(s, alpha=0.15, method=method, max_iter=5000)
    assert res.converged_


def test_dual_survives_collinear_data():
    """Regression: on exactly collinear data the dual R-step can turn R
    indefinite; it must recover (primal fallback) instead of collapsing to the
    empty graph and reporting convergence."""
    S = np.cov(make_collinear_data(), rowvar=False, bias=True)
    primal = fit_cov(S, alpha=0.15, method="primal", max_iter=20000)
    dual = fit_cov(S, alpha=0.15, method="dual", max_iter=20000)
    assert primal.converged_ and dual.converged_
    assert np.array_equal(dual.adjacency_, primal.adjacency_)
    assert abs(dual.objective_ - primal.objective_) < 0.05
    R = -dual.partial_correlation_
    np.fill_diagonal(R, 1.0)
    assert np.linalg.eigvalsh(R).min() > 0.0


@pytest.mark.parametrize("method", ["primal", "dual"])
@pytest.mark.parametrize("bad_d", ["scaled", "random"])
def test_corrupted_warm_state_cannot_change_the_answer(spd_cov, method, bad_d):
    """The warm-start state is only a starting point: R comes from the last
    fit and W = R^{-1} is rebuilt, so even a badly wrong stored d still
    converges to the same estimate as a clean fit. (Previously a stored,
    inconsistent W could make the primal converge to a wrong answer.)"""
    clean = fit_cov(spd_cov, alpha=0.1, method=method, tol=1e-7)
    model = fit_cov(spd_cov, alpha=0.1, method=method, tol=1e-7, warm_start=True)
    d = model._state
    model._state = {
        "scaled": 50.0 * d,
        "random": np.random.default_rng(0).uniform(0.1, 10.0, size=d.shape),
    }[bad_d]
    model.fit(spd_cov)
    assert model.converged_
    assert np.allclose(model.precision_, clean.precision_, atol=1e-5)
    assert np.array_equal(model.adjacency_, clean.adjacency_)
