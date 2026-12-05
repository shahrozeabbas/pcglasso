"""Warm starts must reach the same optimum as a cold start."""

from __future__ import annotations

import numpy as np

from pcglasso import PCGLasso

from conftest import fit_cov


def test_warm_equals_cold(data_X, method):
    cold = PCGLasso(alpha=0.1, method=method, warm_start=False).fit(data_X)

    warm = PCGLasso(alpha=0.1, method=method, warm_start=True)
    warm.fit(data_X)
    warm.fit(data_X)  # second fit resumes from the first solution

    assert np.allclose(cold.precision_, warm.precision_, atol=1e-4)


def test_warm_start_precomputed(spd_cov, method):
    """Warm starts work the same way on a precomputed covariance."""
    first = fit_cov(spd_cov, alpha=0.1, method=method)
    model = fit_cov(spd_cov, alpha=0.1, method=method, warm_start=True)
    model.fit(spd_cov)  # resumes from its own solution
    assert np.allclose(first.precision_, model.precision_, atol=1e-4)


def test_warm_start_mismatched_dim_ignored(method):
    """A warm state of the wrong size is ignored, not fatal."""
    rng = np.random.default_rng(1)
    model = PCGLasso(alpha=0.1, method=method, warm_start=True)
    model.fit(rng.standard_normal((100, 8)))
    # Different feature count: warm state cannot apply, should still fit.
    model.fit(rng.standard_normal((100, 6)))
    assert model.precision_.shape == (6, 6)


def test_cross_method_warm_start(spd_cov):
    """A dual state warm-starts the primal solver to the primal optimum."""
    cold = fit_cov(spd_cov, alpha=0.1, method="primal", tol=1e-6)
    model = fit_cov(spd_cov, alpha=0.1, method="dual", tol=1e-6, warm_start=True)
    model.set_params(method="primal").fit(spd_cov)
    assert np.allclose(cold.precision_, model.precision_, atol=1e-4)
