"""Input validation: bad inputs must raise, not silently misbehave."""

from __future__ import annotations

import numpy as np
import pytest

from pcglasso import PCGLasso

from conftest import fit_cov


def test_non_symmetric_raises():
    s = np.array([[1.0, 0.5], [0.2, 1.0]])
    with pytest.raises(ValueError):
        fit_cov(s, alpha=0.1)


def test_non_square_raises():
    s = np.ones((3, 4))
    with pytest.raises(ValueError):
        fit_cov(s, alpha=0.1)


def test_non_finite_raises():
    s = np.eye(3)
    s[0, 0] = np.nan
    with pytest.raises(ValueError):
        fit_cov(s, alpha=0.1)


def test_negative_alpha_raises(spd_cov):
    with pytest.raises(ValueError):
        fit_cov(spd_cov, alpha=-0.01)


def test_missing_alpha_raises(spd_cov):
    with pytest.raises((ValueError, TypeError)):
        fit_cov(spd_cov, alpha=None)


def test_invalid_method_raises(spd_cov):
    with pytest.raises(ValueError):
        fit_cov(spd_cov, alpha=0.1, method="bogus")


def test_nonpositive_c_raises(spd_cov):
    with pytest.raises(ValueError):
        fit_cov(spd_cov, alpha=0.1, c=0.0)


@pytest.mark.parametrize("diag", [0.0, -1.0])
def test_non_positive_diagonal_raises(diag):
    s = np.array([[1.0, 0.0], [0.0, diag]])
    with pytest.raises(ValueError, match="strictly positive diagonal"):
        fit_cov(s, alpha=0.1)


def test_estimator_requires_2d():
    model = PCGLasso(alpha=0.1)
    with pytest.raises(ValueError):
        model.fit(np.ones(10))


def test_estimator_requires_two_samples():
    model = PCGLasso(alpha=0.1)
    with pytest.raises(ValueError):
        model.fit(np.ones((1, 5)))


def test_symmetry_check_is_relative(spd_cov):
    """Round-off asymmetry on a large-scale covariance is not rejected."""
    s = spd_cov * 1e6
    s[0, 1] += 1e-4  # ~1e-10 relative to the entries
    fit_cov(s, alpha=0.1)



def test_invalid_covariance_param_raises(spd_cov):
    with pytest.raises(ValueError, match="covariance must be"):
        PCGLasso(alpha=0.1, covariance="empirical").fit(spd_cov)


def test_precomputed_requires_square(data_X):
    with pytest.raises(ValueError, match="square"):
        PCGLasso(alpha=0.1, covariance="precomputed").fit(data_X)


def test_zero_variance_column_raises(data_X):
    X = data_X.copy()
    X[:, 3] = 7.0
    with pytest.raises(ValueError, match="column 3 has zero variance"):
        PCGLasso(alpha=0.1).fit(X)


def test_estimator_non_finite_raises():
    X = np.random.default_rng(0).standard_normal((30, 4))
    X[3, 2] = np.inf
    with pytest.raises(ValueError, match="X must contain only finite"):
        PCGLasso(alpha=0.1).fit(X)


def test_indefinite_raises():
    s = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 2.0], [0.0, 2.0, 1.0]])
    with pytest.raises(ValueError, match="positive semidefinite"):
        fit_cov(s, alpha=0.1)
