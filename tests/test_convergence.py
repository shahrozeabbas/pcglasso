"""Non-convergence is reported with a ConvergenceWarning."""

from __future__ import annotations

import warnings

import pytest

from pcglasso import ConvergenceWarning, PCGLasso

from conftest import fit_cov


def test_warns_when_max_iter_reached(spd_cov, method):
    with pytest.warns(ConvergenceWarning):
        res = fit_cov(spd_cov, alpha=0.1, method=method, max_iter=1)
    assert not res.converged_


def test_estimator_warns_when_max_iter_reached(data_X):
    with pytest.warns(ConvergenceWarning):
        PCGLasso(alpha=0.1, max_iter=1).fit(data_X)


def test_no_warning_when_converged(spd_cov, method):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = fit_cov(spd_cov, alpha=0.1, method=method)
    assert res.converged_
