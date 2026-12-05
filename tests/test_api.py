"""API surface: return types, shapes, dtypes, attributes, sklearn params."""

from __future__ import annotations

import numpy as np
import pytest

from pcglasso import PCGLasso, PCGLassoResult, pcglasso


def test_functional_returns_result(spd_cov, method):
    res = pcglasso(spd_cov, alpha=0.1, method=method)
    assert isinstance(res, PCGLassoResult)
    p = spd_cov.shape[0]
    assert res.precision_.shape == (p, p)
    assert res.partial_correlation_.shape == (p, p)
    assert res.adjacency_.shape == (p, p)
    assert res.covariance_.shape == (p, p)
    assert isinstance(res.objective_, float)
    assert isinstance(res.n_iter_, int)
    assert isinstance(res.converged_, bool)
    assert isinstance(res.c_, float)


def test_functional_dtypes(spd_cov):
    res = pcglasso(spd_cov, alpha=0.1)
    assert res.precision_.dtype == np.float64
    assert res.partial_correlation_.dtype == np.float64
    assert res.adjacency_.dtype == bool


def test_estimator_fit_returns_self(data_X, method):
    model = PCGLasso(alpha=0.1, method=method)
    out = model.fit(data_X)
    assert out is model


def test_estimator_attributes_present(data_X):
    model = PCGLasso(alpha=0.1).fit(data_X)
    p = data_X.shape[1]
    for attr in (
        "precision_",
        "partial_correlation_",
        "adjacency_",
        "covariance_",
        "location_",
        "objective_",
        "n_iter_",
        "converged_",
        "c_",
        "n_features_in_",
    ):
        assert hasattr(model, attr), attr
    assert model.precision_.shape == (p, p)
    assert model.location_.shape == (p,)
    assert model.n_features_in_ == p


def test_get_set_params_roundtrip():
    model = PCGLasso(alpha=0.1)
    params = model.get_params()
    assert set(params) == {
        "alpha",
        "c",
        "method",
        "max_iter",
        "tol",
        "warm_start",
        "assume_centered",
    }
    model.set_params(alpha=0.2, method="dual")
    assert model.alpha == 0.2
    assert model.method == "dual"


def test_set_params_rejects_unknown():
    model = PCGLasso(alpha=0.1)
    with pytest.raises(ValueError):
        model.set_params(not_a_param=1)


def test_feature_names_from_dataframe():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    cols = [f"f{i}" for i in range(6)]
    df = pd.DataFrame(rng.standard_normal((80, 6)), columns=cols)
    model = PCGLasso(alpha=0.1).fit(df)
    assert list(model.feature_names_in_) == cols


class _Frame:
    """Minimal DataFrame stand-in: ``columns`` plus array conversion."""

    def __init__(self, data, columns):
        self._data = data
        self.columns = columns

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._data, dtype=dtype)


def test_feature_names_cleared_on_array_refit():
    data = np.random.default_rng(0).standard_normal((80, 4))
    model = PCGLasso(alpha=0.1).fit(_Frame(data, list("abcd")))
    assert list(model.feature_names_in_) == list("abcd")
    model.fit(data)
    assert not hasattr(model, "feature_names_in_")


def test_repr_shows_only_non_defaults():
    assert repr(PCGLasso(alpha=0.1)) == "PCGLasso(alpha=0.1)"
    assert repr(PCGLasso(alpha=0.1, method="primal", tol=1e-6)) == (
        "PCGLasso(alpha=0.1, method='primal', tol=1e-06)"
    )


def test_repr_wraps_long_parameter_lists():
    model = PCGLasso(
        alpha=0.123456789, c=0.5, method="primal", max_iter=50000, tol=1e-7,
        warm_start=True, assume_centered=True,
    )
    lines = repr(model).splitlines()
    assert len(lines) > 1
    assert all(len(line) <= 79 for line in lines)
    assert lines[1].startswith(" " * len("PCGLasso("))


def test_str_adds_fit_summary(data_X):
    model = PCGLasso(alpha=0.1)
    assert str(model) == repr(model)
    model.fit(data_X)
    first, second = str(model).splitlines()
    assert first == "PCGLasso(alpha=0.1)"
    assert second.startswith("  fitted: p=10, edges=")
    assert "converged=True" in second


def test_result_repr_is_a_summary(spd_cov):
    text = repr(pcglasso(spd_cov, alpha=0.1))
    assert text.startswith("PCGLassoResult(p=12, edges=")
    assert "\n" not in text and "array" not in text
