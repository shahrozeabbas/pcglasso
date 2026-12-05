"""Tests for PCGLasso.map: parity with fit, groups by name or position, dict
in/out, precomputed covariance, thread invariance, edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from pcglasso import PCGLasso

from conftest import Frame, fit_cov


def _make_data(n_samples: int, n_features: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_samples, n_features))


def _random_groups(n_features: int, n_groups: int, p_min: int, p_max: int, seed: int):
    rng = np.random.default_rng(seed)
    groups = []
    for _ in range(n_groups):
        p = int(rng.integers(p_min, p_max + 1))
        groups.append(np.sort(rng.choice(n_features, size=p, replace=False)))
    return groups


def test_map_matches_fit(method):
    """Each group's fit equals fit() on those columns, attribute for attribute."""
    X = _make_data(80, 20, seed=11)
    groups = _random_groups(20, n_groups=12, p_min=4, p_max=10, seed=22)
    model = PCGLasso(alpha=0.12, method=method, max_iter=2000, tol=1e-5)

    fits = model.map(X, groups, n_jobs=1)

    assert isinstance(fits, list) and len(fits) == len(groups)
    for cols, fitted in zip(groups, fits):
        ref = PCGLasso(alpha=0.12, method=method, max_iter=2000, tol=1e-5).fit(X[:, cols])
        assert isinstance(fitted, PCGLasso)
        assert fitted.get_params() == model.get_params()
        assert np.allclose(fitted.partial_correlation_, ref.partial_correlation_, atol=1e-4)
        assert np.allclose(fitted.precision_, ref.precision_, atol=1e-4)
        assert np.allclose(fitted.covariance_, ref.covariance_, atol=1e-4)
        assert np.allclose(fitted.location_, ref.location_)
        assert np.array_equal(fitted.adjacency_, ref.adjacency_)
        assert fitted.converged_ == ref.converged_
        assert fitted.n_features_in_ == len(cols)


def test_map_leaves_model_unfitted():
    model = PCGLasso(alpha=0.1)
    model.map(_make_data(40, 6, seed=1), [[0, 1, 2]], n_jobs=1)
    assert not hasattr(model, "precision_")


def test_map_dict_and_names():
    """A dict of named groups returns a dict; names resolve via X.columns."""
    data = _make_data(60, 5, seed=2)
    frame = Frame(data, ["a", "b", "c", "d", "e"])
    fits = PCGLasso(alpha=0.1).map(frame, {"first": ["a", "b", "c"], "last": ["c", "e"]})
    assert list(fits) == ["first", "last"]
    assert list(fits["first"].feature_names_in_) == ["a", "b", "c"]
    assert list(fits["last"].feature_names_in_) == ["c", "e"]
    ref = PCGLasso(alpha=0.1).fit(data[:, [2, 4]])
    assert np.allclose(fits["last"].precision_, ref.precision_, atol=1e-10)


def test_map_positions_with_names():
    """Integers are positions even when X has column names."""
    data = _make_data(60, 4, seed=3)
    fits = PCGLasso(alpha=0.1).map(Frame(data, ["w", "x", "y", "z"]), [[1, 3]])
    assert list(fits[0].feature_names_in_) == ["x", "z"]


def test_map_precomputed_uses_sub_blocks(spd_cov, method):
    """With covariance='precomputed', each group fits S[g, g]."""
    groups = [[0, 1, 2, 3], [2, 5, 7, 9, 11]]
    model = PCGLasso(alpha=0.1, method=method, covariance="precomputed")
    fits = model.map(spd_cov, groups, n_jobs=1)
    for cols, fitted in zip(groups, fits):
        ref = fit_cov(spd_cov[np.ix_(cols, cols)], alpha=0.1, method=method)
        assert np.allclose(fitted.precision_, ref.precision_, atol=1e-10)
        assert not hasattr(fitted, "location_")


def test_map_assume_centered(method):
    X = _make_data(50, 8, seed=4) + 3.0
    model = PCGLasso(alpha=0.1, method=method, assume_centered=True)
    fitted = model.map(X, [[0, 2, 4, 6]], n_jobs=1)[0]
    ref = PCGLasso(alpha=0.1, method=method, assume_centered=True).fit(X[:, [0, 2, 4, 6]])
    assert np.allclose(fitted.precision_, ref.precision_, atol=1e-10)
    assert np.all(fitted.location_ == 0.0)


def test_map_thread_invariance():
    X = _make_data(60, 16, seed=3)
    groups = _random_groups(16, n_groups=20, p_min=3, p_max=8, seed=4)
    model = PCGLasso(alpha=0.1, tol=1e-5)

    one = model.map(X, groups, n_jobs=1)
    four = model.map(X, groups, n_jobs=4)

    for a, b in zip(one, four):
        assert np.array_equal(a.precision_, b.precision_)
        assert a.objective_ == b.objective_
        assert a.n_iter_ == b.n_iter_


def test_map_singleton_group():
    """A one-variable group is solved exactly: precision = c / var."""
    X = _make_data(50, 5, seed=5)
    var = X[:, 2].var()
    fitted = PCGLasso(alpha=0.1).map(X, [[2]], n_jobs=1)[0]
    assert fitted.precision_.shape == (1, 1)
    assert fitted.converged_
    assert np.isclose(fitted.precision_[0, 0], 1.0 / var)
    half = PCGLasso(alpha=0.1, c=0.5).map(X, [[2]], n_jobs=1)[0]
    assert half.c_ == 0.5
    assert np.isclose(half.precision_[0, 0], 0.5 / var)


def test_map_zero_variance_column_raises():
    X = _make_data(40, 4, seed=6)
    X[:, 1] = 3.0
    with pytest.raises(ValueError, match=r"group 'bad'.*column 1"):
        PCGLasso(alpha=0.1).map(X, {"ok": [0, 2], "bad": [0, 1, 2]}, n_jobs=1)


def test_map_rank_deficient_group():
    """n_samples < p: centred rank n-1 = 7, so k = 3 and c = 0.9 * 0.7."""
    X = _make_data(8, 12, seed=7)
    fitted = PCGLasso(alpha=0.15).map(X, [np.arange(10)], n_jobs=1)[0]
    assert np.isclose(fitted.c_, 0.9 * (1 - 3 / 10))
    assert fitted.precision_.shape == (10, 10)
    assert np.all(np.isfinite(fitted.precision_))


def test_map_collinear_group_matches_fit():
    """map and fit use the same rank rule, including collinear columns."""
    X = _make_data(60, 6, seed=12)
    X[:, 5] = X[:, 0] + X[:, 1]  # exact collinearity with n > p
    model = PCGLasso(alpha=0.15, max_iter=5000)
    fitted = model.map(X, [np.arange(6)], n_jobs=1)[0]
    ref = PCGLasso(alpha=0.15, max_iter=5000).fit(X)
    assert np.isclose(fitted.c_, 0.9 * (1 - 1 / 6))
    assert fitted.c_ == ref.c_
    assert np.allclose(fitted.precision_, ref.precision_, atol=1e-8)


def test_map_empty_groups():
    X = _make_data(20, 5, seed=8)
    assert PCGLasso(alpha=0.1).map(X, []) == []
    assert PCGLasso(alpha=0.1).map(X, {}) == {}


@pytest.mark.parametrize(
    "groups, message",
    [
        ([[0, 99]], "out of range"),
        ([[0, 1], []], "non-empty"),
        ([[0, "nope"]], "unknown column"),
        (["ab"], "sequence of columns"),
    ],
)
def test_map_invalid_groups_raise(groups, message):
    X = _make_data(20, 5, seed=9)
    with pytest.raises(ValueError, match=message):
        PCGLasso(alpha=0.1).map(X, groups)


def test_map_is_bit_identical_to_fit(method):
    """fit and map share the Rust covariance path, so results match exactly."""
    X = _make_data(70, 12, seed=13)
    cols = [1, 4, 5, 8, 11]
    fitted = PCGLasso(alpha=0.1, method=method).map(X, [cols], n_jobs=1)[0]
    ref = PCGLasso(alpha=0.1, method=method).fit(X[:, cols])
    assert np.array_equal(fitted.precision_, ref.precision_)
    assert fitted.objective_ == ref.objective_


def test_parallel_covariance_path_is_exact_and_thread_invariant():
    """n * p * p above the parallel threshold: the blocked Rust Gram product
    matches NumPy's covariance and gives identical fits for any thread count."""
    X = _make_data(1200, 70, seed=14)
    cols = list(range(70))
    one = PCGLasso(alpha=0.3).map(X, [cols], n_jobs=1)[0]
    four = PCGLasso(alpha=0.3).map(X, [cols], n_jobs=4)[0]
    assert np.array_equal(one.precision_, four.precision_)
    centred = X - X.mean(axis=0)
    ref = fit_cov(centred.T @ centred / X.shape[0], alpha=0.3)
    assert np.allclose(one.precision_, ref.precision_, atol=1e-8)
    assert np.array_equal(one.adjacency_, ref.adjacency_)
