"""Functional API: ``pcglasso(S, alpha, ...)`` mirroring the R package's
entry point, for callers that already have a covariance matrix, and
``pcglasso_map`` for many column subsets of one data matrix."""

from __future__ import annotations

import warnings

import numpy as np

from . import _core
from ._base import (
    _C_TOO_LARGE,
    ConvergenceWarning,
    PCGLassoResult,
    _check_init_name,
    _check_params,
    _pack_index_sets,
    _resolve_n_threads,
    _to_result,
    solve_precision,
)

__all__ = ["PCGLassoResult", "pcglasso", "pcglasso_map"]


def pcglasso(
    S,
    alpha,
    c=None,
    *,
    method="dual",
    max_iter=1000,
    tol=1e-4,
    init="identity",
):
    """Compute the PCGLASSO precision-matrix estimate from a covariance matrix.

    Parameters
    ----------
    S : (p, p) array_like
        Sample covariance (or correlation) matrix.
    alpha : float
        L1 penalty on the off-diagonal partial correlations (``rho`` in the R
        package / ``lambda`` in Bogdan et al.).
    c : float, optional
        Diagonal parameter. Defaults to ``1`` if ``S`` is positive definite,
        else ``0.9 * (1 - k/p)`` for a rank-``(p-k)`` matrix.
    method : {"dual", "primal"}, default "dual"
        Coordinate-descent variant.
    max_iter : int, default 1000
        Maximum number of outer (biconvex) iterations. A
        :class:`ConvergenceWarning` is issued if it is reached.
    tol : float, default 1e-4
        Outer convergence tolerance.
    init : {"identity", "inverse"} or tuple, default "identity"
        Starting point. ``"identity"`` starts from the empty graph;
        ``"inverse"`` from the partial correlations of the (inverse) sample
        correlation matrix, as the R package does; a ``state_`` triple from a
        previous result warm-starts from that solution (shapes must match).
        ``None`` is the same as ``"identity"``.

    Returns
    -------
    PCGLassoResult
    """
    return solve_precision(
        S,
        alpha,
        c=c,
        method=method,
        max_iter=max_iter,
        tol=tol,
        init=init,
    )


def pcglasso_map(
    X,
    index_sets,
    alpha,
    c=None,
    *,
    method="dual",
    max_iter=1000,
    tol=1e-4,
    init="identity",
    n_jobs=-1,
):
    """Run PCGLASSO on many column subsets of a data matrix in parallel.

    Each subset is fitted exactly as ``PCGLasso(...).fit(X[:, subset])`` would
    fit it, but all fits run in the Rust core without returning to Python.

    Parameters
    ----------
    X : (n_samples, n_features) array_like
        Data matrix; each subset selects feature columns.
    index_sets : sequence of array_like
        Non-empty integer column indices per sub-problem (overlap and
        varying sizes OK).
    alpha : float
        L1 penalty on off-diagonal partial correlations.
    c : float, optional
        Diagonal parameter. ``None`` selects the same data-dependent default
        as :func:`pcglasso`, per subset.
    method : {"dual", "primal"}, default "dual"
        Coordinate-descent variant.
    max_iter : int, default 1000
        Maximum number of outer iterations per subset.
    tol : float, default 1e-4
        Outer convergence tolerance.
    init : {"identity", "inverse"}, default "identity"
        Starting point for every subset (see :func:`pcglasso`).
    n_jobs : int, default -1
        Parallel worker count. ``-1`` uses all available cores,
        ``-2`` all but one, ``1`` serial.

    Returns
    -------
    list of PCGLassoResult
        One result per ``index_sets`` entry.

    Raises
    ------
    ValueError
        If a subset is empty, out of range, or contains a zero-variance
        column.
    """
    alpha, c_opt = _check_params(alpha, c, method)
    _check_init_name(init)

    x = np.ascontiguousarray(X, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("X must be a 2D array of shape (n_samples, n_features)")
    if not np.all(np.isfinite(x)):
        raise ValueError("X must contain only finite values")

    index_sets = list(index_sets)
    if len(index_sets) == 0:
        return []

    n_features = x.shape[1]
    for subset in index_sets:
        cols = np.asarray(subset, dtype=np.int64).ravel()
        if cols.size == 0:
            raise ValueError("index_sets entries must be non-empty")
        if cols.min() < 0 or cols.max() >= n_features:
            raise ValueError("index_sets entries must be valid column indices")

    indptr, indices = _pack_index_sets(index_sets)
    raw = _core.pcglasso_fit_map(
        x,
        indptr,
        indices,
        alpha,
        c_opt,
        method,
        init,
        int(max_iter),
        float(tol),
        _resolve_n_threads(n_jobs),
    )

    results = []
    n_too_large = 0
    for item in raw:
        res, c_too_large = _to_result(item)
        n_too_large += c_too_large
        results.append(res)

    n_unconverged = sum(not r.converged_ for r in results)
    if n_too_large:
        warnings.warn(f"{n_too_large} subset(s): {_C_TOO_LARGE}", stacklevel=2)
    if n_unconverged:
        warnings.warn(
            f"{n_unconverged} of {len(results)} subsets did not converge within "
            f"max_iter={max_iter} iterations (tol={tol}); increase max_iter or tol.",
            ConvergenceWarning,
            stacklevel=2,
        )
    return results
