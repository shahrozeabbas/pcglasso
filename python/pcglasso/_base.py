"""Shared plumbing: parameter checks, the result type, warnings, and the call
into the Rust core.

The whole fit (cov2cor, numerical rank and the default ``c``, the starting
point, the solve, and the results on the original variable scale) runs in the
pure-Rust core with the GIL released; this module only validates arguments and
packages what comes back.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np

from . import _core

class ConvergenceWarning(UserWarning):
    """The solver stopped at ``max_iter`` before reaching ``tol``."""


@dataclass
class PCGLassoResult:
    """Result of a single :func:`pcglasso` or :func:`pcglasso_map` fit.

    Attributes use the sklearn trailing-underscore convention. ``state_`` is the
    correlation-scale ``(R, W, d)`` warm-start triple; pass it back as ``init``
    for a subsequent, similar fit. ``objective_`` is the penalised objective on
    the correlation scale (the scale the solver works on), so it is comparable
    across fits of the same data but not to an objective computed on the
    original covariance.
    """

    precision_: np.ndarray
    partial_correlation_: np.ndarray
    adjacency_: np.ndarray
    covariance_: np.ndarray
    objective_: float
    n_iter_: int
    converged_: bool
    c_: float
    state_: tuple

    def __repr__(self):
        return f"PCGLassoResult({_summary(self)})"


def _summary(fit):
    """One-line summary of a fitted model or result: size, graph, solver."""
    p = fit.precision_.shape[0]
    edges = int(np.count_nonzero(fit.adjacency_)) // 2
    possible = p * (p - 1) // 2
    density = f" ({edges / possible:.1%})" if possible else ""
    return (
        f"p={p}, edges={edges}/{possible}{density}, "
        f"converged={fit.converged_}, n_iter={fit.n_iter_}, c={fit.c_:.4g}"
    )


def _check_params(alpha, c, method):
    """Validate the shared solver parameters; return ``(alpha, c_opt)``."""
    if alpha is None:
        raise ValueError("alpha (the L1 penalty) must be provided")
    alpha = float(alpha)
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative")
    if method not in ("primal", "dual"):
        raise ValueError("method must be 'primal' or 'dual'")
    if c is None:
        return alpha, None
    c = float(c)
    if c <= 0.0:
        raise ValueError("c must be positive")
    return alpha, c


_C_TOO_LARGE = (
    "c is too large for a rank-deficient covariance; "
    "the PCGLASSO solution may not exist."
)


def _to_result(raw):
    """Split a Rust fit dict into ``(PCGLassoResult, c_too_large)``."""
    c_too_large = raw.pop("c_too_large")
    return PCGLassoResult(**raw), c_too_large


def _resolve_n_threads(n_jobs):
    """Map sklearn-style ``n_jobs`` to a Rayon thread count (0 = default)."""
    if n_jobs == 0:
        return 0
    if hasattr(os, "sched_getaffinity"):
        n_cpus = len(os.sched_getaffinity(0))
    else:
        n_cpus = os.cpu_count() or 1
    if n_jobs < 0:
        if n_jobs == -1:
            return n_cpus
        return max(1, n_cpus + 1 + n_jobs)
    return n_jobs


def _pack_index_sets(index_sets):
    """Pack ragged column-index arrays into CSR ``(indptr, indices)``."""
    indptr = [0]
    indices = []
    for subset in index_sets:
        cols = np.asarray(subset, dtype=np.int64).ravel()
        indices.extend(cols.tolist())
        indptr.append(len(indices))
    return (
        np.asarray(indptr, dtype=np.int64),
        np.asarray(indices, dtype=np.int64),
    )


def solve_precision(
    S,
    alpha,
    c=None,
    method="dual",
    max_iter=1000,
    tol=1e-4,
    init=None,
):
    """Run PCGLASSO on a covariance matrix ``S``; return a :class:`PCGLassoResult`.

    ``init`` is ``None`` (start from the empty graph) or a ``state_`` triple
    from a previous result (warm start).
    """
    alpha, c_opt = _check_params(alpha, c, method)

    S = np.ascontiguousarray(S, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("S must be a square 2D matrix")
    p = S.shape[0]

    warm = (None, None, None)
    if init is not None:
        try:
            if isinstance(init, str):
                raise TypeError
            warm = tuple(np.ascontiguousarray(a, dtype=np.float64) for a in init)
            R0, W0, d0 = warm
        except (TypeError, ValueError):
            raise ValueError("init must be None or a state_ triple") from None
        if R0.shape != (p, p) or W0.shape != (p, p) or d0.shape != (p,):
            raise ValueError(
                f"init state shapes {R0.shape}, {W0.shape}, {d0.shape} do not "
                f"match a problem with p={p}"
            )

    raw = _core.pcglasso_fit(S, alpha, c_opt, method, int(max_iter), float(tol), *warm)
    res, c_too_large = _to_result(raw)

    # stacklevel 3: user -> pcglasso()/fit() -> solve_precision
    if c_too_large:
        warnings.warn(_C_TOO_LARGE, stacklevel=3)
    if not res.converged_:
        warnings.warn(
            f"PCGLASSO did not converge within max_iter={max_iter} iterations "
            f"(tol={tol}); increase max_iter or tol.",
            ConvergenceWarning,
            stacklevel=3,
        )
    return res
