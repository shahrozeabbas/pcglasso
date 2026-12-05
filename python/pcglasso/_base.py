"""Shared helpers for the estimator: parameter checks, warnings, column-group
resolution and packing, and the one-line fit summary.

The whole fit (cov2cor, numerical rank and the default ``c``, the solve, and
the results on the original variable scale) runs in the pure-Rust core with the
GIL released; Python only validates arguments and packages what comes back.
"""

from __future__ import annotations

import os

import numpy as np


class ConvergenceWarning(UserWarning):
    """The solver stopped at ``max_iter`` before reaching ``tol``."""


C_TOO_LARGE = (
    "c is too large for a rank-deficient covariance; "
    "the PCGLASSO solution may not exist."
)


def check_params(alpha, c, method):
    """Validate the solver parameters; return ``(alpha, c_opt)``."""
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


def resolve_group(group, lookup, n_features):
    """Column positions for one group. Integers are positions (like ``iloc``);
    anything else is looked up by column name in ``lookup``."""
    if isinstance(group, (str, bytes)) or not hasattr(group, "__iter__"):
        raise ValueError("each group must be a sequence of columns")
    cols = []
    for item in group:
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            pos = int(item)
            if not 0 <= pos < n_features:
                raise ValueError(f"column position {pos} is out of range")
        elif lookup is not None and item in lookup:
            pos = lookup[item]
        else:
            raise ValueError(f"unknown column {item!r}")
        cols.append(pos)
    if not cols:
        raise ValueError("groups must be non-empty")
    return np.asarray(cols, dtype=np.int64)


def pack_groups(index_sets):
    """Pack ragged column-position arrays into CSR ``(indptr, indices)``."""
    indptr = np.zeros(len(index_sets) + 1, dtype=np.int64)
    np.cumsum([len(cols) for cols in index_sets], out=indptr[1:])
    return indptr, np.concatenate(index_sets).astype(np.int64, copy=False)


def resolve_n_threads(n_jobs):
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


def summary(model):
    """One-line summary of a fitted model: size, graph, solver."""
    p = model.precision_.shape[0]
    edges = int(np.count_nonzero(model.adjacency_)) // 2
    possible = p * (p - 1) // 2
    density = f" ({edges / possible:.1%})" if possible else ""
    return (
        f"p={p}, edges={edges}/{possible}{density}, "
        f"converged={model.converged_}, n_iter={model.n_iter_}, c={model.c_:.4g}"
    )
