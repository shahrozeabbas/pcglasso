"""sklearn-style estimator for the Partial Correlation Graphical LASSO."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Mapping

import numpy as np

from . import _core
from ._base import (
    C_TOO_LARGE,
    ConvergenceWarning,
    check_params,
    pack_groups,
    resolve_group,
    resolve_n_threads,
    summary,
)

_PARAM_NAMES = (
    "alpha",
    "c",
    "method",
    "max_iter",
    "tol",
    "warm_start",
    "covariance",
    "assume_centered",
)


class PCGLasso:
    """Partial Correlation Graphical LASSO.

    Estimates a sparse Gaussian precision matrix by penalising the *partial
    correlations* (rather than the raw precision entries as in the graphical
    LASSO), which makes the estimator scale invariant.

    Parameters
    ----------
    alpha : float
        L1 penalty on the off-diagonal partial correlations (``rho`` in the R
        package, ``lambda`` in Bogdan et al.).
    c : float, optional
        Diagonal parameter. ``None`` selects a data-dependent default
        (``1`` if the correlation matrix is positive definite, otherwise
        ``0.9 * (1 - k/p)`` for a rank-``(p - k)`` matrix).
    method : {"dual", "primal"}, default "dual"
        Coordinate-descent variant; both target the same estimate.
        ``"dual"`` (``pcglassoFast_Dual``) adapts the GLASSO dual and is
        usually the faster; ``"primal"`` (``pcglassoFast``) updates the partial
        correlations directly with the closed-form Theorem-5 kernel. If the
        fitted graph is dense (roughly over half of all possible edges, which
        usually means a very small ``alpha``), ``"primal"`` is often faster,
        up to about 4x.
    max_iter : int, default 1000
        Maximum number of outer (biconvex) iterations. A
        :class:`ConvergenceWarning` is issued if it is reached.
    tol : float, default 1e-4
        Outer convergence tolerance.
    warm_start : bool, default False
        When ``True``, :meth:`fit` starts from the previous fit's solution (if
        the feature count matches). Useful for a sequence of similar problems,
        e.g. a path of ``alpha`` values or bootstrap resamples.
    covariance : {None, "precomputed"}, default None
        ``None``: ``X`` passed to :meth:`fit` / :meth:`map` is data of shape
        (n_samples, n_features). ``"precomputed"``: ``X`` is a covariance (or
        correlation) matrix of shape (n_features, n_features).
    assume_centered : bool, default False
        If ``True``, data is assumed already centred and the covariance is
        computed about the origin; otherwise the column means are removed.
        Ignored when ``covariance="precomputed"``.

    Attributes
    ----------
    precision_ : ndarray of shape (p, p)
        Estimated precision matrix.
    partial_correlation_ : ndarray of shape (p, p)
        Partial correlations (unit diagonal); off-diagonal zeros encode
        conditional independence.
    adjacency_ : ndarray of shape (p, p), dtype bool
        Conditional-dependence graph (off-diagonal nonzeros, zero diagonal).
    covariance_ : ndarray of shape (p, p)
        Model-implied covariance (inverse of ``precision_``).
    location_ : ndarray of shape (p,)
        Estimated mean (zeros if ``assume_centered``). Not set when
        ``covariance="precomputed"``.
    objective_ : float
        Final penalised objective on the correlation scale (the scale the
        solver works on): comparable across fits of the same data, not to an
        objective computed on the original covariance.
    n_iter_ : int
        Number of outer iterations run.
    converged_ : bool
        Whether the tolerance was met before ``max_iter``.
    c_ : float
        The resolved diagonal parameter.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray
        Feature names, if ``X`` had a ``columns`` attribute (e.g. a pandas or
        polars DataFrame).
    """

    def __init__(
        self,
        alpha,
        c=None,
        *,
        method="dual",
        max_iter=1000,
        tol=1e-4,
        warm_start=False,
        covariance=None,
        assume_centered=False,
    ):
        self.alpha = alpha
        self.c = c
        self.method = method
        self.max_iter = max_iter
        self.tol = tol
        self.warm_start = warm_start
        self.covariance = covariance
        self.assume_centered = assume_centered

    # -- sklearn-compatible parameter access ------------------------------
    def get_params(self, deep=True):
        return {name: getattr(self, name) for name in _PARAM_NAMES}

    def set_params(self, **params):
        for key, value in params.items():
            if key not in _PARAM_NAMES:
                raise ValueError(f"Invalid parameter {key!r} for PCGLasso")
            setattr(self, key, value)
        return self

    # -- display ----------------------------------------------------------
    def __repr__(self):
        """Constructor call showing only non-default parameters, wrapped like
        sklearn's: ``PCGLasso(alpha=0.1, method='primal')``."""
        defaults = inspect.signature(type(self).__init__).parameters
        parts = []
        for name in _PARAM_NAMES:
            value = getattr(self, name)
            default = defaults[name].default
            if default is inspect.Parameter.empty or value != default:
                parts.append(f"{name}={value!r}")
        head = f"{type(self).__name__}("
        one_line = head + ", ".join(parts) + ")"
        if len(one_line) <= 79:
            return one_line
        return head + (",\n" + " " * len(head)).join(parts) + ")"

    def __str__(self):
        """The constructor call, plus a fit summary once fitted."""
        if not hasattr(self, "precision_"):
            return repr(self)
        return f"{self!r}\n  fitted: {summary(self)}"

    # -- input handling ---------------------------------------------------
    def _solver_args(self):
        """Validated solver arguments shared by ``fit`` and ``map``, in the
        order both Rust entry points take them, plus ``precomputed``."""
        alpha, c_opt = check_params(self.alpha, self.c, self.method)
        if self.covariance not in (None, "precomputed"):
            raise ValueError("covariance must be None or 'precomputed'")
        precomputed = self.covariance == "precomputed"
        args = (
            alpha,
            c_opt,
            self.method,
            int(self.max_iter),
            float(self.tol),
            precomputed,
            bool(self.assume_centered),
        )
        return args, precomputed

    @staticmethod
    def _as_input(X, precomputed):
        """``X`` as a contiguous float array, plus its column names if any."""
        names = getattr(X, "columns", None)
        arr = np.ascontiguousarray(X, dtype=np.float64)
        if precomputed:
            if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
                raise ValueError(
                    "with covariance='precomputed', X must be a square "
                    "(n_features, n_features) covariance matrix"
                )
        else:
            if arr.ndim != 2:
                raise ValueError("X must be a 2D array of shape (n_samples, n_features)")
            if arr.shape[0] < 2:
                raise ValueError("Need at least 2 samples to estimate a covariance")
            if not np.all(np.isfinite(arr)):
                raise ValueError("X must contain only finite values")
        return arr, (None if names is None else np.asarray(names, dtype=object))

    def _store(self, raw, names):
        """Set the fitted attributes from a Rust fit dict (which has
        ``location_`` only for data input); return its ``c_too_large`` flag."""
        c_too_large = raw.pop("c_too_large")
        # Warm-start state (the diagonal d), present only when warm_start
        # asked for it; R comes from partial_correlation_, W is rebuilt in Rust.
        self._state = raw.pop("state_", None)
        if "location_" not in raw and hasattr(self, "location_"):
            del self.location_  # stale from an earlier data fit
        for name, value in raw.items():
            setattr(self, name, value)
        self.n_features_in_ = self.precision_.shape[0]
        if names is not None:
            self.feature_names_in_ = names
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_  # stale from an earlier fit
        return c_too_large

    def _warn(self, n_too_large, n_unconverged, n_groups=None):
        """Issue the fit warnings; ``n_groups`` (from ``map``) turns them
        into counts over groups."""
        counts = n_groups is not None
        if n_too_large:
            prefix = f"{n_too_large} group(s): " if counts else ""
            warnings.warn(prefix + C_TOO_LARGE, stacklevel=3)
        if n_unconverged:
            prefix = f"{n_unconverged} of {n_groups} groups: " if counts else ""
            warnings.warn(
                f"{prefix}PCGLASSO did not converge within max_iter={self.max_iter} "
                f"iterations (tol={self.tol}); increase max_iter or tol.",
                ConvergenceWarning,
                stacklevel=3,
            )

    # -- fitting ----------------------------------------------------------
    def fit(self, X, y=None):
        """Fit the model to ``X``: data of shape (n_samples, n_features), or a
        covariance matrix if ``covariance="precomputed"``."""
        args, precomputed = self._solver_args()
        arr, names = self._as_input(X, precomputed)

        warm = (None, None)
        state = getattr(self, "_state", None)
        if self.warm_start and state is not None and state.shape[0] == arr.shape[1]:
            # R is not stored: it is -partial_correlation_ with a unit diagonal.
            R = -self.partial_correlation_
            np.fill_diagonal(R, 1.0)
            warm = (R, state)

        # The covariance of data is formed in Rust, not with NumPy's BLAS: the
        # whole fit then runs without the GIL or any BLAS thread pool, so fits
        # in a user's thread pool scale (an OpenMP BLAS oversubscribes badly).
        raw = _core.pcglasso_fit(arr, *args, bool(self.warm_start), *warm)
        c_too_large = self._store(raw, names)
        self._warn(c_too_large, not self.converged_)
        return self

    def map(self, X, groups, n_jobs=-1):
        """Fit this model separately on each group of columns, in parallel.

        Each group is fitted exactly as ``fit`` would fit ``X`` restricted to
        those columns (or, with ``covariance="precomputed"``, the covariance
        sub-block ``X[g, g]``), with all fits running in the Rust core.

        Parameters
        ----------
        X : array_like
            Data of shape (n_samples, n_features), or a covariance matrix if
            ``covariance="precomputed"``.
        groups : sequence or mapping of column groups
            Each group is a non-empty sequence of columns, given as integer
            positions or, when ``X`` has a ``columns`` attribute, as column
            names (integers are always positions). Groups may overlap and
            differ in size. A mapping (e.g. ``{"name": [...]}``) returns a
            dict with the same keys; a sequence returns a list.
        n_jobs : int, default -1
            Parallel workers: ``-1`` uses all cores, ``-2`` all but one,
            ``1`` runs serially.

        Returns
        -------
        list or dict of PCGLasso
            One fitted copy of this model per group, with
            ``feature_names_in_`` set to the group's column names when known.
            ``warm_start`` does not apply.
        """
        args, precomputed = self._solver_args()
        arr, names = self._as_input(X, precomputed)

        keys = list(groups) if isinstance(groups, Mapping) else None
        members = [groups[k] for k in keys] if keys is not None else list(groups)
        labels = keys if keys is not None else range(len(members))
        if not members:
            return {} if keys is not None else []

        lookup = None if names is None else {name: i for i, name in enumerate(names)}
        index_sets = []
        for label, group in zip(labels, members):
            try:
                index_sets.append(resolve_group(group, lookup, arr.shape[1]))
            except ValueError as exc:
                raise ValueError(f"group {label!r}: {exc}") from None

        indptr, indices = pack_groups(index_sets)
        try:
            raw = _core.pcglasso_fit_map(
                arr, indptr, indices, *args, resolve_n_threads(n_jobs)
            )
        except ValueError as exc:
            if len(exc.args) == 2 and isinstance(exc.args[0], int):
                position, message = exc.args
                raise ValueError(f"group {labels[position]!r}: {message}") from None
            raise

        params = self.get_params()
        fits = []
        n_too_large = 0
        for cols, item in zip(index_sets, raw):
            model = type(self)(**params)
            group_names = None if names is None else names[cols]
            n_too_large += model._store(item, group_names)
            fits.append(model)

        self._warn(n_too_large, sum(not m.converged_ for m in fits), len(fits))
        return dict(zip(keys, fits)) if keys is not None else fits
