"""Partial Correlation Graphical LASSO (PCGLASSO).

A scale-invariant sparse precision-matrix estimator, with the iterative core
implemented in Rust. Two coordinate-descent solvers are available
(``method="dual"``, the default, and ``method="primal"``).

``PCGLasso(alpha).fit(X)`` fits data; ``covariance="precomputed"`` fits a
covariance matrix instead; ``.map(X, groups)`` fits many column groups in
parallel.
"""

from ._base import ConvergenceWarning
from .estimator import PCGLasso

__all__ = ["PCGLasso", "ConvergenceWarning"]
__version__ = "0.2.0"
