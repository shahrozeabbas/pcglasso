"""Partial Correlation Graphical LASSO (PCGLASSO).

A scale-invariant sparse precision-matrix estimator, with the iterative core
implemented in Rust. Two coordinate-descent solvers are available
(``method="dual"``, the default, and ``method="primal"``).
"""

from ._base import ConvergenceWarning
from ._functional import PCGLassoResult, pcglasso, pcglasso_map
from .estimator import PCGLasso

__all__ = [
    "PCGLasso",
    "pcglasso",
    "pcglasso_map",
    "PCGLassoResult",
    "ConvergenceWarning",
]
__version__ = "0.2.0"
