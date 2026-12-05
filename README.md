# pcglasso

[![Builds](https://github.com/shahrozeabbas/pcglasso/actions/workflows/builds.yaml/badge.svg)](https://github.com/shahrozeabbas/pcglasso/actions/workflows/builds.yaml)
[![PyPI](https://img.shields.io/pypi/v/pcglasso.svg)](https://pypi.org/project/pcglasso/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

`pcglasso` is a Python package for finding direct relationships between
variables in noisy, high-dimensional data.

Instead of asking which variables are merely correlated, PCGLASSO estimates
which variables remain connected after accounting for all the others. The result
can be read as a sparse network: variables are nodes, and selected edges are
direct conditional relationships.

The package exposes a small Python API and runs the iterative solver in Rust for
speed.

## What you can use it for

- Build an interpretable network from tabular data.
- Separate direct relationships from indirect correlations.
- Estimate sparse Gaussian graphical models.
- Work with data where variable scales differ, because PCGLASSO is scale
  invariant.
- Fit many related column subsets in parallel.
- Fit repeated, similar problems efficiently with warm starts.

Common use cases include genomics, neuroscience, finance, survey analysis, and
other settings where many variables may be related but only some relationships
are direct.

## Install

```bash
pip install pcglasso
```

To build from source, use maturin with Python 3.10 or newer:

```bash
pip install maturin
maturin develop --release
```

## Quick start

Use `PCGLasso` like a small sklearn-style estimator:

```python
import numpy as np
from pcglasso import PCGLasso

X = np.random.default_rng(0).standard_normal((200, 20))

model = PCGLasso(alpha=0.1).fit(X)

model.partial_correlation_  # strength of direct relationships
model.adjacency_            # selected network edges
model.precision_            # estimated inverse covariance matrix

print(model)
# PCGLasso(alpha=0.1)
#   fitted: p=20, edges=…/190 (…%), converged=True, n_iter=…, c=1
```

`repr(model)` shows only the parameters you changed from their defaults, e.g.
`PCGLasso(alpha=0.1, method='primal')`; `print(model)` adds a one-line summary
of the fitted graph.

The most readable output is often `adjacency_`, a boolean matrix showing which
variables are connected after the model has removed weaker indirect effects.

If you already have a covariance or correlation matrix, pass it to `fit` with
`covariance="precomputed"`:

```python
model = PCGLasso(alpha=0.1, covariance="precomputed").fit(S)
model.precision_, model.partial_correlation_
```

## Fitting many column groups

`map` fits the same model separately on many groups of columns of one dataset,
in parallel in the Rust core. Groups can overlap and differ in size, and can be
given by column position or, for a DataFrame, by column name. A dict of groups
returns a dict of fitted models with the same keys; a list returns a list.

```python
model = PCGLasso(alpha=0.1)

fits = model.map(df, {
    "p53":   ["TP53", "MDM2", "CDKN1A", "BAX"],
    "cycle": ["CCND1", "CDK4", "RB1"],
}, n_jobs=-1)

fits["p53"]                      # a fitted PCGLasso
fits["p53"].partial_correlation_
fits["p53"].feature_names_in_    # ['TP53', 'MDM2', 'CDKN1A', 'BAX']

fits = model.map(X, [[0, 1, 2, 3], [2, 3, 4, 5]])   # positions, list in -> list out
```

Each group is fitted exactly as `fit` would fit those columns (with
`covariance="precomputed"`, the covariance sub-block). `n_jobs=-1` uses all
cores, `n_jobs=1` runs serially. The model you call `map` on is left unchanged.

For other kinds of repeated fits (bootstrap resamples, separate datasets, a grid
of `alpha` values), run `fit` in a thread pool. The whole fit, including the
covariance of the data, runs in Rust without the GIL and without NumPy's BLAS,
so threads run in parallel. Use a fresh estimator per task:

```python
from concurrent.futures import ThreadPoolExecutor

params = PCGLasso(alpha=0.1).get_params()
with ThreadPoolExecutor() as pool:
    fits = list(pool.map(lambda X_b: PCGLasso(**params).fit(X_b), resamples))
```

If your task function also does heavy NumPy linear algebra of its own (matrix
products, decompositions), limit NumPy's BLAS to one thread inside the pool,
e.g. with `threadpoolctl` or `OMP_NUM_THREADS=1`: some BLAS builds start their
own thread pool on every call, which badly oversubscribes the CPU when many
threads call it at once.

## Choosing `alpha`

`alpha` controls how sparse the network is:

- Larger `alpha` values remove more edges and produce simpler networks.
- Smaller `alpha` values keep more edges and produce denser networks.

There is no universal best value. In practice, choose `alpha` by validation,
stability analysis, domain knowledge, or by fitting a sequence of values and
inspecting how the graph changes.

## Warm starts

Set `warm_start=True` to reuse the previous solution as the next fit's starting
point. This is useful for a sequence of similar problems, such as bootstrap
resamples or a path of nearby `alpha` values.

```python
model = PCGLasso(alpha=0.1, warm_start=True)
graphs = []
for X_b in resamples:
    model.fit(X_b)
    graphs.append(model.precision_.copy())
```

## Main outputs

- `partial_correlation_`: direct relationship strengths on a common scale.
- `adjacency_`: boolean conditional-dependence graph with a zero diagonal.
- `precision_`: estimated precision matrix.
- `covariance_`: model-implied covariance matrix.
- `n_iter_` and `converged_`: basic solver diagnostics.

## Advanced options

PCGLASSO estimates a sparse Gaussian precision matrix by penalising partial
correlations rather than raw precision-matrix entries. This is what makes the
estimator scale invariant and helps with hub-structured graphs.

The package includes two coordinate-descent solvers from Bogdan et al. (2026):

- `method='dual'` (default): uses the `pcglassoFast_Dual` approach, adapted
  from the GLASSO dual. It is usually the faster of the two, as Bogdan et al.
  also report.
- `method='primal'`: uses the `pcglassoFast` approach, updating the partial
  correlations directly with a closed-form coordinate update.

Both solvers target the same estimate; the choice affects speed, not the kind
of graph you get. Hub detection comes from the PCGLASSO objective itself.

If your fitted graph is dense (roughly over half of all possible edges, which
usually means a very small `alpha`), `method='primal'` is often faster, up to
about 4x. For the sparse networks PCGLASSO is typically used for, the default
`method='dual'` is usually 2-5x faster.

Both solvers use a Rust core through PyO3 and maturin. The hot loop does not
require BLAS or LAPACK, which helps keep wheels portable.

Other parameters:

- `c`: diagonal parameter. When `None`, the package chooses a data-dependent
  default.
- `max_iter`: maximum number of outer iterations. A `pcglasso.ConvergenceWarning`
  is issued if it is reached before `tol`.
- `tol`: convergence tolerance.
- `covariance`: `"precomputed"` to pass a covariance matrix to `fit` and `map`
  instead of data.
- `assume_centered`: whether input data has already been centered.

## Status

This is an early Python implementation. The implementation follows the original
R package and the source papers; CI builds the package and runs the test suite
on Linux, macOS, and Windows.

## References

- Carter, J. S., Rossell, D. & Smith, J. Q. (2024). Partial correlation graphical
  LASSO. *Scandinavian Journal of Statistics*, 51(1), 32–63.
  https://doi.org/10.1111/sjos.12675
- Carter, J. S. & Molinari, C. (2025). Existence and optimisation of the partial
  correlation graphical lasso. arXiv:2510.25712.
- Bogdan, M., Chojecki, A., Hejný, I., Kołodziejek, B. & Wallin, J. (2026).
  Identifying network hubs with the partial correlation graphical LASSO.
  arXiv:2508.12258.
- Carter, J. S. PCGLASSO: Partial correlation graphical LASSO (R package).
  https://github.com/JackStorrorCarter/PCGLASSO
