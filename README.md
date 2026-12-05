# pcglasso

[![Builds](https://github.com/shahrozeabbas/pcglasso/actions/workflows/builds.yaml/badge.svg)](https://github.com/shahrozeabbas/pcglasso/actions/workflows/builds.yaml)
[![PyPI](https://img.shields.io/pypi/v/pcglasso.svg)](https://pypi.org/project/pcglasso/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

**Find which variables are *directly* connected, not just correlated.**

Ice cream sales and drownings rise and fall together, but only because both
follow the weather. `pcglasso` tells direct relationships (*weather – ice
cream*) from indirect ones (*ice cream – drownings*): give it a table of
measurements and it returns a sparse network whose edges are the relationships
that remain after accounting for all other variables.

It implements the Partial Correlation Graphical LASSO (PCGLASSO) with a Rust
core and a scikit-learn-style interface.

## Install

```bash
pip install pcglasso
```

Python 3.10+; wheels for Linux, macOS and Windows.

## Quick example

```python
import numpy as np
import pandas as pd
from pcglasso import PCGLasso

rng = np.random.default_rng(0)
weather   = rng.normal(size=500)
icecream  = weather + rng.normal(size=500)
drownings = weather + rng.normal(size=500)
df = pd.DataFrame({"weather": weather, "icecream": icecream, "drownings": drownings})

model = PCGLasso(alpha=0.1).fit(df)
print(model)
```

```text
PCGLasso(alpha=0.1)
  fitted: p=3, edges=2/3 (66.7%), converged=True, n_iter=15, c=1
```

List the edges, strongest first:

```python
pc = model.partial_correlation_
names = model.feature_names_in_
i, j = np.nonzero(np.triu(model.adjacency_))     # each edge once
for a, b, w in sorted(zip(names[i], names[j], pc[i, j]), key=lambda e: -abs(e[2])):
    print(f"{a} — {b}: {w:+.2f}")
```

```text
weather — icecream: +0.60
weather — drownings: +0.56
```

Ice cream and drownings correlate at 0.52 in the raw data, yet there is no
edge between them: the weather explains it.

## Results

| Attribute | Meaning |
|---|---|
| `partial_correlation_` | Strength of each direct relationship (−1 to 1); zero means no edge. The main result. |
| `adjacency_` | The network as a True/False matrix. |
| `precision_` | Estimated inverse covariance, in the units of your data. |
| `covariance_` | Covariance implied by the model. |
| `location_` | Column means that were removed. |
| `feature_names_in_` | Column names, if you passed a DataFrame. Rows and columns of every matrix follow this order. |
| `converged_`, `n_iter_` | Solver diagnostics. |

An edge means two variables are related *given* the others. It does not say
which causes which, and an unmeasured variable can still create one.

## Choosing `alpha`

Larger `alpha` keeps fewer, stronger edges. It is on the correlation scale, so
useful values are usually 0.01–0.5. Fit a range and watch how the network
changes; `warm_start=True` starts each fit from the last one, so the sweep is
fast. On a simulated chain of 20 variables with exactly 19 true links:

```python
rng = np.random.default_rng(1)
X = rng.normal(size=(300, 20))
for k in range(1, 20):
    X[:, k] += 0.6 * X[:, k - 1]     # each variable depends on the previous one

model = PCGLasso(alpha=0.5, warm_start=True)
for alpha in [0.5, 0.3, 0.2, 0.1, 0.05, 0.02]:
    model.set_params(alpha=alpha).fit(X)
    edges = model.adjacency_.sum() // 2
    true_found = np.diagonal(model.adjacency_, offset=1).sum()
    print(f"alpha={alpha:<5} edges={edges:<4} true edges found={true_found}/19")
```

```text
alpha=0.5   edges=20   true edges found=19/19
alpha=0.3   edges=25   true edges found=19/19
alpha=0.2   edges=32   true edges found=19/19
alpha=0.1   edges=60   true edges found=19/19
alpha=0.05  edges=103  true edges found=19/19
alpha=0.02  edges=140  true edges found=19/19
```

Every value finds all 19 real links; smaller values add false ones (1 at 0.5,
121 at 0.02). With real data, choose using domain knowledge, edge stability
across resamples, or held-out fit. A larger `alpha` may miss weak links but adds
far fewer false ones, which is usually the better trade for a network you want
to interpret.

## More ways to fit

**From a covariance matrix** instead of raw data:

```python
model = PCGLasso(alpha=0.1, covariance="precomputed").fit(S)
```

**Many column groups at once.** `map` fits each group separately, in parallel,
and returns one fitted model per group. Groups can overlap and be given by name
or position; a dict in gives a dict out.

```python
fits = PCGLasso(alpha=0.1).map(expression, {     # expression: samples × genes
    "p53":   ["TP53", "MDM2", "CDKN1A", "BAX"],
    "cycle": ["CCND1", "CDK4", "RB1"],
}, n_jobs=-1)

fits["p53"].partial_correlation_
```

**Many separate fits** (bootstrap resamples, other datasets): use a thread
pool, with a fresh model per task. Fits run outside Python's global interpreter
lock, so threads run in parallel.

```python
from concurrent.futures import ThreadPoolExecutor

params = PCGLasso(alpha=0.1).get_params()
with ThreadPoolExecutor() as pool:
    fits = list(pool.map(lambda X: PCGLasso(**params).fit(X), datasets))
```

## Parameters

| Parameter | Default | |
|---|---|---|
| `alpha` | required | Sparsity penalty (see above). |
| `method` | `"dual"` | Solver; both target the same estimate (see *Performance*). |
| `covariance` | `None` | `"precomputed"` to fit a covariance matrix instead of data. |
| `warm_start` | `False` | Start each `fit` from the previous solution. |
| `assume_centered` | `False` | Data is already centred; skip removing means. |
| `max_iter` | `1000` | Iteration limit; a `pcglasso.ConvergenceWarning` is raised if reached. |
| `tol` | `1e-4` | Convergence tolerance. |
| `c` | `None` | Technical diagonal parameter; leave as `None`. |

## Performance

- `method="dual"` is usually 2–5× faster for sparse networks. For dense ones
  (over about half of all possible edges, i.e. very small `alpha`),
  `method="primal"` can be up to 4× faster.
- The fit is pure Rust with no BLAS/LAPACK, so it behaves the same however
  NumPy was built. If your own code inside a thread pool does heavy NumPy
  linear algebra, limit NumPy to one thread (e.g. `OMP_NUM_THREADS=1` or
  `threadpoolctl`) to avoid oversubscribing the CPU.
- Results match the reference R implementation, apart from a few edges in
  large, very dense fits, and are usually several times faster to compute.

## How it works

In a multivariate Gaussian model, two variables are directly connected exactly
when their *partial correlation* (their correlation after removing the effect
of all other variables) is non-zero. PCGLASSO estimates partial correlations
with a penalty that pushes weak ones to zero, leaving a sparse network.

The better-known graphical LASSO penalises the inverse covariance instead,
whose entries depend on each variable's units, so rescaling a variable can
change its network. Partial correlations have no units, so PCGLASSO's network
does not depend on scaling, which also helps it find "hub" variables. The
solvers are the coordinate-descent algorithms of Bogdan et al. (2026).

## Citing

Please cite the software (GitHub's *Cite this repository* button uses
[`CITATION.cff`](CITATION.cff)) and the method papers:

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

## License

GPL-3.0-or-later.
