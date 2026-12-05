# pcglasso

[![Builds](https://github.com/shahrozeabbas/pcglasso/actions/workflows/builds.yaml/badge.svg)](https://github.com/shahrozeabbas/pcglasso/actions/workflows/builds.yaml)
[![PyPI](https://img.shields.io/pypi/v/pcglasso.svg)](https://pypi.org/project/pcglasso/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

**Find which variables are *directly* connected, not just correlated.**

Ice cream sales and drownings rise and fall together, but neither causes the
other: both follow the weather. `pcglasso` separates direct relationships like
*weather – ice cream* from indirect ones like *ice cream – drownings*. Give it a
table of measurements and it returns a sparse network: an edge between two
variables means they are still related after accounting for all the others.

It implements the Partial Correlation Graphical LASSO (PCGLASSO) with a fast
Rust core and a small, scikit-learn-style Python interface.

## Install

```bash
pip install pcglasso
```

Requires Python 3.10 or newer. Pre-built wheels are available for Linux, macOS
and Windows.

## A quick example

```python
import numpy as np
import pandas as pd
from pcglasso import PCGLasso

rng = np.random.default_rng(0)
weather   = rng.normal(size=500)
icecream  = weather + rng.normal(size=500)   # driven by the weather
drownings = weather + rng.normal(size=500)   # also driven by the weather
df = pd.DataFrame({"weather": weather, "icecream": icecream, "drownings": drownings})

model = PCGLasso(alpha=0.1).fit(df)
print(model)
```

```text
PCGLasso(alpha=0.1)
  fitted: p=3, edges=2/3 (66.7%), converged=True, n_iter=15, c=1
```

List the connections, strongest first:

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

Ice cream and drownings are clearly correlated in the raw data (their
correlation is 0.52), but PCGLASSO finds no direct edge between them:
once the weather is taken into account, there is nothing left to explain. The
two weather edges remain. (In this simulation the true strength of each is about
0.58, and the estimates land close to it.)

## Reading the results

A fitted model has these attributes. The matrices are NumPy arrays whose rows
and columns follow the columns of your data (`feature_names_in_` when you pass
a DataFrame).

| Attribute | What it is |
|---|---|
| `partial_correlation_` | Strength of each **direct** relationship, from −1 to 1, with 1 on the diagonal. Zero means no edge. This is the main result. |
| `adjacency_` | The network as a True/False matrix: True where there is an edge. |
| `precision_` | The estimated inverse covariance matrix, in the units of your data. |
| `covariance_` | The covariance implied by the model (the inverse of `precision_`). |
| `location_` | The column means that were removed. |
| `feature_names_in_` | Column names, when the input was a DataFrame. |
| `converged_`, `n_iter_` | Whether the solver reached its tolerance, and in how many iterations. |

`print(model)` shows the settings you changed and, once fitted, a one-line
summary: number of variables, number of edges, and convergence.

An edge means two variables are *conditionally* dependent: related even after
the other measured variables are accounted for. It does not by itself say which
one causes the other, and a variable you did not measure can still create an
edge.

## Choosing `alpha`

`alpha` sets how strict the model is about keeping an edge. Larger values give
fewer, stronger edges; smaller values keep more. It works on the scale of
correlations, so useful values usually lie between about 0.01 and 0.5.

There is no single correct value. A good first step is to fit a range and see
how the network changes. With `warm_start=True` each fit starts from the
previous one, which makes the sweep fast.

Here is a sweep on simulated data whose true network we know: a chain of 20
variables, each depending on the previous one, so there are exactly 19 real
links.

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

Every value finds all 19 real links, but smaller values also add links that
are not there: 1 extra at `alpha=0.5`, 121 at `alpha=0.02`. With real data you
do not know the true network, so pick a value using what you know about the
problem, by checking which edges stay stable when you refit on resampled data,
or by how well models predict held-out data. A larger `alpha` risks missing
weak real links but adds far fewer false ones; for a network you want to read
and interpret, that is often the better trade.

## Common tasks

### Use your own column names

Pass a pandas DataFrame (or another table with a `.columns` attribute that
converts to a NumPy array) and the names are kept in `feature_names_in_`, in the
same order as the rows and columns of every result matrix.

### Start from a covariance matrix

If you already have a covariance or correlation matrix instead of the raw data:

```python
model = PCGLasso(alpha=0.1, covariance="precomputed").fit(S)
```

### Fit many groups of columns at once

`map` fits the same model separately on many groups of columns, in parallel,
and returns one fitted model per group. Groups can overlap and differ in size,
and can be given by column name or position. A dict of groups gives back a dict
with the same keys. For example, with a gene-expression table `expression`
(samples × genes):

```python
fits = PCGLasso(alpha=0.1).map(expression, {
    "p53":   ["TP53", "MDM2", "CDKN1A", "BAX"],
    "cycle": ["CCND1", "CDK4", "RB1"],
}, n_jobs=-1)

fits["p53"].partial_correlation_
fits["p53"].feature_names_in_      # ['TP53', 'MDM2', 'CDKN1A', 'BAX']
```

Each group gets exactly the result `fit` would give on those columns. The model
you call `map` on is left unchanged.

### Run many fits in parallel

For other repeated fits, such as bootstrap resamples or separate datasets, use a
thread pool. The fit runs outside Python's global interpreter lock, so threads
genuinely run in parallel. Use a fresh model per task:

```python
from concurrent.futures import ThreadPoolExecutor

params = PCGLasso(alpha=0.1).get_params()
with ThreadPoolExecutor() as pool:
    fits = list(pool.map(lambda X: PCGLasso(**params).fit(X), datasets))
```

## Parameters

| Parameter | Default | What it does |
|---|---|---|
| `alpha` | required | How strict the model is about keeping edges (see above). |
| `method` | `"dual"` | Which solver to use. Both target the same estimate; see *Performance*. |
| `covariance` | `None` | Set to `"precomputed"` to pass a covariance matrix instead of data. |
| `warm_start` | `False` | Start each `fit` from the previous solution. |
| `assume_centered` | `False` | Skip removing column means (for data that is already centred). |
| `max_iter` | `1000` | Iteration limit. A `pcglasso.ConvergenceWarning` is raised if it is reached. |
| `tol` | `1e-4` | Convergence tolerance. |
| `c` | `None` | Technical diagonal parameter of PCGLASSO. Leave as `None` for the recommended data-dependent default. |

## Performance

- **Solver choice.** `method="dual"` is usually 2–5× faster for the sparse
  networks PCGLASSO is typically used for. If your fitted network is dense
  (roughly more than half of all possible edges, which usually means a very
  small `alpha`), `method="primal"` is often faster, up to about 4×.
- **No BLAS needed.** The whole fit is written in Rust and uses no BLAS or
  LAPACK library, so its speed and results do not depend on how your NumPy was
  built.
- **Threads and NumPy.** If the code you run inside a thread pool also does
  heavy NumPy linear algebra of its own, limit NumPy to one thread (for example
  with `threadpoolctl`, or `OMP_NUM_THREADS=1`). Some NumPy builds start a
  thread pool on every call, which slows everything down when many threads do
  so at once.
- **Validation.** Results are checked against the reference R implementation
  by the method's authors. The networks match, apart from a handful of edges in
  large, very dense fits (very small `alpha`), where the optimisation problem is
  hardest; `pcglasso` is usually several times faster.

## How it works

PCGLASSO models the data as multivariate Gaussian. In that model, two variables
are directly connected exactly when their *partial correlation* (their
correlation after removing the influence of all other variables) is non-zero.
PCGLASSO estimates the partial correlations while penalising them towards zero,
so weak links drop out and a sparse network remains.

The better-known graphical LASSO penalises a different quantity, the entries of
the inverse covariance matrix, which depend on each variable's units: rescaling
one variable can change the network it finds. PCGLASSO penalises partial
correlations, which have no units, so the network does not depend on how each
variable is scaled. This also helps it find "hub" variables that connect to
many others.

The solvers are the coordinate-descent algorithms of Bogdan et al. (2026),
implemented in Rust.

## Citing

If you use `pcglasso`, please cite the software (GitHub's *Cite this
repository* button uses [`CITATION.cff`](CITATION.cff)) and the method papers
below.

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

## License

GPL-3.0-or-later.
