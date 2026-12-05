//! PyO3 bindings for the PCGLASSO Rust core.
//!
//! Exposes two entry points that run the whole fit (cov2cor, rank and default
//! `c`, solve, results on the original scale) with the GIL released:
//! ``pcglasso_fit`` for one covariance matrix and ``pcglasso_fit_map`` for
//! parallel fits on column groups of a data matrix or covariance. Each fit is
//! returned as a dict keyed by the fitted ``PCGLasso`` attribute names, plus
//! optionally ``state_`` (the warm-start ``(W, d)``) and ``c_too_large``. Targets pyo3 / rust-numpy 0.22.

use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;

mod common;
mod d_update;
mod fit;
mod map;
mod r_dual;
mod r_primal;
mod solver;

use fit::{validate_covariance, Fit};
use map::{fit_group, Source};
use solver::Method;

fn parse_method(method: &str) -> PyResult<Method> {
    match method {
        "primal" => Ok(Method::Primal),
        "dual" => Ok(Method::Dual),
        other => Err(PyValueError::new_err(format!(
            "method must be 'primal' or 'dual', got {other:?}"
        ))),
    }
}

fn fit_to_dict(py: Python<'_>, f: Fit, keep_state: bool) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new_bound(py);
    out.set_item("precision_", f.precision.into_pyarray_bound(py))?;
    out.set_item("partial_correlation_", f.partial_correlation.into_pyarray_bound(py))?;
    out.set_item("adjacency_", f.adjacency.into_pyarray_bound(py))?;
    out.set_item("covariance_", f.covariance.into_pyarray_bound(py))?;
    out.set_item("objective_", f.objective)?;
    out.set_item("n_iter_", f.n_iter)?;
    out.set_item("converged_", f.converged)?;
    out.set_item("c_", f.c)?;
    // Warm-start state (W, d), only when asked for: R is recoverable from
    // partial_correlation_, so it is never returned twice.
    if keep_state {
        out.set_item(
            "state_",
            (f.w.into_pyarray_bound(py), f.d.into_pyarray_bound(py)),
        )?;
    }
    out.set_item("c_too_large", f.c_too_large)?;
    if let Some(location) = f.location {
        out.set_item("location_", location.into_pyarray_bound(py))?;
    }
    Ok(out)
}

/// Fit PCGLASSO to ``x``: a data matrix (n_samples x n_features), whose MLE
/// covariance is formed here in Rust (no BLAS, GIL released), or a covariance
/// matrix when ``precomputed`` (validated here).
///
/// ``c_opt=None`` selects the default diagonal parameter; ``warm_*`` is an
/// optional correlation-scale ``(R, W, d)`` warm start (all-or-nothing);
/// otherwise the fit starts from the empty graph. Raises ``ValueError`` for
/// invalid input.
#[pyfunction]
#[pyo3(signature = (x, alpha, c_opt, method, max_iter, tol, precomputed, assume_centered, keep_state, warm_r=None, warm_w=None, warm_d=None))]
#[allow(clippy::too_many_arguments)]
fn pcglasso_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    alpha: f64,
    c_opt: Option<f64>,
    method: &str,
    max_iter: usize,
    tol: f64,
    precomputed: bool,
    assume_centered: bool,
    keep_state: bool,
    warm_r: Option<PyReadonlyArray2<'py, f64>>,
    warm_w: Option<PyReadonlyArray2<'py, f64>>,
    warm_d: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let m = parse_method(method)?;
    let warm = match (warm_r, warm_w, warm_d) {
        (Some(r), Some(w), Some(d)) => Some((
            r.as_array().to_owned(),
            w.as_array().to_owned(),
            d.as_array().to_owned(),
        )),
        _ => None,
    };
    let x_view = x.as_array();

    let fit = py
        .allow_threads(|| {
            let source = if precomputed {
                validate_covariance(&x_view)?;
                Source::Covariance(x_view)
            } else {
                Source::Data {
                    x: x_view,
                    assume_centered,
                }
            };
            let all: Vec<i64> = (0..x_view.ncols() as i64).collect();
            fit_group(&source, &all, alpha, c_opt, m, max_iter, tol, warm)
        })
        .map_err(PyValueError::new_err)?;
    fit_to_dict(py, fit, keep_state)
}

/// Parallel PCGLASSO over column groups of ``x``: a data matrix
/// (n_samples x n_features), or a covariance when ``precomputed`` (validated
/// here once, then each group uses its sub-block). ``indptr``/``indices`` pack
/// the groups in CSR form; ``n_threads=0`` uses the Rayon default. Returns one
/// dict per group, or raises ``ValueError((group_position, message))`` for the
/// first group that cannot be fitted.
#[pyfunction]
#[pyo3(signature = (x, indptr, indices, alpha, c_opt, method, max_iter, tol, precomputed, assume_centered, n_threads=0))]
#[allow(clippy::too_many_arguments)]
fn pcglasso_fit_map<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    alpha: f64,
    c_opt: Option<f64>,
    method: &str,
    max_iter: usize,
    tol: f64,
    precomputed: bool,
    assume_centered: bool,
    n_threads: usize,
) -> PyResult<Bound<'py, PyList>> {
    let m = parse_method(method)?;
    let x_view = x.as_array();
    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;
    let n_groups = indptr_slice.len().saturating_sub(1);

    let source = if precomputed {
        validate_covariance(&x_view).map_err(PyValueError::new_err)?;
        Source::Covariance(x_view)
    } else {
        Source::Data {
            x: x_view,
            assume_centered,
        }
    };

    let pool = ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let fits = py
        .allow_threads(|| {
            pool.install(|| {
                (0..n_groups)
                    .into_par_iter()
                    .map(|t| {
                        let lo = indptr_slice[t] as usize;
                        let hi = indptr_slice[t + 1] as usize;
                        let cols = &indices_slice[lo..hi];
                        fit_group(&source, cols, alpha, c_opt, m, max_iter, tol, None)
                            .map_err(|e| (t, e))
                    })
                    .collect::<Result<Vec<_>, (usize, String)>>()
            })
        })
        .map_err(PyValueError::new_err)?;

    let out = PyList::empty_bound(py);
    for f in fits {
        out.append(fit_to_dict(py, f, false)?)?;
    }
    Ok(out)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pcglasso_fit, m)?)?;
    m.add_function(wrap_pyfunction!(pcglasso_fit_map, m)?)?;
    Ok(())
}
