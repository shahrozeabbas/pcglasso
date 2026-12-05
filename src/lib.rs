//! PyO3 bindings for the PCGLASSO Rust core.
//!
//! Exposes two entry points that run the whole fit (cov2cor, rank and default
//! `c`, starting point, solve, results on the original scale) with the GIL
//! released: ``pcglasso_fit`` for one covariance matrix and
//! ``pcglasso_fit_map`` for parallel fits on column subsets of a data matrix.
//! Each fit is returned as a dict keyed by the ``PCGLassoResult`` field names
//! plus ``c_too_large``. Targets pyo3 / rust-numpy 0.22.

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

use fit::{fit_covariance, validate_covariance, Fit, Init};
use map::fit_subset;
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

/// `true` for the ``"inverse"`` start, `false` for ``"identity"``.
fn parse_init(init: &str) -> PyResult<bool> {
    match init {
        "identity" => Ok(false),
        "inverse" => Ok(true),
        other => Err(PyValueError::new_err(format!(
            "init must be 'identity' or 'inverse', got {other:?}"
        ))),
    }
}

fn fit_to_dict(py: Python<'_>, f: Fit) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new_bound(py);
    out.set_item("precision_", f.precision.into_pyarray_bound(py))?;
    out.set_item("partial_correlation_", f.partial_correlation.into_pyarray_bound(py))?;
    out.set_item("adjacency_", f.adjacency.into_pyarray_bound(py))?;
    out.set_item("covariance_", f.covariance.into_pyarray_bound(py))?;
    out.set_item("objective_", f.objective)?;
    out.set_item("n_iter_", f.n_iter)?;
    out.set_item("converged_", f.converged)?;
    out.set_item("c_", f.c)?;
    out.set_item(
        "state_",
        (
            f.r.into_pyarray_bound(py),
            f.w.into_pyarray_bound(py),
            f.d.into_pyarray_bound(py),
        ),
    )?;
    out.set_item("c_too_large", f.c_too_large)?;
    Ok(out)
}

/// Fit PCGLASSO to a square covariance matrix ``s``.
///
/// ``c_opt=None`` selects the default diagonal parameter; ``warm_*`` is an
/// optional correlation-scale ``(R, W, d)`` state (all-or-nothing) that
/// overrides ``init``. Raises ``ValueError`` for an invalid ``s``.
#[pyfunction]
#[pyo3(signature = (s, alpha, c_opt, method, init, max_iter, tol, warm_r=None, warm_w=None, warm_d=None))]
#[allow(clippy::too_many_arguments)]
fn pcglasso_fit<'py>(
    py: Python<'py>,
    s: PyReadonlyArray2<'py, f64>,
    alpha: f64,
    c_opt: Option<f64>,
    method: &str,
    init: &str,
    max_iter: usize,
    tol: f64,
    warm_r: Option<PyReadonlyArray2<'py, f64>>,
    warm_w: Option<PyReadonlyArray2<'py, f64>>,
    warm_d: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let m = parse_method(method)?;
    let start = match (warm_r, warm_w, warm_d) {
        (Some(r), Some(w), Some(d)) => Init::State(
            r.as_array().to_owned(),
            w.as_array().to_owned(),
            d.as_array().to_owned(),
        ),
        _ if parse_init(init)? => Init::Inverse,
        _ => Init::Identity,
    };
    let s_view = s.as_array();

    let fit = py
        .allow_threads(|| {
            validate_covariance(&s_view)?;
            fit_covariance(&s_view, alpha, c_opt, m, max_iter, tol, start)
        })
        .map_err(PyValueError::new_err)?;
    fit_to_dict(py, fit)
}

/// Parallel PCGLASSO over column subsets of a data matrix ``x``
/// (n_samples x n_features). ``indptr``/``indices`` pack the subsets in CSR
/// form; ``n_threads=0`` uses the Rayon default. Returns one dict per subset,
/// or raises ``ValueError`` naming the first subset that cannot be fitted.
#[pyfunction]
#[pyo3(signature = (x, indptr, indices, alpha, c_opt, method, init, max_iter, tol, n_threads=0))]
#[allow(clippy::too_many_arguments)]
fn pcglasso_fit_map<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    alpha: f64,
    c_opt: Option<f64>,
    method: &str,
    init: &str,
    max_iter: usize,
    tol: f64,
    n_threads: usize,
) -> PyResult<Bound<'py, PyList>> {
    let m = parse_method(method)?;
    let inverse_init = parse_init(init)?;
    let x_view = x.as_array();
    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;
    let n_sets = indptr_slice.len().saturating_sub(1);

    let pool = ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let fits = py
        .allow_threads(|| {
            pool.install(|| {
                (0..n_sets)
                    .into_par_iter()
                    .map(|t| {
                        let lo = indptr_slice[t] as usize;
                        let hi = indptr_slice[t + 1] as usize;
                        let cols = &indices_slice[lo..hi];
                        fit_subset(&x_view, cols, alpha, c_opt, m, max_iter, tol, inverse_init)
                            .map_err(|e| format!("index_sets[{t}]: {e}"))
                    })
                    .collect::<Result<Vec<_>, String>>()
            })
        })
        .map_err(PyValueError::new_err)?;

    let out = PyList::empty_bound(py);
    for f in fits {
        out.append(fit_to_dict(py, f)?)?;
    }
    Ok(out)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pcglasso_fit, m)?)?;
    m.add_function(wrap_pyfunction!(pcglasso_fit_map, m)?)?;
    Ok(())
}
