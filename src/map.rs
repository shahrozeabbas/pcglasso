//! One sub-problem of the parallel map: gather a column subset of the data
//! matrix, centre it, form the MLE covariance, and run the shared fit.

use numpy::ndarray::{Array2, ArrayView2};

use crate::fit::{fit_covariance, Fit, Init};
use crate::solver::Method;

/// Fit PCGLASSO on the columns `cols` of `x` (samples x features).
#[allow(clippy::too_many_arguments)]
pub fn fit_subset(
    x: &ArrayView2<f64>,
    cols: &[i64],
    alpha: f64,
    c_opt: Option<f64>,
    method: Method,
    max_iter: usize,
    tol: f64,
    inverse_init: bool,
) -> Result<Fit, String> {
    let n = x.nrows();
    let p = cols.len();

    // Gather + centre columns (matches X.mean(axis=0) in Python).
    let mut xc = Array2::<f64>::zeros((n, p));
    for (j, &gi) in cols.iter().enumerate() {
        let col = x.column(gi as usize);
        let mean = col.sum() / n as f64;
        for i in 0..n {
            xc[[i, j]] = col[i] - mean;
        }
    }

    // S = Xc^T Xc / n
    let s = xc.t().dot(&xc) / n as f64;
    for (j, &gi) in cols.iter().enumerate() {
        if !(s[[j, j]] > 0.0) {
            return Err(format!("column {gi} has zero variance"));
        }
    }

    let init = if inverse_init { Init::Inverse } else { Init::Identity };
    fit_covariance(&s.view(), alpha, c_opt, method, max_iter, tol, init)
}
