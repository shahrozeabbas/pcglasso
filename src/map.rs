//! One sub-problem of the parallel map: form the covariance of a column group
//! (from data, or as a sub-block of a precomputed covariance) and run the
//! shared fit.

use numpy::ndarray::{Array2, ArrayView2};

use crate::fit::{fit_covariance, Fit};
use crate::solver::Method;

/// What the map runs over.
pub enum Source<'a> {
    /// Data matrix (samples x features): each group's MLE covariance is
    /// formed about the column means, or about the origin if
    /// `assume_centered`.
    Data {
        x: ArrayView2<'a, f64>,
        assume_centered: bool,
    },
    /// A precomputed (validated) covariance: each group uses `S[g, g]`.
    Covariance(ArrayView2<'a, f64>),
}

fn group_covariance(source: &Source, cols: &[i64]) -> Result<Array2<f64>, String> {
    let p = cols.len();
    match source {
        Source::Covariance(s) => Ok(Array2::from_shape_fn((p, p), |(a, b)| {
            s[[cols[a] as usize, cols[b] as usize]]
        })),
        Source::Data { x, assume_centered } => {
            let n = x.nrows();
            let mut xc = Array2::<f64>::zeros((n, p));
            for (j, &gi) in cols.iter().enumerate() {
                let col = x.column(gi as usize);
                let mean = if *assume_centered { 0.0 } else { col.sum() / n as f64 };
                for i in 0..n {
                    xc[[i, j]] = col[i] - mean;
                }
            }
            let s = xc.t().dot(&xc) / n as f64;
            for (j, &gi) in cols.iter().enumerate() {
                if !(s[[j, j]] > 0.0) {
                    return Err(format!("column {gi} has zero variance"));
                }
            }
            Ok(s)
        }
    }
}

/// Fit PCGLASSO on the column group `cols` of `source`.
pub fn fit_group(
    source: &Source,
    cols: &[i64],
    alpha: f64,
    c_opt: Option<f64>,
    method: Method,
    max_iter: usize,
    tol: f64,
) -> Result<Fit, String> {
    let s = group_covariance(source, cols)?;
    fit_covariance(&s.view(), alpha, c_opt, method, max_iter, tol, None)
}
