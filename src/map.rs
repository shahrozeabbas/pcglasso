//! One fit on a column group (all columns for a single `fit`): form the
//! group's covariance, from data or as a sub-block of a precomputed
//! covariance, and run the shared solver.

use numpy::ndarray::{s, Array1, Array2, ArrayView2};
use rayon::prelude::*;

use crate::common::gather;
use crate::fit::{fit_covariance, Fit, WarmStart};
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

/// Covariance of the column group `cols` of `source`, plus the column means
/// removed from data (zeros if `assume_centered`; `None` for a precomputed
/// covariance). Zero-variance data columns are an error.
fn group_covariance(
    source: &Source,
    cols: &[i64],
) -> Result<(Array2<f64>, Option<Array1<f64>>), String> {
    let idx: Vec<usize> = cols.iter().map(|&c| c as usize).collect();
    match source {
        Source::Covariance(s) => Ok((gather(s, &idx), None)),
        Source::Data { x, assume_centered } => {
            let n = x.nrows();
            let p = idx.len();
            // Column means, then the centred columns, both in row order so
            // each row of X is read contiguously.
            let mut mean = Array1::<f64>::zeros(p);
            if !*assume_centered {
                for row in x.rows() {
                    for (m, &c) in mean.iter_mut().zip(&idx) {
                        *m += row[c];
                    }
                }
                mean /= n as f64;
            }
            let mut xc = Array2::<f64>::zeros((n, p));
            for (mut out, row) in xc.rows_mut().into_iter().zip(x.rows()) {
                for ((o, &c), &m) in out.iter_mut().zip(&idx).zip(&mean) {
                    *o = row[c] - m;
                }
            }
            let s = gram(&xc) / n as f64;
            for (j, &gi) in cols.iter().enumerate() {
                if !(s[[j, j]] > 0.0) {
                    return Err(format!("column {gi} has zero variance"));
                }
            }
            Ok((s, Some(mean)))
        }
    }
}

/// Fit PCGLASSO on the column group `cols` of `source`, cold or from `warm`.
#[allow(clippy::too_many_arguments)]
pub fn fit_group(
    source: &Source,
    cols: &[i64],
    alpha: f64,
    c_opt: Option<f64>,
    method: Method,
    max_iter: usize,
    tol: f64,
    warm: Option<WarmStart>,
) -> Result<Fit, String> {
    let (s, location) = group_covariance(source, cols)?;
    let mut fit = fit_covariance(&s.view(), alpha, c_opt, method, max_iter, tol, warm)?;
    fit.location = location;
    Ok(fit)
}

/// Below this many multiply-adds (`n * p * p`) the Gram matrix is one serial
/// product; above it, column blocks run in parallel.
const PAR_MIN_WORK: usize = 1 << 22;
/// Output columns per parallel block.
const COL_BLOCK: usize = 32;

/// `Xc^T Xc` without BLAS. Large products are split into blocks of output
/// columns computed in parallel on the shared Rayon pool (so concurrent fits
/// from many threads queue on one pool instead of oversubscribing). Each block
/// is a separate product written to its own columns, so the result does not
/// depend on the thread count.
fn gram(xc: &Array2<f64>) -> Array2<f64> {
    let (n, p) = xc.dim();
    if n * p * p < PAR_MIN_WORK || p <= COL_BLOCK {
        return xc.t().dot(xc);
    }
    let starts: Vec<usize> = (0..p).step_by(COL_BLOCK).collect();
    let blocks: Vec<Array2<f64>> = starts
        .par_iter()
        .map(|&j0| xc.t().dot(&xc.slice(s![.., j0..(j0 + COL_BLOCK).min(p)])))
        .collect();
    let mut out = Array2::<f64>::zeros((p, p));
    for (&j0, block) in starts.iter().zip(&blocks) {
        out.slice_mut(s![.., j0..j0 + block.ncols()]).assign(block);
    }
    out
}
