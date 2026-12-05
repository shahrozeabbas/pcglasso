//! The full PCGLASSO fit on a covariance matrix, shared by the single-fit and
//! parallel-map paths: cov2cor, numerical rank and the default `c`, the solve
//! (cold or warm-started), and the results on the original variable scale.

use numpy::ndarray::{Array1, Array2, ArrayView2};

use crate::common::psd_rank;
use crate::solver::{solve, Method, SolveResult};

/// A correlation-scale `(R, W, d)` warm start from a previous fit.
pub type WarmStart = (Array2<f64>, Array2<f64>, Array1<f64>);

/// Pivots (on the unit-diagonal correlation scale) below this count as zero
/// when detecting rank deficiency.
const PD_TOL: f64 = 1e-8;
/// Relative tolerance for the symmetry check on a user-supplied `S`.
const SYM_RTOL: f64 = 1e-8;

/// A finished fit: results on the original scale plus the warm-start state.
pub struct Fit {
    pub precision: Array2<f64>,
    pub partial_correlation: Array2<f64>,
    pub adjacency: Array2<bool>,
    pub covariance: Array2<f64>,
    pub r: Array2<f64>,
    pub w: Array2<f64>,
    pub d: Array1<f64>,
    pub n_iter: usize,
    pub converged: bool,
    pub objective: f64,
    pub c: f64,
    /// A user `c` at or above the existence bound `1 - k/p` (k > 0).
    pub c_too_large: bool,
    /// Column means removed from data (zeros if `assume_centered`); `None`
    /// for a precomputed covariance.
    pub location: Option<Array1<f64>>,
}

/// Finiteness and (relative) symmetry of a user-supplied square `S`.
pub fn validate_covariance(s: &ArrayView2<f64>) -> Result<(), String> {
    let p = s.nrows();
    let mut max_abs = 0.0_f64;
    let mut max_asym = 0.0_f64;
    for i in 0..p {
        for j in 0..p {
            let v = s[[i, j]];
            if !v.is_finite() {
                return Err("S must contain only finite values".into());
            }
            max_abs = max_abs.max(v.abs());
            max_asym = max_asym.max((v - s[[j, i]]).abs());
        }
    }
    if max_asym > SYM_RTOL * max_abs {
        return Err("S must be symmetric".into());
    }
    Ok(())
}

/// Default `c` (R package rule) and whether a user `c` is too large.
fn resolve_c(c_opt: Option<f64>, k: usize, p: usize) -> (f64, bool) {
    let bound = 1.0 - k as f64 / p as f64;
    match c_opt {
        None if k == 0 => (1.0, false),
        None => (0.9 * bound, false),
        Some(c) => (c, k > 0 && c >= bound),
    }
}

/// Results on the original scale. With `g = d / sd`,
/// `precision = diag(g) R diag(g)` and, since `W = R^{-1}`,
/// `covariance = diag(1/g) W diag(1/g)` with no further inversion.
fn assemble(res: SolveResult, sd: &Array1<f64>, c: f64, c_too_large: bool) -> Fit {
    let p = res.r.nrows();
    let g = &res.d / sd;
    let mut precision = Array2::<f64>::zeros((p, p));
    let mut partial_correlation = Array2::<f64>::zeros((p, p));
    let mut adjacency = Array2::<bool>::from_elem((p, p), false);
    let mut covariance = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        for j in 0..p {
            let gg = g[i] * g[j];
            let r = res.r[[i, j]];
            precision[[i, j]] = r * gg;
            covariance[[i, j]] = res.w[[i, j]] / gg;
            if i != j {
                partial_correlation[[i, j]] = -r;
                adjacency[[i, j]] = r != 0.0;
            }
        }
        partial_correlation[[i, i]] = 1.0;
    }
    Fit {
        precision,
        partial_correlation,
        adjacency,
        covariance,
        r: res.r,
        w: res.w,
        d: res.d,
        n_iter: res.n_iter,
        converged: res.converged,
        objective: res.objective,
        c,
        c_too_large,
        location: None,
    }
}

/// Fit PCGLASSO to a square, symmetric, finite covariance matrix `s`, from the
/// empty graph or from a `warm` state.
pub fn fit_covariance(
    s: &ArrayView2<f64>,
    alpha: f64,
    c_opt: Option<f64>,
    method: Method,
    max_iter: usize,
    tol: f64,
    warm: Option<WarmStart>,
) -> Result<Fit, String> {
    let p = s.nrows();

    let mut sd = Array1::<f64>::zeros(p);
    for i in 0..p {
        let v = s[[i, i]];
        if !(v > 0.0) {
            return Err("S must have strictly positive diagonal entries".into());
        }
        sd[i] = v.sqrt();
    }

    // C = D_s^{-1} S D_s^{-1}, symmetrised to kill round-off, unit diagonal.
    let mut corr = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        for j in 0..p {
            corr[[i, j]] = 0.5 * (s[[i, j]] + s[[j, i]]) / (sd[i] * sd[j]);
        }
        corr[[i, i]] = 1.0;
    }

    let rank = psd_rank(&corr, PD_TOL).ok_or("S is not positive semidefinite")?;
    let (c, c_too_large) = resolve_c(c_opt, p - rank, p);

    let res = solve(corr, alpha, c, method, max_iter, tol, warm);
    Ok(assemble(res, &sd, c, c_too_large))
}
