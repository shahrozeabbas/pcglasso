//! Outer biconvex alternation: repeatedly solve the `D` sub-problem (diagonal
//! Newton) and the `R` sub-problem (primal or dual coordinate descent) until
//! the partial correlations and diagonal stop changing.
//!
//! Each `R` sub-problem is screened first: with `S' = D C D`, its solution is
//! block diagonal over the connected components of `{|S'_ij| > alpha}` (the
//! graphical-lasso screening rule; the unit-diagonal constraint is per block),
//! so each component is solved on its own and isolated variables cost nothing.
//!
//! Everything here operates on the sample *correlation* matrix `C`; the caller
//! does `cov2cor` and the final rescaling to the original variable scale.

use numpy::ndarray::{Array1, Array2};

use crate::common::{
    cholesky, full_objective, gather, inverse_from_chol, logdet_from_chol, offdiag_l1,
    offdiag_l1_change,
};
use crate::d_update::d_update;
use crate::r_dual::{initial_beta, r_update_dual};
use crate::r_primal::r_update_primal;

#[derive(Clone, Copy)]
pub enum Method {
    Primal,
    Dual,
}

pub struct SolveResult {
    pub r: Array2<f64>, // Delta (partial-correlation matrix, correlation scale)
    pub w: Array2<f64>, // Delta^{-1}
    pub d: Array1<f64>, // xi (sqrt-diagonal, correlation scale)
    pub n_iter: usize,
    pub converged: bool,
    pub objective: f64,
}

const MAX_D_ITER: usize = 100;
const MAX_R_SWEEPS: usize = 100;

fn all_finite(m: &Array2<f64>) -> bool {
    m.iter().all(|x| x.is_finite())
}

/// Connected components of the graph on `0..p` with the given edge rule; indices
/// ascending within each component, components ordered by smallest index.
fn components(p: usize, edge: impl Fn(usize, usize) -> bool) -> Vec<Vec<usize>> {
    let mut seen = vec![false; p];
    let mut comps = Vec::new();
    let mut stack = Vec::new();
    for start in 0..p {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let mut comp = Vec::new();
        while let Some(i) = stack.pop() {
            comp.push(i);
            for (j, s) in seen.iter_mut().enumerate() {
                if !*s && edge(i, j) {
                    *s = true;
                    stack.push(j);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

fn scatter(m: &mut Array2<f64>, block: &Array2<f64>, idx: &[usize]) {
    for (a, &i) in idx.iter().enumerate() {
        for (b, &j) in idx.iter().enumerate() {
            m[[i, j]] = block[[a, b]];
        }
    }
}

/// One `R` step on a (sub)problem. The dual only guarantees a PD `R` at its
/// exact optimum; an inexact step on an ill-conditioned problem can leave `R`
/// indefinite, which makes the next D-update unbounded. Such a step is redone
/// with the primal update (which keeps `R` PD) from the incoming `R`, and the
/// dual's state is re-seeded from the result. Returns `false` if the incoming
/// `R` itself is not PD or the primal update cannot keep `R` PD.
#[allow(clippy::too_many_arguments)]
fn r_step(
    method: Method,
    r: &mut Array2<f64>,
    w: &mut Array2<f64>,
    beta: &mut Array2<f64>,
    c: &Array2<f64>,
    d: &Array1<f64>,
    alpha: f64,
    tol: f64,
) -> bool {
    match method {
        Method::Primal => return r_update_primal(r, w, c, d, alpha, tol, MAX_R_SWEEPS),
        Method::Dual => {
            let r_in = r.clone();
            r_update_dual(r, beta, w, c, d, alpha, tol, MAX_R_SWEEPS);
            if cholesky(r).is_none() {
                let Some(l) = cholesky(&r_in) else {
                    return false;
                };
                r.assign(&r_in);
                *w = inverse_from_chol(&l, r.nrows());
                if !r_update_primal(r, w, c, d, alpha, tol, MAX_R_SWEEPS) {
                    return false;
                }
                // The dual reads W's rows as its columns: undo the primal's
                // rank-update drift from exact symmetry.
                *w = (&*w + &w.t()) * 0.5;
                *beta = initial_beta(r);
            }
        }
    }
    true
}

/// The `R` step over the screening components (`comps.len() > 1`).
#[allow(clippy::too_many_arguments)]
fn r_step_blocks(
    comps: &[Vec<usize>],
    method: Method,
    r_mat: &mut Array2<f64>,
    w_mat: &mut Array2<f64>,
    beta: &mut Array2<f64>,
    c_mat: &Array2<f64>,
    d: &Array1<f64>,
    alpha: f64,
    tol: f64,
) -> bool {
    let p = r_mat.nrows();
    let dual = matches!(method, Method::Dual);
    let mut label = vec![0usize; p];
    for (id, comp) in comps.iter().enumerate() {
        for &i in comp {
            label[i] = id;
        }
    }

    // Cross-block entries are zero at the optimum (and W = 0 there is
    // dual-feasible since |S'_ij| <= alpha). If R had any nonzero, the W and
    // beta sub-blocks no longer match R's diagonal blocks: rebuild them.
    let mut stale = false;
    for i in 0..p {
        for j in 0..p {
            if label[i] != label[j] {
                stale |= r_mat[[i, j]] != 0.0;
                r_mat[[i, j]] = 0.0;
                w_mat[[i, j]] = 0.0;
                if dual {
                    beta[[i, j]] = 0.0;
                }
            }
        }
    }

    for comp in comps {
        if comp.len() == 1 {
            // Isolated variable: R row is e_i, so W row is e_i too.
            w_mat[[comp[0], comp[0]]] = 1.0;
            continue;
        }
        let mut r_b = gather(&r_mat.view(), comp);
        let c_b = gather(&c_mat.view(), comp);
        let d_b: Array1<f64> = comp.iter().map(|&i| d[i]).collect();
        let (mut w_b, mut beta_b) = if stale {
            let Some(l) = cholesky(&r_b) else {
                return false;
            };
            let w_b = inverse_from_chol(&l, comp.len());
            let beta_b = if dual { initial_beta(&r_b) } else { Array2::zeros((0, 0)) };
            (w_b, beta_b)
        } else {
            let beta_b = if dual { gather(&beta.view(), comp) } else { Array2::zeros((0, 0)) };
            (gather(&w_mat.view(), comp), beta_b)
        };

        if !r_step(method, &mut r_b, &mut w_b, &mut beta_b, &c_b, &d_b, alpha, tol) {
            return false;
        }
        scatter(r_mat, &r_b, comp);
        scatter(w_mat, &w_b, comp);
        if dual {
            scatter(beta, &beta_b, comp);
        }
    }
    true
}

/// Solve PCGLASSO on the correlation matrix `c_mat`.
///
/// * `alpha`  - L1 penalty on the off-diagonal partial correlations.
/// * `c_diag` - diagonal parameter `c` (= `1 - alpha_paper1`).
/// * `warm`   - optional `(R, d)` warm start (correlation scale). `W = R^{-1}` is
///   rebuilt here rather than trusted from the caller: an inconsistent W makes
///   the primal solve the wrong column problems and can converge to a wrong
///   answer. A warm R that is not positive definite falls back to a cold start.
pub fn solve(
    c_mat: Array2<f64>,
    alpha: f64,
    c_diag: f64,
    method: Method,
    max_iter: usize,
    tol: f64,
    warm: Option<(Array2<f64>, Array1<f64>)>,
) -> SolveResult {
    let p = c_mat.nrows();

    let warm = warm
        .filter(|(r, dd)| r.nrows() == p && dd.len() == p)
        .and_then(|(r, dd)| exact_inverse(&r).map(|(w, _)| (r, w, dd)));
    // Cold start: empty graph R = I (=> W = I) and unit diagonal.
    let (mut r_mat, mut w_mat, mut d) =
        warm.unwrap_or_else(|| (Array2::eye(p), Array2::eye(p), Array1::ones(p)));

    // The dual's coefficients persist across outer iterations (see r_dual.rs).
    let mut beta = match method {
        Method::Dual => initial_beta(&r_mat),
        Method::Primal => Array2::zeros((0, 0)),
    };

    let mut converged = false;
    let mut n_iter = 0;

    for it in 0..max_iter {
        n_iter = it + 1;
        let r_old = r_mat.clone();
        let d_old = d.clone();

        // Annealed inner tolerance (loose early, tightening with the outer loop).
        let inner_tol = (1e-3 * 0.9_f64.powi(it as i32)).max(0.1 * tol);

        // D given R, then R given D (screened into independent blocks).
        d_update(&mut d, &r_mat, &c_mat, c_diag, inner_tol, MAX_D_ITER);
        let comps = components(p, |i, j| (d[i] * c_mat[[i, j]] * d[j]).abs() > alpha);
        let ok = if comps.len() == 1 {
            r_step(method, &mut r_mat, &mut w_mat, &mut beta, &c_mat, &d, alpha, inner_tol)
        } else {
            r_step_blocks(
                &comps, method, &mut r_mat, &mut w_mat, &mut beta, &c_mat, &d, alpha, inner_tol,
            )
        };

        // Never iterate on (or report convergence from) a non-PD start or
        // non-finite values, e.g. after an overflow: return the last good
        // iterate instead.
        if !(ok && all_finite(&r_mat) && all_finite(&w_mat) && d.iter().all(|x| x.is_finite())) {
            r_mat = r_old;
            d = d_old;
            break;
        }

        // Outer convergence: relative L1 change of off-diagonal R plus d.
        let dr = offdiag_l1_change(&r_mat, &r_old);
        let r_norm = offdiag_l1(&r_old).max(1e-8);
        let dd: f64 = d
            .iter()
            .zip(d_old.iter())
            .map(|(&x, &y)| (x - y).abs())
            .sum();
        let d_norm = d_old.iter().map(|&x| x.abs()).sum::<f64>().max(1e-8);
        if dr / r_norm + dd / d_norm < tol {
            converged = true;
            break;
        }
    }

    // Cholesky of R gives the log-det for the objective and an exact
    // W = R^{-1}: the dual only keeps W approximately, and the primal's rank
    // updates drift, while warm starts and covariance_ need the true inverse.
    // R is block diagonal over the connected components of its support, so
    // each block is factored on its own. If R is not numerically PD, keep the
    // solver's W and report NaN.
    let objective = match exact_inverse(&r_mat) {
        Some((w, logdet)) => {
            w_mat = w;
            full_objective(&r_mat, &d, &c_mat, alpha, c_diag, logdet)
        }
        None => {
            // A non-PD final R is not a valid estimate, whatever the step
            // sizes said: do not report convergence.
            converged = false;
            f64::NAN
        }
    };

    SolveResult {
        r: r_mat,
        w: w_mat,
        d,
        n_iter,
        converged,
        objective,
    }
}

/// `(R^{-1}, log det R)` block by block over the connected components of R's
/// support (exact, since R is block diagonal there); `None` if a block is not
/// numerically positive definite.
fn exact_inverse(r_mat: &Array2<f64>) -> Option<(Array2<f64>, f64)> {
    let p = r_mat.nrows();
    let mut w = Array2::<f64>::zeros((p, p));
    let mut logdet = 0.0;
    for comp in components(p, |i, j| r_mat[[i, j]] != 0.0) {
        if let [i] = comp[..] {
            let r = r_mat[[i, i]];
            if r.is_nan() || r <= 0.0 {
                return None;
            }
            w[[i, i]] = 1.0 / r;
            logdet += r.ln();
            continue;
        }
        let l = cholesky(&gather(&r_mat.view(), &comp))?;
        logdet += logdet_from_chol(&l, comp.len());
        scatter(&mut w, &inverse_from_chol(&l, comp.len()), &comp);
    }
    Some((w, logdet))
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::array;

    #[test]
    fn blockwise_inverse_matches_full_inverse() {
        // Block diagonal over {0, 2} and {1, 3}, plus an isolated variable 4.
        let r = array![
            [1.0, 0.0, 0.4, 0.0, 0.0],
            [0.0, 1.0, 0.0, -0.3, 0.0],
            [0.4, 0.0, 1.0, 0.0, 0.0],
            [0.0, -0.3, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
        ];
        let (w, logdet) = exact_inverse(&r).expect("PD");
        let l = cholesky(&r).unwrap();
        let full = inverse_from_chol(&l, 5);
        assert!(w.iter().zip(full.iter()).all(|(a, b)| (a - b).abs() < 1e-12));
        assert!((logdet - logdet_from_chol(&l, 5)).abs() < 1e-12);
    }

    #[test]
    fn components_follow_the_edge_rule() {
        let comps = components(5, |i, j| (i == 0 && j == 3) || (i == 3 && j == 0) || i + j == 3 && i != j);
        assert_eq!(comps, vec![vec![0, 3], vec![1, 2], vec![4]]);
    }
}
