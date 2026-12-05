//! Dual coordinate descent for the `R` (= Delta) sub-problem
//! (`pcglassoFast_Dual`, Bogdan et al. Algorithm 4 / Lemma 4).
//!
//! The dual of the unit-diagonal GLASSO is
//!
//! `max_{W>0} log det W   s.t.  |W_ij - S'_ij| <= alpha for all i != j`,
//!
//! with the diagonal of `W` free. This is the classic Friedman/glassoFast block
//! coordinate ascent with two PCGLASSO-specific twists: the free diagonal is set
//! so that the recovered `R` has unit diagonal (`W_jj = 1 + beta^T w_12`), and
//! the partial-correlation column is recovered as `R_{-j,j} = -beta`.
//!
//! The LASSO coefficients are stored **transposed**, `beta[[j, i]]` being
//! coefficient `i` of column `j`, so each column's coefficients are a
//! contiguous row; `W` is kept exactly symmetric, so its rows stand in for its
//! columns. `beta` (zero diagonal) is the dual's own state and persists across
//! outer iterations: it is seeded once from the starting `Delta` by
//! [`initial_beta`] (the paper's warm start) and is never re-derived from the
//! symmetrised `R`. Column `j` gives `R_{-j,j}`, so `beta` is only symmetric up
//! to the tolerance; feeding the averaged `R` back in would desynchronise it
//! from `W`.

use crate::common::soft_threshold;
use numpy::ndarray::{Array1, Array2};

const MAX_INNER_LASSO: usize = 100;

/// Dual coefficients for a starting `Delta`, stored transposed:
/// `beta[[j, i]] = -Delta[[i, j]]`, zero diagonal.
pub fn initial_beta(r_mat: &Array2<f64>) -> Array2<f64> {
    let mut beta = r_mat.t().mapv(|x| -x);
    beta.diag_mut().fill(0.0);
    beta
}

/// Update `beta` and `W` in place, then write the symmetrised `R` (average of
/// the two coefficient estimates of each pair, unit diagonal) into `r_mat`.
#[allow(clippy::too_many_arguments)]
pub fn r_update_dual(
    r_mat: &mut Array2<f64>,
    beta: &mut Array2<f64>,
    w_mat: &mut Array2<f64>,
    c_mat: &Array2<f64>,
    d: &Array1<f64>,
    alpha: f64,
    tol: f64,
    max_sweeps: usize,
) {
    let p = r_mat.nrows();
    if p < 2 {
        return;
    }

    let mut v = Array1::<f64>::zeros(p); // v = W * beta_j

    for _ in 0..max_sweeps {
        let mut outer_change = 0.0_f64;

        for j in 0..p {
            // v = W beta_j from the nonzeros of beta_j only: O(p * nnz)
            // instead of a dense O(p^2) mat-vec when the column is sparse.
            v.fill(0.0);
            for k in 0..p {
                let b = beta[[j, k]];
                if b != 0.0 {
                    v.scaled_add(b, &w_mat.row(k));
                }
            }

            // Inner box-constrained LASSO over beta_j (i != j).
            for _ in 0..MAX_INNER_LASSO {
                let mut delta_max = 0.0_f64;
                for i in 0..p {
                    if i == j {
                        continue;
                    }
                    let w_ii = w_mat[[i, i]].max(1e-12);
                    let s_ij = d[i] * c_mat[[j, i]] * d[j];
                    let old = beta[[j, i]];
                    let beta_new = soft_threshold(s_ij - v[i] + w_ii * old, alpha) / w_ii;
                    let delta = beta_new - old;
                    if delta != 0.0 {
                        beta[[j, i]] = beta_new;
                        v.scaled_add(delta, &w_mat.row(i));
                        delta_max = delta_max.max(delta.abs());
                    }
                }
                if delta_max * (p as f64) < tol {
                    break;
                }
            }

            // Off-diagonal column change (for the convergence test).
            let mut col_change = 0.0;
            for i in 0..p {
                if i != j {
                    col_change += (w_mat[[j, i]] - v[i]).abs();
                }
            }

            // Free diagonal: W_jj = 1 + beta_j^T w_12  (enforces R_jj = 1).
            let new_diag = 1.0 + v.dot(&beta.row(j));
            let diag_change = (new_diag - w_mat[[j, j]]).abs();

            // Write row and column j of W: w_12 = v, then the diagonal.
            w_mat.row_mut(j).assign(&v);
            w_mat.column_mut(j).assign(&v);
            w_mat[[j, j]] = new_diag;

            outer_change = outer_change.max(col_change.max(diag_change));
        }

        if outer_change < tol {
            break;
        }
    }

    // Recover Delta: R_ij = -beta_j[i] from column j and -beta_i[j] from
    // column i; they agree only up to the tolerance, so average them (the
    // D-update and objective require a symmetric R).
    for i in 0..p {
        r_mat[[i, i]] = 1.0;
        for j in i + 1..p {
            let r = -0.5 * (beta[[j, i]] + beta[[i, j]]);
            r_mat[[i, j]] = r;
            r_mat[[j, i]] = r;
        }
    }
}
