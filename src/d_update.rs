//! Algorithm 1 (Bogdan et al.): diagonal-Hessian Newton method for the
//! `D` (= xi) sub-problem, shared by both the primal and dual solvers.
//!
//! Given the partial-correlation matrix `R` fixed, the diagonal `d` minimises
//!
//! `f(d) = 0.5 * d^T A d - sum_i log d_i`,   with `A = (R .* C) / c`,
//!
//! whose unique stationary point satisfies `D A D 1 = 1`. We use Newton's
//! method with a diagonal Hessian approximation (`h_i = A_ii + 1/d_i^2`) and a
//! backtracking Armijo line search that keeps `d` strictly positive. Each
//! iteration costs O(p^2) (one matrix-vector product), no eigendecomposition.
//!
//! Along a search direction `s` the quadratic part is an exact polynomial,
//! `0.5 (d - eta s)^T A (d - eta s) = 0.5 dAd - eta sAd + 0.5 eta^2 sAs`, and
//! `A (d - eta s) = Ad - eta As`, so each Newton step needs the single product
//! `As`; line-search trials cost O(p) and reuse one buffer.

use numpy::ndarray::{Array1, Array2, Zip};

const MAX_LINE_SEARCH: usize = 60;
const ARMIJO_C1: f64 = 1e-4;

fn sum_log(x: &Array1<f64>) -> f64 {
    x.iter().map(|&v| v.ln()).sum()
}

pub fn d_update(
    d: &mut Array1<f64>,
    r_mat: &Array2<f64>,
    c_mat: &Array2<f64>,
    c_diag: f64,
    tol: f64,
    max_iter: usize,
) {
    let p = d.len();
    let a_mat = Array2::from_shape_fn((p, p), |(i, j)| r_mat[[i, j]] * c_mat[[i, j]] / c_diag);

    let mut ad = a_mat.dot(&*d);
    let mut f_old = 0.5 * d.dot(&ad) - sum_log(d);
    let mut step = Array1::<f64>::zeros(p);
    let mut cand = Array1::<f64>::zeros(p);

    for _ in 0..max_iter {
        // Diagonal-Newton step; g^T step = sum_i g_i^2 / h_i (>= 0).
        let mut g_dot_step = 0.0;
        for i in 0..p {
            let g = ad[i] - 1.0 / d[i];
            let h = a_mat[[i, i]] + 1.0 / (d[i] * d[i]);
            step[i] = g / h;
            g_dot_step += g * step[i];
        }

        // Cap the step so that d - eta*step stays strictly positive.
        let mut eta = 1.0_f64;
        for i in 0..p {
            if step[i] > 0.0 {
                eta = eta.min(0.99 * d[i] / step[i]);
            }
        }

        let a_step = a_mat.dot(&step);
        let dad = d.dot(&ad);
        let sad = step.dot(&ad);
        let sas = step.dot(&a_step);

        // Backtracking Armijo line search on f(d - eta*step).
        let mut f_new = f_old;
        let mut accepted = false;
        for _ in 0..MAX_LINE_SEARCH {
            Zip::from(&mut cand).and(&*d).and(&step).for_each(|c, &x, &s| *c = x - eta * s);
            if cand.iter().all(|&x| x > 0.0) {
                f_new = 0.5 * (dad - 2.0 * eta * sad + eta * eta * sas) - sum_log(&cand);
                if f_new <= f_old - ARMIJO_C1 * eta * g_dot_step {
                    std::mem::swap(d, &mut cand);
                    ad.scaled_add(-eta, &a_step);
                    accepted = true;
                    break;
                }
            }
            eta *= 0.5;
        }

        if !accepted {
            break;
        }
        if (f_old - f_new).abs() <= tol * f_old.abs().max(1.0) {
            break;
        }
        f_old = f_new;
    }
}
