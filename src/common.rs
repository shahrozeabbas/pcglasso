//! Shared helpers: soft-thresholding, Cholesky log-determinant and inverse,
//! and the full PCGLASSO objective.

use numpy::ndarray::{Array1, Array2, ArrayView2};

/// Soft-threshold operator `S(x, lam) = sign(x) * max(|x| - lam, 0)`.
#[inline]
pub fn soft_threshold(x: f64, lam: f64) -> f64 {
    if x > lam {
        x - lam
    } else if x < -lam {
        x + lam
    } else {
        0.0
    }
}

/// Hand-rolled Cholesky factorisation `m = L L^T` (no LAPACK dependency).
/// Returns the lower factor `L` row-major (`L[i * p + j]`), or `None` if `m`
/// is not numerically positive definite. Reads only the lower triangle.
pub fn cholesky(m: &Array2<f64>) -> Option<Vec<f64>> {
    let p = m.nrows();
    let mut l = vec![0.0f64; p * p];
    for i in 0..p {
        for j in 0..=i {
            let mut sum = m[[i, j]];
            for k in 0..j {
                sum -= l[i * p + k] * l[j * p + k];
            }
            if i == j {
                if sum <= 0.0 {
                    return None;
                }
                l[i * p + j] = sum.sqrt();
            } else {
                l[i * p + j] = sum / l[j * p + j];
            }
        }
    }
    Some(l)
}

/// Numerical rank of a symmetric positive-semidefinite matrix by Cholesky with
/// diagonal pivoting: always eliminate the largest remaining pivot, and stop
/// once every remaining pivot is below `tol`. Returns `None` if the matrix is
/// detectably indefinite, i.e. the remaining Schur complement is not ~0 (a PSD
/// matrix has `|a_il| <= sqrt(a_ii a_ll) < tol` there).
pub fn psd_rank(m: &Array2<f64>, tol: f64) -> Option<usize> {
    let p = m.nrows();
    let mut a = m.to_owned();
    let mut active: Vec<usize> = (0..p).collect();
    let mut col = vec![0.0f64; p];
    while !active.is_empty() {
        let (pos, j) = active
            .iter()
            .enumerate()
            .max_by(|x, y| a[[*x.1, *x.1]].total_cmp(&a[[*y.1, *y.1]]))
            .map(|(pos, &j)| (pos, j))
            .unwrap();
        let piv = a[[j, j]];
        if piv < tol {
            for &i in &active {
                for &l in &active {
                    if a[[i, l]].abs() > tol {
                        return None;
                    }
                }
            }
            break;
        }
        active.swap_remove(pos);
        let s = piv.sqrt();
        for &i in &active {
            col[i] = a[[i, j]] / s;
        }
        for &i in &active {
            let ci = col[i];
            for &l in &active {
                a[[i, l]] -= ci * col[l];
            }
        }
    }
    Some(p - active.len())
}

/// `log det m` from its Cholesky factor.
pub fn logdet_from_chol(l: &[f64], p: usize) -> f64 {
    (0..p).map(|i| 2.0 * l[i * p + i].ln()).sum()
}

/// `m^{-1} = L^{-T} L^{-1}` from its Cholesky factor; exactly symmetric.
pub fn inverse_from_chol(l: &[f64], p: usize) -> Array2<f64> {
    // Lower-triangular L^{-1} by forward substitution, row-major.
    let mut li = vec![0.0f64; p * p];
    for j in 0..p {
        li[j * p + j] = 1.0 / l[j * p + j];
        for i in j + 1..p {
            let mut sum = 0.0;
            for k in j..i {
                sum += l[i * p + k] * li[k * p + j];
            }
            li[i * p + j] = -sum / l[i * p + i];
        }
    }
    // (L^{-T} L^{-1})_{ij} = sum_{k >= max(i, j)} L^{-1}_{ki} L^{-1}_{kj}.
    let mut inv = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in i..p {
                sum += li[k * p + i] * li[k * p + j];
            }
            inv[[i, j]] = sum;
            inv[[j, i]] = sum;
        }
    }
    inv
}

/// Full PCGLASSO objective on the correlation scale:
///
/// `J = -log det R - 2 c * sum_i log d_i + tr(C D R D) + alpha * sum_{i!=j} |R_ij|`
///
/// where `R = Delta`, `d = xi`, `C` is the sample correlation matrix and
/// `logdet_r = log det R` (passed in so it is computed only once).
pub fn full_objective(
    r: &Array2<f64>,
    d: &Array1<f64>,
    c_mat: &Array2<f64>,
    alpha: f64,
    c_diag: f64,
    logdet_r: f64,
) -> f64 {
    let p = r.nrows();
    let mut tr = 0.0;
    for i in 0..p {
        for j in 0..p {
            tr += c_mat[[i, j]] * d[i] * d[j] * r[[i, j]];
        }
    }
    let diag_term = -2.0 * c_diag * d.iter().map(|&x| x.ln()).sum::<f64>();
    -logdet_r + diag_term + tr + alpha * offdiag_l1(r)
}

/// Sum of `|f(i, j)|` over the off-diagonal entries of a `p x p` matrix.
fn offdiag_abs_sum(p: usize, f: impl Fn(usize, usize) -> f64) -> f64 {
    let mut s = 0.0;
    for i in 0..p {
        for j in 0..p {
            if i != j {
                s += f(i, j).abs();
            }
        }
    }
    s
}

/// Off-diagonal L1 norm `sum_{i != j} |m_ij|`.
pub fn offdiag_l1(m: &Array2<f64>) -> f64 {
    offdiag_abs_sum(m.nrows(), |i, j| m[[i, j]])
}

/// Off-diagonal L1 distance `sum_{i != j} |a_ij - b_ij|`.
pub fn offdiag_l1_change(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    offdiag_abs_sum(a.nrows(), |i, j| a[[i, j]] - b[[i, j]])
}

/// The square sub-matrix `m[idx, idx]`.
pub fn gather(m: &ArrayView2<f64>, idx: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn((idx.len(), idx.len()), |(a, b)| m[[idx[a], idx[b]]])
}
