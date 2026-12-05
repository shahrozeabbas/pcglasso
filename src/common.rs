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

/// Dot product of two equal-length slices, accumulated in 8 independent lanes
/// so the compiler can vectorise it (a single running sum cannot be reordered).
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f64; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        let (x, y) = (&a[c * 8..c * 8 + 8], &b[c * 8..c * 8 + 8]);
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s = acc.iter().sum::<f64>();
    for k in chunks * 8..n {
        s += a[k] * b[k];
    }
    s
}

/// Hand-rolled Cholesky factorisation `m = L L^T` (no LAPACK dependency).
/// Returns the lower factor `L` row-major (`L[i * p + j]`), or `None` if `m`
/// is not numerically positive definite. Reads only the lower triangle. Each
/// entry is a dot product of two contiguous row prefixes of `L`.
pub fn cholesky(m: &Array2<f64>) -> Option<Vec<f64>> {
    let p = m.nrows();
    let mut l = vec![0.0f64; p * p];
    for i in 0..p {
        for j in 0..=i {
            let s = m[[i, j]] - dot(&l[i * p..i * p + j], &l[j * p..j * p + j]);
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                l[i * p + i] = s.sqrt();
            } else {
                l[i * p + j] = s / l[j * p + j];
            }
        }
    }
    Some(l)
}

/// Numerical rank of a symmetric positive-semidefinite matrix by left-looking
/// Cholesky with diagonal pivoting: always eliminate the variable with the
/// largest remaining pivot, and stop once every remaining pivot is below `tol`.
/// Returns `None` if the matrix is detectably indefinite, i.e. the remaining
/// Schur complement is not ~0 (a PSD matrix has `|s_il| <= sqrt(s_ii s_ll) <
/// tol` there). `L` is kept row-major in the original variable order, so every
/// update is a dot product of contiguous row prefixes.
pub fn psd_rank(m: &Array2<f64>, tol: f64) -> Option<usize> {
    let p = m.nrows();
    let mut l = vec![0.0f64; p * p];
    let mut resid: Vec<f64> = (0..p).map(|i| m[[i, i]]).collect();
    let mut active: Vec<usize> = (0..p).collect();
    let mut rank = 0;
    while let Some((pos, &j)) = active
        .iter()
        .enumerate()
        .max_by(|x, y| resid[*x.1].total_cmp(&resid[*y.1]))
    {
        if resid[j] < tol {
            break;
        }
        active.swap_remove(pos);
        let s = resid[j].sqrt();
        l[j * p + rank] = s;
        for &i in &active {
            let v = (m[[i, j]] - dot(&l[i * p..i * p + rank], &l[j * p..j * p + rank])) / s;
            l[i * p + rank] = v;
            resid[i] -= v * v;
        }
        rank += 1;
    }
    // The remaining Schur complement must be ~0 for a PSD matrix.
    for &i in &active {
        for &k in &active {
            let s = m[[i, k]] - dot(&l[i * p..i * p + rank], &l[k * p..k * p + rank]);
            if s.abs() > tol {
                return None;
            }
        }
    }
    Some(rank)
}

/// `log det m` from its Cholesky factor.
pub fn logdet_from_chol(l: &[f64], p: usize) -> f64 {
    (0..p).map(|i| 2.0 * l[i * p + i].ln()).sum()
}

/// `m^{-1} = L^{-T} L^{-1}` from its Cholesky factor; exactly symmetric.
///
/// Row `j` of `t` holds column `j` of `L^{-1}` (zero before position `j`),
/// found by forward substitution with contiguous dot products; then
/// `(m^{-1})_{ij} = sum_{k >= max(i, j)} t[i][k] t[j][k]` is again a dot
/// product of contiguous row suffixes.
pub fn inverse_from_chol(l: &[f64], p: usize) -> Array2<f64> {
    let mut t = vec![0.0f64; p * p];
    for j in 0..p {
        t[j * p + j] = 1.0 / l[j * p + j];
        for i in j + 1..p {
            let s = dot(&l[i * p + j..i * p + i], &t[j * p + j..j * p + i]);
            t[j * p + i] = -s / l[i * p + i];
        }
    }
    let mut inv = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        for j in 0..=i {
            let s = dot(&t[i * p + i..i * p + p], &t[j * p + i..j * p + p]);
            inv[[i, j]] = s;
            inv[[j, i]] = s;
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

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::array;

    fn spd3() -> Array2<f64> {
        array![[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]]
    }

    fn close(a: &Array2<f64>, b: &Array2<f64>, tol: f64) -> bool {
        a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn soft_threshold_cases() {
        assert_eq!(soft_threshold(3.0, 1.0), 2.0);
        assert_eq!(soft_threshold(-3.0, 1.0), -2.0);
        assert_eq!(soft_threshold(0.5, 1.0), 0.0);
        assert_eq!(soft_threshold(-1.0, 1.0), 0.0);
    }

    #[test]
    fn dot_matches_naive_for_all_lengths() {
        for n in 0..40 {
            let a: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
            let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.11).cos()).collect();
            let naive: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert!((dot(&a, &b) - naive).abs() < 1e-12, "n={n}");
        }
    }

    #[test]
    fn cholesky_reconstructs_and_rejects_indefinite() {
        let m = spd3();
        let l = cholesky(&m).expect("SPD");
        let p = 3;
        let lm = Array2::from_shape_fn((p, p), |(i, j)| if j <= i { l[i * p + j] } else { 0.0 });
        assert!(close(&lm.dot(&lm.t()), &m, 1e-12));
        assert!(cholesky(&array![[1.0, 2.0], [2.0, 1.0]]).is_none());
    }

    #[test]
    fn inverse_and_logdet_from_cholesky() {
        let m = spd3();
        let l = cholesky(&m).unwrap();
        let inv = inverse_from_chol(&l, 3);
        assert!(close(&m.dot(&inv), &Array2::eye(3), 1e-12));
        assert_eq!(inv, inv.t());
        // det = 4*(6 - 0.04) - 1*(2 - 0.1) + 0.5*(0.2 - 1.5) = 21.29
        assert!((logdet_from_chol(&l, 3) - 21.29_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn psd_rank_counts_and_detects_indefinite() {
        assert_eq!(psd_rank(&spd3(), 1e-8), Some(3));
        // rank 2: sum of two outer products in 4 dimensions
        let u = array![1.0, 2.0, 0.0, 1.0];
        let v = array![0.0, 1.0, 1.0, -1.0];
        let low = Array2::from_shape_fn((4, 4), |(i, j)| u[i] * u[j] + v[i] * v[j]);
        assert_eq!(psd_rank(&low, 1e-8), Some(2));
        // indefinite with small diagonal: caught by the Schur-complement check
        let bad = array![[1.0, 0.0, 0.0], [0.0, 1e-12, 1.0], [0.0, 1.0, 1e-12]];
        assert_eq!(psd_rank(&bad, 1e-8), None);
    }

    #[test]
    fn offdiag_norms_and_gather() {
        let m = array![[1.0, -2.0, 3.0], [-2.0, 5.0, 0.5], [3.0, 0.5, 9.0]];
        assert_eq!(offdiag_l1(&m), 11.0);
        assert_eq!(offdiag_l1_change(&m, &Array2::eye(3)), 11.0);
        assert_eq!(gather(&m.view(), &[0, 2]), array![[1.0, 3.0], [3.0, 9.0]]);
    }
}
