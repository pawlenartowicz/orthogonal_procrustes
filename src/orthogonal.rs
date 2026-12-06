//! Continuous orthogonal Procrustes alignment via Schönemann SVD.
//!
//! References:
//! - Schönemann, P. H. (1966). A generalized solution of the orthogonal
//!   Procrustes problem. *Psychometrika*, 31, 1–10.
//! - Umeyama, S. (1991). Least-squares estimation of transformation parameters
//!   between two point patterns. *IEEE Trans. PAMI*, 13(4), 376–380.

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::lu::partial_pivoting::factor::{lu_in_place, lu_in_place_scratch};
use faer::linalg::matmul::matmul;
use faer::linalg::svd::{self, ComputeSvdVectors};
use faer::{Accum, Mat, MatRef, Par, Spec};

use crate::{check_pair, ProcrustesError};

/// Solve `min_R ‖a · R − reference‖_F` over orthogonal `K×K` `R`.
///
/// Closed-form Schönemann SVD: with `M = aᵀ · reference = U Σ Vᵀ`,
/// the optimum is `R = U · Vᵀ`.
///
/// Checked against `scipy.linalg.orthogonal_procrustes` in
/// `tests/scipy_parity.rs`.
///
/// # Errors
/// - [`ProcrustesError::DimensionMismatch`] if `a` and `reference` differ
///   in rows or columns.
/// - [`ProcrustesError::EmptyInput`] if either dimension is zero.
/// - [`ProcrustesError::NonFinite`] if `check_finite` is `true` and any
///   input value is NaN or infinite.
/// - [`ProcrustesError::SvdFailed`] if `aᵀ · reference` is non-finite: NaN or
///   infinite input with `check_finite = false`, or finite entries above
///   about 1e154 that overflow the product (even with `check_finite = true`).
///
/// # Examples
/// ```
/// use procrustes::Mat;
/// let a = Mat::<f64>::from_fn(4, 2, |i, j| if i == j { 1.0 } else { 0.0 });
/// let reference = a.clone();
/// let alignment = procrustes::orthogonal(a.as_ref(), reference.as_ref(), true).unwrap();
/// // a equals reference, so the rotation is the identity and scale = sum(svd(I₂)) = 2.
/// assert!((alignment.scale - 2.0).abs() < 1e-10);
/// ```
pub fn orthogonal(
    a: MatRef<'_, f64>,
    reference: MatRef<'_, f64>,
    check_finite: bool,
) -> Result<OrthogonalAlignment, ProcrustesError> {
    solve(a, reference, check_finite, false)
}

/// Orthogonal Procrustes restricted to proper rotations (`det(R) = +1`,
/// `R ∈ SO(K)`).
///
/// Identical to [`orthogonal`] except: if the SVD-derived rotation has
/// `det(R) = -1` (i.e. is a reflection), flip the sign of the last column
/// of `U` before forming `R`. The returned rotation is then guaranteed
/// proper at the cost of a typically small increase in residual.
///
/// Use this when reflection is physically meaningless (chemistry, physics,
/// rigid-body alignment) or when sign convention must be preserved across
/// independent calls.
///
/// At `K = 1`, `SO(1) = {[[1.0]]}`, so the returned rotation is always the
/// identity regardless of input — even when a sign flip would minimize the
/// residual.
///
/// `scale` in the returned [`OrthogonalAlignment`] is computed against the
/// returned (possibly flipped) `R`; see [`OrthogonalAlignment::scale`].
///
/// Checked against `scipy.spatial.transform.Rotation.align_vectors` at
/// `K = 3`, including a case whose unconstrained optimum is a reflection, in
/// `tests/scipy_parity.rs`.
///
/// # Errors
/// Same as [`orthogonal`]:
/// [`ProcrustesError::DimensionMismatch`] on shape mismatch,
/// [`ProcrustesError::EmptyInput`] if either dimension is zero,
/// [`ProcrustesError::NonFinite`] if `check_finite` is `true` and any input
/// value is NaN or infinite,
/// [`ProcrustesError::SvdFailed`] if `aᵀ · reference` is non-finite.
///
/// # Examples
/// ```
/// use procrustes::Mat;
/// // a == reference, so the rotation is the identity (det = +1).
/// let a = Mat::<f64>::from_fn(4, 2, |i, j| if i == j { 1.0 } else { 0.0 });
/// let aln = procrustes::rotation_only(a.as_ref(), a.as_ref(), true).unwrap();
/// // Identity is a proper rotation; residual is zero.
/// assert!(aln.residual_frobenius(a.as_ref(), a.as_ref()) < 1e-10);
/// ```
pub fn rotation_only(
    a: MatRef<'_, f64>,
    reference: MatRef<'_, f64>,
    check_finite: bool,
) -> Result<OrthogonalAlignment, ProcrustesError> {
    solve(a, reference, check_finite, true)
}

/// Shared body of [`orthogonal`] (`proper = false`) and [`rotation_only`]
/// (`proper = true`).
#[allow(clippy::many_single_char_names)]
fn solve(
    a: MatRef<'_, f64>,
    reference: MatRef<'_, f64>,
    check_finite: bool,
    proper: bool,
) -> Result<OrthogonalAlignment, ProcrustesError> {
    check_pair(a, reference, check_finite)?;
    let k = a.ncols();

    // M = aᵀ · reference  (K × K)
    let mut m_buf = Mat::<f64>::zeros(k, k);
    matmul(
        m_buf.as_mut(),
        Accum::Replace,
        a.transpose(),
        reference,
        1.0,
        Par::Seq,
    );

    // SVD: M = U · diag(s) · Vᵀ, serial like every other faer call here (the
    // `.svd()` convenience uses faer's global parallelism). faer reports
    // non-finite M as `NoConvergence`; see `ProcrustesError::SvdFailed`.
    let mut u = Mat::<f64>::zeros(k, k);
    let mut v = Mat::<f64>::zeros(k, k);
    let mut s = Diag::<f64>::zeros(k);
    svd::svd(
        m_buf.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        Some(v.as_mut()),
        Par::Seq,
        MemStack::new(&mut MemBuffer::new(svd::svd_scratch::<f64>(
            k,
            k,
            ComputeSvdVectors::Full,
            ComputeSvdVectors::Full,
            Par::Seq,
            Spec::default(),
        ))),
        Spec::default(),
    )
    .map_err(|_| ProcrustesError::SvdFailed)?;

    // R = U · Vᵀ  (K × K orthogonal; may be a reflection).
    let mut rotation = Mat::<f64>::zeros(k, k);
    matmul(
        rotation.as_mut(),
        Accum::Replace,
        u.as_ref(),
        v.transpose(),
        1.0,
        Par::Seq,
    );

    if proper {
        // Umeyama (1991): when det(U · Vᵀ) = −1, the best R ∈ SO(K) negates
        // the singular pair with the smallest singular value, i.e. the last
        // column of U (faer sorts singular values in nonincreasing order).
        // For an orthogonal R, det = ±1, so partial-pivoting LU is ample.
        if det_is_negative(rotation.as_ref()) {
            let last = k - 1;
            let u_flipped =
                Mat::<f64>::from_fn(k, k, |i, j| if j == last { -u[(i, j)] } else { u[(i, j)] });
            matmul(
                rotation.as_mut(),
                Accum::Replace,
                u_flipped.as_ref(),
                v.transpose(),
                1.0,
                Par::Seq,
            );
        }
    }

    // scale = Σ_{i,j} M[i,j] · R[i,j] = trace(Mᵀ · R). For the unflipped
    // R = U · Vᵀ this is the nuclear norm ‖M‖_* = Σ s. Column-major outer
    // loop matches faer's storage layout.
    let mut scale = 0.0;
    for j in 0..k {
        for i in 0..k {
            scale += m_buf[(i, j)] * rotation[(i, j)];
        }
    }

    Ok(OrthogonalAlignment { rotation, scale })
}

/// `det(r) < 0` for square `r`, via partial-pivoting LU run serially: the
/// body of faer's `MatRef::determinant` with `Par::Seq` in place of the
/// global parallelism.
fn det_is_negative(r: MatRef<'_, f64>) -> bool {
    let k = r.nrows();
    let mut lu = r.to_owned();
    let mut perm = vec![0_usize; k];
    let mut perm_inv = vec![0_usize; k];
    let (info, _) = lu_in_place(
        lu.as_mut(),
        &mut perm,
        &mut perm_inv,
        Par::Seq,
        MemStack::new(&mut MemBuffer::new(lu_in_place_scratch::<usize, f64>(
            k,
            k,
            Par::Seq,
            Spec::default(),
        ))),
        Spec::default(),
    );
    let mut det = 1.0;
    for i in 0..k {
        det *= lu[(i, i)];
    }
    if info.transposition_count % 2 == 1 {
        det = -det;
    }
    det < 0.0
}

/// Result of [`orthogonal`] and [`rotation_only`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct OrthogonalAlignment {
    /// `K×K` orthogonal rotation `R` such that `a · R ≈ reference`.
    pub rotation: Mat<f64>,
    /// `Σ_ij M_ij · R_ij` with `M = aᵀ · reference`. For [`orthogonal`] this is
    /// the nuclear norm `‖M‖_*` (the sum of singular values), matching `SciPy`'s
    /// `orthogonal_procrustes` scale. For [`rotation_only`] after a reflection
    /// flip it is the sum of singular values minus twice the smallest. Free
    /// byproduct of the SVD path. Use [`Self::residual_frobenius`] for the
    /// Frobenius distance, which costs `O(M·K²)` and is therefore not eager.
    pub scale: f64,
}

impl OrthogonalAlignment {
    /// Compute `‖a · rotation − reference‖_F` for the same `(a, reference)`
    /// passed to the call that produced this result. Costs `O(M·K²)`. NaN in the inputs gives NaN.
    #[must_use]
    pub fn residual_frobenius(&self, a: MatRef<'_, f64>, reference: MatRef<'_, f64>) -> f64 {
        // Summed directly: the shortcut ‖a‖² + ‖ref‖² − 2·scale cancels to a
        // sqrt(eps)·‖a‖ floor, so a near-exact fit would read as noise or 0.
        let r = self.rotation.as_ref();
        let mut s = 0.0;
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                let mut ar = 0.0;
                for k in 0..a.ncols() {
                    ar += a[(i, k)] * r[(k, j)];
                }
                let d = ar - reference[(i, j)];
                s += d * d;
            }
        }
        s.sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ProcrustesError;
    use faer::linalg::matmul::matmul;
    use faer::{Accum, Mat, Par};

    #[test]
    fn procrustes_recovers_known_rotation() {
        // a = reference @ R0; orthogonal should return R0ᵀ.
        let reference = Mat::<f64>::from_fn(4, 2, |i, j| match (i, j) {
            (0, 0) | (1, 1) => 1.0,
            (2, 0) | (3, 1) => 0.5,
            _ => 0.0,
        });
        let theta = std::f64::consts::PI / 6.0;
        let r0 = Mat::<f64>::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) | (1, 1) => theta.cos(),
            (0, 1) => -theta.sin(),
            (1, 0) => theta.sin(),
            _ => unreachable!(),
        });
        let a: Mat<f64> = &reference * &r0;

        let aln = orthogonal(a.as_ref(), reference.as_ref(), false).unwrap();
        let recovered: Mat<f64> = &a * &aln.rotation;
        for i in 0..4 {
            for j in 0..2 {
                assert!(
                    (recovered[(i, j)] - reference[(i, j)]).abs() < 1e-10,
                    "i={i} j={j} got {} want {}",
                    recovered[(i, j)],
                    reference[(i, j)]
                );
            }
        }
    }

    #[test]
    #[allow(non_snake_case)]
    fn orthogonality_of_R() {
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let a = Mat::<f64>::from_fn(8, 4, |_, _| rand::Rng::gen_range(&mut rng, -1.0..1.0));
        let reference = Mat::<f64>::from_fn(8, 4, |_, _| rand::Rng::gen_range(&mut rng, -1.0..1.0));
        let aln = orthogonal(a.as_ref(), reference.as_ref(), false).unwrap();
        let mut rtr = Mat::<f64>::zeros(4, 4);
        matmul(
            rtr.as_mut(),
            Accum::Replace,
            aln.rotation.transpose(),
            aln.rotation.as_ref(),
            1.0,
            Par::Seq,
        );
        for i in 0..4 {
            for j in 0..4 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (rtr[(i, j)] - want).abs() < 1e-12,
                    "RᵀR[{i},{j}] = {}",
                    rtr[(i, j)]
                );
            }
        }
    }

    #[test]
    fn procrustes_zero_input_returns_orthogonal() {
        let w = Mat::<f64>::zeros(5, 3);
        let aln = orthogonal(w.as_ref(), w.as_ref(), false).unwrap();
        let mut rtr = Mat::<f64>::zeros(3, 3);
        matmul(
            rtr.as_mut(),
            Accum::Replace,
            aln.rotation.transpose(),
            aln.rotation.as_ref(),
            1.0,
            Par::Seq,
        );
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((rtr[(i, j)] - want).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn scale_matches_nuclear_norm() {
        // For a = reference, scale = ‖aᵀa‖_* = sum of singular values of aᵀa.
        // For an orthonormal a (a = first K columns of identity), aᵀa = I_K so scale = K.
        let a = Mat::<f64>::from_fn(6, 3, |i, j| if i == j { 1.0 } else { 0.0 });
        let aln = orthogonal(a.as_ref(), a.as_ref(), false).unwrap();
        assert!(
            (aln.scale - 3.0).abs() < 1e-12,
            "scale = {} want 3",
            aln.scale
        );
    }

    #[test]
    fn residual_frobenius_method_matches_direct_computation() {
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let a = Mat::<f64>::from_fn(10, 3, |_, _| rand::Rng::gen_range(&mut rng, -1.0..1.0));
        let reference =
            Mat::<f64>::from_fn(10, 3, |_, _| rand::Rng::gen_range(&mut rng, -1.0..1.0));
        let aln = orthogonal(a.as_ref(), reference.as_ref(), false).unwrap();

        // Direct: ‖a · R − reference‖_F.
        let mut ar = Mat::<f64>::zeros(10, 3);
        matmul(
            ar.as_mut(),
            Accum::Replace,
            a.as_ref(),
            aln.rotation.as_ref(),
            1.0,
            Par::Seq,
        );
        let mut direct_sq = 0.0;
        for i in 0..10 {
            for j in 0..3 {
                let d = ar[(i, j)] - reference[(i, j)];
                direct_sq += d * d;
            }
        }
        let direct = direct_sq.sqrt();

        let via_method = aln.residual_frobenius(a.as_ref(), reference.as_ref());
        assert!(
            (via_method - direct).abs() < 1e-12,
            "method {via_method} direct {direct}"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn k_eq_1() {
        let a = Mat::<f64>::from_fn(5, 1, |i, _| (i as f64) - 2.0);
        let reference = Mat::<f64>::from_fn(5, 1, |i, _| -((i as f64) - 2.0));
        let aln = orthogonal(a.as_ref(), reference.as_ref(), false).unwrap();
        // K=1: only sign flip is available; expect rotation = [[-1.0]].
        assert!((aln.rotation[(0, 0)] + 1.0).abs() < 1e-12);
    }

    #[test]
    fn empty_input_returns_error() {
        let zero_rows = Mat::<f64>::zeros(0, 3);
        let zero_cols = Mat::<f64>::zeros(5, 0);
        assert!(matches!(
            orthogonal(zero_rows.as_ref(), zero_rows.as_ref(), false),
            Err(ProcrustesError::EmptyInput)
        ));
        assert!(matches!(
            orthogonal(zero_cols.as_ref(), zero_cols.as_ref(), false),
            Err(ProcrustesError::EmptyInput)
        ));
    }

    #[test]
    fn dim_mismatch_returns_error() {
        let a = Mat::<f64>::zeros(5, 3);
        let ref_rows = Mat::<f64>::zeros(4, 3);
        let ref_cols = Mat::<f64>::zeros(5, 2);
        assert!(matches!(
            orthogonal(a.as_ref(), ref_rows.as_ref(), false),
            Err(ProcrustesError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            orthogonal(a.as_ref(), ref_cols.as_ref(), false),
            Err(ProcrustesError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn nan_with_check_finite_true_returns_error() {
        let mut a = Mat::<f64>::zeros(3, 2);
        a[(1, 1)] = f64::NAN;
        let reference = Mat::<f64>::zeros(3, 2);
        assert!(matches!(
            orthogonal(a.as_ref(), reference.as_ref(), true),
            Err(ProcrustesError::NonFinite)
        ));
    }

    #[test]
    fn nan_with_check_finite_false_returns_svd_failed() {
        let mut a = Mat::<f64>::from_fn(3, 2, |i, j| if i == j { 1.0 } else { 0.0 });
        a[(1, 1)] = f64::NAN;
        let reference = Mat::<f64>::from_fn(3, 2, |i, j| if i == j { 1.0 } else { 0.0 });
        assert!(matches!(
            orthogonal(a.as_ref(), reference.as_ref(), false),
            Err(ProcrustesError::SvdFailed)
        ));
    }

    #[test]
    fn overflow_with_check_finite_true_returns_svd_failed() {
        // Finite entries of 1e200: aᵀ · reference overflows to inf.
        let a = Mat::<f64>::from_fn(3, 2, |i, j| if i == j { 1e200 } else { 0.0 });
        assert!(matches!(
            orthogonal(a.as_ref(), a.as_ref(), true),
            Err(ProcrustesError::SvdFailed)
        ));
        assert!(matches!(
            rotation_only(a.as_ref(), a.as_ref(), true),
            Err(ProcrustesError::SvdFailed)
        ));
    }
}
