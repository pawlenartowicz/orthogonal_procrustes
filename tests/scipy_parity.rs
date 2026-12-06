//! `SciPy` parity for `orthogonal` (`scipy.linalg.orthogonal_procrustes`),
//! `signed_permutation` (`scipy.optimize.linear_sum_assignment`) and
//! `rotation_only` (`scipy.spatial.transform.Rotation.align_vectors`).
//! Reference values are precomputed by the commented recipes and hardcoded;
//! no live `SciPy` invocation.

/* Regeneration recipe (Python ≥ 3.10, scipy ≥ 1.10):

   import numpy as np
   from scipy.linalg import orthogonal_procrustes

   a1 = np.array([
       [ 1.0,  2.0, -1.0],
       [ 0.5, -0.5,  1.5],
       [-1.0,  1.0,  0.0],
       [ 2.0,  0.0,  1.0],
   ])
   b1 = np.array([
       [ 1.5,  0.7, -0.3],
       [ 0.1,  0.6,  1.0],
       [-0.8,  1.2,  0.4],
       [ 1.9, -0.2,  1.1],
   ])
   R1, scale1 = orthogonal_procrustes(a1, b1)
   np.set_printoptions(precision=17, floatmode='unique')
   print("R1 =", R1.tolist())
   print("scale1 =", scale1)
*/

use procrustes::Mat;

#[test]
fn scipy_parity_fixture_1() {
    let a = Mat::<f64>::from_fn(4, 3, |i, j| {
        let rows = [
            [1.0, 2.0, -1.0],
            [0.5, -0.5, 1.5],
            [-1.0, 1.0, 0.0],
            [2.0, 0.0, 1.0],
        ];
        rows[i][j]
    });
    let reference = Mat::<f64>::from_fn(4, 3, |i, j| {
        let rows = [
            [1.5, 0.7, -0.3],
            [0.1, 0.6, 1.0],
            [-0.8, 1.2, 0.4],
            [1.9, -0.2, 1.1],
        ];
        rows[i][j]
    });

    // SciPy reference values (scipy 1.16.3, generated 2026-04-30).
    let expected_r: [[f64; 3]; 3] = [
        [
            0.932_624_270_603_516_6,
            -0.306_702_826_708_488_14,
            0.190_119_294_050_552_7,
        ],
        [
            0.341_551_777_168_233_43,
            0.920_278_282_546_697_2,
            -0.190_867_142_761_982_63,
        ],
        [
            -0.116_423_165_196_960_72,
            0.242_942_912_557_508_05,
            0.963_028_757_537_175_5,
        ],
    ];
    let expected_scale: f64 = 12.013_233_575_039_8;

    let aln = procrustes::orthogonal(a.as_ref(), reference.as_ref(), false).unwrap();

    #[allow(clippy::needless_range_loop)]
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (aln.rotation[(i, j)] - expected_r[i][j]).abs() < 1e-10,
                "R[{i},{j}] = {} want {}",
                aln.rotation[(i, j)],
                expected_r[i][j]
            );
        }
    }
    assert!(
        (aln.scale - expected_scale).abs() < 1e-10,
        "scale = {} want {}",
        aln.scale,
        expected_scale
    );
}

/* Regeneration recipe (Python ≥ 3.10, scipy ≥ 1.10):

   import numpy as np
   from scipy.linalg import orthogonal_procrustes
   a = np.array([[(i - 3.5) * 0.5] for i in range(8)], dtype=float)
   b = np.array([[((i * 3) % 7) - 3.0] for i in range(8)], dtype=float)
   R, scale = orthogonal_procrustes(a, b)
   np.set_printoptions(precision=17, floatmode='unique')
   print("R =", R.tolist())
   print("scale =", scale)
*/
#[allow(clippy::cast_precision_loss)]
#[test]
fn scipy_parity_k_eq_1() {
    let a = Mat::<f64>::from_fn(8, 1, |i, _| ((i as f64) - 3.5) * 0.5);
    let reference = Mat::<f64>::from_fn(8, 1, |i, _| (((i * 3) % 7) as f64) - 3.0);

    // SciPy reference values (scipy 1.16.3, generated 2026-05-01).
    let expected_r: f64 = -1.0;
    let expected_scale: f64 = 1.75;

    let aln = procrustes::orthogonal(a.as_ref(), reference.as_ref(), false).unwrap();

    assert!(
        (aln.rotation[(0, 0)] - expected_r).abs() < 1e-10,
        "R[0,0] = {} want {}",
        aln.rotation[(0, 0)],
        expected_r
    );
    assert!(
        (aln.scale - expected_scale).abs() < 1e-10,
        "scale = {} want {}",
        aln.scale,
        expected_scale
    );
}

/* Regeneration recipe (Python ≥ 3.10, scipy ≥ 1.10):

   import numpy as np
   from scipy.linalg import orthogonal_procrustes
   M = np.array([[float(((i*4 + j*7 + 11) % 13) - 6) for j in range(4)] for i in range(6)])
   Qa, _ = np.linalg.qr(M)
   sigma = np.array([1.0, 1.0, 1.0, 0.001])
   a = Qa
   b = Qa @ np.diag(sigma)
   R, scale = orthogonal_procrustes(a, b)
   np.set_printoptions(precision=17, floatmode='unique')
   print("a =", a.tolist())
   print("R =", R.tolist())
   print("scale =", scale)
   # Sanity: singular values of a^T b
   print("svd(a^T b) =", np.linalg.svd(a.T @ b, compute_uv=False).tolist())
*/
#[test]
fn scipy_parity_near_degenerate() {
    // a: 6×4 with orthonormal columns (output of numpy.linalg.qr on a
    // deterministic 6×4 integer matrix — values hardcoded since faer's QR
    // need not produce the same signs/order).
    #[rustfmt::skip]
    let a_vals: [[f64; 4]; 6] = [
        [-0.548_821_299_948_451_6, -0.176_002_570_100_906_75, -0.421_452_485_589_294_2, -0.315_264_144_377_731_5],
        [ 0.439_057_039_958_761_4, -0.122_624_741_463_746_47, -0.380_963_600_510_846_9, -0.405_339_614_199_940_5],
        [ 0.0,                      0.718_436_720_575_832_5, -0.462_861_572_601_343,    0.472_896_216_566_597_2],
        [-0.439_057_039_958_761_4,  0.002_885_288_034_441_116, -0.429_734_302_991_704_1, -0.157_632_072_188_865_77],
        [ 0.548_821_299_948_451_7,  0.056_263_116_671_601_3, -0.389_245_417_913_256_6, -0.247_707_542_011_074_76],
        [ 0.109_764_259_989_690_35, -0.659_288_315_869_79,    -0.356_118_148_303_617_77, 0.653_047_156_211_015_2],
    ];
    let a = Mat::<f64>::from_fn(6, 4, |i, j| a_vals[i][j]);

    // reference = a · diag(1, 1, 1, 0.001)
    let sigma = [1.0, 1.0, 1.0, 0.001];
    let reference = Mat::<f64>::from_fn(6, 4, |i, j| a_vals[i][j] * sigma[j]);

    // SciPy reference values (scipy 1.16.3, generated 2026-05-01). Because
    // a^T · b = diag(sigma), its SVD has U = V = I (modulo sign/order under
    // clustered SVs), so R is identity to within 1e-15. The test guards
    // against any future SVD path that returns large numerical noise on
    // clustered singular values.
    let expected_r: [[f64; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let expected_scale: f64 = 3.001; // = 1 + 1 + 1 + 0.001

    let aln = procrustes::orthogonal(a.as_ref(), reference.as_ref(), false).unwrap();

    #[allow(clippy::needless_range_loop)]
    for i in 0..4 {
        for j in 0..4 {
            assert!(
                (aln.rotation[(i, j)] - expected_r[i][j]).abs() < 1e-10,
                "R[{i},{j}] = {} want {}",
                aln.rotation[(i, j)],
                expected_r[i][j]
            );
        }
    }
    assert!(
        (aln.scale - expected_scale).abs() < 1e-10,
        "scale = {} want {}",
        aln.scale,
        expected_scale
    );
}

/* Regeneration recipe (Python ≥ 3.10, scipy ≥ 1.10):

   import numpy as np
   from scipy.linalg import orthogonal_procrustes
   M, K = 100, 2
   a = np.zeros((M, K))
   b = np.zeros((M, K))
   for i in range(M):
       for j in range(K):
           ax = ((i + 1) * (j + 2)) % 17 - 8
           ay = ((i * 3 + j * 5) % 11) - 5
           a[i, j] = ax * 0.1 + ay * 0.05
           bx = ((i + 3) * (j + 1)) % 19 - 9
           by = ((i * 7 + j * 11) % 13) - 6
           b[i, j] = bx * 0.07 + by * 0.04
   R, scale = orthogonal_procrustes(a, b)
   np.set_printoptions(precision=17, floatmode='unique')
   print("R =", R.tolist())
   print("scale =", scale)
*/
#[allow(clippy::cast_precision_loss)]
#[test]
fn scipy_parity_tall_skinny() {
    let m: usize = 100;
    let k: usize = 2;
    let a = Mat::<f64>::from_fn(m, k, |i, j| {
        let ax = (((i + 1) * (j + 2)) % 17) as f64 - 8.0;
        let ay = ((i * 3 + j * 5) % 11) as f64 - 5.0;
        ax * 0.1 + ay * 0.05
    });
    let reference = Mat::<f64>::from_fn(m, k, |i, j| {
        let bx = (((i + 3) * (j + 1)) % 19) as f64 - 9.0;
        let by = ((i * 7 + j * 11) % 13) as f64 - 6.0;
        bx * 0.07 + by * 0.04
    });

    // SciPy reference values (scipy 1.16.3, generated 2026-05-01).
    let expected_r: [[f64; 2]; 2] = [
        [-0.269_012_263_893_954_05, 0.963_136_751_388_217_7],
        [0.963_136_751_388_217_9, 0.269_012_263_893_954_1],
    ];
    let expected_scale: f64 = 0.960_922_733_626_384_1;

    let aln = procrustes::orthogonal(a.as_ref(), reference.as_ref(), false).unwrap();

    #[allow(clippy::needless_range_loop)]
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (aln.rotation[(i, j)] - expected_r[i][j]).abs() < 1e-10,
                "R[{i},{j}] = {} want {}",
                aln.rotation[(i, j)],
                expected_r[i][j]
            );
        }
    }
    assert!(
        (aln.scale - expected_scale).abs() < 1e-10,
        "scale = {} want {}",
        aln.scale,
        expected_scale
    );
}

/* Regeneration recipe for the `signed_permutation` and `rotation_only`
   fixtures below (Python ≥ 3.10, scipy ≥ 1.10). Inputs are rounded to two
   decimals so the literals are exact.

   import numpy as np
   from scipy.optimize import linear_sum_assignment
   from scipy.spatial.transform import Rotation
   from scipy.stats import special_ortho_group
   np.set_printoptions(precision=17, floatmode='unique')

   # signed_permutation: optimal assignment on -|aᵀ·ref|.
   M = 12
   for K, seed in [(4, 4), (6, 6), (10, 10)]:
       rng = np.random.default_rng(seed)
       a = rng.standard_normal((M, K)).round(2)
       perm = rng.permutation(K)
       sg = rng.choice([-1.0, 1.0], K)
       ref = (a[:, perm] * sg + 0.3 * rng.standard_normal((M, K))).round(2)
       dot = a.T @ ref
       r, c = linear_sum_assignment(-np.abs(dot))
       assigned = np.empty(K, int)
       assigned[c] = r
       signs = np.where(dot[assigned, np.arange(K)] >= 0, 1.0, -1.0)
       resid = np.linalg.norm(a[:, assigned] * signs - ref)
       print(K, a.tolist(), ref.tolist(), assigned.tolist(), signs.tolist(), repr(resid))

   # rotation_only: rows are vectors, a_i · R ≈ ref_i ⇔ ref_i ≈ Rᵀ a_i, so
   # Rotation.align_vectors(ref, a) returns Rᵀ.
   for seed, reflect in [(1, False), (2, True)]:
       rng = np.random.default_rng(seed)
       a = rng.standard_normal((6, 3)).round(2)
       q = special_ortho_group.rvs(3, random_state=rng)
       if reflect:
           q = q @ np.diag([1.0, 1.0, -1.0])
       ref = (a @ q + 0.05 * rng.standard_normal((6, 3))).round(2)
       rot, _ = Rotation.align_vectors(ref, a)
       print(a.tolist(), ref.tolist(), rot.as_matrix().T.tolist())
*/

/// `rows.len() × rows[0].len()` matrix from row-major literals.
fn from_rows(rows: &[&[f64]]) -> Mat<f64> {
    Mat::<f64>::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

fn check_signed_permutation(
    a: &[&[f64]],
    reference: &[&[f64]],
    assigned: &[usize],
    signs: &[f64],
    residual: f64,
) {
    let (a, reference) = (from_rows(a), from_rows(reference));
    let aln = procrustes::signed_permutation(a.as_ref(), reference.as_ref(), true).unwrap();
    assert_eq!(aln.assigned, assigned);
    assert_eq!(aln.signs, signs);
    assert!(
        (aln.residual_frobenius - residual).abs() < 1e-12 * residual,
        "residual = {} want {residual}",
        aln.residual_frobenius
    );
}

// SciPy reference values (scipy 1.18.1 `linear_sum_assignment`, generated 2026-11-20).
#[test]
fn scipy_parity_signed_permutation_k4() {
    const A: &[&[f64]] = &[
        &[-0.65, -0.17, 1.66, 0.66],
        &[-1.64, -0.01, -0.62, 0.15],
        &[-1.61, 0.24, 0.24, 1.58],
        &[0.32, 0.51, -1.49, 2.25],
        &[-1.92, 1.1, -0.33, -0.88],
        &[-0.66, -0.67, 0.38, -0.11],
        &[1.48, -1.83, -0.0, -0.89],
        &[0.78, -2.12, -0.34, 0.21],
        &[-1.48, 0.99, 0.18, 1.01],
        &[0.96, -0.98, -0.8, -0.2],
        &[0.75, 0.85, -0.71, -0.61],
        &[-0.8, -0.58, -0.24, -0.13],
    ];
    const REF: &[&[f64]] = &[
        &[-1.95, 0.55, 0.65, 0.06],
        &[0.23, 0.56, 1.53, 0.04],
        &[0.01, 1.78, 1.93, 0.29],
        &[1.48, 2.34, -0.62, 0.87],
        &[0.1, -1.26, 2.54, 1.06],
        &[-0.73, 0.45, 0.56, -0.35],
        &[-0.25, -0.96, -1.99, -2.4],
        &[0.05, 0.19, -0.54, -1.39],
        &[-0.49, 1.31, 1.3, 0.94],
        &[0.36, -0.64, -1.19, -1.34],
        &[0.71, -0.82, -0.37, 0.9],
        &[0.29, 0.21, 0.96, -0.59],
    ];
    check_signed_permutation(
        A,
        REF,
        &[2, 3, 0, 1],
        &[-1.0, 1.0, -1.0, 1.0],
        2.122_215_823_143_348_3,
    );
}

// SciPy reference values (scipy 1.18.1 `linear_sum_assignment`, generated 2026-11-20).
#[test]
fn scipy_parity_signed_permutation_k6() {
    const A: &[&[f64]] = &[
        &[1.05, 1.78, -2.55, -0.14, 1.01, 1.35],
        &[0.65, 1.5, 0.29, 0.55, 0.18, -1.07],
        &[-0.85, 0.38, -0.58, 1.27, 1.29, 1.8],
        &[-0.03, 1.38, -0.91, -0.82, 0.08, 0.28],
        &[-1.6, -1.73, 0.36, -0.86, 1.21, 0.39],
        &[0.31, 0.21, 0.9, -0.15, 1.09, -0.53],
        &[-0.22, -0.68, 0.6, 0.04, -0.86, 2.0],
        &[-0.36, -0.12, 0.39, 1.75, -0.15, 0.7],
        &[0.1, -1.46, 0.79, 1.02, -0.24, -0.02],
        &[-1.5, -1.52, -0.39, 0.63, -0.47, 0.29],
        &[0.97, 0.1, 0.57, 1.45, -1.25, 0.74],
        &[-1.88, 0.43, 0.2, -0.54, -1.08, -0.06],
    ];
    const REF: &[&[f64]] = &[
        &[1.73, -3.0, -1.17, -1.43, 0.81, -0.23],
        &[-0.99, 0.2, -0.4, -1.78, 0.24, -0.35],
        &[2.11, -0.91, 1.28, -0.65, 0.84, -1.56],
        &[0.33, -1.01, 0.16, -1.23, 0.18, 0.74],
        &[0.93, -0.3, 1.08, 1.58, 0.83, 0.09],
        &[-0.77, 0.68, -1.04, 0.05, 1.48, 0.52],
        &[1.85, 0.64, -0.12, 0.74, -1.06, 0.08],
        &[0.6, 0.7, 0.61, 0.49, -0.63, -2.3],
        &[0.1, 0.62, 0.02, 1.55, -0.19, -0.74],
        &[0.46, -0.25, 1.23, 2.04, -0.43, -0.3],
        &[0.84, 0.95, -0.92, -0.03, -1.21, -1.66],
        &[-0.23, 0.16, 1.84, -0.72, -0.37, 0.25],
    ];
    check_signed_permutation(
        A,
        REF,
        &[5, 2, 0, 1, 4, 3],
        &[1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
        2.650_905_505_671_6,
    );
}

// SciPy reference values (scipy 1.18.1 `linear_sum_assignment`, generated 2026-11-20).
#[test]
fn scipy_parity_signed_permutation_k10() {
    const A: &[&[f64]] = &[
        &[
            -1.1, -0.73, -0.78, 0.27, -0.25, 0.13, 0.84, 0.86, 0.48, -0.45,
        ],
        &[
            -0.75, -0.81, -0.34, -0.05, -0.97, -1.13, 0.31, -1.85, -0.18, 0.43,
        ],
        &[
            -0.99, -1.11, -0.76, 0.65, -0.13, -1.87, -0.42, 1.01, 0.98, 0.63,
        ],
        &[
            -0.24, -1.84, 0.17, -0.18, 0.08, 1.54, 0.18, 0.28, 0.61, -0.26,
        ],
        &[
            -0.66, -0.74, 0.77, 0.5, -0.49, 1.15, 0.18, -1.34, 0.61, -0.14,
        ],
        &[
            -1.33, 0.52, -0.34, -0.39, 0.59, -2.19, -1.28, -0.42, 0.25, -0.67,
        ],
        &[
            -1.0, -1.05, -0.12, 0.68, -1.45, -2.08, -0.3, -0.38, -0.91, 0.61,
        ],
        &[
            0.8, -0.56, -0.34, 0.57, -0.43, -1.4, -0.07, -0.9, 0.33, -0.51,
        ],
        &[
            -0.19, 0.52, -0.12, -0.63, -1.01, 1.72, 1.11, -1.5, -1.05, 0.58,
        ],
        &[
            -0.59, 0.02, 0.81, 0.13, -0.13, -0.47, -0.09, 0.39, 1.73, 1.07,
        ],
        &[
            -0.2, 0.92, 0.12, -1.48, -0.11, 0.99, -0.6, 0.94, -0.31, 0.03,
        ],
        &[
            -1.19, 2.07, 0.45, 1.01, -0.45, -1.46, 1.21, -0.71, 1.65, -0.17,
        ],
    ];
    const REF: &[&[f64]] = &[
        &[
            -1.32, -0.12, -0.16, 0.34, -1.46, 0.41, 1.08, -0.33, -0.73, -1.02,
        ],
        &[
            -0.27, 0.07, -1.35, -0.66, -0.83, -0.47, -1.46, -1.13, 0.14, -1.57,
        ],
        &[
            -0.9, 0.45, -2.04, 0.77, -1.06, -0.2, 0.91, 0.17, 0.33, -1.14,
        ],
        &[
            -0.59, -0.21, 1.66, 0.21, -0.48, -0.05, 0.85, -0.27, -0.45, -2.7,
        ],
        &[
            0.24, 0.5, 0.71, -0.27, -0.81, 0.11, -1.33, -0.45, -0.42, 0.02,
        ],
        &[
            -0.57, -0.32, -2.63, 0.0, -1.85, 0.67, -0.6, 0.23, 0.62, 0.62,
        ],
        &[
            0.06, 0.86, -2.17, -0.77, -0.79, -0.52, -0.01, -1.56, 0.3, -1.55,
        ],
        &[0.23, 0.3, -1.35, 0.47, 0.51, 0.45, -0.74, -0.5, -0.06, -0.7],
        &[
            -0.37, -0.72, 1.79, -0.95, 0.1, -0.6, -1.69, -0.8, -1.04, 0.78,
        ],
        &[
            0.83, 0.26, -0.38, 1.92, -0.91, -1.13, 0.41, 0.35, 0.04, 0.13,
        ],
        &[
            0.04, -2.12, 1.33, -0.14, 0.14, -0.46, 1.0, -0.09, 0.11, 1.03,
        ],
        &[
            0.24, 1.13, -1.98, 1.36, -1.43, -0.31, -0.72, -0.09, -1.24, 2.23,
        ],
    ];
    check_signed_permutation(
        A,
        REF,
        &[2, 3, 5, 8, 0, 9, 7, 4, 6, 1],
        &[1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0],
        3.408_929_450_722_029_6,
    );
}

fn check_rotation_only(a: &[&[f64]], reference: &[&[f64]], expected: &[&[f64]]) {
    let (a, reference) = (from_rows(a), from_rows(reference));
    let aln = procrustes::rotation_only(a.as_ref(), reference.as_ref(), true).unwrap();
    for (i, row) in expected.iter().enumerate() {
        for (j, &want) in row.iter().enumerate() {
            assert!(
                (aln.rotation[(i, j)] - want).abs() < 1e-10,
                "R[{i},{j}] = {} want {want}",
                aln.rotation[(i, j)]
            );
        }
    }
}

/// 3×3 determinant by cofactor expansion along the first row.
fn det3(r: &Mat<f64>) -> f64 {
    r[(0, 0)] * (r[(1, 1)] * r[(2, 2)] - r[(1, 2)] * r[(2, 1)])
        - r[(0, 1)] * (r[(1, 0)] * r[(2, 2)] - r[(1, 2)] * r[(2, 0)])
        + r[(0, 2)] * (r[(1, 0)] * r[(2, 1)] - r[(1, 1)] * r[(2, 0)])
}

// SciPy reference values (scipy 1.18.1 `Rotation.align_vectors`, generated 2026-11-20).
#[test]
fn scipy_parity_rotation_only_proper() {
    const A: &[&[f64]] = &[
        &[0.35, 0.82, 0.33],
        &[-1.3, 0.91, 0.45],
        &[-0.54, 0.58, 0.36],
        &[0.29, 0.03, 0.55],
        &[-0.74, -0.16, -0.48],
        &[0.6, 0.04, -0.29],
    ];
    const REF: &[&[f64]] = &[
        &[-0.32, 0.71, 0.58],
        &[-0.77, 0.97, -0.97],
        &[-0.45, 0.63, -0.28],
        &[-0.47, -0.18, 0.43],
        &[0.28, -0.04, -0.89],
        &[0.44, -0.06, 0.5],
    ];
    const R: &[&[f64]] = &[
        &[
            0.244_470_442_886_671_25,
            -0.157_479_380_812_081_5,
            0.956_783_385_711_644_8,
        ],
        &[
            -0.070_301_464_345_997_04,
            0.981_248_467_256_667_3,
            0.179_469_077_050_196_88,
        ],
        &[
            -0.967_104_909_854_976_9,
            -0.111_138_157_828_373_29,
            0.228_815_216_296_714_59,
        ],
    ];
    let o = procrustes::orthogonal(from_rows(A).as_ref(), from_rows(REF).as_ref(), true).unwrap();
    assert!(det3(&o.rotation) > 0.0);
    check_rotation_only(A, REF, R);
}

// SciPy reference values (scipy 1.18.1 `Rotation.align_vectors`, generated 2026-11-20).
#[test]
fn scipy_parity_rotation_only_reflection() {
    const A: &[&[f64]] = &[
        &[0.19, -0.52, -0.41],
        &[-2.44, 1.8, 1.14],
        &[-0.33, 0.77, 0.28],
        &[-0.55, 0.98, -0.31],
        &[-0.33, -0.79, 0.45],
        &[-0.1, 0.55, -0.61],
    ];
    const REF: &[&[f64]] = &[
        &[0.25, -0.51, 0.35],
        &[-1.04, 3.01, -0.48],
        &[-0.14, 0.69, -0.53],
        &[0.4, 1.02, -0.53],
        &[-0.64, -0.12, 0.82],
        &[0.64, 0.32, -0.3],
    ];
    const R: &[&[f64]] = &[
        &[
            0.780_164_260_809_508_4,
            -0.440_156_925_321_342_76,
            0.444_528_522_422_595_1,
        ],
        &[
            0.583_850_440_194_796_9,
            0.767_482_096_057_083,
            -0.264_744_963_533_149_5,
        ],
        &[
            -0.224_638_353_002_989_18,
            0.466_082_732_273_454_6,
            0.855_747_916_758_560_4,
        ],
    ];
    // The unconstrained optimum is a reflection, so this case exercises the flip.
    let o = procrustes::orthogonal(from_rows(A).as_ref(), from_rows(REF).as_ref(), true).unwrap();
    assert!(det3(&o.rotation) < 0.0);
    check_rotation_only(A, REF, R);
}
