//! Parity of `generalized` with qc-procrustes `generalized()`
//! (<https://github.com/theochem/procrustes>, `pip install qc-procrustes`).
//!
//! The two implementations start from different seeds and stop on different
//! criteria, so both are run to a tight convergence and compared at the fixed
//! point. A GPA fixed point is unique only up to one global orthogonal
//! transform, so the consensus is compared after one `orthogonal` alignment
//! onto the reference consensus.

/* Recipe (Python ≥ 3.10, scipy ≥ 1.10, qc-procrustes 1.1.3). Inputs are
   rounded to two decimals so the literals are exact.

   import numpy as np
   from scipy.stats import ortho_group
   from procrustes import generalized
   np.set_printoptions(precision=17, floatmode='unique')
   rng = np.random.default_rng(0)
   base = rng.standard_normal((6, 3))
   inputs = [((base + 0.1 * rng.standard_normal((6, 3)))
              @ ortho_group.rvs(3, random_state=rng)).round(2) for _ in range(4)]
   aligned, err = generalized(inputs, ref=None, tol=1e-30, n_iter=10000)
   print("inputs =", [x.tolist() for x in inputs])
   print("consensus =", np.mean(aligned, axis=0).tolist())
*/

use procrustes::{generalized, GpaOptions, InnerAligner, Mat, MatRef};

/// `rows.len() × rows[0].len()` matrix from row-major literals.
fn from_rows(rows: &[&[f64]]) -> Mat<f64> {
    Mat::<f64>::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

// qc-procrustes reference values (qc-procrustes 1.1.3, generated 2026-11-20).
#[test]
fn gpa_parity_qc_procrustes_4n_6m_3k() {
    const INPUTS: &[&[&[f64]]] = &[
        &[
            &[0.33, 0.43, 0.36],
            &[-0.25, 0.66, 0.29],
            &[-0.25, -1.44, 1.15],
            &[-0.01, 0.74, -1.32],
            &[-0.22, -0.31, -2.72],
            &[-0.34, 0.28, -0.79],
        ],
        &[
            &[-0.68, 0.45, 0.22],
            &[-0.6, -0.02, -0.2],
            &[0.84, 0.88, -1.1],
            &[-0.15, -0.94, 1.17],
            &[1.26, -1.75, 1.51],
            &[-0.13, -0.88, 0.51],
        ],
        &[
            &[0.26, 0.04, -0.83],
            &[0.65, 0.09, -0.37],
            &[-1.65, 0.87, 0.12],
            &[1.06, -0.87, 0.56],
            &[0.78, -1.74, 1.95],
            &[0.75, -0.23, 0.39],
        ],
        &[
            &[-0.63, 0.39, 0.02],
            &[-0.61, -0.03, 0.5],
            &[1.38, 0.78, 0.23],
            &[-0.85, -1.2, -0.63],
            &[-0.06, -2.21, -1.43],
            &[-0.4, -0.83, -0.02],
        ],
    ];
    const CONSENSUS: &[&[f64]] = &[
        &[
            0.395_894_945_394_747_46,
            0.555_788_876_851_332_2,
            0.362_531_546_410_306_05,
        ],
        &[
            -0.169_389_520_665_346_4,
            0.664_137_400_155_757_6,
            0.217_140_927_340_544_55,
        ],
        &[
            -0.163_161_304_175_003_96,
            -1.376_846_146_032_776_3,
            1.054_332_631_048_038_8,
        ],
        &[
            0.022_989_214_384_048_72,
            0.688_152_942_903_701_2,
            -1.359_452_969_342_918_7,
        ],
        &[
            -0.195_166_320_239_739_5,
            -0.297_330_831_732_994_6,
            -2.660_853_764_922_005,
        ],
        &[
            -0.322_951_331_632_857_3,
            0.410_751_243_319_743_1,
            -0.766_567_756_004_199_5,
        ],
    ];

    let mats: Vec<Mat<f64>> = INPUTS.iter().map(|m| from_rows(m)).collect();
    let mat_refs: Vec<MatRef<'_, f64>> = mats.iter().map(Mat::as_ref).collect();
    let opts = GpaOptions {
        inner: InnerAligner::Orthogonal,
        tol: 1e-14,
        max_iters: 1000,
        ..Default::default()
    };
    let aln = generalized(&mat_refs, opts).unwrap();
    assert!(aln.converged);

    let expected = from_rows(CONSENSUS);
    let r = procrustes::orthogonal(aln.consensus.as_ref(), expected.as_ref(), true).unwrap();
    let got = &aln.consensus * &r.rotation;
    let mut worst = 0.0_f64;
    for i in 0..expected.nrows() {
        for j in 0..expected.ncols() {
            worst = worst.max((got[(i, j)] - expected[(i, j)]).abs());
        }
    }
    assert!(worst < 1e-10, "max |consensus · R − expected| = {worst:e}");
}
