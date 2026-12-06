# Changelog

All notable changes to this crate will be documented in this file.

## [0.1.2] — 2026-12-06

- Fixed: `orthogonal` and `rotation_only` returned `Ok` with a NaN rotation
  when the SVD of `aᵀ·reference` failed. They now return the new
  `ProcrustesError::SvdFailed`. This covers NaN/inf input with
  `check_finite = false` and finite entries above about 1e154 that overflow
  the product, even with `check_finite = true`. `generalized` passes the error
  up instead of looping to `max_iters` with a NaN consensus.
- Fixed: `residual_frobenius` of `orthogonal`/`rotation_only`, `signed_permutation`
  and `sign_align` is now summed directly. The old shortcut
  `‖a‖² + ‖ref‖² − 2·⟨·⟩` cancelled to an absolute floor of about
  `1.5e-8·‖a‖` and clamped negative noise to 0, so near-exact fits read as noise
  or exactly 0, and NaN input read as a perfect fit (0). NaN input now gives a
  NaN residual. `OrthogonalAlignment::residual_frobenius` now costs `O(M·K²)`.
  The residual pins in `tests/bit_parity.rs` moved by 3, 150 and 29 327 ULPs.
- Fixed: `GpaOptions::tol` is relative: GPA stops once
  `‖M_t − M_{t-1}‖_F ≤ tol · ‖M_t‖_F`. With the absolute test, inputs with
  `‖M‖` around 1e6 or more never converged. The `procrustes_form` zero check
  now rejects only all-zero inputs.
- Fixed: the Jonker-Volgenant scan treated reduced costs within `f64::EPSILON`
  as ties, which could return a non-optimal assignment on small-scale data
  (K ≥ 4). Ties are now exact.
- Changed: the SVD in `orthogonal`/`rotation_only` and the determinant in
  `rotation_only` run serially (`Par::Seq`), like the crate's matmuls, instead
  of under faer's global parallelism. The bit-parity pins did not move.
- Docs: `OrthogonalAlignment::scale` is defined for both producers;
  `GpaAlignment::aligned` is aligned to the previous consensus; the README
  convention covers every alignment function; the bit-parity pins are tied to
  the runner's SIMD level.
- `benchmarks/` is excluded from the published package.
- `faer` is pulled with `default-features = false, features = ["std"]`. The crate never used faer's `rayon`, `sparse-linalg`, `rand` or `npy` features; dropping them removes 65 packages from the dependency tree.

## [0.1.1] — 2026-05-04

- Added: `generalized(matrices, opts) -> Result<GpaAlignment, _>` — iterative
  consensus alignment of `N` matrices. Public surface: `generalized`,
  `GpaAlignment`, `GpaOptions`, `GpaInit`, `InnerAligner`. Inner aligner is
  configurable (`Orthogonal` / `SignedPermutation` / `RotationOnly`); init
  is `FirstMatrix` (default) or `Mean`; supports per-matrix scalar weights
  and optional Procrustes-form pre-scaling. Convergence on consensus drift,
  default `tol = 1e-10`, `max_iters = 100`.
- Added: `ProcrustesError::InvalidOptions(&'static str)` variant for options
  validation errors in `generalized`.
- Added: Jonker-Volgenant `O(K³)` fast path inside `signed_permutation` for
  `K ≥ 4` (brute force kept for `K ≤ 3`). Public signature unchanged.
  Both paths return the global optimum; permutation at exact cost ties is
  implementation-defined.
- Added: `LICENSE-THIRDPARTY` documenting the MIT-licensed JV core ported
  from `Antti/lapjv-rust` v0.3.0.
- Out of scope (deferred to `0.2.0+` on user request): `ndarray` / `nalgebra`
  adapter feature flags. File an issue if needed.
- Added: `sign_align(a, reference, check_finite) -> Result<SignAlignment, _>`
  for sign-only alignment (degenerate `signed_permutation` with identity
  permutation). `O(M·K)`, intended for PLS bootstrap and similar workflows
  where column order is canonical. Result exposes `signs` and eager
  `residual_frobenius` (un-squared, matching `SignedPermutationAlignment`).
- Added: `rotation_only(a, reference, check_finite) -> Result<OrthogonalAlignment, _>` —
  orthogonal Procrustes restricted to `SO(K)` (proper rotations,
  `det(R) = +1`). Flips the last column of `U` from the SVD when the
  unconstrained rotation is a reflection. `orthogonal` is unchanged.
- Added: Criterion-based wall-time benches in `benches/alignment.rs` covering
  all four alignment entry points (`orthogonal`, `rotation_only`,
  `signed_permutation`, `sign_align`) over `K ∈ {2, 3, 4, 6, 10, 16}` at
  `M = 32`. The `signed_permutation` sweep crosses `BRUTE_FORCE_CUTOFF` so
  the brute-force and Jonker-Volgenant paths are both exercised. CI runs
  `cargo bench --no-run --locked` as a compile-check; actual measurements
  are local-only (runners are too noisy).
- `deny.toml` introduced (advisories / licenses / bans / sources). CI runs
  `cargo deny check` with `continue-on-error: true` for one release cycle;
  promote to required in `0.1.3` or `0.2.0`.

## [0.1.0] — 2026-05-02

Initial release. Public surface: `orthogonal`, `signed_permutation`, plus result and error types. Faer 0.24 in the public API.
