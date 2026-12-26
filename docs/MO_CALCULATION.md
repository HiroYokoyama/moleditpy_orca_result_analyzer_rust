# How Molecular Orbitals Are Evaluated

Reference for `crates/orca_mo_rs/src/mo_engine.rs` (Rust grid evaluator) and `orca_result_analyzer_rust/mo_engine.py` (Python wrapper, cube I/O, and compatibility layer), which evaluate molecular orbitals parsed from ORCA `.out` files on a 3-D grid and write Gaussian `.cube` files.

The goal is that anyone changing either the Rust crate or the Python wrapper can verify correctness numerically against independent references rather than by eye — see [Verification and reference agreement](#5-verification-and-reference-agreement-s-through-i).

## 1. Overview and supported shells

A molecular orbital is evaluated as a linear combination of atom-centred contracted Gaussian basis functions:

```
psi_i(r) = sum_mu  C[mu][i] * phi_mu(r)
```

`C` comes from ORCA's `MOLECULAR ORBITALS` block (`crates/orca_parser_rs/src/parser.rs`, requiring `!PrintMOs` or `Print[P_MOs] 1`), and each `phi_mu` is built from the `BASIS SET IN INPUT FORMAT` block (`!PrintBasis` or `Print[P_Basis] 2`). `BasisSetEngine.evaluate_mo_on_grid` delegates grid evaluation to Rust `orca_mo_rs::BasisSetEngineRust`, which parallelizes grid points with Rayon and applies a distance cutoff (`exp(-alpha_min * r^2) < 1e-15`).

### Supported shell types (`S` through `I`)

ORCA uses pure spherical harmonics for all `l >= 2`:

| `type` | Shell | Count | Order |
|---|---|---|---|
| 0 | S | 1 | — |
| 1 | P | 3 | `px, py, pz` (canonical; ORCA prints `pz, px, py`) |
| 2 | D (spherical) | 5 | `m = 0, +1, −1, +2, −2` |
| 3 | F (spherical) | 7 | `m = 0, +1, −1, +2, −2, +3, −3` |
| 4 | G (spherical) | 9 | `m = 0, +1, −1, …, +4, −4` |
| 5 | H (spherical) | 11 | `m = 0, +1, −1, …, +5, −5` |
| 6 | I (spherical) | 13 | `m = 0, +1, −1, …, +6, −6` |

### Refusing unsupported basis sets

Shells beyond `I` (`K` and higher, `l >= 7`) are parsed by letter in `orca_parser_rs` (`S P D F G H I K`) so the engine refuses them by name:

- Both `orca_result_analyzer_rust/mo_engine.py` (`_precompute_shells`) and `orca_mo_rs` (`BasisSetEngineRust::new`) refuse `l >= 7` with `UnsupportedBasisError` / `ValueError` instead of skipping the shell.
- `mo_analysis` also checks `len(coeffs) == engine.n_basis` and refuses mismatches with an explicit dialog rather than silently truncating the vector.

## 2. Mathematical formulation

### Cartesian Gaussian primitives

A primitive of angular momentum `(l, m, n)` with `L = l + m + n` is

```
g(r) = N(alpha, l, m, n) * x^l y^m z^n * exp(-alpha * r^2)
```

`normalization_prefactor` (in `crates/orca_mo_rs/src/mo_engine.rs`) computes `N` so that `integral |g|^2 dV = 1`:

```
N = (2*alpha/pi)^(3/4) * sqrt( (8*alpha)^L * l! m! n! / ((2l)! (2m)! (2n)!) )
```

### Spherical solid harmonics (`build_sph_defs`)

Real solid harmonics `r^l Y_lm` (without Condon–Shortley phase) are written as polynomials in raw Cartesian monomials. `build_sph_defs` divides each raw monomial coefficient by `n_cart_part(l, m, n)` and normalizes against the closed-form intra-shell overlap `angular_overlap`:

```
S(a, b) = 2^L * (A-1)!! (B-1)!! (C-1)!! * n_cart_part(a) * n_cart_part(b)
```

where `A = a_x + b_x` (zero if any of `A, B, C` is odd). The `d` table uses exact `3.0_f64.sqrt() / 2.0` for `d(x^2-y^2)`.

`orca_result_analyzer_rust/mo_engine.py` also exposes `basis_definitions`, `_angular_overlap`, and `shell["basis_data"]` so all shared analytic `C^T S C = I` tests run unchanged against the Rust-backed `BasisSetEngine`.

## 3. ORCA-specific conventions

### Sign convention (`ORCA_INVERTED_COMPONENTS`)

ORCA defines `m = ±3` (for `l >= 3`) and `m = ±4` (for `l >= 4`, including `h` at `l = 5` and `i` at `l = 6`) with the **opposite sign** to standard real solid harmonics, while `m = ±5` and `m = ±6` are **not** inverted.

After the native `orca_parser_rs::parse_all` pass, `OrcaParser.parse_all` runs the shared `parse_orca_signs` step (one of the steps outside `NATIVE_STEPS`), negating those components via `ORCA_INVERTED_COMPONENTS` and setting `data["orca_sign_fix"] = True`. See also [PySCF #2352](https://github.com/pyscf/pyscf/issues/2352) for the same ORCA `f(±3)` sign convention difference.

### MO table parsing guards

`crates/orca_parser_rs/src/parser.rs` validates every MO row's AO label against `^\d+[spdfghik]` and terminates on `TIMINGS` or `*` banners, matching Python `parser_electronic.py`.

## 4. Grid and cube output

- `CalcWorker` and `CubeWriter` are shared verbatim with the Python ORCA plugin (enforced by `scripts/check_python_sync.py`).
- Cube geometry is in **Bohr** (Z-fastest / C order; `vis._build_grid` reshapes to X-fastest / F order for PyVista `StructuredGrid`). Every Bohr ↔ Angstrom conversion uses `0.529177249`, and negative `NX` voxel counts (Angstrom grids) are honoured.

## 5. Verification and reference agreement (`s` through `i`)

Changes to either Rust crate or Python wrapper must be verified numerically, never by eye:

1. **Rust engine angular shape & nodal cones (`tests/test_mo_engine_shells.py`, `tests/test_mo_engine.py`)**: Every spherical component (`d` through `i`) evaluated by `orca_mo_rs` is compared against `scipy.special.sph_harm_y` (cosine similarity = `1.000000`), with closed-form nodal cones checked for `f(z^3)` (`39.23°`) and `g(z^4)` (`30.56°`, `70.12°`), and `K` (`l=7`) shells verified to raise `UnsupportedBasisError`.
2. **Exact normalization (`tests/test_port_orca.py`)**: Closed-form `_angular_overlap` check to `1e-12`.
3. **Analytic `C^T S C = I` and `orca_plot` cube comparison (`tests/test_mo_orthonormality.py`, `tests/test_mo_reference_orca*.py`)**: All canonical Python ORCA reference tests run directly against the Rust parser and Rust MO engine:

| Job | Basis / shells | `max \|C^T S C - I\|` | Tested cubes (0-based MO) | rel. L2 vs `orca_plot` | Cosine similarity |
|---|---|---|---|---|---|
| `orca_nico4` | `def2-TZVP` / `def2-QZVP` (`f`, `g` on Ni, 293 / 540 MOs) | `3.3e-6` / `3.1e-6` | 41, 42, 246, 247 / 468, 471 | `1.4e-5` – `4.5e-5` | `>= 1 - 1e-9` |
| `orca_hi_ecp` | `def2-TZVP` + def2 ECP (HI, 26e⁻) | `1.7e-6` | 13, 14 | `2.2e-6` | `>= 1 - 1e-11` |
| `orca_ch2_triplet` | UKS triplet CH₂ (α & β) | `< 1e-5` | α 4, 5 / β 3, 4 | `< 5e-5` | `> 0.99999999` |
| `orca_h2o_631gd` | `6-31G(d)` (18 MOs) | `< 2e-5` | 4, 5, 10, 15 | `< 5e-5` | `> 0.99999999` |
| `orca_h2o_ccpv5z` | `cc-pV5Z` (`h`, `l=5`, 201 MOs) | `< 5e-5` | 4, 5, 99, 194 | `< 1.2e-4` | `> 0.99999999` |
| `orca_h2o_ccpv6z` | `cc-pV6Z` (`h` & `i`, `l=6`, 322 MOs) | `3.2e-5` | 4, 5, 100, 181 (`h`-max), 200, 289 (`i`-max) | `9.6e-5` (MO 289) | `0.9999999954` (MO 289) |

## 6. Historical bugs

Recorded so regressions in subtle, visually plausible failure modes stay visible:

- **Sync from 5.4.1 to 5.8.1 (fixed in 5.8.1)**:
  - **Missing ORCA `f`/`g`/`h`/`i` sign conversion**: Until 5.8.1 the Rust plugin lacked `parse_orca_signs`, leaving `m = ±3, ±4` inverted on `def2-TZVP`/`QZVP` and larger basis sets.
  - **Missing `h`/`i` shells & `d(x^2-y^2)` rounding**: `orca_mo_rs` stopped at `G` (`l = 4`) and used `0.866025` instead of `3.0_f64.sqrt() / 2.0`.
  - **Short last MO blocks**: `orca_parser_rs` lacked the AO-label filter and `*` terminator, allowing population-analysis rows into 1–2 column last MO blocks.
  - **Fractional HOMO/LUMO & Hartree-to-eV constant**: Synced `0.1` occupation threshold and CODATA `27.211386` from Python 5.6.0.
- **Inherited from earlier ORCA plugin versions (fixed in 3.12.0–4.1.3)**: Touching fixed-width MO coefficients, multi-job basis/MO mixing, `f`/`g` spherical harmonic normalization errors (`f(z^3)` nodal cone `28.6°` instead of `39.23°`, `g(+2)` ≈ 2× `g(+1)`), silent shell skipping, and Angstrom-flagged cube scaling.
