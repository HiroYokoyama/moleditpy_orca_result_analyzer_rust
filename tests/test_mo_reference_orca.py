"""
tests/test_mo_reference_orca.py

The plugin's orbitals checked against ORCA itself, on a molecule whose orbitals
carry real f and g weight: Ni(CO)4, B3LYP, ORCA 6.1.1, def2-TZVP (f on Ni) and
def2-QZVP (g on Ni), Td geometry from gas-phase electron diffraction.

Reference files (tests/sample_outputs/mo_reference/orca_nico4/, gzip-compressed,
contents unchanged):

- nico4_tzvp.out / nico4_qzvp.out: the jobs, printed with Print[P_Basis] 2 and
  Print[P_MOs] 1 (all 293 / 540 orbitals, six-decimal coefficients).
- nico4_*.molden.input: the same orbitals written by orca_2mkl (12 decimals).
- nico4_*.moNNNa.cube: orca_plot cubes, 40x40x40, 0-based MO numbers. TZVP:
  41 (HOMO), 42 (LUMO), 246 and 247 (two of the t2 set that is the only
  f-dominated virtual set, Ni f weight 0.79). QZVP: 41, 42, 468 (Ni g 0.45, t2)
  and 471 (Ni g 0.32, e).

Benzene (test_mo_basis_agreement) could not test f/g accuracy, because its
f and g functions carry under 0.5% of any occupied orbital. Here they dominate
the chosen virtual orbitals, so a wrong f or g component shows up in every
check below.

Every orbital goes through the plugin's normal path: OrcaParser on the output,
then MODialog.get_engine (the dialog's own Angstrom -> Bohr shell conversion and
BasisSetEngine), then the coefficient vector the dialog passes to CalcWorker
(mo_coeffs[key]["coeffs"][*]["coeff"], with each p block permuted from ORCA's
pz, px, py print order into the engine's canonical px, py, pz) into
evaluate_mo_on_grid.

Measured on this data (full grids; the tests use every 4th z plane, and every
2nd point along each axis for the negative checks):

(a) C^T S C over the engine's own basis (S analytic, Obara-Saika), all orbitals.
    ORCA prints six decimals (rounding 5e-7 per coefficient):
      TZVP 293 MOs: max |C^T S C - I| = 3.3e-6   (occupied block 3.3e-6)
      QZVP 540 MOs: max |C^T S C - I| = 3.1e-6   (occupied block 2.9e-6)
    Tolerance 1e-5. With the f/g sign conversion undone (coefficients as ORCA
    printed them, 18 / 74 basis functions):
      TZVP 1.75 (occupied 5.2e-3);  QZVP 14.9 (occupied 7.9e-3).

(b) Against orca_plot's cubes, on the grid the cube header states:
                max|diff|  max|cube|  rel L2    cosine
      TZVP  41  1.9e-5     0.888      1.9e-5    1 - 2e-10
      TZVP  42  8.3e-6     0.560      1.4e-5    1 - 1e-10
      TZVP 246  2.0e-5     0.581      3.0e-5    1 - 4e-10
      TZVP 247  2.0e-5     0.571      2.9e-5    1 - 4e-10
      QZVP  41  1.5e-5     0.958      1.7e-5    1 - 1e-10
      QZVP  42  1.1e-5     0.530      1.7e-5    1 - 1e-10
      QZVP 468  1.6e-5     0.891      2.2e-5    1 - 2e-10
      QZVP 471  2.5e-5     0.494      4.5e-5    1 - 1e-9
    On the tested sample the same figures are max|diff| 8.3e-6 to 2.5e-5 and
    rel L2 1.5e-5 to 5.2e-5.
    Tolerances: max|diff| 1e-4, rel L2 1e-4, cosine 1 - 1e-7. No sign flip is
    allowed: orca_plot evaluates the very vector the .out prints, so its phase
    is fixed, and the cosine must be positive.
    The residual sits next to the Ni nucleus and comes from the header, which
    prints the spacing 0.525650718 Bohr as 0.525651: by the last plane the
    stated grid is 1.1e-5 Bohr off ORCA's. The grid is symmetric about Ni at the
    origin (the cube's atoms are Td about it), so its exact spacing is
    -2*origin/(n-1); on that grid max|diff| falls to <= 2.5e-6 and rel L2 to
    <= 7.8e-6, the rounding of the six-decimal coefficients (tolerances 5e-6,
    1.5e-5). With the sign conversion undone, rel L2 is 0.0024-0.0115 for the
    HOMO/LUMO and 0.69-1.48 for the f/g orbitals (cosine down to -0.08 for
    QZVP 471); on the coarse sample 0.0017-0.011 and 0.60-1.49.

(c) Against orca_2mkl's Molden files. After reordering Molden's p (x, y, z)
    to ORCA's (z, x, y) -- d, f and g are m = 0, +1, -1, ... in both -- the
    Molden coefficients equal ORCA's printed ones to 5.0e-7 for every orbital
    of both jobs, i.e. orca_2mkl writes ORCA's own sign convention, and the
    parsed vectors equal them to 5.0e-7 once the parser's f(+-3), g(+-3),
    g(+-4) conversion is undone; without undoing it they differ by up to 1.42
    (TZVP) and 1.57 (QZVP) on exactly those components. Energies agree to
    5.0e-6 Eh (the .out's five decimals), occupations exactly.
    Grid: the 12-decimal Molden vectors through the same engine on the exact
    grid match the cubes to max|diff| <= 5.9e-7 and rel L2 <= 1.5e-6, the
    cubes' own print precision (%.5E); tolerances 1e-6 and 3e-6.
    Checked once outside this suite: the Molden Analyzer (0.3.0 code), reading
    the Molden files with its own [GTO] reader, gives grid values within
    2.5e-6 (rel L2 <= 7.7e-6) of this plugin's .out path for all eight MOs.

The sign conversion was checked against this module by removing
parse_orca_signs from PARSE_STEPS in a scratch copy: every check that reads the
parser's vectors then fails -- C^T S C off by 1.75 (TZVP) and 14.9 (QZVP),
max|diff| against the cubes 9.0e-4 to 1.6e-3 (HOMO/LUMO) and 0.51 to 0.80
(f/g orbitals), the Molden coefficients off by 1.42 and 1.57. Only
test_molden_vectors_reproduce_the_cubes, which never reads the parser's
vectors, still passes.
"""

import gzip
import os
import sys
import unittest
from math import pi
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_harness
from _parser_loader import load_standalone_parser

M = gui_harness.load_isolated("mo_analysis")
OrcaParser = load_standalone_parser("orca_parser_mo_reference").OrcaParser

_REF = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "sample_outputs",
    "mo_reference",
    "orca_nico4",
)
_CUBE_MOS = {"tzvp": (41, 42, 246, 247), "qzvp": (41, 42, 468, 471)}
# Orbitals whose character is set by the Ni f (TZVP) or g (QZVP) functions.
_HIGH_L_MOS = {"tzvp": (246, 247), "qzvp": (468, 471)}
_MAX_L = {"tzvp": 3, "qzvp": 4}
_N_BASIS = {"tzvp": 293, "qzvp": 540}

# ORCA's components that are the negatives of the standard real harmonics.
_INVERTED = {"f+3", "f-3", "g+3", "g-3", "g+4", "g-4"}
_NCOMP = {"s": 1, "p": 3, "d": 5, "f": 7, "g": 9}

_ORTHO_TOL = 1e-5  # six printed decimals; measured 3.3e-6
_CUBE_MAX_TOL = 1e-4  # header grid; measured <= 2.5e-5
_CUBE_REL_TOL = 1e-4  # measured <= 4.5e-5 (full grid), 5.2e-5 (sample)
_CUBE_COS_TOL = 1e-7  # 1 - cosine; measured <= 1e-9
_EXACT_MAX_TOL = 5e-6  # exact grid, .out vector; measured <= 2.5e-6
_EXACT_REL_TOL = 1.5e-5  # measured <= 7.8e-6
_MOLDEN_COEF_TOL = 5.0e-7 + 1e-12  # half a unit of the .out's sixth decimal
_MOLDEN_MAX_TOL = 1e-6  # Molden vector, exact grid; measured <= 5.9e-7
_MOLDEN_REL_TOL = 3e-6  # measured <= 1.5e-6

_cache = {}


def _cached(key, build):
    if key not in _cache:
        _cache[key] = build()
    return _cache[key]


def _read_text(name):
    with gzip.open(os.path.join(_REF, name + ".gz"), "rt", encoding="utf-8") as fh:
        return fh.read()


def _job(tag):
    """Parser and engine for one job, built the way the MO dialog builds them."""

    def build():
        parser = OrcaParser()
        name = f"nico4_{tag}.out"
        parser.load_from_memory(_read_text(name), name)
        host = SimpleNamespace(parent_dlg=SimpleNamespace(parser=parser))
        engine = M.MODialog.get_engine(host)
        return parser, engine

    return _cached(("job", tag), build)


def _keys(parser):
    mos = parser.data["mo_coeffs"]
    return sorted(mos, key=lambda k: mos[k]["id"])


def _canonical(engine, values):
    """ORCA-order coefficients in the engine's canonical component order.

    ORCA prints p shells pz, px, py; the shared engine evaluates px, py, pz,
    so each p block is permuted by [1, 2, 0] -- the permutation the dialog
    applies in mo_analysis.canonical_mo_coeffs, written out here so these
    checks stay independent of it. *values* is one MO vector or a matrix
    whose rows are basis functions.
    """
    out = np.array(values, dtype=float, copy=True)
    for shell in engine.shells:
        if shell["type"] == 1:
            start = shell["start_idx"]
            out[start : start + 3] = out[start : start + 3][[1, 2, 0]]
    return out


def _vector(tag, mo):
    """The coefficient vector the dialog hands CalcWorker for restricted MO *mo*."""
    parser, engine = _job(tag)
    rows = parser.data["mo_coeffs"][f"{mo}_restricted"]["coeffs"]
    return _canonical(engine, [r["coeff"] for r in rows])


def _printed_signs(parser):
    """+-1 per basis function from ORCA's own row labels (not the parser's table)."""
    rows = parser.data["mo_coeffs"][_keys(parser)[0]]["coeffs"]
    return np.array(
        [-1.0 if r["orb"].lstrip("0123456789") in _INVERTED else 1.0 for r in rows]
    )


# --------------------------------------------------------------------------
# Analytic overlap of the engine's basis functions
# --------------------------------------------------------------------------


def _overlap_1d(l_a, l_b, a, b, ca, cb):
    """Obara-Saika table S[i, j] (i <= l_a, j <= l_b) for all primitive pairs."""
    p = a[:, None] + b[None, :]
    xpa = (a[:, None] * ca + b[None, :] * cb) / p - ca
    xpb = xpa + ca - cb
    s = np.zeros((l_a + 1, l_b + 1) + p.shape)
    s[0, 0] = np.sqrt(pi / p)
    for i in range(l_a + 1):
        for j in range(l_b + 1):
            if i == 0 and j == 0:
                continue
            if i > 0:
                v = xpa * s[i - 1, j]
                if i > 1:
                    v = v + (i - 1) / (2 * p) * s[i - 2, j]
                if j > 0:
                    v = v + j / (2 * p) * s[i - 1, j - 1]
            else:
                v = xpb * s[i, j - 1]
                if j > 1:
                    v = v + (j - 1) / (2 * p) * s[i, j - 2]
            s[i, j] = v
    return s


def _shell_tables(engine):
    """Per shell: centre, exponents, its Cartesian monomials and each function's weights on them.

    The engine folds contraction, primitive normalization and the spherical
    combination into comp["coeffs"], so a basis function is exactly
    sum over comps and primitives of coeffs[k] x^l y^m z^n exp(-alpha_k r^2).
    """
    tables = []
    for sh in engine.shells:
        monos = sorted({(c["l"], c["m"], c["n"]) for f in sh["basis_data"] for c in f})
        index = {m: i for i, m in enumerate(monos)}
        weights = np.zeros((len(sh["basis_data"]), len(monos), len(sh["exps"])))
        for fi, function in enumerate(sh["basis_data"]):
            for comp in function:
                weights[fi, index[(comp["l"], comp["m"], comp["n"])]] += comp["coeffs"]
        tables.append(
            (
                np.asarray(sh["center"], float),
                np.asarray(sh["exps"], float),
                np.array(monos),
                weights,
                sh["start_idx"],
            )
        )
    return tables


def _overlap_matrix(engine):
    tables = _shell_tables(engine)
    s = np.zeros((engine.n_basis, engine.n_basis))
    for ia, (ca, a, ma, wa, sa) in enumerate(tables):
        for cb, b, mb, wb, sb in tables[ia:]:
            p = a[:, None] + b[None, :]
            prim = np.exp(-(a[:, None] * b[None, :] / p) * np.sum((ca - cb) ** 2))
            prim = prim[None, None]
            for k in range(3):
                table = _overlap_1d(
                    int(ma[:, k].max()), int(mb[:, k].max()), a, b, ca[k], cb[k]
                )
                prim = prim * table[ma[:, k][:, None], mb[:, k][None, :]]
            block = np.einsum("imk,mMkq,jMq->ij", wa, prim, wb)
            s[sa : sa + wa.shape[0], sb : sb + wb.shape[0]] = block
            s[sb : sb + wb.shape[0], sa : sa + wa.shape[0]] = block.T
    return s


def _gram_deviation(tag, signs=None):
    """max |C^T S C - I| over all orbitals, and over the occupied block."""

    def build():
        return _overlap_matrix(_job(tag)[1])

    parser, engine = _job(tag)
    overlap = _cached(("overlap", tag), build)
    keys = _keys(parser)
    c = np.array(
        [[r["coeff"] for r in parser.data["mo_coeffs"][k]["coeffs"]] for k in keys]
    ).T
    if signs is not None:
        c = c * signs[:, None]
    c = _canonical(engine, c)
    dev = np.abs(c.T @ overlap @ c - np.eye(c.shape[1]))
    nocc = sum(1 for k in keys if parser.data["mo_coeffs"][k]["occ"] > 0.1)
    return float(dev.max()), float(dev[:nocc, :nocc].max())


# --------------------------------------------------------------------------
# Cubes
# --------------------------------------------------------------------------


def _cube(tag, mo):
    """orca_plot cube: origin, counts, axis vectors (Bohr), values in file order."""

    def build():
        lines = _read_text(f"nico4_{tag}.mo{mo}a.cube").splitlines()
        first = lines[2].split()
        n_atoms = int(first[0])
        origin = np.array([float(v) for v in first[1:4]])
        header = [lines[i].split() for i in (3, 4, 5)]
        counts = tuple(int(h[0]) for h in header)
        axes = np.array([[float(v) for v in h[1:4]] for h in header])
        atoms = np.array(
            [[float(v) for v in lines[6 + i].split()[2:5]] for i in range(abs(n_atoms))]
        )
        start = 6 + abs(n_atoms)
        orbital = None
        if n_atoms < 0:  # an orbital cube: one more line, "count index..."
            orbital = [int(v) for v in lines[start].split()[1:]]
            start += 1
        values = np.array(" ".join(lines[start:]).split(), dtype=float)
        return {
            "origin": origin,
            "counts": counts,
            "axes": axes,
            "atoms": atoms,
            "orbital": orbital,
            "values": values,
        }

    return _cached(("cube", tag, mo), build)


def _sample(cube, coarse=False):
    """Indices (file order) of the sampled grid points.

    Every 4th z plane in full (z = 0, 4, ..., 36: a quarter of the grid,
    including the plane beside Ni where the residual peaks); for the negative
    checks, which miss by orders of magnitude, every 2nd point along each axis.
    """
    index = np.indices(cube["counts"]).reshape(3, -1).T
    keep = np.all(index % 2 == 0, axis=1) if coarse else index[:, 2] % 4 == 0
    return np.flatnonzero(keep)


def _points(cube, exact=False, coarse=False):
    """Sampled grid points in Bohr, in file order (z fastest)."""
    index = np.indices(cube["counts"]).reshape(3, -1).T[_sample(cube, coarse)]
    if not exact:
        return cube["origin"] + index @ cube["axes"]
    step = -2.0 * cube["origin"] / (np.array(cube["counts"]) - 1)
    return cube["origin"] + index * step


def _evaluate(tag, mo, vector, exact=False, coarse=False):
    _parser, engine = _job(tag)
    return engine.evaluate_mo_on_grid(
        f"{mo}_restricted", _points(_cube(tag, mo), exact, coarse), vector
    )


def _cube_values(tag, mo, coarse=False):
    cube = _cube(tag, mo)
    return cube["values"][_sample(cube, coarse)]


def _compare(values, cube_values):
    diff = values - cube_values
    return {
        "max": float(np.abs(diff).max()),
        "cube": float(np.abs(cube_values).max()),
        "rel": float(np.linalg.norm(diff) / np.linalg.norm(cube_values)),
        "cos": float(
            values
            @ cube_values
            / (np.linalg.norm(values) * np.linalg.norm(cube_values))
        ),
    }


def _plugin_grid(tag, mo, exact=False):
    return _cached(
        ("grid", tag, mo, exact),
        lambda: _compare(
            _evaluate(tag, mo, _vector(tag, mo), exact),
            _cube_values(tag, mo),
        ),
    )


# --------------------------------------------------------------------------
# orca_2mkl Molden files
# --------------------------------------------------------------------------


def _molden(tag):
    """Shell letters per atom and the MO blocks of an orca_2mkl Molden file."""

    def build():
        shells, mos, section = [], [], None
        lines = _read_text(f"nico4_{tag}.molden.input").splitlines()
        i = 0
        while i < len(lines):
            text = lines[i].strip()
            i += 1
            if text.startswith("["):
                section = text[1 : text.index("]")].upper()
                continue
            fields = text.split()
            if section == "GTO" and len(fields) >= 2 and fields[0].lower() in _NCOMP:
                shells.append(fields[0].lower())
                i += int(fields[1])  # skip the primitives
            elif section == "MO" and fields:
                if text.startswith("Sym="):
                    mos.append({"coeffs": []})
                elif "=" in text:
                    key, value = text.split("=", 1)
                    mos[-1][key.strip()] = value.strip()
                else:
                    mos[-1]["coeffs"].append(float(fields[1]))
        return shells, mos

    return _cached(("molden", tag), build)


def _molden_matrix(tag):
    """Molden coefficients (columns = MOs) reordered to ORCA's basis order."""
    shells, mos = _molden(tag)
    order, pos = [], 0
    for letter in shells:
        n = _NCOMP[letter]
        # Molden p is x, y, z; ORCA prints z, x, y. d/f/g: m = 0, +1, -1, ... in both.
        order += [pos + 2, pos, pos + 1] if letter == "p" else list(range(pos, pos + n))
        pos += n
    return np.array([m["coeffs"] for m in mos]).T[order]


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


class TestJobsCarryHighAngularMomentum(unittest.TestCase):
    def test_basis_and_vectors_match(self):
        for tag in ("tzvp", "qzvp"):
            with self.subTest(tag=tag):
                parser, engine = _job(tag)
                self.assertEqual(
                    max(s["l"] for s in parser.data["basis_set_shells"]), _MAX_L[tag]
                )
                self.assertEqual(engine.n_basis, _N_BASIS[tag])
                self.assertEqual(len(parser.data["mo_coeffs"]), _N_BASIS[tag])
                self.assertEqual(len(_vector(tag, 41)), engine.n_basis)


class TestOrbitalsAreOrthonormal(unittest.TestCase):
    """(a) C^T S C = I over the engine's basis, every orbital ORCA printed."""

    def test_tzvp_f_on_nickel(self):
        worst, occupied = _gram_deviation("tzvp")
        self.assertLess(worst, _ORTHO_TOL)  # measured 3.3e-6
        self.assertLess(occupied, _ORTHO_TOL)

    def test_qzvp_g_on_nickel(self):
        worst, occupied = _gram_deviation("qzvp")
        self.assertLess(worst, _ORTHO_TOL)  # measured 3.1e-6
        self.assertLess(occupied, _ORTHO_TOL)

    def test_orcas_own_signs_are_not_orthonormal(self):
        """Undo the f(+-3), g(+-3), g(+-4) conversion: off by orders of magnitude."""
        for tag, floor in (("tzvp", 1.0), ("qzvp", 10.0)):
            with self.subTest(tag=tag):
                signs = _printed_signs(_job(tag)[0])
                self.assertIn(-1.0, signs)
                worst, occupied = _gram_deviation(tag, signs)
                self.assertGreater(worst, floor)  # measured 1.75, 14.9
                self.assertGreater(occupied, 100 * _ORTHO_TOL)  # 5.2e-3, 7.9e-3


class TestCubesFromOrcaPlot(unittest.TestCase):
    """(b) Grid values against orca_plot, MO by MO."""

    def test_cube_is_the_orbital_it_names(self):
        for tag, mos in _CUBE_MOS.items():
            for mo in mos:
                with self.subTest(tag=tag, mo=mo):
                    self.assertEqual(_cube(tag, mo)["orbital"], [mo])
                    self.assertEqual(_cube(tag, mo)["counts"], (40, 40, 40))

    def test_values_on_the_stated_grid(self):
        for tag, mos in _CUBE_MOS.items():
            for mo in mos:
                with self.subTest(tag=tag, mo=mo):
                    r = _plugin_grid(tag, mo)
                    self.assertGreater(r["cube"], 0.4)
                    self.assertLess(r["max"], _CUBE_MAX_TOL)
                    self.assertLess(r["rel"], _CUBE_REL_TOL)
                    # Same printed vector, same phase: no sign flip allowed.
                    self.assertGreater(r["cos"], 1.0 - _CUBE_COS_TOL)

    def test_residual_is_the_rounded_header_spacing(self):
        for tag, mos in _CUBE_MOS.items():
            for mo in mos:
                with self.subTest(tag=tag, mo=mo):
                    cube = _cube(tag, mo)
                    # The atoms span a box symmetric about the origin (Td about
                    # Ni), so orca_plot's padded grid ends at -origin.
                    np.testing.assert_allclose(
                        cube["atoms"].max(axis=0), -cube["atoms"].min(axis=0), atol=1e-6
                    )
                    exact = -2.0 * cube["origin"] / (np.array(cube["counts"]) - 1)
                    np.testing.assert_allclose(np.diag(cube["axes"]), exact, atol=5e-7)
                    r = _plugin_grid(tag, mo, exact=True)
                    self.assertLess(r["max"], _EXACT_MAX_TOL)  # measured <= 2.5e-6
                    self.assertLess(r["rel"], _EXACT_REL_TOL)  # measured <= 7.8e-6

    def test_orcas_own_signs_do_not_reproduce_the_cubes(self):
        for tag, mos in _CUBE_MOS.items():
            signs = _printed_signs(_job(tag)[0])
            for mo in mos:
                with self.subTest(tag=tag, mo=mo):
                    vector = _vector(tag, mo) * signs
                    r = _compare(
                        _evaluate(tag, mo, vector, coarse=True),
                        _cube_values(tag, mo, coarse=True),
                    )
                    # measured here 0.0017-0.011 (HOMO/LUMO), 0.60-1.49 (f/g)
                    floor = 0.3 if mo in _HIGH_L_MOS[tag] else 1e-3
                    self.assertGreater(r["rel"], floor)


class TestOrca2mklMolden(unittest.TestCase):
    """(c) The .out path against orca_2mkl's Molden file of the same job."""

    def test_same_orbitals_in_the_same_order(self):
        for tag in ("tzvp", "qzvp"):
            with self.subTest(tag=tag):
                parser = _job(tag)[0]
                keys = _keys(parser)
                _shells, mos = _molden(tag)
                self.assertEqual(len(mos), len(keys))
                energies = np.array([float(m["Ene"].replace("D", "E")) for m in mos])
                printed = np.array(
                    [parser.data["mo_coeffs"][k]["energy"] for k in keys]
                )
                self.assertLess(np.abs(energies - printed).max(), 5.0e-6 + 1e-9)
                self.assertEqual(
                    [float(m["Occup"]) for m in mos],
                    [parser.data["mo_coeffs"][k]["occ"] for k in keys],
                )

    def test_coefficients_agree_in_orcas_sign_convention(self):
        for tag in ("tzvp", "qzvp"):
            with self.subTest(tag=tag):
                parser = _job(tag)[0]
                parsed = np.array(
                    [
                        [r["coeff"] for r in parser.data["mo_coeffs"][k]["coeffs"]]
                        for k in _keys(parser)
                    ]
                ).T
                molden = _molden_matrix(tag)
                self.assertEqual(molden.shape, parsed.shape)
                signs = _printed_signs(parser)
                # orca_2mkl writes ORCA's convention: undo the parser's conversion.
                self.assertLess(
                    np.abs(parsed * signs[:, None] - molden).max(), _MOLDEN_COEF_TOL
                )
                # The parsed (engine) vectors differ there and only there.
                rows = np.abs(parsed - molden).max(axis=1)
                self.assertGreater(rows[signs < 0].max(), 1.0)  # 1.42 / 1.57
                self.assertLess(rows[signs > 0].max(), _MOLDEN_COEF_TOL)

    def test_molden_vectors_reproduce_the_cubes(self):
        for tag, mos in _CUBE_MOS.items():
            parser = _job(tag)[0]
            molden = _molden_matrix(tag) * _printed_signs(parser)[:, None]
            for mo in mos:
                with self.subTest(tag=tag, mo=mo):
                    r = _compare(
                        _evaluate(
                            tag, mo, _canonical(_job(tag)[1], molden[:, mo]), exact=True
                        ),
                        _cube_values(tag, mo),
                    )
                    self.assertLess(r["max"], _MOLDEN_MAX_TOL)  # measured <= 5.9e-7
                    self.assertLess(r["rel"], _MOLDEN_REL_TOL)  # measured <= 1.4e-6
                    self.assertGreater(r["cos"], 1.0 - _CUBE_COS_TOL)


if __name__ == "__main__":
    unittest.main()
