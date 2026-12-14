"""
tests/test_mo_reference_orca_uks.py

The plugin's unrestricted orbitals checked against ORCA itself: triplet CH2,
UKS B3LYP/def2-TZVP (f on C, 43 basis functions), ORCA 6.1.1, r(CH) 1.078 A,
HCH 133.9 deg.

Reference files (tests/sample_outputs/mo_reference/orca_ch2_triplet/,
gzip-compressed, contents unchanged):

- ch2_triplet.out: printed with Print[P_Basis] 2 and Print[P_MOs] 1, so the
  MOLECULAR ORBITALS (UHF) block holds all 43 alpha and then all 43 beta
  orbitals (six-decimal coefficients).
- ch2_triplet.molden.input: the same orbitals written by orca_2mkl, 43
  "Spin= Alpha" blocks followed by 43 "Spin=Beta" blocks (12 decimals).
- ch2_triplet_{alpha,beta}_moN.cube: orca_plot cubes, 40x40x40. N in the file
  name is 1-based; ORCA's own (0-based) numbers, which the cube's comment line
  and orbital line state and which the plugin shows, are alpha 3, 4 and
  beta 2, 3 ("Molecular orbital 3 of operator 0" = alpha MO 3).

Every orbital goes through the MO dialog's own path: OrcaParser on the output,
MODialog built on its mo_coeffs, the tree row the user would pick (found by
its label, e.g. "3 (a)"), then MODialog._generate_single_mo for that row, which
hands CalcWorker the engine, the row's key and the coefficient vector. Those
captured arguments are evaluated with engine.evaluate_mo_on_grid on the cube's
own grid.

Measured on this data:

(1) The .out.
    86 orbitals, 43 per spin; 5 alpha (0-4) and 3 beta (0-2) occupied, as in
    the ORBITAL ENERGIES table (which lists the first 16 alpha and 14 beta
    orbitals). The tree marks alpha HOMO 4 / LUMO 5 and beta HOMO 2 / LUMO 3;
    parsed energies equal that table to 5e-6 Eh (the MO block's five
    decimals). <S**2> parsed 2.005365, as printed.
    C^T S C over the engine's basis (S analytic, Obara-Saika), per spin:
      alpha: max |C^T S C - I| = 2.2e-6 (occupied block 2.2e-6)
      beta:  max |C^T S C - I| = 2.1e-6 (occupied block 2.1e-6)
    Tolerance 1e-5 (six printed decimals). With the f(+-3) sign conversion
    undone (2 basis functions): 3.36 / 3.31.

(2) Against orca_plot's cubes, full 40^3 grid, the vector the dialog hands
    CalcWorker for the row "3 (a)", "4 (a)", "2 (b)" or "3 (b)":
                    max|diff|  max|cube|  rel L2    1 - cosine
      3 (a) HOMO-1  6.0e-6     0.398      6.0e-6    1.8e-11
      4 (a) HOMO    8.3e-6     0.367      8.9e-6    3.9e-11
      2 (b) HOMO    4.3e-6     0.300      6.7e-6    2.2e-11
      3 (b) LUMO    6.2e-6     0.340      5.3e-6    1.4e-11
    Tolerances: max|diff| 5e-5, rel L2 5e-5, cosine 1 - 1e-7. No sign flip
    is allowed: orca_plot evaluates the vector the .out prints, so its phase
    is fixed.
    The header prints the spacing to six decimals; orca_plot's grid is the
    atoms' box padded by 7 Bohr on each side (which reproduces the printed
    origin and spacing to 5e-7). On that exact grid max|diff| is 6.7e-7 to
    8.1e-7 and rel L2 1.6e-6 to 1.7e-6 (tolerances 2.5e-6, 5e-6).
    The wrong vector misses by orders of magnitude (rel L2):
      the other spin's orbital of the same number: 1.99, 0.189, 0.034, 1.99
        (alpha 2 and beta 2 are nearly the same orbital, cosine 0.9994;
        floor 0.01, i.e. 200x the tolerance);
      the orbital one below or above in the same spin: 1.41 to 1.42 (0.3);
      ORCA's printed f(+3)/f(-3) signs: 2.1e-3 for 4 (a), 1.4e-2 for 2 (b)
        (floor 1e-3); 3 (a) and 3 (b) carry no f(+-3) weight.

(3) Against orca_2mkl's Molden file. After reordering Molden's p (x, y, z) to
    ORCA's (z, x, y), the Molden coefficients of each spin equal ORCA's
    printed ones to 5.0e-7, i.e. the parsed vectors once the f(+-3) sign
    conversion is undone (without undoing it: 2.39 on those two rows only).
    Against the other spin's Molden block they differ by 12.0. Energies
    agree to 4.9e-6 Eh, occupations exactly. The 12-decimal Molden vectors on
    the exact grid match the cubes to max|diff| <= 5.9e-7, rel L2 <= 1.5e-6
    (the cubes' %.5E print precision; tolerances 1e-6, 3e-6).

Each check was run against broken copies of the plugin (outside the repo):
  - parser labels the alpha block beta and vice versa: every cube check fails
    (max|diff| 0.012 to 0.74), the Molden energies differ by 0.19 Eh and the
    coefficients by 12.0, and the tree's frontier labels and keys are wrong;
  - the dialog hands CalcWorker the other spin's coefficients for a row: the
    row-key check fails and max|diff| is 0.012 to 0.74;
  - the tree shows 1-based numbers, or a row's key points one orbital up:
    max|diff| 0.44 to 0.56, plus the label and key checks;
  - HOMO/LUMO counted over both spins together: the frontier-label check;
  - d primitives normalized 10% too large: C^T S C 0.25, max|diff| 1.7e-4 to
    9.5e-4, Molden grid 1.7e-4 to 9.5e-4;
  - f components without the N_cart division (the pre-3.12 bug): C^T S C
    0.52, max|diff| 2.4e-4 to 1.9e-3;
  - parse_orca_signs removed: C^T S C 3.36 / 3.31, max|diff| 7.7e-4 (4 (a))
    and 5.3e-3 (2 (b)), Molden coefficients 2.39.
"""

import gzip
import os
import re
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_harness
import test_mo_reference_orca as _ref
from _parser_loader import load_standalone_parser

M = gui_harness.load_isolated("mo_analysis")
OrcaParser = load_standalone_parser("orca_parser_mo_reference_uks").OrcaParser

_REF = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "sample_outputs",
    "mo_reference",
    "orca_ch2_triplet",
)
_N_BASIS = 43
_N_OCC = {"alpha": 5, "beta": 3}
# (spin, ORCA's 0-based MO number) -> cube file stem (1-based in the name)
_CUBES = {
    ("alpha", 3): "ch2_triplet_alpha_mo4",
    ("alpha", 4): "ch2_triplet_alpha_mo5",
    ("beta", 2): "ch2_triplet_beta_mo3",
    ("beta", 3): "ch2_triplet_beta_mo4",
}
_OPERATOR = {"alpha": 0, "beta": 1}
_SUFFIX = {"alpha": "(a)", "beta": "(b)"}
_OTHER = {"alpha": "beta", "beta": "alpha"}
# ORCA pads the molecule's bounding box by 7 Bohr on every side.
_ORCA_PLOT_PAD = 7.0

_ORTHO_TOL = 1e-5  # six printed decimals; measured 2.2e-6
_ENERGY_TOL = 5.0e-6 + 1e-9  # the MO block prints five decimals
_CUBE_MAX_TOL = 5e-5  # header grid; measured <= 8.3e-6
_CUBE_REL_TOL = 5e-5  # measured <= 8.9e-6
_CUBE_COS_TOL = 1e-7  # 1 - cosine; measured <= 4e-11
_EXACT_MAX_TOL = 2.5e-6  # exact grid, .out vector; measured <= 8.1e-7
_EXACT_REL_TOL = 5e-6  # measured <= 1.7e-6
_MOLDEN_COEF_TOL = 5.0e-7 + 1e-12  # half a unit of the .out's sixth decimal
_MOLDEN_MAX_TOL = 1e-6  # Molden vector, exact grid; measured <= 5.9e-7
_MOLDEN_REL_TOL = 3e-6  # measured <= 1.5e-6
# rel L2 of the wrong vector, 200x _CUBE_REL_TOL; measured >= 0.034 (other spin)
_WRONG_FLOOR = 0.01
_NEIGHBOUR_FLOOR = 0.3  # measured >= 1.41
_SIGN_FLOOR = 1e-3  # ORCA's printed f(+-3) signs; measured 2.1e-3 / 1.4e-2
# Orbitals with f(+-3) weight on C: the sign conversion changes their cubes.
_SIGN_SENSITIVE = (("alpha", 4), ("beta", 2))

_cache = {}


def _cached(key, build):
    if key not in _cache:
        _cache[key] = build()
    return _cache[key]


def _read_text(name):
    with gzip.open(os.path.join(_REF, name + ".gz"), "rt", encoding="utf-8") as fh:
        return fh.read()


def _parser():
    def build():
        parser = OrcaParser()
        # A temp path, so the dialog's cube directory never lands in the cwd.
        tmp = tempfile.mkdtemp(prefix="orca_uks_ref_")
        _cache["tmp"] = tmp
        parser.load_from_memory(
            _read_text("ch2_triplet.out"), os.path.join(tmp, "ch2_triplet.out")
        )
        return parser

    return _cached("parser", build)


def _keys(spin):
    mos = _parser().data["mo_coeffs"]
    return sorted(
        (k for k in mos if mos[k]["spin"] == spin), key=lambda k: mos[k]["id"]
    )


def _matrix(spin):
    mos = _parser().data["mo_coeffs"]
    return np.array([[r["coeff"] for r in mos[k]["coeffs"]] for k in _keys(spin)]).T


def _canonical(values):
    """ORCA-order coefficients in the engine's canonical order (p: px, py, pz)."""
    return _ref._canonical(_dialog().dlg.get_engine(), values)


def _printed_signs():
    rows = _parser().data["mo_coeffs"][_keys("alpha")[0]]["coeffs"]
    return np.array(
        [-1.0 if r["orb"].lstrip("0123456789") in _ref._INVERTED else 1.0 for r in rows]
    )


def _printed_orbital_table():
    """(occupation, energy) per spin from the .out's ORBITAL ENERGIES block."""
    lines = _read_text("ch2_triplet.out").splitlines()
    table, spin = {"alpha": [], "beta": []}, None
    start = next(i for i, t in enumerate(lines) if t.strip() == "ORBITAL ENERGIES")
    for text in lines[start:]:
        if "SPIN UP ORBITALS" in text:
            spin = "alpha"
        elif "SPIN DOWN ORBITALS" in text:
            spin = "beta"
        elif spin and re.match(r"^\s*\d+\s+[\d.]+\s+-?[\d.]+\s+-?[\d.]+\s*$", text):
            _no, occ, e_eh, _e_ev = text.split()
            table[spin].append((float(occ), float(e_eh)))
        elif spin == "beta" and table["beta"] and not text.strip():
            break
    return table


# --------------------------------------------------------------------------
# The MO dialog
# --------------------------------------------------------------------------


class _Dialog:
    """MODialog on the parsed job, with CalcWorker captured instead of run."""

    def __init__(self):
        parser = _parser()
        self.tmp = os.path.dirname(parser.filename)
        self.host = MagicMock()
        self.host.parser = parser
        self.host.file_path = parser.filename
        saved = M.__file__
        M.__file__ = os.path.join(self.tmp, "mo_analysis.py")
        try:
            self.dlg = M.MODialog(
                self.host, parser.data["mo_coeffs"], result_dir=self.tmp
            )
            self.dlg.parent_dlg = self.host
            self.dlg.settings_file = os.path.join(self.tmp, "settings.json")
        finally:
            M.__file__ = saved

    def rows(self):
        """Tree rows: (label, HOMO/LUMO, occ, eV, Eh) -> the row's lookup key."""
        tree = self.dlg.tree
        out = {}
        for i in range(tree.topLevelItemCount()):
            item = tree.topLevelItem(i)
            out[item.text(0)] = (
                tuple(item.text(c) for c in range(5)),
                item.data(0, M.Qt.ItemDataRole.UserRole),
            )
        return out

    def worker_args(self, label):
        """What the dialog hands CalcWorker for the row labelled *label*."""
        _texts, key = self.rows()[label]
        with (
            patch.object(M, "CalcWorker") as worker,
            patch.object(M, "_RUNNING_WORKERS", set()),
        ):
            self.dlg.progress_dialog = None
            self.dlg.generation_force = True
            self.dlg._generate_single_mo(key)  # pylint: disable=protected-access
        args = worker.call_args.args
        return args[0], args[1], np.asarray(args[6], dtype=float)


def _dialog():
    return _cached("dialog", _Dialog)


def _label(spin, mo):
    return f"{mo} {_SUFFIX[spin]}"


# --------------------------------------------------------------------------
# Cubes
# --------------------------------------------------------------------------


def _cube(stem):
    """orca_plot cube: comment, origin, counts, axes (Bohr), atoms, orbital line, values."""

    def build():
        lines = _read_text(stem + ".cube").splitlines()
        first = lines[2].split()
        n_atoms = int(first[0])
        header = [lines[i].split() for i in (3, 4, 5)]
        atoms = np.array(
            [[float(v) for v in lines[6 + i].split()[2:5]] for i in range(abs(n_atoms))]
        )
        start = 6 + abs(n_atoms)
        orbital = None
        if n_atoms < 0:
            orbital = [int(v) for v in lines[start].split()[1:]]
            start += 1
        return {
            "comment": lines[1].strip(),
            "origin": np.array([float(v) for v in first[1:4]]),
            "counts": tuple(int(h[0]) for h in header),
            "axes": np.array([[float(v) for v in h[1:4]] for h in header]),
            "atoms": atoms,
            "orbital": orbital,
            "values": np.array(" ".join(lines[start:]).split(), dtype=float),
        }

    return _cached(("cube", stem), build)


def _points(cube, exact=False):
    """Every grid point in Bohr, in file order (z fastest)."""
    index = np.indices(cube["counts"]).reshape(3, -1).T
    if not exact:
        return cube["origin"] + index @ cube["axes"]
    # orca_plot's grid runs from the atoms' box minus 7 Bohr to plus 7 Bohr;
    # the header prints the spacing to six decimals only.
    low = cube["atoms"].min(axis=0) - _ORCA_PLOT_PAD
    high = cube["atoms"].max(axis=0) + _ORCA_PLOT_PAD
    return low + index * (high - low) / (np.array(cube["counts"]) - 1)


def _grid(spin, mo, vector=None, exact=False):
    """Compare a vector (default: the dialog's own for that row) with the cube."""

    def build():
        engine, key, own = _dialog().worker_args(_label(spin, mo))
        cube = _cube(_CUBES[(spin, mo)])
        values = engine.evaluate_mo_on_grid(
            key, _points(cube, exact), own if vector is None else vector
        )
        return _ref._compare(values, cube["values"])

    if vector is not None:
        return build()
    return _cached(("grid", spin, mo, exact), build)


# --------------------------------------------------------------------------
# orca_2mkl Molden file
# --------------------------------------------------------------------------


def _molden():
    """Shell letters and MO blocks (with Spin) of the orca_2mkl Molden file."""

    def build():
        shells, mos, section = [], [], None
        lines = _read_text("ch2_triplet.molden.input").splitlines()
        i = 0
        while i < len(lines):
            text = lines[i].strip()
            i += 1
            if text.startswith("["):
                section = text[1 : text.index("]")].upper()
                continue
            fields = text.split()
            if (
                section == "GTO"
                and len(fields) >= 2
                and fields[0].lower() in _ref._NCOMP
            ):
                shells.append(fields[0].lower())
                i += int(fields[1])
            elif section == "MO" and fields:
                if text.startswith("Sym="):
                    mos.append({"coeffs": []})
                elif "=" in text:
                    key, value = text.split("=", 1)
                    mos[-1][key.strip()] = value.strip()
                else:
                    mos[-1]["coeffs"].append(float(fields[1]))
        return shells, mos

    return _cached("molden", build)


def _molden_matrix(spin):
    """Molden coefficients of one spin (columns = MOs), in ORCA's basis order."""
    shells, mos = _molden()
    order, pos = [], 0
    for letter in shells:
        n = _ref._NCOMP[letter]
        order += [pos + 2, pos, pos + 1] if letter == "p" else list(range(pos, pos + n))
        pos += n
    picked = [m for m in mos if m["Spin"].lower() == spin]
    return np.array([m["coeffs"] for m in picked]).T[order], picked


def tearDownModule():  # pylint: disable=invalid-name
    """Remove the temp directory holding the dialog's (empty) cube folder."""
    tmp = _cache.pop("tmp", None)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


class TestUnrestrictedOutput(unittest.TestCase):
    """(1) Both spins parsed, occupied and labelled as the .out prints them."""

    def test_both_spins_are_parsed(self):
        data = _parser().data
        self.assertEqual(len(data["mo_coeffs"]), 2 * _N_BASIS)
        for spin in ("alpha", "beta"):
            with self.subTest(spin=spin):
                keys = _keys(spin)
                self.assertEqual(len(keys), _N_BASIS)
                self.assertEqual(keys[0], f"0_{spin}")
                self.assertEqual(_matrix(spin).shape, (_N_BASIS, _N_BASIS))
        # The two spins are different orbitals: alpha 3 is not beta 3.
        self.assertGreater(
            np.abs(_matrix("alpha")[:, 3] - _matrix("beta")[:, 3]).max(), 0.05
        )

    def test_occupations_and_energies_match_the_printed_table(self):
        mos = _parser().data["mo_coeffs"]
        table = _printed_orbital_table()
        for spin in ("alpha", "beta"):
            with self.subTest(spin=spin):
                # ORCA lists every occupied orbital and the first virtuals.
                printed_n = len(table[spin])
                self.assertEqual(printed_n, {"alpha": 16, "beta": 14}[spin])
                keys = _keys(spin)
                occ = [mos[k]["occ"] for k in keys]
                self.assertEqual(occ[:printed_n], [t[0] for t in table[spin]])
                self.assertEqual(sum(o > 0.5 for o in occ), _N_OCC[spin])
                self.assertEqual(sum(t[0] > 0.5 for t in table[spin]), _N_OCC[spin])
                energies = np.array([mos[k]["energy"] for k in keys[:printed_n]])
                printed = np.array([t[1] for t in table[spin]])
                self.assertLess(np.abs(energies - printed).max(), _ENERGY_TOL)

    def test_spin_contamination_is_the_printed_value(self):
        text = _read_text("ch2_triplet.out")
        printed = float(
            re.search(r"Expectation value of <S\*\*2>\s*:\s*(\S+)", text)[1]
        )
        s2 = _parser().data["spin_s2"]
        self.assertAlmostEqual(s2["actual"], printed, places=9)  # 2.005365
        self.assertEqual(s2["ideal"], 2.0)
        self.assertEqual(_parser().data["mult"], 3)

    def test_the_tree_lists_each_spin_with_its_own_frontier(self):
        rows = _dialog().rows()
        self.assertEqual(len(rows), 2 * _N_BASIS)
        expected = {
            "4 (a)": "HOMO",
            "5 (a)": "LUMO",
            "3 (a)": "HOMO-1",
            "2 (b)": "HOMO",
            "3 (b)": "LUMO",
            "4 (b)": "LUMO+1",
        }
        for label, frontier in expected.items():
            with self.subTest(row=label):
                texts, key = rows[label]
                self.assertEqual(texts[1], frontier)
                spin = "alpha" if label.endswith("(a)") else "beta"
                self.assertEqual(key, f"{label.split()[0]}_{spin}")
        self.assertEqual(rows["2 (b)"][0][2], "1.00")
        self.assertEqual(rows["3 (b)"][0][2], "0.00")
        self.assertEqual(rows["3 (a)"][0][2], "1.00")


class TestOrbitalsAreOrthonormalPerSpin(unittest.TestCase):
    """(1) C^T S C = I for the alpha and for the beta orbitals separately."""

    def _deviation(self, spin, signs=None):
        overlap = _cached(
            "overlap", lambda: _ref._overlap_matrix(_dialog().dlg.get_engine())
        )
        c = _matrix(spin)
        if signs is not None:
            c = c * signs[:, None]
        c = _canonical(c)
        dev = np.abs(c.T @ overlap @ c - np.eye(c.shape[1]))
        n = _N_OCC[spin]
        return float(dev.max()), float(dev[:n, :n].max())

    def test_each_spin(self):
        for spin in ("alpha", "beta"):
            with self.subTest(spin=spin):
                worst, occupied = self._deviation(spin)
                self.assertLess(worst, _ORTHO_TOL)  # measured 2.2e-6 / 2.1e-6
                self.assertLess(occupied, _ORTHO_TOL)

    def test_orcas_own_signs_are_not_orthonormal(self):
        signs = _printed_signs()
        self.assertEqual(int((signs < 0).sum()), 2)  # C f(+3), f(-3)
        for spin in ("alpha", "beta"):
            with self.subTest(spin=spin):
                worst, _occupied = self._deviation(spin, signs)
                self.assertGreater(worst, 1.0)  # measured 3.36 / 3.31


class TestCubesFromOrcaPlot(unittest.TestCase):
    """(2) The dialog's rows against orca_plot, spin by spin."""

    def test_each_cube_is_the_orbital_its_name_says(self):
        for (spin, mo), stem in _CUBES.items():
            with self.subTest(cube=stem):
                cube = _cube(stem)
                # File names are 1-based, ORCA's own numbers 0-based.
                self.assertTrue(stem.endswith(f"_{spin}_mo{mo + 1}"))
                self.assertEqual(
                    cube["comment"],
                    f"Molecular orbital {mo} of operator {_OPERATOR[spin]}",
                )
                self.assertEqual(cube["orbital"], [mo])
                self.assertEqual(cube["counts"], (40, 40, 40))
                self.assertEqual(len(cube["values"]), 40**3)

    def test_the_dialog_hands_over_the_rows_own_orbital(self):
        for spin, mo in _CUBES:
            with self.subTest(spin=spin, mo=mo):
                engine, key, vector = _dialog().worker_args(_label(spin, mo))
                self.assertEqual(key, f"{mo}_{spin}")
                self.assertEqual(engine.n_basis, _N_BASIS)
                np.testing.assert_array_equal(
                    vector, _canonical(_matrix(spin)[:, mo])
                )

    def test_values_on_the_stated_grid(self):
        for spin, mo in _CUBES:
            with self.subTest(spin=spin, mo=mo):
                r = _grid(spin, mo)
                self.assertGreater(r["cube"], 0.2)
                self.assertLess(r["max"], _CUBE_MAX_TOL)
                self.assertLess(r["rel"], _CUBE_REL_TOL)
                # Same printed vector, same phase: no sign flip allowed.
                self.assertGreater(r["cos"], 1.0 - _CUBE_COS_TOL)

    def test_values_on_the_exact_grid(self):
        for (spin, mo), stem in _CUBES.items():
            with self.subTest(spin=spin, mo=mo):
                cube = _cube(stem)
                exact = _points(cube, exact=True)
                # The header's spacing is the exact one to its six decimals.
                np.testing.assert_allclose(
                    exact[1 + 40 + 1600] - exact[0], np.diag(cube["axes"]), atol=5e-7
                )
                np.testing.assert_allclose(exact[0], cube["origin"], atol=5e-7)
                r = _grid(spin, mo, exact=True)
                self.assertLess(r["max"], _EXACT_MAX_TOL)
                self.assertLess(r["rel"], _EXACT_REL_TOL)

    def test_the_other_spin_does_not_reproduce_the_cube(self):
        for spin, mo in _CUBES:
            with self.subTest(spin=spin, mo=mo):
                wrong = _canonical(_matrix(_OTHER[spin])[:, mo])
                r = _grid(spin, mo, vector=wrong)
                self.assertGreater(r["rel"], _WRONG_FLOOR)

    def test_a_neighbouring_orbital_does_not_reproduce_the_cube(self):
        for spin, mo in _CUBES:
            for other in (mo - 1, mo + 1):
                with self.subTest(spin=spin, mo=mo, neighbour=other):
                    r = _grid(spin, mo, vector=_canonical(_matrix(spin)[:, other]))
                    self.assertGreater(r["rel"], _NEIGHBOUR_FLOOR)

    def test_orcas_own_signs_do_not_reproduce_the_cubes(self):
        signs = _printed_signs()
        for spin, mo in _SIGN_SENSITIVE:
            with self.subTest(spin=spin, mo=mo):
                r = _grid(
                    spin, mo, vector=_canonical(_matrix(spin)[:, mo] * signs)
                )
                self.assertGreater(r["rel"], _SIGN_FLOOR)


class TestOrca2mklMolden(unittest.TestCase):
    """(3) The .out path against orca_2mkl's Molden file, per spin."""

    def test_same_orbitals_in_the_same_order(self):
        mos = _parser().data["mo_coeffs"]
        for spin in ("alpha", "beta"):
            with self.subTest(spin=spin):
                _matrix_m, blocks = _molden_matrix(spin)
                keys = _keys(spin)
                self.assertEqual(len(blocks), len(keys))
                energies = np.array([float(b["Ene"].replace("D", "E")) for b in blocks])
                printed = np.array([mos[k]["energy"] for k in keys])
                self.assertLess(np.abs(energies - printed).max(), _ENERGY_TOL)
                self.assertEqual(
                    [float(b["Occup"]) for b in blocks], [mos[k]["occ"] for k in keys]
                )

    def test_coefficients_agree_in_orcas_sign_convention(self):
        signs = _printed_signs()
        for spin in ("alpha", "beta"):
            with self.subTest(spin=spin):
                parsed = _matrix(spin)
                molden, _blocks = _molden_matrix(spin)
                self.assertEqual(molden.shape, parsed.shape)
                self.assertLess(
                    np.abs(parsed * signs[:, None] - molden).max(), _MOLDEN_COEF_TOL
                )
                rows = np.abs(parsed - molden).max(axis=1)
                self.assertGreater(rows[signs < 0].max(), 1.0)  # 2.39
                self.assertLess(rows[signs > 0].max(), _MOLDEN_COEF_TOL)
                # The other spin's Molden block is a different set of orbitals.
                other, _b = _molden_matrix(_OTHER[spin])
                self.assertGreater(
                    np.abs(parsed * signs[:, None] - other).max(), 1.0
                )  # 12.0

    def test_molden_vectors_reproduce_the_cubes(self):
        signs = _printed_signs()
        for spin, mo in _CUBES:
            with self.subTest(spin=spin, mo=mo):
                molden, _blocks = _molden_matrix(spin)
                r = _grid(
                    spin, mo, vector=_canonical(molden[:, mo] * signs), exact=True
                )
                self.assertLess(r["max"], _MOLDEN_MAX_TOL)
                self.assertLess(r["rel"], _MOLDEN_REL_TOL)
                self.assertGreater(r["cos"], 1.0 - _CUBE_COS_TOL)


if __name__ == "__main__":
    unittest.main()
