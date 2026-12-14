"""
tests/test_mo_reference_orca_ecp.py

The plugin's orbitals checked against ORCA itself for a molecule with an
effective core potential: HI, RKS B3LYP/def2-TZVP, ORCA 6.1.1, r(HI) 1.609 A
along z. def2-TZVP brings the def2 ECP on I, replacing 28 core electrons
(I: 6s5p3d2f, so f functions on I; 56 basis functions in all).

Reference files (tests/sample_outputs/mo_reference/orca_hi_ecp/,
gzip-compressed, contents unchanged):

- hi_ecp.out: printed with Print[P_Basis] 2 and Print[P_MOs] 1, so the
  MOLECULAR ORBITALS block holds all 56 orbitals (six-decimal coefficients).
  ORCA prints NEL = 26 and ZA = "25.0000*" for I ("core charge reduced due to
  ECP"), and the ECP parameters under "ECP BASIS IN INPUT FORMAT".
- hi_ecp.molden.input: the same orbitals written by orca_2mkl (12 decimals).
  Its [Atoms] gives I as element 53; a separate [Pseudo] section gives its
  ECP-reduced charge, "I 2 25".
- hi_ecp_mo13.cube, hi_ecp_mo14.cube: orca_plot cubes, 40x40x40. The number
  in the file name is 1-based; the comment line and the orbital line state
  ORCA's own 0-based numbers, 12 (HOMO) and 13 (LUMO), which the plugin shows.
  The atom lines give I as "53 25.000000" (element, ECP-reduced charge).

Every orbital goes through the MO dialog's own path: OrcaParser on the output,
MODialog built on its mo_coeffs, the tree row the user would pick (found by its
label, "12" or "13"), then MODialog._generate_single_mo for that row, which
hands CalcWorker the engine, the row's key and the coefficient vector. Those
captured arguments are evaluated with engine.evaluate_mo_on_grid on the cube's
own grid.

Measured on this data:

(1) The .out and the ECP.
    Atoms ["H", "I"], charge 0, multiplicity 1, no ghost atoms. 56 restricted
    orbitals, 13 doubly occupied: occupations sum to 26, ORCA's NEL, not to the
    54 electrons of an all-electron HI. The tree marks 12 HOMO (degenerate with
    11, the I lone pair pi set, -0.27911 Eh) and 13 LUMO; parsed energies equal
    the ORBITAL ENERGIES table to 5e-6 Eh.
    The parser keeps no ECP data (no key for the core electrons or ZA) and
    needs none: the ECP parameters (s 7, p 8, d 10, f 4 terms) are not read as
    basis shells. The basis is H 3s1p and I 6s5p3d2f, 20 shells, 56 functions,
    and its contractions equal orca_2mkl's [GTO] shell for shell (the same
    exponents).
    C^T S C over the engine's basis (S analytic, Obara-Saika):
      max |C^T S C - I| = 1.7e-6 (occupied block 1.7e-6), tolerance 1e-5.
    The f(+-3) functions (1f+3, 1f-3, 2f+3, 2f-3 on I) are the only rows the
    parser's sign conversion touches. On a z-axis molecule they make up the
    phi orbitals 28, 29, 45 and 46 (largest coefficient 0.91 / 1.01) and
    enter the pi and delta pairs only at the DFT grid's noise level (<= 9.1e-5:
    the octahedral grid mixes m = +-1 with -+3); the HOMO and LUMO print
    0.000000 on all four rows. They overlap only each other, so undoing the
    conversion leaves C^T S C unchanged to 1e-12 and leaves the HOMO/LUMO
    cubes as they are: this job cannot test the convention on the grid; the
    Molden check (3) tests it.

(2) Against orca_plot's cubes, full 40^3 grid, the vector the dialog hands
    CalcWorker for the row "12" or "13":
                    max|diff|  max|cube|  rel L2    1 - cosine
      12 HOMO       7.8e-6     0.281      1.0e-5    4.9e-11
      13 LUMO       6.9e-6     0.256      1.0e-5    5.1e-11
    Tolerances: max|diff| 5e-5, rel L2 5e-5, cosine 1 - 1e-7. No sign flip is
    allowed: orca_plot evaluates the vector the .out prints.
    The header prints the spacing to six decimals; orca_plot's grid is the
    atoms' box padded by 7 Bohr on each side (which reproduces the printed
    origin and spacing to 5e-7). On that exact grid max|diff| is 8.7e-7 /
    6.2e-7 and rel L2 2.2e-6 / 1.9e-6 (tolerances 2.5e-6, 5e-6).
    The orbital one below or above misses by rel L2 1.413 to 1.414 (floor
    0.3): that covers 11, the HOMO's degenerate partner (the same pi level
    turned by 90 deg), and the 1-based reading of the file names (row "13"
    for hi_ecp_mo13.cube).

(3) Against orca_2mkl's Molden file. After reordering Molden's p (x, y, z) to
    ORCA's (z, x, y), the Molden coefficients equal ORCA's printed ones to
    5.0e-7, i.e. the parsed vectors once the f(+-3) sign conversion is undone;
    without undoing it they differ by 1.82 (rows 1f+-3) and 2.02 (2f+-3), in
    orbitals 28, 29, 45, 46, by <= 1.8e-4 in the pi/delta pairs and not at
    all in 12 and 13. Energies agree to 4.9e-6 Eh, occupations exactly. The
    12-decimal Molden vectors on the exact grid match the cubes to max|diff|
    <= 5.0e-7, rel L2 <= 1.6e-6 (tolerances 1e-6, 3e-6).

Each check was run against broken copies of the plugin (outside the repo):
  - the tree shows 1-based numbers, or a row's key points one orbital up:
    the label/key checks fail and max|diff| is 0.38 to 0.40 (rel L2 1.4);
  - HOMO taken as the occupied count (13) instead of the highest occupied
    number: the frontier-label check fails;
  - d primitives normalized 10% too large: C^T S C 0.21, max|diff| 5.7e-4
    (HOMO) and 7.9e-3 (LUMO), the Molden vectors on the grid the same;
  - f components without the N_cart division (the pre-3.12 bug): C^T S C
    0.38, max|diff| 1.3e-3 / 5.8e-3, and the f(+-3) functions then overlap
    the other f functions, so the sign check of (1) fails too;
  - parse_orca_signs removed: only the Molden coefficient check fails (2.02),
    as (1) predicts;
  - the basis reader not stopping at the end of its block, so the auxiliary
    J basis and the ECP terms are read as I shells: 141 functions instead
    of 56, and 16 checks fail.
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
OrcaParser = load_standalone_parser("orca_parser_mo_reference_ecp").OrcaParser

_REF = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "sample_outputs",
    "mo_reference",
    "orca_hi_ecp",
)
_N_BASIS = 56
_N_OCC = 13  # 26 electrons left after the ECP's 28
_N_ELECTRONS = 26
_ECP_CORE = 28
_Z_IODINE = 53
_HOMO, _LUMO = 12, 13
# ORCA's 0-based MO number -> cube file stem (1-based in the name)
_CUBES = {12: "hi_ecp_mo13", 13: "hi_ecp_mo14"}
# Orbitals with f(+-3) weight: the phi orbitals of the I f shells.
_PHI_MOS = (28, 29, 45, 46)
# ORCA pads the molecule's bounding box by 7 Bohr on every side.
_ORCA_PLOT_PAD = 7.0

_ORTHO_TOL = 1e-5  # six printed decimals; measured 1.7e-6
_ENERGY_TOL = 5.0e-6 + 1e-9  # the MO block prints five decimals
_CUBE_MAX_TOL = 5e-5  # header grid; measured <= 5.2e-6
_CUBE_REL_TOL = 5e-5  # measured <= 6.3e-6
_CUBE_COS_TOL = 1e-7  # 1 - cosine; measured <= 2e-11
_EXACT_MAX_TOL = 2.5e-6  # exact grid, .out vector; measured <= 7.6e-7
_EXACT_REL_TOL = 5e-6  # measured <= 1.6e-6
_MOLDEN_COEF_TOL = 5.0e-7 + 1e-12  # half a unit of the .out's sixth decimal
_MOLDEN_MAX_TOL = 1e-6  # Molden vector, exact grid; measured <= 5.9e-7
_MOLDEN_REL_TOL = 3e-6  # measured <= 1.5e-6
_NEIGHBOUR_FLOOR = 0.3  # measured >= 1.41
# Largest f(+-3) coefficient outside the phi orbitals: the DFT grid's
# octahedral symmetry mixes m = +-1 and -+3 slightly; measured 9.1e-5.
_GRID_NOISE = 2e-4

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
        tmp = tempfile.mkdtemp(prefix="orca_ecp_ref_")
        _cache["tmp"] = tmp
        parser.load_from_memory(
            _read_text("hi_ecp.out"), os.path.join(tmp, "hi_ecp.out")
        )
        return parser

    return _cached("parser", build)


def _keys():
    mos = _parser().data["mo_coeffs"]
    return sorted(mos, key=lambda k: mos[k]["id"])


def _matrix():
    mos = _parser().data["mo_coeffs"]
    return np.array([[r["coeff"] for r in mos[k]["coeffs"]] for k in _keys()]).T


def _canonical(values):
    """ORCA-order coefficients in the engine's canonical order (p: px, py, pz)."""
    return _ref._canonical(_dialog().dlg.get_engine(), values)


def _printed_signs():
    rows = _parser().data["mo_coeffs"][_keys()[0]]["coeffs"]
    return np.array(
        [-1.0 if r["orb"].lstrip("0123456789") in _ref._INVERTED else 1.0 for r in rows]
    )


def _printed_orbital_table():
    """(occupation, energy) rows of the .out's ORBITAL ENERGIES block."""
    lines = _read_text("hi_ecp.out").splitlines()
    start = next(i for i, t in enumerate(lines) if t.strip() == "ORBITAL ENERGIES")
    table = []
    for text in lines[start + 4 :]:
        if not re.match(r"^\s*\d+\s+[\d.]+\s+-?[\d.]+\s+-?[\d.]+\s*$", text):
            break
        _no, occ, e_eh, _e_ev = text.split()
        table.append((float(occ), float(e_eh)))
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


def _overlap():
    return _cached("overlap", lambda: _ref._overlap_matrix(_dialog().dlg.get_engine()))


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
        atom_lines = [lines[6 + i].split() for i in range(abs(n_atoms))]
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
            "z": [int(a[0]) for a in atom_lines],
            "charge": [float(a[1]) for a in atom_lines],
            "atoms": np.array([[float(v) for v in a[2:5]] for a in atom_lines]),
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


def _grid(mo, vector=None, exact=False):
    """Compare a vector (default: the dialog's own for row *mo*) with cube *mo*."""

    def build():
        engine, key, own = _dialog().worker_args(str(mo))
        cube = _cube(_CUBES[mo])
        values = engine.evaluate_mo_on_grid(
            key, _points(cube, exact), own if vector is None else vector
        )
        return _ref._compare(values, cube["values"])

    if vector is not None:
        return build()
    return _cached(("grid", mo, exact), build)


# --------------------------------------------------------------------------
# orca_2mkl Molden file
# --------------------------------------------------------------------------


def _molden():
    """[Atoms], [Pseudo], [GTO] shells (letter, exponents) and [MO] blocks."""

    def build():
        atoms, pseudo, shells, mos, section = [], [], [], [], None
        lines = _read_text("hi_ecp.molden.input").splitlines()
        i = 0
        while i < len(lines):
            text = lines[i].strip()
            i += 1
            if text.startswith("["):
                section = text[1 : text.index("]")].upper()
                continue
            fields = text.split()
            if not fields:
                continue
            if section == "ATOMS":
                atoms.append((fields[0], int(fields[2])))
            elif section == "PSEUDO":
                pseudo.append((fields[0], int(fields[2])))
            elif (
                section == "GTO"
                and len(fields) >= 2
                and fields[0].lower() in _ref._NCOMP
            ):
                n = int(fields[1])
                exps = [float(lines[i + k].split()[0]) for k in range(n)]
                shells.append((fields[0].lower(), exps))
                i += n
            elif section == "MO":
                if text.startswith("Sym="):
                    mos.append({"coeffs": []})
                elif "=" in text:
                    key, value = text.split("=", 1)
                    mos[-1][key.strip()] = value.strip()
                else:
                    mos[-1]["coeffs"].append(float(fields[1]))
        return {"atoms": atoms, "pseudo": pseudo, "shells": shells, "mos": mos}

    return _cached("molden", build)


def _molden_matrix():
    """Molden coefficients (columns = MOs), in ORCA's basis order."""
    molden = _molden()
    order, pos = [], 0
    for letter, _exps in molden["shells"]:
        n = _ref._NCOMP[letter]
        order += [pos + 2, pos, pos + 1] if letter == "p" else list(range(pos, pos + n))
        pos += n
    return np.array([m["coeffs"] for m in molden["mos"]]).T[order]


def tearDownModule():  # pylint: disable=invalid-name
    """Remove the temp directory holding the dialog's (empty) cube folder."""
    tmp = _cache.pop("tmp", None)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


class TestEcpOutput(unittest.TestCase):
    """(1) Atoms, electrons, occupations and basis as the .out prints them."""

    def test_the_output_is_an_ecp_job(self):
        text = _read_text("hi_ecp.out")
        self.assertIn(f"replacing {_ECP_CORE} core electrons", text)
        self.assertRegex(text, r"Number of Electrons\s+NEL\s+\.+\s+26\b")
        self.assertRegex(text, r"\n\s+1 I\s+25\.0000\*")

    def test_atoms_charge_and_multiplicity(self):
        data = _parser().data
        self.assertEqual(data["atoms"], ["H", "I"])
        np.testing.assert_allclose(data["coords"], [[0, 0, 0], [0, 0, 1.609]])
        self.assertEqual(data["atom_ghost"], [False, False])
        self.assertEqual(data["charge"], 0)
        self.assertEqual(data["mult"], 1)
        # I is element 53 in every file of the job, whatever its ECP charge.
        self.assertEqual(_molden()["atoms"], [("H", 1), ("I", _Z_IODINE)])
        self.assertEqual(_molden()["pseudo"], [("I", _Z_IODINE - _ECP_CORE)])
        for stem in _CUBES.values():
            self.assertEqual(_cube(stem)["z"], [1, _Z_IODINE])
            self.assertEqual(_cube(stem)["charge"], [1.0, _Z_IODINE - _ECP_CORE])

    def test_electron_count_is_the_valence_count(self):
        mos = _parser().data["mo_coeffs"]
        occ = [mos[k]["occ"] for k in _keys()]
        self.assertEqual(len(occ), _N_BASIS)
        self.assertEqual(sum(occ), _N_ELECTRONS)  # not 54
        self.assertEqual(occ[:_N_OCC], [2.0] * _N_OCC)
        self.assertEqual(set(occ[_N_OCC:]), {0.0})
        self.assertEqual({mos[k]["spin"] for k in _keys()}, {"restricted"})

    def test_occupations_and_energies_match_the_printed_table(self):
        mos = _parser().data["mo_coeffs"]
        table = _printed_orbital_table()
        keys = _keys()
        n = len(table)
        self.assertGreater(n, _LUMO + 1)
        self.assertEqual([mos[k]["occ"] for k in keys[:n]], [t[0] for t in table])
        energies = np.array([mos[k]["energy"] for k in keys[:n]])
        self.assertLess(np.abs(energies - [t[1] for t in table]).max(), _ENERGY_TOL)
        # The HOMO is one of the degenerate I lone-pair pi orbitals.
        self.assertEqual(table[_HOMO - 1][1], table[_HOMO][1])

    def test_the_tree_numbers_and_frontier_labels(self):
        rows = _dialog().rows()
        self.assertEqual(len(rows), _N_BASIS)
        expected = {
            "10": "HOMO-2",
            "11": "HOMO-1",
            "12": "HOMO",
            "13": "LUMO",
            "14": "LUMO+1",
        }
        for label, frontier in expected.items():
            with self.subTest(row=label):
                texts, key = rows[label]
                self.assertEqual(texts[1], frontier)
                self.assertEqual(key, f"{label}_restricted")
        self.assertEqual(rows["12"][0][2:], ("2.00", "-7.595", "-0.27911"))
        self.assertEqual(rows["13"][0][2:], ("0.00", "-0.998", "-0.03669"))
        self.assertNotIn("56", rows)  # 0-based: 0 to 55

    def test_the_ecp_is_not_read_as_basis_shells(self):
        shells = _parser().data["basis_set_shells"]
        per_atom = [[s["l"] for s in shells if s["atom_idx"] == a] for a in (0, 1)]
        self.assertEqual(per_atom[0], [0, 0, 0, 1])  # H 3s1p
        self.assertEqual(
            per_atom[1], [0] * 6 + [1] * 5 + [2] * 3 + [3] * 2
        )  # I 6s5p3d2f
        self.assertEqual(_dialog().dlg.get_engine().n_basis, _N_BASIS)
        # Shell for shell the contractions orca_2mkl wrote.
        molden = _molden()["shells"]
        self.assertEqual(len(molden), len(shells))
        for shell, (letter, exps) in zip(shells, molden):
            self.assertEqual("spdfg"[shell["l"]], letter)
            np.testing.assert_allclose(shell["exps"], exps, rtol=1e-12)

    def test_the_parser_keeps_no_ecp_data(self):
        data = _parser().data
        self.assertFalse([k for k in data if "ecp" in k.lower() or "core" in k.lower()])


class TestOrbitalsAreOrthonormal(unittest.TestCase):
    """(1) C^T S C = I over the engine's valence basis."""

    def test_all_orbitals(self):
        c = _canonical(_matrix())
        dev = np.abs(c.T @ _overlap() @ c - np.eye(_N_BASIS))
        self.assertLess(float(dev.max()), _ORTHO_TOL)  # measured 1.7e-6
        self.assertLess(float(dev[:_N_OCC, :_N_OCC].max()), _ORTHO_TOL)

    def test_the_f_sign_conversion_touches_only_the_phi_orbitals(self):
        signs = _printed_signs()
        rows = _parser().data["mo_coeffs"][_keys()[0]]["coeffs"]
        self.assertEqual(
            [(r["atom_idx"], r["orb"]) for r, s in zip(rows, signs) if s < 0],
            [(1, "1f+3"), (1, "1f-3"), (1, "2f+3"), (1, "2f-3")],
        )
        largest = np.abs(_matrix()[signs < 0]).max(axis=0)
        self.assertEqual(tuple(np.flatnonzero(largest > 0.5)), _PHI_MOS)
        others = np.delete(largest, _PHI_MOS)
        self.assertLess(others.max(), _GRID_NOISE)  # 9.1e-5, pi/delta pairs
        # The orbitals the cubes hold print 0.000000 on every f(+-3) row.
        self.assertEqual(largest[_HOMO], 0.0)
        self.assertEqual(largest[_LUMO], 0.0)

    def test_undoing_the_sign_conversion_leaves_the_overlap_alone(self):
        # f(+-3) overlaps only f(+-3) on a z-axis molecule, so here, and only
        # here, C^T S C cannot see the convention (the Molden check can).
        c = _canonical(_matrix())
        flipped = _canonical(_matrix() * _printed_signs()[:, None])
        s = _overlap()
        np.testing.assert_allclose(flipped.T @ s @ flipped, c.T @ s @ c, atol=1e-12)


class TestCubesFromOrcaPlot(unittest.TestCase):
    """(2) The dialog's rows "12" and "13" against orca_plot."""

    def test_each_cube_is_the_orbital_its_header_says(self):
        for mo, stem in _CUBES.items():
            with self.subTest(cube=stem):
                cube = _cube(stem)
                # File names are 1-based, ORCA's own numbers 0-based.
                self.assertTrue(stem.endswith(f"_mo{mo + 1}"))
                self.assertEqual(
                    cube["comment"], f"Molecular orbital {mo} of operator 0"
                )
                self.assertEqual(cube["orbital"], [mo])
                self.assertEqual(cube["counts"], (40, 40, 40))
                self.assertEqual(len(cube["values"]), 40**3)

    def test_the_dialog_hands_over_the_rows_own_orbital(self):
        for mo in _CUBES:
            with self.subTest(mo=mo):
                engine, key, vector = _dialog().worker_args(str(mo))
                self.assertEqual(key, f"{mo}_restricted")
                self.assertEqual(engine.n_basis, _N_BASIS)
                np.testing.assert_array_equal(vector, _canonical(_matrix()[:, mo]))

    def test_values_on_the_stated_grid(self):
        for mo in _CUBES:
            with self.subTest(mo=mo):
                r = _grid(mo)
                self.assertGreater(r["cube"], 0.2)
                self.assertLess(r["max"], _CUBE_MAX_TOL)
                self.assertLess(r["rel"], _CUBE_REL_TOL)
                # Same printed vector, same phase: no sign flip allowed.
                self.assertGreater(r["cos"], 1.0 - _CUBE_COS_TOL)

    def test_values_on_the_exact_grid(self):
        for mo, stem in _CUBES.items():
            with self.subTest(mo=mo):
                cube = _cube(stem)
                exact = _points(cube, exact=True)
                # The header's spacing is the exact one to its six decimals.
                np.testing.assert_allclose(
                    exact[1 + 40 + 1600] - exact[0], np.diag(cube["axes"]), atol=5e-7
                )
                np.testing.assert_allclose(exact[0], cube["origin"], atol=5e-7)
                r = _grid(mo, exact=True)
                self.assertLess(r["max"], _EXACT_MAX_TOL)
                self.assertLess(r["rel"], _EXACT_REL_TOL)

    def test_a_neighbouring_orbital_does_not_reproduce_the_cube(self):
        # For the HOMO, 11 is its degenerate partner and 13 the file name's number.
        for mo in _CUBES:
            for other in (mo - 1, mo + 1):
                with self.subTest(mo=mo, neighbour=other):
                    r = _grid(mo, vector=_canonical(_matrix()[:, other]))
                    self.assertGreater(r["rel"], _NEIGHBOUR_FLOOR)


class TestOrca2mklMolden(unittest.TestCase):
    """(3) The .out path against orca_2mkl's Molden file."""

    def test_same_orbitals_in_the_same_order(self):
        mos = _parser().data["mo_coeffs"]
        blocks = _molden()["mos"]
        keys = _keys()
        self.assertEqual(len(blocks), len(keys))
        energies = np.array([float(b["Ene"].replace("D", "E")) for b in blocks])
        printed = np.array([mos[k]["energy"] for k in keys])
        self.assertLess(np.abs(energies - printed).max(), _ENERGY_TOL)
        self.assertEqual(
            [float(b["Occup"]) for b in blocks], [mos[k]["occ"] for k in keys]
        )

    def test_coefficients_agree_in_orcas_sign_convention(self):
        signs = _printed_signs()
        parsed = _matrix()
        molden = _molden_matrix()
        self.assertEqual(molden.shape, parsed.shape)
        self.assertLess(
            np.abs(parsed * signs[:, None] - molden).max(), _MOLDEN_COEF_TOL
        )
        rows = np.abs(parsed - molden).max(axis=1)
        self.assertGreater(rows[signs < 0].min(), 1.0)  # 1.82 (1f), 2.02 (2f)
        self.assertLess(rows[signs > 0].max(), _MOLDEN_COEF_TOL)
        cols = np.abs(parsed - molden).max(axis=0)
        self.assertEqual(tuple(np.flatnonzero(cols > 1.0)), _PHI_MOS)  # 1.82, 2.02
        self.assertLess(np.delete(cols, _PHI_MOS).max(), 2 * _GRID_NOISE)
        self.assertLess(cols[[_HOMO, _LUMO]].max(), _MOLDEN_COEF_TOL)

    def test_molden_vectors_reproduce_the_cubes(self):
        molden = _molden_matrix() * _printed_signs()[:, None]
        for mo in _CUBES:
            with self.subTest(mo=mo):
                r = _grid(mo, vector=_canonical(molden[:, mo]), exact=True)
                self.assertLess(r["max"], _MOLDEN_MAX_TOL)
                self.assertLess(r["rel"], _MOLDEN_REL_TOL)
                self.assertGreater(r["cos"], 1.0 - _CUBE_COS_TOL)


if __name__ == "__main__":
    unittest.main()
