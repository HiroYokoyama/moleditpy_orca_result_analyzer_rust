"""Regression tests for the MO table and orbital energy diagram.

- The energy diagram counted any occupation above zero as occupied, so a
  smeared or FOD run (occupations like 0.0002 above the gap) put HOMO, the
  electron arrows and the default view on a virtual orbital, disagreeing with
  the MO table, which uses 0.1.
- The MO table converted Eh to eV with 27.2114 instead of the CODATA value
  ORCA itself prints with; the eV column drifted from ORCA's own for core
  levels of heavier atoms.
"""

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness
import test_mo_orthonormality as _ortho
from _parser_loader import load_standalone_parser

E = gui_harness.load_isolated("energy_diag")
M = gui_harness.load_isolated("mo_analysis")

CODATA_EV = 27.211386245988


class _Point:
    def __init__(self, x, y):
        self._x, self._y = x, y

    def x(self):
        return self._x

    def y(self):
        return self._y


class _Rect:
    def __init__(self, x, y, w, h):
        self._x, self._y, self._w, self._h = x, y, w, h

    def left(self):
        return self._x

    def right(self):
        return self._x + self._w

    def center(self):
        return _Point(self._x + self._w // 2, self._y + self._h // 2)


def _diagram(data):
    dlg = E.EnergyDiagramDialog(data)
    dlg.width = lambda: 500
    dlg.height = lambda: 600
    dlg.unit_combo = MagicMock()
    dlg.unit_combo.currentText.return_value = "eV"
    dlg.status_label = MagicMock()
    return dlg


class TestDiagramFractionalOccupation(unittest.TestCase):
    """Smeared occupations above the gap are not the HOMO."""

    DATA = {
        "type": "RHF",
        "energies": [-1.0, -0.8, -0.5, 0.20, 0.25, 0.6],
        "occupations": [2.0, 2.0, 1.9994, 0.0004, 0.0002, 0.0],
    }

    def setUp(self):
        self._saved = E.QRect
        E.QRect = _Rect
        self.addCleanup(lambda: setattr(E, "QRect", self._saved))

    def test_frontier_energies_follow_the_mo_table_threshold(self):
        dlg = _diagram(self.DATA)
        self.assertEqual(dlg.homo_energy, -0.5)
        self.assertEqual(dlg.lumo_energy, 0.20)

    def test_labels_put_homo_below_the_gap(self):
        dlg = _diagram(self.DATA)
        dlg.current_min, dlg.current_max = -1.5, 1.0
        dlg.paintEvent(object())
        labels = {zone[1]: zone[2] for zone in dlg.hit_zones}
        self.assertEqual(labels[2], "HOMO")
        self.assertEqual(labels[3], "LUMO")
        self.assertEqual(labels[4], "LUMO+1")

    def test_integer_occupations_are_unchanged(self):
        dlg = _diagram(
            {"type": "RHF", "energies": [-1.0, -0.5, 0.2], "occupations": [2, 2, 0]}
        )
        self.assertEqual((dlg.homo_energy, dlg.lumo_energy), (-0.5, 0.2))

    def _arrows(self, data):
        """(left edge, text) of every electron arrow the diagram paints."""
        painter = MagicMock()
        painter.fontMetrics.return_value.horizontalAdvance.return_value = 10
        dlg = _diagram(data)
        dlg.current_min, dlg.current_max = -1.5, 1.0
        with patch.object(E, "QPainter", MagicMock(return_value=painter)):
            dlg.paintEvent(object())
        return [
            (c.args[0].left(), c.args[2])
            for c in painter.drawText.call_args_list
            if len(c.args) == 3 and c.args[2] in ("↑↓", "↑", "↓")
        ]

    def test_smeared_levels_get_no_electrons(self):
        self.assertEqual([t for _, t in self._arrows(self.DATA)], ["↑↓"] * 3)

    def test_smeared_level_does_not_push_an_occupied_arrow_aside(self):
        # A level 0.0001 Eh above the HOMO with 0.0004 electrons is not an
        # occupied neighbour whose arrows the HOMO's must make room for.
        arrows = self._arrows(
            {
                "type": "RHF",
                "energies": [-1.0, -0.5, -0.4999, 0.6],
                "occupations": [2.0, 2.0, 0.0004, 0.0],
            }
        )
        self.assertEqual(len(arrows), 2)
        self.assertEqual(arrows[0][0], arrows[1][0])


class TestMOTableElectronvolts(unittest.TestCase):
    """The eV column uses the same Hartree as ORCA's E(eV) column."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        saved = M.__file__
        M.__file__ = os.path.join(tmp.name, "mo_analysis.py")
        self.addCleanup(lambda: setattr(M, "__file__", saved))
        self.host = MagicMock()
        self.host.parser.filename = os.path.join(tmp.name, "job.out")

    def test_core_level_ev_matches_codata(self):
        # Br 1s with all-electron def2-SVP; 27.2114 is 0.007 eV off here.
        mos = {
            "0_restricted": {"id": 0, "energy": -482.8, "occ": 2.0,
                             "spin": "restricted"},
            "1_restricted": {"id": 1, "energy": 0.1, "occ": 0.0,
                             "spin": "restricted"},
        }
        dlg = M.MODialog(self.host, mos)
        tree = dlg.tree
        rows = {tree.topLevelItem(i).text(0): tree.topLevelItem(i).text(3)
                for i in range(tree.topLevelItemCount())}
        self.assertEqual(rows["0"], f"{-482.8 * CODATA_EV:.3f}")

    def test_diagram_converts_an_ev_only_energy_with_codata(self):
        mos = {
            "0_restricted": {
                "id": 0,
                "energy_ev": -13137.0,
                "occ": 2.0,
                "spin": "restricted",
            },
            "1_restricted": {"id": 1, "energy": 0.1, "occ": 0.0, "spin": "restricted"},
        }
        dlg = M.MODialog(self.host, mos)
        diagram = MagicMock()
        with patch.object(M, "EnergyDiagramDialog", diagram):
            dlg.show_mo_diagram()
        energies = diagram.call_args.args[0]["energies"]
        self.assertIn(-13137.0 / CODATA_EV, energies)


def _parse(sample):
    parser = load_standalone_parser("bugfix_orca_mo").OrcaParser()
    path = os.path.join(os.path.dirname(__file__), "sample_outputs", "basic", sample + ".out")
    with open(path, encoding="utf-8") as handle:
        parser.load_from_memory(handle.read(), path)
    return parser


class TestOrcaCoefficientsReachTheEngine(unittest.TestCase):
    """The vector the MO dialog hands CalcWorker is orthonormal over the engine's basis."""

    def _vectors(self, sample, keys):
        parser = _parse(sample)
        captured = {}

        def worker(engine, key, *args):
            captured[key] = (engine, np.array(args[4], dtype=float))
            return MagicMock()

        host = SimpleNamespace(
            parser=parser, file_path=parser.filename, context=MagicMock()
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            M, "CalcWorker", worker
        ), patch.object(M, "BasisSetEngine", _ortho.ENGINE.BasisSetEngine), patch.object(
            M, "connect_queued", lambda *a, **k: None
        ), patch.object(M, "_RUNNING_WORKERS", set()), patch.object(
            M, "__file__", os.path.join(tmp, "mo_analysis.py")
        ):
            parser.filename = os.path.join(tmp, sample + ".out")
            dlg = M.MODialog(host, parser.data["mo_coeffs"])
            for key in keys:
                dlg.progress_dialog = MagicMock()
                dlg._generate_single_mo(key)
        return captured

    def _gram(self, captured, keys):
        engine = captured[keys[0]][0]
        overlap = _ortho._overlap_matrix(_ortho._basis_functions(engine))
        c = np.array([captured[k][1] for k in keys]).T
        return c.T @ overlap @ c

    def test_uhf_alpha_and_beta_vectors_are_orthonormal(self):
        keys = ["7_alpha", "8_alpha", "6_beta", "7_beta"]
        gram = self._gram(self._vectors("o2-opt_orb", keys), keys)
        np.testing.assert_allclose(np.diag(gram), 1.0, atol=1e-4)
        np.testing.assert_allclose(gram[:2, :2], np.eye(2), atol=1e-4)
        np.testing.assert_allclose(gram[2:, 2:], np.eye(2), atol=1e-4)

    def test_qzvp_vector_carries_orcas_f_and_g_signs(self):
        """Exactly the f(+-3), g(+-3), g(+-4) rows differ in sign from ORCA's printout.

        test_mo_orthonormality shows that this convention, and only it, makes
        the QZVP orbitals orthonormal; the parser converts them once, and the
        dialog's vector is the parsed one with each p block permuted from
        ORCA's pz, px, py into the engine's canonical px, py, pz.
        """
        key = "279_restricted"
        _engine, vec = self._vectors("benzene-opt-eneQZ", [key])[key]
        printed = load_standalone_parser("bugfix_orca_mo").OrcaParser()
        printed.PARSE_STEPS = [
            s for s in printed.PARSE_STEPS if s[0] != "parse_orca_signs"
        ]
        path = os.path.join(
            os.path.dirname(__file__), "sample_outputs", "basic", "benzene-opt-eneQZ.out"
        )
        with open(path, encoding="utf-8") as handle:
            printed.load_from_memory(handle.read(), path)
        rows = printed.data["mo_coeffs"][key]["coeffs"]
        flipped = {"f+3", "f-3", "g+3", "g-3", "g+4", "g-4"}
        expected = [
            -r["coeff"] if r["orb"].lstrip("0123456789") in flipped else r["coeff"]
            for r in rows
        ]
        self.assertTrue(any(r["orb"].lstrip("0123456789") in flipped for r in rows))
        np.testing.assert_array_equal(
            vec, _ortho.canonical_coefficients(_engine, expected)
        )


class TestParserToCubeEndToEnd(unittest.TestCase):
    """A real fixture through parser, dialog and worker to a cube file.

    The reference tests evaluate in memory or capture the worker's vector;
    this drives the whole path the user drives and reads the written cube
    back, so the p-block permutation, the grid geometry and the cube
    branding/stamp are checked together on the file itself.
    """

    def test_benzene_mo21_cube_file(self):
        parser = _parse("benzene-opt-ene")
        workers = []
        real_worker = M.CalcWorker

        def make_worker(*args):
            worker = real_worker(*args)
            worker.finished_sig = MagicMock()
            worker.progress_sig = MagicMock()
            worker.finished = MagicMock()
            worker.start = MagicMock()
            workers.append(worker)
            return worker

        with tempfile.TemporaryDirectory() as tmp:
            parser.filename = os.path.join(tmp, "benzene-opt-ene.out")
            host = SimpleNamespace(
                parser=parser, file_path=parser.filename, context=MagicMock()
            )
            with (
                patch.object(M, "CalcWorker", make_worker),
                patch.object(M, "connect_queued", lambda *a, **k: None),
                patch.object(M, "_RUNNING_WORKERS", set()),
                patch.object(M, "__file__", os.path.join(tmp, "mo_analysis.py")),
            ):
                dlg = M.MODialog(host, parser.data["mo_coeffs"], result_dir=tmp)
                dlg.spin_pts.setValue(12)
                dlg.spin_margin.setValue(2.0)
                dlg.progress_dialog = MagicMock()
                dlg.generation_force = True
                dlg._generate_single_mo("21_restricted")
            self.assertEqual(len(workers), 1)
            worker = workers[0]
            worker.run()
            success, path = worker.finished_sig.emit.call_args[0]
            self.assertTrue(success, path)
            with open(path, encoding="utf-8") as fh:
                lines = fh.read().splitlines()

        self.assertEqual(lines[0], "ORCA Result Analyzer Cube File: MO 22_restricted")
        self.assertIn("Generated by MoleditPy ORCA Result Analyzer v", lines[1])
        self.assertIn("grid=12", lines[1])
        self.assertIn("margin=2.00", lines[1])

        n_atoms = int(lines[2].split()[0])
        origin = np.array([float(v) for v in lines[2].split()[1:4]])
        header = [lines[i].split() for i in (3, 4, 5)]
        dims = tuple(int(h[0]) for h in header)
        self.assertEqual(dims, (12, 12, 12))
        vectors = np.array([[float(v) for v in h[1:4]] for h in header])
        values = np.array(
            [float(v) for row in lines[6 + n_atoms :] for v in row.split()]
        )
        self.assertEqual(values.shape, (12**3,))

        # The file's values are the orbital the parser printed: canonical
        # (p-permuted) coefficients evaluated on the cube's own grid. Cube
        # values print to six significant digits, hence the tolerance.
        idx = np.indices(dims).reshape(3, -1).T
        grid = origin + idx @ vectors
        raw = [r["coeff"] for r in parser.data["mo_coeffs"]["21_restricted"]["coeffs"]]
        expected = worker.engine.evaluate_mo_on_grid(
            21, grid, _ortho.canonical_coefficients(worker.engine, raw)
        )
        np.testing.assert_allclose(values, expected, rtol=2e-5, atol=1e-8)
        self.assertGreater(np.abs(values).max(), 0.1)


if __name__ == "__main__":
    unittest.main()
