"""
tests/test_bugfix_orca_other.py
Regressions for wrong results in the analysis windows: the scan summary that
repeated each converged scan point before its own cycles, NBO hybrids numbered
from 0 under an orbital labelled from 1, a Force window reload that replaced
the job being shown with the last one, and ghost atoms (ZA = 0) treated as real
nuclei in the 3D structure and the dipole anchor.
"""

import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness
from _parser_loader import load_standalone_parser

_SAMPLES = os.path.join(os.path.dirname(__file__), "sample_outputs", "basic")
OrcaParser = load_standalone_parser("orca_parser_bugfix_other").OrcaParser


def _parse(name):
    path = os.path.join(_SAMPLES, name)
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    parser = OrcaParser()
    parser.load_from_memory(text, path)
    return parser


TR = gui_harness.load_isolated("traj_analysis")
FA = gui_harness.load_isolated("force_analysis")
B = gui_harness.load_isolated("bond_analysis")
D = gui_harness.load_isolated("dipole_analysis")
G = gui_harness.load_isolated("gui")


class TestScanSummariesAreNotFrames(unittest.TestCase):
    """ethane-scan.out: 5 relaxed scan points, each optimized in 5-7 cycles."""

    @classmethod
    def setUpClass(cls):
        cls.steps = _parse("ethane-scan.out").data["scan_steps"]

    def test_the_summary_repeats_the_converged_point(self):
        group = [s for s in self.steps if s["scan_step_id"] == 1]
        summary = next(s for s in group if s["type"] == "scan_step")
        final = next(s for s in group if s["type"] == "opt_final")
        self.assertEqual(group[0], summary)
        self.assertEqual(summary["coords"], final["coords"])
        self.assertEqual(summary["energy"], final["energy"])

    def _gui(self):
        parser = MagicMock()
        parser.data = {"scan_steps": self.steps, "charge": 0}
        dlg = G.OrcaResultAnalyzerDialog(MagicMock(), parser, "", context=MagicMock())
        dlg.traj_dlg = dlg.conv_graph_dlg = None
        return dlg

    def test_the_full_trajectory_starts_each_scan_point_at_cycle_1(self):
        dlg = self._gui()
        with patch.object(G, "TrajectoryResultDialog") as traj:
            dlg.show_trajectory()
        frames = traj.call_args.args[1]
        self.assertEqual(len(frames), len(self.steps) - 5)
        self.assertNotIn("scan_step", {s["type"] for s in frames})
        self.assertEqual((frames[0]["type"], frames[0]["step"]), ("opt_cycle", 1))
        self.assertAlmostEqual(frames[0]["energy"], -79.791503286)
        shown = TR.TrajectoryResultDialog(MagicMock(), frames, context=MagicMock())
        self.assertEqual(len(shown.scan_points), 5)

    def test_the_convergence_graph_has_one_point_per_cycle(self):
        dlg = self._gui()
        with patch.object(G, "ConvergenceGraphDialog") as graph:
            dlg.show_convergence_graph_direct()
        frames = graph.call_args.args[1]
        self.assertNotIn("scan_step", {s["type"] for s in frames})
        self.assertEqual(len(frames), len(self.steps) - 5)

    def test_the_force_window_steps_through_cycles_only(self):
        parser = MagicMock()
        parser.data = {"scan_steps": self.steps, "atoms": [], "gradients": []}
        viewer = FA.ForceViewerDialog(MagicMock(), [], parser=parser)
        self.assertEqual(len(viewer.traj_steps), len(self.steps) - 5)

    def test_a_summary_without_its_cycles_is_kept(self):
        dlg = self._gui()
        dlg.parser.data["scan_steps"] = [
            {"type": "scan_step", "scan_step_id": 1, "energy": -1.0}
        ]
        with patch.object(G, "TrajectoryResultDialog") as traj:
            dlg.show_trajectory()
        self.assertEqual(len(traj.call_args.args[1]), 1)


class TestNboDetailNumbering(unittest.TestCase):
    def test_hybrids_use_the_orbitals_own_atom_numbers(self):
        data = _parse("nbo-test.out").data
        orbital = next(o for o in data["nbo_orbitals"] if o["index"] == 4)
        self.assertEqual(" ".join(orbital["atoms"].split()), "O 1- H 2")
        host = MagicMock()
        host.parser.data = data
        dlg = B.BondAnalysisDialog(host, data)
        row = data["nbo_orbitals"].index(orbital)
        with patch.object(B.QMessageBox, "information") as info:
            dlg._show_nbo_detail(row)
        text = info.call_args.args[2]
        self.assertIn("  O 1:  s 22.56%", text)
        self.assertIn("  H 2:  s 99.76%", text)
        self.assertNotIn("  O 0:", text)


def _job(label):
    return {
        "label": label,
        "gradients": [],
        "scan_steps": [],
        "atoms": ["O"],
        "coords": [[0.0, 0.0, 0.0]],
        "termination_status": "Terminated normally",
    }


class TestForceReloadKeepsTheShownJob(unittest.TestCase):
    def _reload(self, shown):
        parser = MagicMock()
        parser.filename = __file__
        parser.job_data = [_job("old 1"), _job("old 2")]
        parser.data = parser.job_data[shown]
        fresh = types.SimpleNamespace(
            data=_job("new 2"),
            lines=[],
            raw_content="",
        )
        fresh.job_data = [_job("new 1"), fresh.data]
        with patch.object(FA, "load_orca_parser", MagicMock(return_value=fresh)):
            dlg = FA.ForceViewerDialog(MagicMock(), [], parser=parser)
            dlg.reload_data()
        return parser

    def test_an_earlier_job_is_reloaded_as_itself(self):
        parser = self._reload(0)
        self.assertEqual(parser.data["label"], "new 1")
        self.assertIs(parser.data, parser.job_data[0])

    def test_the_last_job_is_reloaded_as_the_last_job(self):
        self.assertEqual(self._reload(1).data["label"], "new 2")


WATER_GHOSTS = {
    "atoms": ["O", "H", "H", "H", "H"],
    "atom_ghost": [False, False, False, True, True],
    "coords": [
        [0.0, 0.0, 0.1173],
        [0.0, 0.7572, -0.4692],
        [0.0, -0.7572, -0.4692],
        [0.0, 0.0, 1.1173],
        [0.0, 0.0, 2.1173],
    ],
    "charge": 0,
}


class _FakeAtom:
    def __init__(self, sym):
        self.sym = sym


class _FakeMol:
    def __init__(self):
        self.atoms = []

    def AddAtom(self, atom):
        self.atoms.append(atom.sym)
        return len(self.atoms) - 1

    def AddConformer(self, conf):
        self.conf = conf

    def GetMol(self):
        return self


class TestGhostAtomsAreNotNuclei(unittest.TestCase):
    def test_the_3d_structure_draws_ghosts_as_dummies(self):
        parser = MagicMock()
        parser.data = dict(WATER_GHOSTS)
        context = MagicMock()
        dlg = G.OrcaResultAnalyzerDialog(MagicMock(), parser, "", context=context)
        dlg.traj_dlg = dlg.freq_dlg = None
        chem = types.SimpleNamespace(
            RWMol=_FakeMol, Conformer=lambda *a: MagicMock(), Atom=_FakeAtom
        )
        utils = sys.modules[G.structure_symbols.__module__]
        with (
            patch.object(G, "Chem", chem),
            patch.object(G, "Point3D", MagicMock()),
            patch.object(G, "determine_bonds_without_dummies") as bonds,
            patch.object(utils, "normalize_atom_symbol", lambda s: s.strip()),
        ):
            dlg.load_structure_3d()
        mol = context.draw_molecule_3d.call_args.args[0]
        self.assertEqual(mol.atoms, ["O", "H", "H", "*", "*"])
        bonds.assert_called_once()

    def _weights(self, atoms, kind):
        table = {"mass": {"O": 16.0, "H": 1.0}, "charge": {"O": 8.0, "H": 1.0}}
        return D.np.array([table[kind][a] for a in atoms])

    def test_the_dipole_anchor_leaves_ghosts_out(self):
        d = WATER_GHOSTS
        for mode, z in (
            ("mass", 16 * 0.1173 - 2 * 0.4692),
            ("charge", 8 * 0.1173 - 2 * 0.4692),
        ):
            total = 18.0 if mode == "mass" else 10.0
            p = D.anchor_point(
                mode, d["atoms"], d["coords"], self._weights, ghosts=d["atom_ghost"]
            )
            self.assertAlmostEqual(float(p[2]), z / total, places=9)
        p = D.anchor_point(
            "centroid", d["atoms"], d["coords"], self._weights, ghosts=d["atom_ghost"]
        )
        self.assertAlmostEqual(float(p[2]), (0.1173 - 2 * 0.4692) / 3, places=9)

    def test_the_dipole_window_anchors_the_arrow_without_ghosts(self):
        """The window must hand the parser's ghost flags to anchor_point."""

        def value(v):
            return types.SimpleNamespace(value=lambda: v)

        dlg = D.DipoleDialog.__new__(D.DipoleDialog)
        dlg.dipole_data = {"vector_debye": [0.0, 0.0, 1.0]}
        dlg.parent_dlg = types.SimpleNamespace(
            mw=types.SimpleNamespace(plotter=MagicMock()),
            parser=types.SimpleNamespace(data=dict(WATER_GHOSTS)),
        )
        dlg.arrow_actor = None
        dlg.arrow_color = "cyan"
        dlg.arrow_res = 20
        dlg.chk_show = types.SimpleNamespace(isChecked=lambda: True)
        dlg.chk_reverse = types.SimpleNamespace(isChecked=lambda: False)
        dlg.spin_scale = value(1.0)
        dlg.spin_width = value(0.2)
        dlg.spin_alpha = value(1.0)
        dlg.combo_anchor = types.SimpleNamespace(currentData=lambda: "centroid")
        dlg.combo_place = types.SimpleNamespace(currentData=lambda: "tail")
        arrows = []
        with patch.object(
            D.pv, "Arrow", lambda **k: arrows.append(k) or object(), create=True
        ):
            dlg.update_view()
        self.assertEqual(len(arrows), 1)
        # Centroid of O, H, H; with the two ghosts it would be +0.483.
        self.assertAlmostEqual(
            float(arrows[0]["start"][2]), (0.1173 - 2 * 0.4692) / 3, places=9
        )

    def test_the_force_window_draws_ghosts_as_dummies(self):
        """ForceViewerDialog.update_structure builds its own molecule from the frame."""
        numbers = {"O": 8, "H": 1, "*": 0}

        class _Mol:
            def __init__(self):
                self.numbers = []

            def AddAtom(self, atom):
                self.numbers.append(atom)
                return len(self.numbers) - 1

            def AddConformer(self, conf):
                self.conf = conf

            def GetMol(self):
                return self

        chem = types.ModuleType("rdkit.Chem")
        chem.RWMol = _Mol
        chem.Conformer = MagicMock
        chem.Atom = lambda number: number
        chem.GetPeriodicTable = lambda: types.SimpleNamespace(
            GetAtomicNumber=lambda sym: numbers[sym]
        )
        geometry = types.ModuleType("rdkit.Geometry")
        geometry.Point3D = lambda *xyz: xyz
        rdkit = types.ModuleType("rdkit")
        rdkit.Chem, rdkit.Geometry = chem, geometry
        utils = sys.modules[f"{FA.__package__}.utils"]
        context = MagicMock()
        dlg = FA.ForceViewerDialog.__new__(FA.ForceViewerDialog)
        dlg.parser = types.SimpleNamespace(data=dict(WATER_GHOSTS))
        dlg.parent_dlg = types.SimpleNamespace(context=context)
        with (
            patch.dict(
                sys.modules,
                {"rdkit": rdkit, "rdkit.Chem": chem, "rdkit.Geometry": geometry},
            ),
            patch.object(utils, "determine_bonds_without_dummies") as bonds,
        ):
            dlg.update_structure(WATER_GHOSTS["atoms"], WATER_GHOSTS["coords"])
        bonds.assert_called_once()
        drawn = context.draw_molecule_3d.call_args.args[0]
        self.assertEqual(drawn.numbers, [8, 1, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()
