"""
tests/test_feature_reference_orca.py

Frequencies, Raman, a transition state, an IRC and open-shell population
analyses checked against real ORCA 6.1.1 output
(tests/sample_outputs/feature_reference/, hcn_ts.out gzip-compressed, contents
unchanged):

- orca_h2o_raman/h2o_raman.out: H2O B3LYP Opt NumFreq, %elprop Polar 1,
  E = -76.321269061983 Eh. IR 55.06 / 4.80 / 26.26 km/mol and Raman activity
  6.782360 / 77.087211 / 36.701474 at 1637.77 / 3788.26 / 3882.78 cm-1, with
  depolarization ratios 0.527709 / 0.165439 / 0.749965 beside them.
- orca_hcn_ts_irc/hcn_ts.out: HCN <-> HNC OptTS Freq, E = -93.224273604750.
  The Hessian at the starting geometry prints -774.06 cm-1 as an imaginary
  mode; the final frequency job at the TS has one imaginary mode, -1122.05
  cm-1, and G = -93.23453854 Eh. Every view must show the final one.
- orca_hcn_ts_irc/hcn_irc.out: IRC from that TS (MaxIter 100), both directions
  converged, path summary from the HCN end (-93.300413) through the TS
  (-93.224280, point 34) to the HNC end (-93.278634), 68 points. The output
  holds no geometries along the path; ORCA writes them to
  hcn_irc_IRC_Full_trj.xyz (68 frames; _F 34 and _B 33 frames without the TS),
  copied here unchanged.
- orca_o2_triplet_pop/o2_triplet_pop.out: triplet O2 UKS B3LYP/def2-TZVP,
  E = -150.329852647454, <S**2> = 2.009065. Mulliken and Loewdin print charge
  and spin (1.000000 per O); Hirshfeld and MBIS print charge 0.000001 and
  spin 0.999999 per O (MBIS also population 7.999999).
"""

import contextlib
import csv
import gzip
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness

CLI = gui_harness.load_isolated("cli")
F = gui_harness.load_isolated("freq_analysis")
TH = gui_harness.load_isolated("thermal_analysis")
T = gui_harness.load_isolated("traj_analysis")
C = gui_harness.load_isolated("charge_analysis")
G = gui_harness.load_isolated("gui")

_REF = os.path.join(os.path.dirname(__file__), "sample_outputs", "feature_reference")
_RAMAN = os.path.join(_REF, "orca_h2o_raman", "h2o_raman.out")
_TS_GZ = os.path.join(_REF, "orca_hcn_ts_irc", "hcn_ts.out.gz")
_IRC = os.path.join(_REF, "orca_hcn_ts_irc", "hcn_irc.out")
_IRC_FULL = os.path.join(_REF, "orca_hcn_ts_irc", "hcn_irc_IRC_Full_trj.xyz")
_O2 = os.path.join(_REF, "orca_o2_triplet_pop", "o2_triplet_pop.out")

_CACHE = {}


def _tmpdir():
    if "tmp" not in _CACHE:
        _CACHE["tmp"] = tempfile.mkdtemp(prefix="orca_feature_ref_")
    return _CACHE["tmp"]


def tearDownModule():
    if "tmp" in _CACHE:
        shutil.rmtree(_CACHE.pop("tmp"), ignore_errors=True)


def _ts_path():
    """hcn_ts.out decompressed to a temp file, as the user would have it."""
    path = os.path.join(_tmpdir(), "hcn_ts.out")
    if not os.path.exists(path):
        with gzip.open(_TS_GZ, "rt", encoding="utf-8") as src:
            text = src.read()
        with open(path, "w", encoding="utf-8") as dst:
            dst.write(text)
    return path


def _data(path):
    if path not in _CACHE:
        _CACHE[path] = CLI.parse_file(path)
    return _CACHE[path]


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = CLI.main(list(argv))
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class _Isolated(unittest.TestCase):
    """Redirect each dialog module's settings path into a temp dir."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        for mod in (F, TH, T, C):
            saved = mod.__file__
            mod.__file__ = os.path.join(self._tmp.name, "mod.py")
            self.addCleanup(setattr, mod, "__file__", saved)


def _tree_rows(dlg, ncols=5):
    tree = dlg.tree
    return [
        [tree.topLevelItem(i).text(c) for c in range(ncols)]
        for i in range(tree.topLevelItemCount())
    ]


def _thermal_rows(data):
    dlg = TH.ThermalTableDialog(None, data)
    return {row[0]: row[1] for row in dlg.table_rows()}


class H2ORaman(_Isolated):
    def test_energy_and_frequencies(self):
        d = _data(_RAMAN)
        self.assertEqual(d["scf_energy"], -76.321269061983)
        vib = [(f["freq"], f["ir"], f["raman"]) for f in d["frequencies"][6:]]
        self.assertEqual(
            vib,
            [
                (1637.77, 55.06, 6.78236),
                (3788.26, 4.80, 77.087211),
                (3882.78, 26.26, 36.701474),
            ],
        )
        self.assertEqual([f["freq"] for f in d["frequencies"][:6]], [0.0] * 6)
        self.assertEqual(d["thermal"]["imaginary_freq_count"], 0)

    def test_frequency_window_rows(self):
        d = _data(_RAMAN)
        dlg = F.FrequencyDialog(
            MagicMock(), d["frequencies"], d["atoms"], d["coords"], MagicMock()
        )
        self.assertEqual(
            _tree_rows(dlg),
            [
                ["6", "1637.77", "1637.77", "55.06", "6.78"],
                ["7", "3788.26", "3788.26", "4.80", "77.09"],
                ["8", "3882.78", "3882.78", "26.26", "36.70"],
            ],
        )

    def test_depolarization_ratios_are_read(self):
        d = _data(_RAMAN)
        self.assertEqual(
            [f["raman_depol"] for f in d["frequencies"][6:]],
            [0.527709, 0.165439, 0.749965],
        )
        self.assertNotIn("raman_depol", d["frequencies"][0])

    def test_frequency_window_depolarization_column(self):
        d = _data(_RAMAN)
        dlg = F.FrequencyDialog(
            MagicMock(), d["frequencies"], d["atoms"], d["coords"], MagicMock()
        )
        self.assertEqual(dlg.tree.headerItem().text(5), "Depolarization")
        self.assertEqual(
            [row[4:] for row in _tree_rows(dlg, 6)],
            [["6.78", "0.5277"], ["77.09", "0.1654"], ["36.70", "0.7500"]],
        )

    def test_no_depolarization_column_without_raman(self):
        d = _data(_ts_path())
        dlg = F.FrequencyDialog(
            MagicMock(), d["frequencies"], d["atoms"], d["coords"], MagicMock()
        )
        self.assertFalse(dlg.has_depol)
        self.assertEqual(dlg.tree.columnCount(), 5)

    def test_raman_sticks_export_the_printed_activities(self):
        d = _data(_RAMAN)
        win = F.FreqSpectrumWindow(MagicMock(), d["frequencies"])
        win.radio_raman.setChecked(True)
        win.switch_spectrum_type()
        path = os.path.join(self._tmp.name, "sticks.csv")
        self.assertTrue(win.spectrum.save_sticks_csv(path))
        with open(path, encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(
            rows[0], ["Raman Shift (cm-1)", "Activity (Å⁴/amu)", "Depolarization"]
        )
        self.assertEqual(
            [tuple(float(v) for v in row) for row in rows[1:]],
            [
                (1637.77, 6.78236, 0.527709),
                (3788.26, 77.087211, 0.165439),
                (3882.78, 36.701474, 0.749965),
            ],
        )

    def test_ir_sticks_have_no_depolarization(self):
        d = _data(_RAMAN)
        win = F.FreqSpectrumWindow(MagicMock(), d["frequencies"])
        win.radio_raman.setChecked(True)
        win.switch_spectrum_type()
        win.radio_raman.setChecked(False)
        win.switch_spectrum_type()
        path = os.path.join(self._tmp.name, "ir_sticks.csv")
        self.assertTrue(win.spectrum.save_sticks_csv(path))
        with open(path, encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0], ["Frequency (cm-1)", "Intensity (km/mol)"])
        self.assertEqual(
            [(float(x), float(y)) for x, y in rows[1:]],
            [(1637.77, 55.06), (3788.26, 4.8), (3882.78, 26.26)],
        )

    def test_command_line(self):
        code, out, err = _cli("parse", _RAMAN)
        self.assertEqual(code, 0, err)
        self.assertIn("Energy:      -76.3212690620 Eh (final single point)", out)
        self.assertIn("Frequencies: 3 modes, 0 imaginary", out)
        self.assertIn("Gibbs:       -76.31772738 Eh at 298.15 K", out)


class HCNTransitionState(_Isolated):
    def test_the_final_frequency_job_is_read(self):
        d = _data(_ts_path())
        self.assertEqual(d["scf_energy"], -93.22427360475)
        vib = [(f["freq"], f["ir"]) for f in d["frequencies"][6:]]
        self.assertEqual(vib, [(-1122.05, 0.0), (2090.03, 10.31), (2626.89, 150.74)])
        self.assertNotIn(-774.06, [f["freq"] for f in d["frequencies"]])

    def test_imaginary_count_and_thermochemistry(self):
        d = _data(_ts_path())
        thermal = d["thermal"]
        self.assertEqual(thermal["imaginary_freq_count"], 1)
        self.assertEqual(thermal["imaginary_freqs"], [-1122.05])
        self.assertEqual(thermal["electronic_energy"], -93.2242736)
        self.assertEqual(thermal["zpe"], 0.01074593)
        self.assertEqual(thermal["enthalpy"], -93.20975049)
        self.assertEqual(thermal["entropy"], 0.02478805)
        self.assertEqual(thermal["gibbs"], -93.23453854)
        self.assertEqual(d["jobs"][0]["n_imaginary"], 1)
        self.assertEqual(d["jobs"][0]["imaginary_freqs"], [-1122.05])

    def test_windows(self):
        d = _data(_ts_path())
        dlg = F.FrequencyDialog(
            MagicMock(), d["frequencies"], d["atoms"], d["coords"], MagicMock()
        )
        self.assertEqual(
            _tree_rows(dlg),
            [
                ["6", "-1122.05", "-1122.05", "0.00", "0.00"],
                ["7", "2090.03", "2090.03", "10.31", "0.00"],
                ["8", "2626.89", "2626.89", "150.74", "0.00"],
            ],
        )
        rows = _thermal_rows(d["thermal"])
        self.assertTrue(rows["Imaginary Frequencies"].startswith("1 (-1122."))
        self.assertEqual(rows["Gibbs Free Energy (G)"], "-93.23453854")

    def test_optimisation_steps(self):
        steps = _data(_ts_path())["scan_steps"]
        self.assertEqual(
            [(s["type"], s["energy"]) for s in steps],
            [
                ("opt_cycle", -93.2273409),
                ("opt_cycle", -93.224273516),
                ("opt_cycle", -93.224333004),
                ("opt_cycle", -93.2242842),
                ("opt_cycle", -93.224275708),
                ("opt_final", -93.22427360475),
            ],
        )
        dlg = T.TrajectoryResultDialog(MagicMock(), steps, context=MagicMock())
        self.assertEqual(dlg.energies[-1], -93.22427360475)
        self.assertEqual(len(dlg.steps), 6)

    def test_command_line(self):
        code, out, err = _cli("parse", _ts_path())
        self.assertEqual(code, 0, err)
        self.assertIn("Frequencies: 3 modes, 1 imaginary (-1122.0 cm-1)", out)
        self.assertNotIn("774", out)
        self.assertIn("Gibbs:       -93.23453854 Eh at 298.15 K", out)
        self.assertIn("Optimised:   converged", out)


def _irc_alone():
    """hcn_irc.out copied without its trajectory files."""
    path = os.path.join(_tmpdir(), "alone", "hcn_irc.out")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path))
        shutil.copy(_IRC, path)
    return path


def _irc_full_frames():
    """(energy, atoms, coords) of each frame of hcn_irc_IRC_Full_trj.xyz, read directly."""
    with open(_IRC_FULL, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    frames = []
    i = 0
    while i < len(lines):
        n = int(lines[i])
        energy = float(lines[i + 1].split()[-1])
        rows = [line.split() for line in lines[i + 2 : i + 2 + n]]
        frames.append(
            (energy, [r[0] for r in rows], [[float(v) for v in r[1:4]] for r in rows])
        )
        i += 2 + n
    return frames


class HCNIrc(_Isolated):
    def test_the_transition_state_point_is_still_the_structure(self):
        d = _data(_IRC)
        self.assertEqual(d["scf_energy"], -93.22427959141)
        self.assertEqual(d["scan_steps"], [])
        self.assertEqual(d["frequencies"], [])

    def test_path_summary(self):
        path = _data(_IRC)["irc_path"]
        self.assertEqual([p["step"] for p in path], list(range(1, 69)))
        self.assertEqual(
            [(p["step"], p["energy"], p["de_kcal"]) for p in path if p["ts"]],
            [(34, -93.22428, 0.0)],
        )
        self.assertEqual(
            (path[0]["energy"], path[0]["de_kcal"], path[0]["max_grad"], path[0]["rms_grad"]),
            (-93.300413, -47.774421, 0.000676, 0.000281),
        )
        self.assertEqual((path[-1]["energy"], path[-1]["de_kcal"]), (-93.278634, -34.107904))
        self.assertEqual(min(p["energy"] for p in path), -93.300413)
        self.assertEqual(_data(_IRC)["jobs"][0]["n_irc_points"], 68)

    def test_geometries_come_from_the_full_trajectory(self):
        d = _data(_IRC)
        self.assertEqual(d["irc_trj_file"], "hcn_irc_IRC_Full_trj.xyz")
        self.assertEqual(os.path.normpath(d["irc_trj_path"]), os.path.normpath(_IRC_FULL))
        frames = _irc_full_frames()
        self.assertEqual(len(frames), 68)
        for point, (energy, atoms, coords) in zip(d["irc_path"], frames):
            self.assertEqual(point["trj_energy"], energy)
            self.assertEqual(point["atoms"], atoms)
            self.assertEqual(point["coords"], coords)
            self.assertAlmostEqual(point["energy"], energy, places=6)
        # The TS frame is the output's own structure and final energy.
        ts = d["irc_path"][33]
        self.assertEqual(ts["trj_energy"], d["scf_energy"])
        for got, want in zip(ts["coords"], d["coords"]):
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, places=5)

    def test_ends_are_hcn_and_hnc(self):
        path = _data(_IRC)["irc_path"]

        def bonded_to_h(point):
            atoms, coords = point["atoms"], point["coords"]
            h = coords[atoms.index("H")]
            dist = {
                sym: sum((a - b) ** 2 for a, b in zip(coords[k], h)) ** 0.5
                for k, sym in enumerate(atoms)
                if sym != "H"
            }
            return min(dist, key=dist.get)

        self.assertEqual(bonded_to_h(path[0]), "C")
        self.assertEqual(bonded_to_h(path[-1]), "N")

    def test_without_the_trajectory_the_points_have_no_geometry(self):
        d = CLI.parse_file(_irc_alone())
        self.assertEqual(len(d["irc_path"]), 68)
        self.assertTrue(all(p["atoms"] == [] for p in d["irc_path"]))
        self.assertNotIn("irc_trj_path", d)

    def test_a_trajectory_of_another_run_is_not_used(self):
        folder = os.path.join(self._tmp.name, "mismatch")
        os.makedirs(folder)
        out = os.path.join(folder, "hcn_irc.out")
        shutil.copy(_IRC, out)
        shutil.copy(
            os.path.join(_REF, "orca_hcn_ts_irc", "hcn_irc_IRC_F_trj.xyz"),
            os.path.join(folder, "hcn_irc_IRC_Full_trj.xyz"),
        )
        d = CLI.parse_file(out)
        self.assertTrue(all(p["atoms"] == [] for p in d["irc_path"]))
        self.assertEqual(
            d["irc_trj_warning"],
            "hcn_irc_IRC_Full_trj.xyz has 34 frames, the IRC path summary 68 points",
        )

    def _window(self, data=None):
        steps = CLI.irc_trajectory_steps((data or _data(_IRC))["irc_path"])
        return T.TrajectoryResultDialog(MagicMock(), steps, context=MagicMock())

    def test_trajectory_window_steps_through_the_path(self):
        dlg = self._window()
        self.assertEqual(len(dlg.steps), 68)
        self.assertEqual(dlg.energies[0], -93.300413143313)
        self.assertEqual(dlg.energies[33], -93.22427959141)
        self.assertEqual(dlg.energies[-1], -93.278634114755)
        self.assertTrue(dlg.radio_rel.isChecked())
        self.assertTrue(dlg.radio_idx.isChecked())
        self.assertTrue(dlg.btn_play.isEnabled())
        self.assertEqual(dlg.slider.maximum(), 67)
        dlg.on_step_changed(33)
        self.assertEqual(
            dlg.lbl_info.text(),
            "Step 34/68 | TS | 199.88861308 kJ/mol (Abs: -93.2242795914 Eh)",
        )
        dlg.on_step_changed(67)
        self.assertEqual(
            dlg.lbl_info.text(),
            "Step 68/68 | 57.18083163 kJ/mol (Abs: -93.2786341148 Eh)",
        )

    def test_trajectory_window_without_geometries_shows_the_profile(self):
        dlg = self._window(CLI.parse_file(_irc_alone()))
        self.assertEqual(len(dlg.steps), 68)
        self.assertEqual(dlg.energies[33], -93.22428)
        self.assertFalse(dlg.btn_play.isEnabled())

    def test_trajectory_csv_marks_the_ts(self):
        dlg = self._window()
        out = os.path.join(self._tmp.name, "irc.csv")
        saved = T.QFileDialog
        T.QFileDialog = MagicMock()
        T.QFileDialog.getSaveFileName.return_value = (out, "CSV Files (*.csv)")
        self.addCleanup(setattr, T, "QFileDialog", saved)
        dlg.save_csv()
        with open(out, encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0], ["Step", "Energy_kJ_mol", "Mode", "TS"])
        self.assertEqual(len(rows), 69)
        self.assertEqual(rows[34][0], "34")
        self.assertEqual(rows[34][3], "TS")
        self.assertEqual(float(rows[1][1]), 0.0)
        self.assertEqual([r[3] for r in rows[1:]].count("TS"), 1)

    def test_main_window_opens_the_irc_path(self):
        parser = MagicMock()
        parser.data = _data(_IRC)
        dlg = G.OrcaResultAnalyzerDialog(MagicMock(), parser, "", context=MagicMock())
        dlg.traj_dlg = None
        dlg.update_button_states()
        self.assertTrue(dlg.btn_traj.isEnabled())
        with patch.object(G, "TrajectoryResultDialog") as traj:
            dlg.show_trajectory()
        steps = traj.call_args.args[1]
        self.assertEqual(traj.call_args.kwargs["title"], "IRC Path")
        self.assertEqual(len(steps), 68)
        self.assertEqual([s["step"] for s in steps if s["irc_ts"]], [34])

    def test_main_window_asks_when_there_are_optimisation_steps_too(self):
        data = dict(_data(_IRC))
        data["scan_steps"] = _data(_ts_path())["scan_steps"]
        parser = MagicMock()
        parser.data = data
        dlg = G.OrcaResultAnalyzerDialog(MagicMock(), parser, "", context=MagicMock())
        dlg.traj_dlg = None
        for answer, title, count in (
            (("IRC path", True), "IRC Path", 68),
            (("Optimization / scan steps", True), "Trajectory / NEB Analysis", 6),
        ):
            with self.subTest(answer=answer[0]):
                with patch.object(G, "QInputDialog") as ask, patch.object(
                    G, "TrajectoryResultDialog"
                ) as traj:
                    ask.getItem.return_value = answer
                    dlg.show_trajectory()
                self.assertEqual(traj.call_args.kwargs["title"], title)
                self.assertEqual(len(traj.call_args.args[1]), count)
        with patch.object(G, "QInputDialog") as ask, patch.object(
            G, "TrajectoryResultDialog"
        ) as traj:
            ask.getItem.return_value = ("IRC path", False)
            dlg.show_trajectory()
        traj.assert_not_called()

    def test_command_line_summary(self):
        code, out, err = _cli("parse", _IRC)
        self.assertEqual(code, 0, err)
        self.assertIn(
            "IRC:         68 points, TS at point 34 (-93.224280 Eh), "
            "ends -93.300413 Eh (point 1) and -93.278634 Eh (point 68)\n"
            "             geometries from hcn_irc_IRC_Full_trj.xyz\n",
            out,
        )
        code, out, err = _cli("parse", _irc_alone())
        self.assertEqual(code, 0, err)
        self.assertIn(
            "             no geometries: hcn_irc_IRC_Full_trj.xyz not found beside the output",
            out,
        )

    def test_xyz_all_writes_the_irc_points(self):
        code, out, err = _cli("xyz", _IRC, "--all")
        self.assertEqual(code, 0, err)
        lines = out.splitlines()
        self.assertEqual(len(lines), 68 * 5)
        comments = lines[1::5]
        self.assertEqual(
            comments[0], "hcn_irc.out  IRC point 1  E = -93.300413143313 Eh"
        )
        self.assertEqual(
            comments[33], "hcn_irc.out  IRC point 34  E = -93.224279591410 Eh  TS"
        )
        self.assertEqual(
            comments[67], "hcn_irc.out  IRC point 68  E = -93.278634114755 Eh"
        )
        frames = _irc_full_frames()
        for k in (0, 33, 67):
            rows = [line.split() for line in lines[5 * k + 2 : 5 * k + 5]]
            self.assertEqual([r[0] for r in rows], frames[k][1])
            self.assertEqual(
                [[float(v) for v in r[1:]] for r in rows], frames[k][2]
            )

    def test_xyz_all_explains_missing_irc_geometries(self):
        code, out, err = _cli("xyz", _irc_alone(), "--all")
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(
            err.strip(),
            "Error: hcn_irc.out has no optimisation or scan steps, and the "
            "geometries of its 68 IRC points are not in the output: "
            "hcn_irc_IRC_Full_trj.xyz was not found beside it.",
        )

    def test_xyz_help_names_the_irc_trajectory(self):
        code, out, _ = _cli("xyz", "--help")
        self.assertEqual(code, 0)
        self.assertIn("_IRC_Full_trj.xyz", " ".join(out.split()))


class O2TripletPopulations(_Isolated):
    def test_spin_contamination(self):
        d = _data(_O2)
        self.assertEqual(d["scf_energy"], -150.329852647454)
        self.assertEqual(d["mult"], 3)
        self.assertEqual(d["spin_s2"]["actual"], 2.009065)
        self.assertEqual(d["spin_s2"]["ideal"], 2.0)

    def test_every_scheme_carries_the_printed_spin(self):
        charges = _data(_O2)["charges"]
        expected = {
            "Mulliken": [(0.0, 1.0), (0.0, 1.0)],
            "Loewdin": [(0.0, 1.0), (0.0, 1.0)],
            "Hirshfeld": [(0.000001, 0.999999), (0.000001, 0.999999)],
            "MBIS": [(0.000001, 0.999999), (0.000001, 0.999999)],
        }
        for scheme, values in expected.items():
            with self.subTest(scheme=scheme):
                rows = charges[scheme]
                self.assertEqual([r["atom_sym"] for r in rows], ["O", "O"])
                self.assertEqual([(r["charge"], r["spin"]) for r in rows], values)
        self.assertEqual([r["population"] for r in charges["MBIS"]], [7.999999] * 2)
        self.assertEqual(
            [(r["valency"], r["bonded_valency"]) for r in charges["Mayer"]],
            [(2.3652, 1.8233)] * 2,
        )

    def _dialog(self):
        host = MagicMock()
        host.file_path = os.path.join(self._tmp.name, "o2_triplet_pop.out")
        return C.ChargeDialog(host, _data(_O2)["charges"])

    def test_charge_window_shows_mulliken_and_loewdin_spin(self):
        dlg = self._dialog()
        for scheme, spin in (
            ("Mulliken", "1.0000"),
            ("Loewdin", "1.0000"),
            ("Hirshfeld", "1.0000"),
            ("MBIS", "1.0000"),
        ):
            with self.subTest(scheme=scheme):
                dlg.on_type_change(scheme)
                headers = [
                    dlg.table.horizontalHeaderItem(c).text()
                    for c in range(dlg.table.columnCount())
                ]
                self.assertIn("Spin", headers)
                col = headers.index("Spin")
                self.assertEqual(
                    [dlg.table.item(r, col).text() for r in range(2)], [spin, spin]
                )

    def test_csv_export_has_the_mulliken_spin(self):
        dlg = self._dialog()
        dlg.on_type_change("Mulliken")
        out = os.path.join(self._tmp.name, "charges.csv")
        saved = C.QFileDialog
        C.QFileDialog = MagicMock()
        C.QFileDialog.getSaveFileName.return_value = (out, "CSV Files (*.csv)")
        self.addCleanup(setattr, C, "QFileDialog", saved)
        dlg.export_csv()
        with open(out, encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0], ["Index", "Atom", "Charge", "Spin"])
        self.assertEqual(rows[1:], [["0", "O", "-0.0", "1.0"], ["1", "O", "0.0", "1.0"]])

    def test_command_line(self):
        code, out, err = _cli("parse", _O2)
        self.assertEqual(code, 0, err)
        self.assertIn("<S**2>:      2.0091 (ideal 2.0)", out)
        self.assertIn("Charges:     Mulliken, Loewdin, Hirshfeld, MBIS, Mayer", out)


if __name__ == "__main__":
    unittest.main()
