"""
tests/test_gui_load_file.py
Covers OrcaResultAnalyzerDialog.load_file: encoding fallback, the NEB
trajectory auto-load that upgrades a path summary to real frames, and the
state reset that has to happen when a new result replaces the previous one.
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness

G = gui_harness.load_isolated("gui")

OUT_TEXT = """
                       * O   R   C   A *

Program Version 5.0.4

CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O      0.000000    0.000000    0.000000
  H      0.960000    0.000000    0.000000

FINAL SINGLE POINT ENERGY      -76.400000000000

                             ****ORCA TERMINATED NORMALLY****
"""


def _xyz(frames):
    out = []
    for energy, x in frames:
        out.append("2")
        out.append(f"Coordinates from ORCA-job E {energy:.8f}")
        out.append("O    0.000000    0.000000    0.000000")
        out.append(f"H    {x:.6f}    0.000000    0.000000")
    return "\n".join(out) + "\n"


class _LoadCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

        self.first = self._write("first.out", OUT_TEXT)

        self.context = MagicMock()
        self.mw = MagicMock()
        self.parser = MagicMock()
        self.parser.filename = self.first
        self.parser.data = {}

        self.dlg = G.OrcaResultAnalyzerDialog(
            self.mw, self.parser, self.first, context=self.context
        )
        # Drawing needs a live 3D viewer; covered separately.
        patcher = patch.object(self.dlg, "load_structure_3d")
        self.draw = patcher.start()
        self.addCleanup(patcher.stop)

    def _write(self, name, text, encoding="utf-8"):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding=encoding) as fh:
            fh.write(text)
        return path


class TestLoadFile(_LoadCase):
    def test_a_rejected_child_close_keeps_the_current_result(self):
        child = MagicMock()
        child.close.return_value = False
        self.dlg.nmr_dlg = child
        before = self.dlg.file_path
        with patch.object(G, "load_orca_parser") as load:
            self.dlg.load_file(self._write("second.out", OUT_TEXT))
        load.assert_not_called()
        self.assertEqual(self.dlg.file_path, before)
        self.assertIs(self.dlg.nmr_dlg, child)

    def test_a_rejected_child_close_keeps_the_analyzer_open(self):
        child = MagicMock()
        child.close.return_value = False
        self.dlg.nmr_dlg = child
        event = MagicMock()
        self.dlg.closeEvent(event)
        event.ignore.assert_called_once()
        event.accept.assert_not_called()

    def test_the_file_becomes_the_current_result(self):
        path = self._write("second.out", OUT_TEXT)
        self.dlg.load_file(path)
        self.assertEqual(self.dlg.file_path, path)

    def test_the_output_is_parsed(self):
        path = self._write("second.out", OUT_TEXT)
        self.dlg.load_file(path)
        self.assertEqual(self.dlg.parser.data.get("version"), "5.0.4")

    def test_the_geometry_is_parsed(self):
        path = self._write("second.out", OUT_TEXT)
        self.dlg.load_file(path)
        self.assertEqual(len(self.dlg.parser.data.get("coords", [])), 2)

    def test_the_structure_is_reframed_for_a_new_result(self):
        path = self._write("second.out", OUT_TEXT)
        self.dlg.load_file(path)
        self.draw.assert_called_once_with(fit_camera=True)

    def test_open_analysis_windows_are_closed_first(self):
        stale = MagicMock()
        self.dlg.mo_dlg = stale
        self.dlg.load_file(self._write("second.out", OUT_TEXT))
        stale.close.assert_called_once()

    def test_atom_colours_from_the_previous_result_are_cleared(self):
        with patch.object(G, "clear_atom_color_overrides") as clear:
            self.dlg.load_file(self._write("second.out", OUT_TEXT))
        clear.assert_called_once_with(self.dlg.mw)

    def test_the_main_window_title_is_synced(self):
        path = self._write("second.out", OUT_TEXT)
        self.dlg.load_file(path)
        self.assertEqual(self.mw.init_manager.current_file_path, path)

    def test_the_main_window_title_is_actually_redrawn(self):
        path = self._write("second.out", OUT_TEXT)
        self.dlg.load_file(path)
        self.mw.state_manager.update_window_title.assert_called()

    def test_cancelling_the_load_keeps_the_previous_result(self):
        before = self.dlg.file_path
        with patch.object(G, "load_orca_parser", return_value=None):
            self.dlg.load_file(self._write("second.out", OUT_TEXT))
        self.assertEqual(self.dlg.file_path, before)

    def test_cancelling_the_load_is_reported(self):
        with patch.object(G, "load_orca_parser", return_value=None):
            self.dlg.load_file(self._write("second.out", OUT_TEXT))
        self.assertTrue(
            any(
                "cancelled" in str(c.args[0]).lower()
                for c in self.context.show_status_message.call_args_list
            )
        )

    def test_success_is_reported(self):
        self.dlg.load_file(self._write("second.out", OUT_TEXT))
        self.assertTrue(
            any(
                "Successfully loaded" in str(c.args[0])
                for c in self.context.show_status_message.call_args_list
            )
        )

    def test_a_utf16_output_is_read(self):
        path = self._write("utf16.out", OUT_TEXT, encoding="utf-16")
        self.dlg.load_file(path)
        self.assertEqual(self.dlg.parser.data.get("version"), "5.0.4")

    def test_undecodable_bytes_do_not_stop_the_load(self):
        path = os.path.join(self.tmp, "binary.out")
        with open(path, "wb") as fh:
            fh.write(OUT_TEXT.encode("utf-8") + b"\xff\xfe\x00rubbish")
        self.dlg.load_file(path)
        self.assertEqual(self.dlg.file_path, path)

    def test_a_missing_file_is_reported(self):
        with patch.object(G.QMessageBox, "critical") as crit:
            self.dlg.load_file(os.path.join(self.tmp, "nope.out"))
        crit.assert_called_once()

    def test_a_failed_load_keeps_the_previous_result(self):
        before = self.dlg.file_path
        with patch.object(G.QMessageBox, "critical"):
            self.dlg.load_file(os.path.join(self.tmp, "nope.out"))
        self.assertEqual(self.dlg.file_path, before)


class TestNebTrajectoryAutoload(_LoadCase):
    def _write(self, name, text, encoding="utf-8"):
        if name == "neb.out":
            text += "\nNUDGED ELASTIC BAND\n"
        return super()._write(name, text, encoding)

    def test_non_neb_output_ignores_a_stale_sibling_trajectory(self):
        path = self._write("plain.out", OUT_TEXT)
        self._write("plain_MEP_trj.xyz", _xyz([(-100.0, 9.0)]))
        self.dlg.load_file(path)
        self.assertEqual(self.dlg.parser.data["scan_steps"], [])
        self.assertAlmostEqual(self.dlg.parser.data["coords"][1][0], 0.96)

    def test_a_sibling_mep_trajectory_is_picked_up(self):
        path = self._write("neb.out", OUT_TEXT)
        self._write("neb_MEP_trj.xyz", _xyz([(-100.0, 0.96), (-100.5, 0.97)]))
        self.dlg.load_file(path)
        self.assertEqual(len(self.dlg.parser.data.get("scan_steps", [])), 2)

    def test_the_trajectory_replaces_the_summary_geometry(self):
        path = self._write("neb.out", OUT_TEXT)
        self._write("neb_MEP_trj.xyz", _xyz([(-100.0, 0.96), (-100.5, 1.40)]))
        self.dlg.load_file(path)
        # the final frame becomes the displayed structure
        self.assertAlmostEqual(self.dlg.parser.data["coords"][1][0], 1.40, places=5)

    def test_a_neb_ts_job_keeps_its_transition_state(self):
        path = self._write(
            "neb.out",
            OUT_TEXT.replace("5.0.4\n", "5.0.4\n|  1> ! B3LYP NEB-TS Freq\n"),
        )
        self._write("neb_MEP_trj.xyz", _xyz([(-100.0, 0.96), (-100.5, 1.40)]))
        self.dlg.load_file(path)
        self.assertEqual(len(self.dlg.parser.data["scan_steps"]), 2)
        self.assertNotAlmostEqual(self.dlg.parser.data["coords"][1][0], 1.40)

    def test_loading_a_trajectory_is_reported(self):
        path = self._write("neb.out", OUT_TEXT)
        self._write("neb_MEP_trj.xyz", _xyz([(-100.0, 0.96)]))
        self.dlg.load_file(path)
        self.assertTrue(
            any(
                "NEB Trajectory" in str(c.args[0])
                for c in self.context.show_status_message.call_args_list
            )
        )

    def test_no_sibling_trajectory_leaves_the_summary_alone(self):
        path = self._write("plain.out", OUT_TEXT)
        self.dlg.load_file(path)
        self.assertEqual(self.dlg.parser.data.get("scan_steps", []), [])

    def test_an_empty_trajectory_is_ignored(self):
        path = self._write("neb.out", OUT_TEXT)
        self._write("neb_MEP_trj.xyz", "")
        self.dlg.load_file(path)
        self.assertEqual(self.dlg.parser.data.get("scan_steps", []), [])

    def test_an_unreadable_trajectory_does_not_stop_the_load(self):
        path = self._write("neb.out", OUT_TEXT)
        self._write("neb_MEP_trj.xyz", "not an xyz file at all\n")
        self.dlg.load_file(path)
        self.assertEqual(self.dlg.file_path, path)


_IRC_DIR = os.path.join(
    os.path.dirname(__file__), "sample_outputs", "feature_reference", "orca_hcn_ts_irc"
)


class TestIrcTrajectory(_LoadCase):
    """hcn_irc.out (68 IRC points), with and without ORCA's full IRC trajectory."""

    def _copy(self, *names):
        for src, dst in names:
            with open(os.path.join(_IRC_DIR, src), encoding="utf-8") as fh:
                self._write(dst, fh.read())
        return os.path.join(self.tmp, "hcn_irc.out")

    def _messages(self):
        return [str(c.args[0]) for c in self.context.show_status_message.call_args_list]

    def test_the_full_trajectory_is_attached_and_reported(self):
        path = self._copy(
            ("hcn_irc.out", "hcn_irc.out"),
            ("hcn_irc_IRC_Full_trj.xyz", "hcn_irc_IRC_Full_trj.xyz"),
        )
        self.dlg.load_file(path)
        points = self.dlg.parser.data["irc_path"]
        self.assertEqual(len(points), 68)
        self.assertEqual(points[33]["trj_energy"], -93.22427959141)
        self.assertEqual(points[0]["atoms"], ["C", "N", "H"])
        self.assertIn(
            "Loaded IRC path geometries from hcn_irc_IRC_Full_trj.xyz", self._messages()
        )
        # The output's own structure (the TS) stays the one shown.
        self.assertEqual(self.dlg.parser.data["scan_steps"], [])
        self.assertTrue(self.dlg.btn_traj.isEnabled())

    def test_a_mismatched_trajectory_is_reported_not_used(self):
        path = self._copy(
            ("hcn_irc.out", "hcn_irc.out"),
            ("hcn_irc_IRC_B_trj.xyz", "hcn_irc_IRC_Full_trj.xyz"),
        )
        self.dlg.load_file(path)
        self.assertTrue(
            all(p["atoms"] == [] for p in self.dlg.parser.data["irc_path"])
        )
        self.assertIn(
            "IRC path shown without geometries: hcn_irc_IRC_Full_trj.xyz has 33 "
            "frames, the IRC path summary 68 points",
            self._messages(),
        )


if __name__ == "__main__":
    unittest.main()
