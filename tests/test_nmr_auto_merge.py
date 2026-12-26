"""The Auto Merge button of the NMR window."""

import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness

N = gui_harness.load_isolated("nmr_analysis")
NM = sys.modules[f"{N.__package__}.nmr_merge"]


class TestAutoMerge(unittest.TestCase):
    def setUp(self):
        self.shown = []
        for name, value in (
            ("find_bonds", lambda symbols, coords: [(0, 1)]),
            ("equivalent_atoms", self._equivalent),
            ("notify", lambda owner, text, timeout: self.shown.append(text)),
            ("QMessageBox", MagicMock()),
        ):
            patcher = patch.object(NM, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.groups = [[1, 2, 3], [4, 5]]
        self.dialog = types.SimpleNamespace(
            parent_dlg=types.SimpleNamespace(
                parser=types.SimpleNamespace(
                    data={
                        "atoms": ["C", "H", "H", "H", "H", "H", "H"],
                        "coords": [[k, 0, 0] for k in range(7)],
                        "atom_ghost": [False] * 6 + [True],
                    }
                )
            ),
            data=[
                {"atom_idx": k, "atom_sym": "H", "shielding": 30.0, "ghost": k == 6}
                for k in range(1, 7)
            ],
            merged_peaks=[],
            _mark_merges_dirty=MagicMock(),
            _show_merges=MagicMock(),
            save_merges_clicked=MagicMock(return_value=True),
        )

    def _equivalent(self, symbols, coords, bonds, atoms):
        self.asked = (symbols, sorted(atoms))
        return self.groups

    def _press(self):
        N.NMRDialog.auto_merge_peaks(self.dialog)

    def test_groups_are_added_and_drawn(self):
        self._press()
        self.assertEqual(
            self.dialog.merged_peaks, [{"indices": [1, 2, 3]}, {"indices": [4, 5]}]
        )
        self.dialog._mark_merges_dirty.assert_called_once()
        self.dialog._show_merges.assert_called_once()
        self.assertEqual(self.shown, ["Merged 5 equivalent atoms into 2 peaks, saved"])
        self.dialog.save_merges_clicked.assert_called_once()

    def test_ghost_atoms_are_no_part_of_the_molecule(self):
        self._press()
        self.assertEqual(self.asked, (["C"] + ["H"] * 5 + ["*"], [1, 2, 3, 4, 5]))

    def test_merges_made_by_hand_stay(self):
        self.dialog.merged_peaks = [{"indices": [1, 2]}]
        self._press()
        self.assertEqual(
            self.dialog.merged_peaks, [{"indices": [1, 2]}, {"indices": [4, 5]}]
        )

    def test_a_second_press_changes_nothing(self):
        self._press()
        self.dialog._show_merges.reset_mock()
        self._press()
        self.assertEqual(len(self.dialog.merged_peaks), 2)
        self.dialog._show_merges.assert_not_called()
        self.assertEqual(self.shown[-1], "No more equivalent atoms to merge")

    def test_a_structure_of_other_atoms_is_refused(self):
        self.dialog.parent_dlg.parser.data["atoms"][2] = "F"
        self._press()
        self.assertEqual(self.dialog.merged_peaks, [])
        NM.QMessageBox.warning.assert_called_once()

    def test_without_bonds_nothing_is_merged(self):
        with patch.object(NM, "find_bonds", lambda symbols, coords: []):
            self._press()
        self.assertEqual(self.dialog.merged_peaks, [])
        NM.QMessageBox.warning.assert_called_once()

    def test_a_saved_merge_of_another_molecule_does_not_block(self):
        self.dialog.merged_peaks = [{"indices": [1, 50]}, {"indices": [4, 5]}]
        self._press()
        self.assertIn({"indices": [1, 2, 3]}, self.dialog.merged_peaks)

    def test_a_failed_save_is_not_reported_as_saved(self):
        self.dialog.save_merges_clicked.return_value = False
        self._press()
        self.assertEqual(len(self.dialog.merged_peaks), 2)
        self.assertEqual(self.shown, [])

    def test_labels_of_all_atoms_come_back(self):
        for ticked in (True, False):
            with self.subTest(ticked):
                calls = []
                N.NMRDialog._show_merges(
                    types.SimpleNamespace(
                        show_all_mode=ticked,
                        clear_peak_selection=lambda: calls.append("clear"),
                        recalc=lambda: calls.append("recalc"),
                        toggle_all_labels=lambda: calls.append("labels"),
                    )
                )
                self.assertEqual(calls, ["clear", "recalc"] + ["labels"] * ticked)


class TestFindBonds(unittest.TestCase):
    def test_an_unknown_element_gives_no_bonds(self):
        chem = MagicMock()
        chem.Atom.side_effect = RuntimeError("Element 'Q' not found")
        rdkit = types.SimpleNamespace(Chem=chem)
        modules = {"rdkit": rdkit, "rdkit.Chem": chem, "rdkit.Geometry": MagicMock()}
        with patch.dict(sys.modules, modules):
            with self.assertLogs(level="WARNING"):
                self.assertEqual(NM.find_bonds(["Q"], [[0, 0, 0]]), [])


if __name__ == "__main__":
    unittest.main()
