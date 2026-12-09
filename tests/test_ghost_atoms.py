"""Ghost atoms (``H:`` in the input, NICS probe points) are told apart from real atoms.

The fixture is water with two ghost points above it, laid out as ORCA 6 prints
the coordinate tables and the shielding summary; ghosts carry ZA = 0.
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
from _parser_loader import load_standalone_parser

import gui_harness

OrcaParser = load_standalone_parser("orca_parser_ghost_atoms").OrcaParser

WATER_WITH_GHOSTS = """
                         Program Version 6.1.1  -  RELEASE   -

|  1> ! HF def2-SVP NMR
|  2> * xyz 0 1
|  3> O      0.000000     0.000000     0.117300
|  4> H      0.000000     0.757200    -0.469200
|  5> H      0.000000    -0.757200    -0.469200
|  6> H:     0.000000     0.000000     1.117300  NewGTO S 1 1 1e6 1 end
|  7> H:     0.000000     0.000000     2.117300  NewGTO S 1 1 1e6 1 end
|  8> *

---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O      0.000000    0.000000    0.117300
  H      0.000000    0.757200   -0.469200
  H      0.000000   -0.757200   -0.469200
  H      0.000000    0.000000    1.117300
  H      0.000000    0.000000    2.117300

----------------------------
CARTESIAN COORDINATES (A.U.)
----------------------------
  NO LB      ZA    FRAG     MASS         X           Y           Z
   0 O     8.0000    0    15.999    0.000000    0.000000    0.221664
   1 H     1.0000    0     1.008    0.000000    1.430918   -0.886656
   2 H     1.0000    0     1.008    0.000000   -1.430918   -0.886656
   3 H     0.0000    0     0.000    0.000000    0.000000    2.111390
   4 H     0.0000    0     0.000    0.000000    0.000000    4.001116

--------------------------------
CHEMICAL SHIELDING SUMMARY (ppm)
--------------------------------


  Nucleus  Element    Isotropic     Anisotropy
  -------  -------  ------------   ------------
      0       O          330.000         50.000
      1       H           31.000         20.000
      2       H           31.000         20.000
      3       H            4.500          8.000
      4       H           -1.250          3.000

"""


def _parse(text=WATER_WITH_GHOSTS):
    parser = OrcaParser()
    parser.load_from_memory(text)
    return parser.data


class TestGhostFlags(unittest.TestCase):
    def test_atoms_keep_their_symbols_and_gain_a_parallel_ghost_flag(self):
        data = _parse()
        self.assertEqual(data["atoms"], ["O", "H", "H", "H", "H"])
        self.assertEqual(data["atom_ghost"], [False, False, False, True, True])

    def test_each_shielding_says_whether_it_belongs_to_a_ghost(self):
        flags = [(e["atom_idx"], e["ghost"]) for e in _parse()["nmr_shielding"]]
        self.assertEqual(
            flags, [(0, False), (1, False), (2, False), (3, True), (4, True)]
        )

    def test_nics_lists_minus_sigma_at_the_ghost_points_only(self):
        nics = _parse()["nics"]
        self.assertEqual([p["atom_idx"] for p in nics], [3, 4])
        self.assertEqual([p["nics"] for p in nics], [-4.5, 1.25])
        self.assertEqual(nics[1]["coords"], [0.0, 0.0, 2.1173])

    def test_without_ghosts_every_flag_is_false(self):
        text = WATER_WITH_GHOSTS.replace(
            "0.0000    0     0.000", "1.0000    0     1.008"
        )
        data = _parse(text)
        self.assertEqual(data["atom_ghost"], [False] * 5)
        self.assertEqual(data["nics"], [])

    def test_a_missing_au_table_leaves_atoms_unflagged(self):
        text = WATER_WITH_GHOSTS.split(
            "----------------------------\nCARTESIAN COORDINATES (A.U.)"
        )[0]
        data = _parse(text)
        self.assertEqual(data["atom_ghost"], [False] * 5)


M = gui_harness.load_isolated("cli")


class TestSummaryLeavesGhostsOut(unittest.TestCase):
    def test_formula_and_atom_count_exclude_ghosts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "water_nics.out")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(WATER_WITH_GHOSTS)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(M.main(["parse", path]), 0)
        text = out.getvalue()
        self.assertIn("Molecule:    H2O, 3 atoms (+2 ghost)", text)
        self.assertIn("NMR:         3 shieldings, 2 NICS points (ghost atoms)", text)


G = gui_harness.load_isolated("gui")


class TestNmrWindowGetsRealNucleiOnly(unittest.TestCase):
    def test_ghost_shieldings_are_not_passed_to_the_nmr_window(self):
        parser = MagicMock()
        parser.filename = "water_nics.out"
        parser.data = _parse()
        dlg = G.OrcaResultAnalyzerDialog(MagicMock(), parser, "", context=MagicMock())
        dlg.nmr_dlg = None
        with (
            patch.object(dlg, "load_structure_3d"),
            patch.object(G, "NMRDialog") as sub,
        ):
            dlg.show_nmr()
        passed = sub.call_args[0][1]
        self.assertEqual([e["atom_idx"] for e in passed], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
