"""TD-DFT runs with triplets: every state is kept and labelled with its multiplicity.

The fixture copies the layout of an ORCA 6 TDA run with ``triplets true``
(singlets numbered 1.., triplets continuing the count, ``Mult`` on each STATE
line and ``0-1A -> n-3A`` rows in the spectrum table); the numbers are made up.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
from _parser_loader import load_standalone_parser

import gui_harness

OrcaParser = load_standalone_parser("orca_parser_tddft_triplets").OrcaParser

_RULE = "-" * 100

ORCA6_TDA = f"""
                         Program Version 6.1.1  -  RELEASE   -

TD-DFT/TDA EXCITED STATES (SINGLETS)
------------------------------------

STATE  1:  E=   0.150000 au      4.082 eV    32921.6 cm**-1 <S**2> =   0.000000 Mult 1
    10a ->  11a  :     0.950000 (c= -0.97467943)

STATE  2:  E=   0.200000 au      5.442 eV    43895.4 cm**-1 <S**2> =   0.000000 Mult 1
    9a ->  11a  :     0.900000 (c=  0.94868330)

TD-DFT/TDA EXCITED STATES (TRIPLETS)
------------------------------------

STATE  3:  E=   0.100000 au      2.721 eV    21947.7 cm**-1 <S**2> =   2.000000 Mult 3
    10a ->  11a  :     0.980000 (c= -0.98994949)

STATE  4:  E=   0.170000 au      4.626 eV    37311.1 cm**-1 <S**2> =   2.000000 Mult 3
    9a ->  11a  :     0.960000 (c=  0.97979590)

{_RULE}
                     ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
{_RULE}
     Transition      Energy     Energy  Wavelength fosc(D2)      D2        DX        DY        DZ
                      (eV)      (cm-1)    (nm)                 (au**2)    (au)      (au)      (au)
{_RULE}
  0-1A  ->  1-3A    2.721000   21947.7   455.6   0.000000000   0.00000   0.00000   0.00000   0.00000
  0-1A  ->  2-3A    4.626000   37311.1   268.0   0.000000000   0.00000   0.00000   0.00000   0.00000
  0-1A  ->  1-1A    4.082000   32921.6   303.7   0.250000000   2.00000   1.41421   0.00000   0.00000
  0-1A  ->  2-1A    5.442000   43895.4   227.8   0.030000000   0.18000   0.00000   0.42426   0.00000

"""


def _states():
    parser = OrcaParser()
    parser.load_from_memory(ORCA6_TDA)
    return parser.data["tddft"]


class TestTripletsAreKept(unittest.TestCase):
    def test_every_state_is_returned_with_its_multiplicity(self):
        states = {(s["mult"], s["state"]): s for s in _states()}
        self.assertEqual(sorted(states), [(1, 1), (1, 2), (3, 3), (3, 4)])
        self.assertAlmostEqual(states[(3, 3)]["energy_ev"], 2.721)
        self.assertEqual(states[(3, 3)]["transitions"][0].split(" (")[0], "10a ->  11a")

    def test_triplets_carry_no_oscillator_strength(self):
        for state in _states():
            if state["mult"] == 3:
                self.assertEqual((state["osc"], state["osc_len"]), (0.0, 0.0))

    def test_singlet_strengths_are_not_taken_from_triplet_rows(self):
        singlets = {s["state"]: s for s in _states() if s["mult"] == 1}
        self.assertAlmostEqual(singlets[1]["osc"], 0.25)
        self.assertAlmostEqual(singlets[2]["osc"], 0.03)

    def test_unlabelled_states_take_the_ground_state_multiplicity(self):
        text = ORCA6_TDA.replace(" Mult 1", "").replace(" Mult 3", "")
        text = text.replace(" (SINGLETS)", "").split(
            "TD-DFT/TDA EXCITED STATES (TRIPLETS)"
        )[0]
        parser = OrcaParser()
        parser.load_from_memory(text)
        self.assertEqual({s["mult"] for s in parser.data["tddft"]}, {1})


G = gui_harness.load_isolated("gui")


class TestSpectrumWindowShowsOnlySpinAllowedStates(unittest.TestCase):
    def _dialog(self, data):
        parser = MagicMock()
        parser.filename = "job.out"
        parser.data = data
        dlg = G.OrcaResultAnalyzerDialog(MagicMock(), parser, "", context=MagicMock())
        patcher = patch.object(dlg, "load_structure_3d")
        patcher.start()
        self.addCleanup(patcher.stop)
        dlg.tddft_dlg = None
        return dlg

    def test_closed_shell_run_passes_singlets_only(self):
        dlg = self._dialog({"mult": 1, "tddft": _states()})
        with patch.object(G, "TDDFTDialog") as sub:
            dlg.show_tddft()
        passed = sub.call_args[0][1]
        self.assertEqual(sorted(s["state"] for s in passed), [1, 2])

    def test_triplet_ground_state_keeps_its_own_states(self):
        states = [{"state": 1, "mult": 3, "energy_ev": 2.0, "osc": 0.1}]
        dlg = self._dialog({"mult": 3, "tddft": states})
        with patch.object(G, "TDDFTDialog") as sub:
            dlg.show_tddft()
        self.assertEqual(sub.call_args[0][1], states)

    def test_triplets_alone_do_not_open_an_empty_window(self):
        states = [s for s in _states() if s["mult"] == 3]
        dlg = self._dialog({"mult": 1, "tddft": states})
        with patch.object(G, "TDDFTDialog") as sub:
            with patch.object(G.QMessageBox, "warning") as warn:
                dlg.show_tddft()
        sub.assert_not_called()
        warn.assert_called_once()


if __name__ == "__main__":
    unittest.main()
