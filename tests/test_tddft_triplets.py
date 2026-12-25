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

    def test_triplets_alone_are_shown(self):
        states = [s for s in _states() if s["mult"] == 3]
        dlg = self._dialog({"mult": 1, "tddft": states})
        with patch.object(G, "TDDFTDialog") as sub:
            dlg.show_tddft()
        self.assertEqual(sub.call_args[0][1], states)


def _tddft(text):
    parser = OrcaParser()
    parser.load_from_memory(text)
    return parser.data["tddft"]


class TestUnrestrictedStates(unittest.TestCase):
    """ORCA 6 takes Mult from the contaminated <S**2> of an unrestricted run."""

    TEXT = """
 Multiplicity           Mult            ....    1

TD-DFT/TDA EXCITED STATES

STATE  1:  E=   0.069016 au      1.878 eV    15147.2 cm**-1 <S**2> =   0.826 Mult 3
    10a ->  11a  :     0.900000
STATE  2:  E=   0.070118 au      1.908 eV    15389.1 cm**-1 <S**2> =   0.748 Mult 1
    10b ->  11b  :     0.900000

         ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
----------------------------------------------------------------------------
     Transition      Energy     Energy  Wavelength fosc(D2)      D2
                      (eV)      (cm-1)    (nm)                 (au**2)
----------------------------------------------------------------------------
  0-1A  ->  1-3A    1.878000   15147.2   660.2   0.123000000   0.10000
  0-1A  ->  2-1A    1.908000   15389.1   649.8   0.045000000   0.10000

"""

    def test_every_state_is_kept_with_its_strength(self):
        states = _tddft(self.TEXT)
        self.assertEqual([(s["state"], s["mult"]) for s in states], [(1, 1), (2, 1)])
        self.assertEqual([s["osc"] for s in states], [0.123, 0.045])


class TestNaturalTransitionOrbitals(unittest.TestCase):
    def test_they_are_not_transitions_of_the_last_state(self):
        text = TestUnrestrictedStates.TEXT.replace(
            "\n         ABSORPTION",
            "\nNATURAL TRANSITION ORBITALS FOR STATE    1\n"
            "    10a ->  11a  : n=  0.99824359\n\n         ABSORPTION",
        )
        last = _tddft(text)[-1]
        self.assertEqual(len(last["transitions"]), 1)


class TestSpinFlipStates(unittest.TestCase):
    """A real SF-TDA run of twisted ethylene from its triplet reference."""

    @classmethod
    def setUpClass(cls):
        path = os.path.join(
            os.path.dirname(__file__),
            "sample_outputs",
            "basic",
            "ethylene_sf_tddft.out",
        )
        with open(path, encoding="utf-8") as handle:
            cls.text = handle.read()
        cls.data = _tddft_data(cls.text)

    def test_states_carry_the_multiplicity_and_strengths_orca_prints(self):
        states = self.data["tddft"]
        self.assertEqual(
            [(s["state"], s["mult"]) for s in states], [(2, 1), (3, 1), (4, 1)]
        )
        self.assertEqual(
            [s["energy_ev"] for s in states], [0.009181, 2.567132, 2.622419]
        )
        self.assertAlmostEqual(states[0]["osc_vel"], 0.003971958)
        self.assertEqual(states[2]["energy_nm"], 472.8)

    def test_energies_count_from_the_lowest_state_without_a_spectrum(self):
        text = self.text.split("SPIN FLIP ABSORPTION SPECTRUM")[0]
        states = _tddft_data(text)["tddft"]
        # As in ORCA's spectrum; the eV column would give 0.010 for state 2.
        for state, ev in zip(states, (0.009181, 2.567132, 2.622419)):
            self.assertAlmostEqual(state["energy_ev"], ev, places=4)
        self.assertAlmostEqual(states[1]["energy_nm"], 483.0, places=1)

    def test_a_run_without_mult_takes_it_from_s2(self):
        text = self.text.replace(" Mult 1", "").replace(" Mult 3", "")
        states = _tddft_data(text)["tddft"]
        self.assertEqual(
            [(s["state"], s["mult"]) for s in states], [(2, 1), (3, 1), (4, 1)]
        )
        self.assertAlmostEqual(states[0]["osc_vel"], 0.003971958)

    def test_a_contaminated_state_gets_the_multiplicity_orca_estimates(self):
        # ORCA's manual lists <S**2> = 1.029543 as Mult 3.
        text = self.text.replace("0.076975 Mult 1", "1.029543")
        mults = {s["state"]: s["mult"] for s in _tddft_data(text)["tddft"]}
        self.assertEqual(mults, {2: 1, 3: 3, 4: 1})

    def test_the_spectrum_window_lists_them(self):
        parser = MagicMock()
        parser.filename = "job.out"
        parser.data = self.data
        dlg = G.OrcaResultAnalyzerDialog(MagicMock(), parser, "", context=MagicMock())
        dlg.tddft_dlg = None
        with (
            patch.object(dlg, "load_structure_3d"),
            patch.object(G, "TDDFTDialog") as sub,
        ):
            dlg.show_tddft()
        self.assertEqual([s["state"] for s in sub.call_args[0][1]], [2, 3, 4])


#: What the gradient of a TD-DFT root adds after its states, from an ORCA 6.1.1 run.
_ROOT_GRADIENT = """
CIS-vectors being read from        ... job.cis
 => Number of Vectors found: 4
 => Orbital Window: 1...4 -> 5...23
                    1...2 -> 3...23

-------------
DIPOLE MOMENT
-------------

Method             : TDA/CIS
Type of density    : Electron Density
Level              : Relaxed density
State              :   2
Multiplicity       :   3
"""


class TestSpinFlipOfOrca5(unittest.TestCase):
    """The layout of a published ORCA 5.0.1 run of CH2 from its triplet."""

    TEXT = """
                         Program Version 5.0.1 -  RELEASE  -

 Multiplicity           Mult            ....    3

---------------------
SF-TDA EXCITED STATES
---------------------

the weight of the individual excitations are printed if larger than 1.0e-02

(SPIN-FLIP GROUND STATE)
STATE  1:  E=   0.000023 au      0.001 eV        5.2 cm**-1 <S**2> =   0.012641
     4a ->   3b  :     0.996040 (c= -0.99801806)

STATE  2:  E=   0.087931 au      2.393 eV    19298.7 cm**-1 <S**2> =   1.996135
     2a ->   3b  :     0.459513 (c=  0.67787362)
     4a ->   4b  :     0.534592 (c= -0.73115804)

-----------------------------------------------------------------------------
         ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
-----------------------------------------------------------------------------
State   Energy    Wavelength  fosc         T2        TX        TY        TZ
        (cm-1)      (nm)                 (au**2)    (au)      (au)      (au)
-----------------------------------------------------------------------------
   2   19293.6    518.3   0.000391708   0.00668   0.00000   0.00000   0.08175

-----------------------------------------------------------------------------
         ABSORPTION SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS
-----------------------------------------------------------------------------
State   Energy    Wavelength   fosc        P2         PX        PY        PZ
        (cm-1)      (nm)                 (au**2)     (au)      (au)      (au)
-----------------------------------------------------------------------------
   2   19293.6    518.3   0.003250747   0.00043  -0.00000  -0.00000  -0.02070

-------------------------------------------------------------------
                             CD SPECTRUM
-------------------------------------------------------------------
State  Energy     Wavelength     R         MX        MY        MZ
       (cm-1)       (nm)     (1e40*cgs)   (au)      (au)      (au)
-------------------------------------------------------------------
   2   19293.6    518.3      0.00000   0.00823  -0.00527  -0.00000

"""

    def test_the_state_is_read_from_every_table(self):
        (state,) = _tddft(self.TEXT)
        self.assertEqual((state["state"], state["mult"]), (2, 3))
        self.assertTrue(state["spin_flip"])
        self.assertAlmostEqual(state["energy_ev"], 2.3921, places=4)
        self.assertEqual(state["osc"], 0.000391708)
        self.assertEqual(state["osc_vel"], 0.003250747)
        self.assertEqual(state["rot_len"], 0.0)

    def test_this_version_has_no_velocity_table_of_the_cd_spectrum(self):
        self.assertIsNone(_tddft(self.TEXT)[0]["rot_vel"])


class TestStrengthsWithoutATable(unittest.TestCase):
    """EOM-CCSD in ORCA 6 prints one table, that of the dipole length."""

    @classmethod
    def setUpClass(cls):
        path = os.path.join(
            os.path.dirname(__file__), "sample_outputs", "job_outputs", "eom_orca6.out"
        )
        with open(path, encoding="utf-8") as handle:
            cls.states = _tddft(handle.read())

    def test_they_are_unknown_not_zero(self):
        self.assertEqual(self.states[1]["osc"], 0.003477254)
        for state in self.states:
            for key in ("osc_vel", "rot_len", "rot_vel", "rotatory_strength"):
                self.assertIsNone(state[key], key)


class TestMultireferenceRoots(unittest.TestCase):
    def test_the_window_shows_every_root(self):
        path = os.path.join(
            os.path.dirname(__file__),
            "sample_outputs",
            "job_outputs",
            "casscf_nevpt2_orca6.out",
        )
        with open(path, encoding="utf-8") as handle:
            shown, every = G.tddft_window_states(_tddft_data(handle.read()))
        self.assertEqual(
            [(s["mult"], s["root"]) for s in shown], [(3, 0), (1, 1), (3, 1)]
        )
        self.assertEqual(shown, every)

    def test_a_spectrum_from_another_root_does_not_change_the_energies(self):
        text = """
SA-CASSCF TRANSITION ENERGIES
------------------------------

LOWEST ROOT (ROOT 0 ,MULT 3) =   -149.700000000 Eh -4073.5 eV

STATE   ROOT MULT  DE/a.u.    DE/eV    DE/cm**-1
   1:    0    1   0.036749     1.000   8065.5
   2:    1    1   0.055124     1.500  12098.3

         ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
----------------------------------------------------------------------------
     Transition      Energy     Energy  Wavelength fosc(D2)      D2
                      (eV)      (cm-1)    (nm)                 (au**2)
----------------------------------------------------------------------------
  0-1A  ->  1-1A    0.500000    4032.8  2479.7   0.100000000   0.10000

"""
        states = _tddft(text)
        self.assertEqual([s["energy_cm"] for s in states], [8065.5, 12098.3])
        self.assertEqual([s["osc"] for s in states], [0.0, 0.0])


class TestGradientOfAnExcitedState(unittest.TestCase):
    TEXT = (
        " Multiplicity           Mult            ....    1\n"
        + ORCA6_TDA.split("-" * 100)[0]
    )

    def test_the_orbital_window_is_not_a_transition(self):
        for state in _tddft_data(self.TEXT + _ROOT_GRADIENT)["tddft"]:
            self.assertEqual(len(state["transitions"]), 1, state)

    def test_the_roots_multiplicity_is_not_the_ground_states(self):
        self.assertEqual(_tddft_data(self.TEXT + _ROOT_GRADIENT)["mult"], 1)


class TestSpinFlipFromAQuartet(unittest.TestCase):
    """A real SF-TDA run of NO: its 2-Pi ground state is a degenerate pair."""

    @classmethod
    def setUpClass(cls):
        path = os.path.join(
            os.path.dirname(__file__),
            "sample_outputs",
            "basic",
            "no_sf_quartet.out",
        )
        with open(path, encoding="utf-8") as handle:
            cls.text = handle.read()

    def _check(self, text):
        states = _tddft_data(text)["tddft"]
        self.assertEqual(
            [(s["state"], s["mult"], s["energy_ev"], s["osc"]) for s in states],
            [
                (3, 4, 6.957448, 0.000181940),
                (4, 2, 8.204850, 0.011645752),
                (5, 2, 8.205923, 0.011648324),
                (6, 2, 8.854688, 0.015504801),
            ],
        )

    def test_doublets_and_the_quartet_are_told_apart(self):
        self._check(self.text)

    def test_the_same_multiplicities_follow_from_s2_alone(self):
        self._check(self.text.replace(" Mult 2", "").replace(" Mult 4", ""))


def _tddft_data(text):
    parser = OrcaParser()
    parser.load_from_memory(text)
    return parser.data


class TestTransientSpectra(unittest.TestCase):
    """%tddft DoTrans: spectra from excited states follow the ordinary ones."""

    TABLE = """
ORCA TD-DFT/TDA CALCULATION

STATE  1:  E=   0.200000 au      5.442 eV    43895.0 cm**-1

STATE  2:  E=   0.230000 au      6.259 eV    50479.0 cm**-1

----------------------------------------------------------------------------
         {title}ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
----------------------------------------------------------------------------
     Transition      Energy     Energy  Wavelength fosc(D2)      D2
                      (eV)      (cm-1)    (nm)                 (au**2)
----------------------------------------------------------------------------
{rows}

"""
    GROUND = (
        "  0-1A  ->  1-1A    5.442277   43895.0   227.8   0.010000000   0.07500\n"
        "  0-1A  ->  2-1A    6.258619   50479.0   198.1   0.020000000   0.13043"
    )
    EXCITED = "  1-1A  ->  2-1A    0.816342    6584.0  1518.8   0.250000000  12.50000"

    def _strengths(self, text):
        return [(s["state"], s["energy_ev"], s["osc"]) for s in _tddft(text)]

    def test_the_absorption_from_the_ground_state_is_kept(self):
        ordinary = self.TABLE.format(title="", rows=self.GROUND)
        expected = self._strengths(ordinary)
        self.assertEqual([s[2] for s in expected], [0.01, 0.02])
        for title in ("TRANSIENT ", ""):  # by the title, and by the initial state
            transient = self.TABLE.format(title=title, rows=self.EXCITED)
            transient = transient[transient.index("-----") :]
            self.assertEqual(self._strengths(ordinary + transient), expected, title)



if __name__ == "__main__":
    unittest.main()
