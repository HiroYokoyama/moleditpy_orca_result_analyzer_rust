"""Regression tests for wrong results found in the ORCA parser modules."""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(__file__))
from _parser_loader import load_standalone_parser

OrcaParser = load_standalone_parser("orca_parser_bugfix").OrcaParser

SAMPLES = os.path.join(os.path.dirname(__file__), "sample_outputs")


def _read(name):
    with open(os.path.join(SAMPLES, name), encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _parse(text):
    parser = OrcaParser()
    parser.load_from_memory(text)
    return parser.data


def _short_last_mo_block(keep):
    """benzene-opt-ene.out with only *keep* orbitals in its last MO block."""
    lines = _read("benzene-opt-ene.out").splitlines()
    header = [str(n) for n in range(108, 114)]
    h = max(i for i, line in enumerate(lines) if line.split() == header)
    out = lines[:h]
    out.append("   ".join(header[:keep]))
    for k in (1, 2, 3):
        out.append("   ".join(lines[h + k].split()[:keep]))
    i = h + 4
    while lines[i].strip():
        parts = lines[i].split()
        out.append(f"  {parts[0]} {parts[1]}   " + "   ".join(parts[2 : 2 + keep]))
        i += 1
    return "\n".join(out + lines[i:])


class TestShortLastMoBlock(unittest.TestCase):
    """A last MO block of one or two columns used to absorb population rows."""

    def _check(self, keep):
        mos = _parse(_short_last_mo_block(keep))["mo_coeffs"]
        self.assertEqual(len(mos), 108 + keep)
        for key, mo in mos.items():
            self.assertEqual(len(mo["coeffs"]), 114, key)
            self.assertTrue(all(c["orb"][0].isdigit() for c in mo["coeffs"]), key)

    def test_one_column_block_skips_mulliken_charges(self):
        self._check(1)

    def test_two_column_block_skips_reduced_orbital_charges(self):
        self._check(2)


class TestOrca5CdSpectrum(unittest.TestCase):
    """ORCA 5 titles the length-gauge CD table plain "CD SPECTRUM"."""

    def test_length_gauge_rotatory_strengths_are_read(self):
        states = {s["state"]: s for s in _parse(_read("benzene-opt-vex_5.out"))["tddft"]}
        self.assertAlmostEqual(states[3]["rot_len"], -0.00020)
        self.assertAlmostEqual(states[3]["rotatory_strength"], -0.00020)
        self.assertAlmostEqual(states[4]["rot_len"], 0.00005)
        self.assertAlmostEqual(states[3]["rot_vel"], -0.00008)


class TestNebFlag(unittest.TestCase):
    """Every ORCA header credits "NEB" authors; that is not an NEB job."""

    def test_optimisation_is_not_flagged_as_neb(self):
        self.assertFalse(_parse(_read("acetone-opt.out")).get("is_neb"))

    def test_neb_keyword_in_input_echo_flags_neb(self):
        self.assertTrue(_parse("|  1> ! B3LYP def2-SVP NEB-TS\n").get("is_neb"))


_SPIN_SECTION = """
 *******         {spin} spin orbitals         *******

 NATURAL POPULATIONS:  Natural atomic orbital occupancies

  NAO Atom No lang   Type(AO)    Occupancy      Energy
 -------------------------------------------------------
   1    O  1  s      Cor( 1s)     0.99998     -18.75648

 Summary of Natural Population Analysis:

                                     Natural Population
             Natural    ---------------------------------------------
  Atom No    Charge        Core      Valence    Rydberg      Total
 --------------------------------------------------------------------
    O  1   -0.11111      0.99998     3.43445    0.00798     4.44241
    H  2    0.05555      0.00000     0.27567    0.00313     0.27879
    H  3    0.05556      0.00000     0.27567    0.00313     0.27879
 ====================================================================
"""


class TestOpenShellNboCharges(unittest.TestCase):
    """NBO charges come from the spin-summed table, not the beta one."""

    def test_charges_match_the_spin_summed_population_table(self):
        text = _read("nbo-test.out")
        cut = text.index("    Atom No         Natural Electron Configuration")
        text = (
            text[:cut]
            + _SPIN_SECTION.format(spin="Alpha")
            + _SPIN_SECTION.format(spin="Beta ")
            + text[cut:]
        )
        data = _parse(text)
        charges = [a["charge"] for a in data["charges"]["NBO"]]
        self.assertEqual(charges, [-0.88482, 0.44241, 0.44241])
        self.assertEqual(charges, [r["charge"] for r in data["nbo_population"]])


_WATER_WITH_GHOST = """
                         Program Version 6.1.1  -  RELEASE   -

---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O      0.000000    0.000000    0.117300
  H      0.000000    0.757200   -0.469200
  H      0.000000   -0.757200   -0.469200
  H      0.000000    0.000000    1.117300

----------------------------
CARTESIAN COORDINATES (A.U.)
----------------------------
  NO LB      ZA    FRAG     MASS         X           Y           Z
   0 O     8.0000    0    15.999    0.000000    0.000000    0.221664
   1 H     1.0000    0     1.008    0.000000    1.430918   -0.886656
   2 H     1.0000    0     1.008    0.000000   -1.430918   -0.886656
   3 H     0.0000    0     0.000    0.000000    0.000000    2.111390

FINAL SINGLE POINT ENERGY       -76.000000000000
"""


class TestXyzExportSkipsGhosts(unittest.TestCase):
    """``xyz`` used to write a NICS ghost point as a real hydrogen."""

    def test_final_structure_has_only_real_atoms(self):
        import gui_harness

        cli = gui_harness.load_isolated("cli")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "water-nics.out")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(_WATER_WITH_GHOST)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli.main(["xyz", path])
        self.assertEqual(code, 0)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "3")
        self.assertEqual([line.split()[0] for line in lines[2:]], ["O", "H", "H"])

    def test_every_step_has_only_real_atoms(self):
        """``xyz --all`` writes each optimisation step without the ghosts too."""
        import gui_harness

        cli = gui_harness.load_isolated("cli")
        atoms = ["O", "H", "H", "H"]
        coords = [[0.0, 0.0, 0.0], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47], [0, 0, 1.1]]
        data = {
            "atoms": atoms,
            "coords": coords,
            "atom_ghost": [False, False, False, True],
            "scan_steps": [
                {"type": "opt_cycle", "step": n, "atoms": atoms, "coords": coords}
                for n in (1, 2)
            ],
        }
        out = io.StringIO()
        with (
            patch.object(cli, "_load", return_value=(data, 0)),
            contextlib.redirect_stdout(out),
        ):
            code = cli.main(["xyz", "--all", "water-nics.out"])
        self.assertEqual(code, 0)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2 * (2 + 3))
        for frame in (lines[:5], lines[5:]):
            self.assertEqual(frame[0], "3")
            self.assertEqual([line.split()[0] for line in frame[2:]], ["O", "H", "H"])


if __name__ == "__main__":
    unittest.main()
