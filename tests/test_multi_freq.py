"""Tests for multiple VIBRATIONAL FREQUENCIES blocks within a single ORCA job."""

import os
import unittest

from orca_result_analyzer_rust.parser import OrcaParser


_MULTI_FREQ_OUT = """\
Program Version 6.0.0

Total Charge           Charge          ....    0
Multiplicity           Mult            ....    1

---------
GEOMETRY OPTIMIZATION CYCLE   1
---------
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O      0.000000    0.000000    0.000000
  H      0.000000    0.750000    0.600000

-----------------------
VIBRATIONAL FREQUENCIES
-----------------------
   0:         0.00 cm**-1
   1:         0.00 cm**-1
   2:         0.00 cm**-1
   3:       -250.00 cm**-1 ***imaginary mode***
   4:        -40.00 cm**-1 ***imaginary mode***
   5:       1500.00 cm**-1

------------
NORMAL MODES
------------

These modes are the Cartesian displacements weighted by the diagonal matrix
M(i,i)=1/sqrt(m[i]) where m[i] is the mass of the displaced atom
Thus, these vectors are normalized but *not* orthogonal

                  0          1          2          3          4          5
      0       0.000000   0.000000   0.000000   0.100000   0.200000   0.300000
      1       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      2       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      3       0.000000   0.000000   0.000000  -0.100000  -0.200000  -0.300000
      4       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      5       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000

---------
GEOMETRY OPTIMIZATION CYCLE   2
---------
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O      0.000000    0.000000    0.100000
  H      0.000000    0.800000    0.650000

-----------------------
VIBRATIONAL FREQUENCIES
-----------------------
   0:         0.00 cm**-1
   1:         0.00 cm**-1
   2:         0.00 cm**-1
   3:       -180.00 cm**-1 ***imaginary mode***
   4:        420.00 cm**-1
   5:       1620.00 cm**-1

------------
NORMAL MODES
------------

These modes are the Cartesian displacements weighted by the diagonal matrix
M(i,i)=1/sqrt(m[i]) where m[i] is the mass of the displaced atom
Thus, these vectors are normalized but *not* orthogonal

                  0          1          2          3          4          5
      0       0.000000   0.000000   0.000000   0.400000   0.500000   0.600000
      1       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      2       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      3       0.000000   0.000000   0.000000  -0.400000  -0.500000  -0.600000
      4       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      5       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000

********************HURRAY********************
***        THE OPTIMIZATION HAS CONVERGED     ***
*************************************************

FINAL ENERGY EVALUATION AT THE STATIONARY POINT
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O      0.000000    0.000000    0.200000
  H      0.000000    0.950000    0.700000

-----------------------
VIBRATIONAL FREQUENCIES
-----------------------
   0:         0.00 cm**-1
   1:         0.00 cm**-1
   2:         0.00 cm**-1
   3:        510.00 cm**-1
   4:       1595.00 cm**-1
   5:       3650.00 cm**-1

------------
NORMAL MODES
------------

These modes are the Cartesian displacements weighted by the diagonal matrix
M(i,i)=1/sqrt(m[i]) where m[i] is the mass of the displaced atom
Thus, these vectors are normalized but *not* orthogonal

                  0          1          2          3          4          5
      0       0.000000   0.000000   0.000000   0.700000   0.800000   0.900000
      1       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      2       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      3       0.000000   0.000000   0.000000  -0.700000  -0.800000  -0.900000
      4       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      5       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000

-----------
IR SPECTRUM
-----------
 Mode   freq       eps      Int      T**2         TX        TY        TZ
       cm**-1   L/(mol*cm) km/mol    a.u.
----------------------------------------------------------------------------
  3:    510.00   0.001000   15.50  0.001000  ( 0.010000  0.000000  0.000000)
  4:   1595.00   0.002000   72.30  0.002000  ( 0.000000  0.020000  0.000000)
  5:   3650.00   0.003000   44.10  0.003000  ( 0.000000  0.000000  0.030000)

The first frequency considered to be a vibration is 3
****ORCA TERMINATED NORMALLY****
"""


class TestMultiFrequencyBlocks(unittest.TestCase):
    def test_parses_all_blocks_with_matching_geometries(self):
        parser = OrcaParser()
        parser.load_from_memory(_MULTI_FREQ_OUT)

        sets = parser.data["frequency_sets"]
        self.assertEqual(len(sets), 3)

        # Labels reflect cycle / final status and imaginary count
        self.assertEqual(sets[0]["label"], "#1: Opt Cycle 1 (2 imag)")
        self.assertEqual(sets[1]["label"], "#2: Opt Cycle 2 (1 imag)")
        self.assertEqual(sets[2]["label"], "#3: Final Freq (0 imag)")

        # Each block is linked to its own preceding geometry, not the final one
        self.assertAlmostEqual(sets[0]["coords"][0][2], 0.0)
        self.assertAlmostEqual(sets[0]["coords"][1][1], 0.75)
        self.assertAlmostEqual(sets[1]["coords"][0][2], 0.1)
        self.assertAlmostEqual(sets[1]["coords"][1][1], 0.80)
        self.assertAlmostEqual(sets[2]["coords"][0][2], 0.2)
        self.assertAlmostEqual(sets[2]["coords"][1][1], 0.95)

        # Frequencies and normal-mode vectors stay isolated per block
        self.assertAlmostEqual(sets[0]["frequencies"][3]["freq"], -250.0)
        self.assertAlmostEqual(sets[0]["frequencies"][3]["vector"][0][0], 0.1)
        self.assertFalse(sets[0]["has_ir"])
        self.assertEqual(sets[0]["frequencies"][3]["ir"], 0.0)

        self.assertAlmostEqual(sets[1]["frequencies"][3]["freq"], -180.0)
        self.assertAlmostEqual(sets[1]["frequencies"][3]["vector"][0][0], 0.4)
        self.assertFalse(sets[1]["has_ir"])

        self.assertAlmostEqual(sets[2]["frequencies"][3]["freq"], 510.0)
        self.assertAlmostEqual(sets[2]["frequencies"][3]["vector"][0][0], 0.7)
        self.assertTrue(sets[2]["has_ir"])
        self.assertAlmostEqual(sets[2]["frequencies"][3]["ir"], 15.5)

        # Top-level frequencies remains the last block for backward compatibility
        self.assertIs(parser.data["frequencies"], sets[-1]["frequencies"])

    def test_the_phrase_in_other_text_is_not_a_block(self):
        parser = OrcaParser()
        parser.load_from_memory(
            "|  1> # vibrational frequencies of water\n"
            + _MULTI_FREQ_OUT
            + "\n  J. Doe, Harmonic vibrational frequencies, 2020\n"
        )
        self.assertEqual(len(parser.data["frequency_sets"]), 3)
        self.assertEqual(len(parser.data["frequencies"]), 6)

    def test_empty_output_has_no_frequency_sets(self):
        parser = OrcaParser()
        parser.load_from_memory("Program Version 6.0.0\n****ORCA TERMINATED NORMALLY****\n")
        self.assertEqual(parser.data["frequency_sets"], [])
        self.assertEqual(parser.data["frequencies"], [])

    def test_real_orca7_recalc_hess_1_output(self):
        path = os.path.join(
            os.path.dirname(__file__),
            "sample_outputs",
            "basic",
            "water_recalc_hess_orca7.out",
        )
        with open(path, encoding="utf-8") as fh:
            content = fh.read()
        parser = OrcaParser()
        parser.load_from_memory(content)

        sets = parser.data["frequency_sets"]
        self.assertEqual(len(sets), 6)
        self.assertEqual(sets[0]["label"], "#1: Opt Cycle 1 (0 imag)")
        self.assertEqual(sets[4]["label"], "#5: Opt Cycle 5 (0 imag)")
        self.assertEqual(sets[5]["label"], "#6: Final Freq (0 imag)")

        # Every intermediate Recalc_Hess 1 block keeps its own vectors, IR and geometry
        for s in sets:
            self.assertEqual(len(s["frequencies"]), 9)
            self.assertTrue(s["has_ir"])
            self.assertEqual(len(s["frequencies"][6]["vector"]), 3)
            self.assertEqual(len(s["coords"]), 3)

        # Geometries and IR intensities genuinely evolve across cycles
        self.assertAlmostEqual(sets[0]["coords"][1][1], 0.9, places=3)
        self.assertAlmostEqual(sets[-1]["coords"][1][1], 0.7547, places=3)
        self.assertAlmostEqual(sets[0]["frequencies"][6]["ir"], 69.05, places=1)
        self.assertAlmostEqual(sets[-1]["frequencies"][6]["ir"], 110.08, places=1)
        self.assertIs(parser.data["frequencies"], sets[-1]["frequencies"])


def _sample(name):
    path = os.path.join(os.path.dirname(__file__), "sample_outputs", "basic", name)
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _parse(text):
    parser = OrcaParser()
    parser.load_from_memory(text)
    return parser.data


class TestBlockSelection(unittest.TestCase):
    def test_a_block_with_only_its_header_does_not_hide_the_finished_ones(self):
        text = _sample("water_recalc_hess_orca7.out")
        header = "VIBRATIONAL FREQUENCIES"
        cut = text[: text.rindex(header) + len(header)] + "\n"
        whole, data = _parse(text), _parse(cut)
        self.assertEqual(
            len(data["frequency_sets"]), len(whole["frequency_sets"]) - 1
        )
        self.assertTrue(data["frequencies"])
        self.assertIs(data["frequencies"], data["frequency_sets"][-1]["frequencies"])
        self.assertNotIn("Final", data["frequency_sets"][-1]["label"])

    def test_the_next_scan_step_is_not_labelled_final(self):
        text = _sample("water_recalc_hess_orca7.out")
        second = text.index("GEOMETRY OPTIMIZATION CYCLE")
        second = text.rindex("\n", 0, second) + 1
        end = text.rindex("VIBRATIONAL FREQUENCIES")
        cycles = text[second:end]
        cycles = cycles[: cycles.index("THE OPTIMIZATION HAS CONVERGED")]
        labels = [s["label"] for s in _parse(text + cycles)["frequency_sets"]]
        self.assertGreater(len(labels), 6)
        self.assertFalse(any("Final" in label for label in labels))


if __name__ == "__main__":
    unittest.main()
