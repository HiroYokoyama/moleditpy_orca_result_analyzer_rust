"""
tests/test_port_orca.py
Wrong results fixed in the sibling Gaussian, GAMESS and Molden plugins that
ORCA's copy shared: the 6-digit sqrt(3)/2 of pure d(x^2-y^2), UV-Vis (nm)
ranges that cut bands broadened in cm-1, stale saved NMR merge groups applied
unchecked, and the final stationary-point energy lost after 1500 lines.
"""

import csv
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness
import test_mo_engine as _mo_engine_tests
from _parser_loader import load_standalone_parser

ENGINE = _mo_engine_tests._load_mo_engine()
N = gui_harness.load_isolated("nmr_analysis")
NMRDialog = N.NMRDialog
NP = sys.modules[N.__package__ + ".nmr_plot"]
S = gui_harness.load_isolated("spectrum_widget")
OrcaParser = load_standalone_parser("orca_parser_port").OrcaParser

_SAMPLES = os.path.join(os.path.dirname(__file__), "sample_outputs", "basic")

#: FWHM-to-width factor of the widget's exp(-((x-x0)/sigma)^2) lineshape
FWHM_TO_SIGMA = 1.6651092223153954


class TestSphericalFunctionsAreUnitNorm(unittest.TestCase):
    def test_every_pure_d_f_g_function_has_unit_angular_norm(self):
        # d(x^2-y^2) with 0.866025 had norm 0.9999991.
        engine = ENGINE.BasisSetEngine([])
        for l in (2, 3, 4):
            for k, comps in enumerate(engine.basis_definitions[l]):
                norm = sum(
                    wa * wb * engine._angular_overlap(a, b)
                    for wa, a in comps
                    for wb, b in comps
                )
                with self.subTest(l=l, component=k):
                    self.assertAlmostEqual(norm, 1.0, delta=1e-12)


class TestWavelengthRangeOfEnergyBroadenedBands(unittest.TestCase):
    """A TD-DFT band broadened in cm-1 must fit the nm window it is shown and exported in."""

    # One 700 nm state, 3000 cm-1 FWHM: its half-maximum points lie at
    # 633.5 nm and 782.1 nm. The fixed 50 nm margin showed and exported only
    # 650..750 nm, cutting the band at 69 % and 76 % of its height.
    BLUE_HALF_MAX = 1e7 / (1e7 / 700.0 + 1500.0)
    RED_HALF_MAX = 1e7 / (1e7 / 700.0 - 1500.0)

    def _widget(self):
        w = S.SpectrumWidget(
            [{"energy_nm": 700.0, "osc": 0.1}],
            x_key="energy_nm",
            y_key="osc",
            x_unit="Wavelength (nm)",
        )
        w.broaden_in_energy = True
        w.normalization_mode = "area"
        w.sigma = 3000.0 / FWHM_TO_SIGMA
        w.plot_spectrum()
        return w

    def test_auto_range_shows_the_whole_band(self):
        lo, hi = sorted(self._widget().canvas.axes.get_xlim())
        self.assertLess(lo, self.BLUE_HALF_MAX)
        self.assertGreater(hi, self.RED_HALF_MAX)

    def test_csv_export_holds_the_whole_band(self):
        w = self._widget()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "uv.csv")
        self.assertTrue(w.save_csv(path))
        with open(path, encoding="utf-8") as f:
            rows = [[float(v) for v in r] for r in list(csv.reader(f))[1:]]
        y = [r[1] for r in rows]
        self.assertLess(y[0], 1e-3 * max(y))
        self.assertLess(y[-1], 1e-3 * max(y))

    def test_curve_spans_a_wider_manual_range(self):
        # The curve stopped at 800 nm, at 37 % of its height, whatever the range.
        w = self._widget()
        w.set_x_range(500.0, 1000.0)
        x = w.canvas.axes.lines[0].get_xdata()
        self.assertGreaterEqual(max(x), 1000.0)
        self.assertLessEqual(min(x), 500.0)


def _methanol_like_dialog(merged):
    """C0 and two H atoms, shown in the H view against TMS."""
    dlg = NMRDialog.__new__(NMRDialog)
    dlg.data = [
        {"atom_idx": 0, "atom_sym": "C", "shielding": 152.05},
        {"atom_idx": 1, "atom_sym": "H", "shielding": 29.15},
        {"atom_idx": 2, "atom_sym": "H", "shielding": 29.23},
    ]
    dlg.displayed_data = [d for d in dlg.data if d["atom_sym"] == "H"]
    dlg.delta_ref = 0.0
    dlg.sigma_ref = 31.80
    dlg.merged_peaks = merged
    return dlg


class TestStaleMergeGroups(unittest.TestCase):
    """A merge file saved for an earlier molecule under the same job name
    must not average shieldings of different nuclei or count missing atoms."""

    def test_group_mixing_nuclei_is_not_averaged(self):
        dlg = _methanol_like_dialog([{"indices": [0, 1]}])
        peaks = NMRDialog._get_current_peaks(dlg)
        shifts = sorted(round(p[0], 2) for p in peaks)
        self.assertEqual(shifts, [2.57, 2.65])
        self.assertTrue(all(p[1] == 1.0 for p in peaks))

    def test_group_with_missing_atom_does_not_inflate_the_count(self):
        dlg = _methanol_like_dialog([{"indices": [2, 7]}])
        peaks = NMRDialog._get_current_peaks(dlg)
        self.assertEqual(sum(p[1] for p in peaks), 2.0)

    def test_valid_group_is_still_merged(self):
        dlg = _methanol_like_dialog([{"indices": [1, 2]}])
        peaks = NMRDialog._get_current_peaks(dlg)
        self.assertEqual(len(peaks), 1)
        self.assertAlmostEqual(peaks[0][0], 31.80 - (29.15 + 29.23) / 2)
        self.assertEqual(peaks[0][1], 2.0)

    def test_table_matches_the_plot(self):
        dlg = _methanol_like_dialog([{"indices": [0, 1]}])
        cells = {}
        dlg.table = MagicMock()
        dlg.table.setItem.side_effect = lambda r, c, item: cells.__setitem__(
            (r, c), item.text()
        )
        dlg.plot_spectrum = MagicMock()
        NMRDialog.recalc(dlg)
        shifts = sorted(v for (_, c), v in cells.items() if c == 3)
        self.assertEqual(shifts, ["2.57", "2.65"])

    def test_stale_group_does_not_split_a_partner_as_equivalent_nuclei(self):
        # H2 couples only to H1 (7 Hz): a doublet. The stale C0+H1 group made
        # H1 count as two equivalent partners and H2 a triplet.
        dlg = _methanol_like_dialog([{"indices": [0, 1]}])
        dlg.couplings = [{"atom_idx1": 1, "atom_idx2": 2, "coupling": 7.0}]
        dlg.current_nucleus = "H"
        dlg.selected_peak_indices = set()
        dlg.peaks_metadata = []
        dlg.canvas = MagicMock()
        for name in ("spin_mhz", "spin_real_width", "chk_real_spectrum"):
            setattr(dlg, name, MagicMock())
        dlg.spin_mhz.value.return_value = 400.0
        dlg.spin_real_width.value.return_value = 1.0
        dlg.chk_real_spectrum.isChecked.return_value = True
        dlg.chk_auto_x = MagicMock()
        dlg.chk_auto_x.isChecked.return_value = True
        captured = []

        def run(specs, grid, width):
            captured.extend(specs)
            raise RuntimeError("stop after the multiplets are built")

        dlg._run_coupling_simulation = run
        with patch.object(NP, "first_order_multiplet", object()):
            with self.assertRaises(RuntimeError):
                NMRDialog.plot_real_spectrum(dlg, MagicMock())
        couplings = sorted(tuple(c) for _, _, cpl in captured for c in cpl)
        self.assertEqual(couplings, [(7.0, 1), (7.0, 1)])

    def test_stale_group_does_not_join_two_partners_into_one(self):
        # H2 couples to H1 (7 Hz) and H3 (3 Hz): a doublet of doublets. A stale
        # group [1, 3, 9] (atom 9 no longer exists) is ignored for merging, but
        # keying partners by it made H1 and H3 one partner with J = 5 Hz.
        dlg = _methanol_like_dialog([{"indices": [1, 3, 9]}])
        dlg.data.append({"atom_idx": 3, "atom_sym": "H", "shielding": 29.40})
        dlg.displayed_data = [d for d in dlg.data if d["atom_sym"] == "H"]
        dlg.couplings = [
            {"atom_idx1": 1, "atom_idx2": 2, "coupling": 7.0},
            {"atom_idx1": 2, "atom_idx2": 3, "coupling": 3.0},
        ]
        couplings = sorted(tuple(c) for c in self._multiplets(dlg))
        self.assertEqual(couplings, [(3.0, 1), (3.0, 1), (7.0, 1), (7.0, 1)])

    def test_ignored_groups_are_logged(self):
        with tempfile.TemporaryDirectory() as tmp:
            dlg = _methanol_like_dialog([])
            dlg.merged_peaks_file = os.path.join(tmp, "job-nmr_peak_info.json")
            with open(dlg.merged_peaks_file, "w", encoding="utf-8") as fh:
                fh.write('[{"indices": [0, 1]}, {"indices": [1, 2]}]')
            with self.assertLogs(level="WARNING") as logs:
                NMRDialog.load_merged_peaks(dlg)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("[[0, 1]]", logs.output[0])
        self.assertIn(dlg.merged_peaks_file, logs.output[0])

    def _multiplets(self, dlg):
        """Couplings of every multiplet plot_real_spectrum builds for the H view."""
        dlg.current_nucleus = "H"
        dlg.selected_peak_indices = set()
        dlg.peaks_metadata = []
        dlg.canvas = MagicMock()
        for name in ("spin_mhz", "spin_real_width", "chk_real_spectrum", "chk_auto_x"):
            setattr(dlg, name, MagicMock())
        dlg.spin_mhz.value.return_value = 400.0
        dlg.spin_real_width.value.return_value = 1.0
        dlg.chk_real_spectrum.isChecked.return_value = True
        dlg.chk_auto_x.isChecked.return_value = True
        captured = []

        def run(specs, grid, width):
            captured.extend(specs)
            raise RuntimeError("stop after the multiplets are built")

        dlg._run_coupling_simulation = run
        with (
            patch.object(NP, "first_order_multiplet", object()),
            self.assertRaises(RuntimeError),
        ):
            NMRDialog.plot_real_spectrum(dlg, MagicMock())
        return [c for _, _, cpl in captured for c in cpl]


class TestFinalStationaryPointEnergy(unittest.TestCase):
    """The final evaluation of a larger molecule prints more than 1500 lines
    before its energy; the energy was then lost and the converged frame with it."""

    @staticmethod
    def _padded_acetone(extra_blocks):
        with open(
            os.path.join(_SAMPLES, "acetone-opt.out"), encoding="utf-8", errors="replace"
        ) as fh:
            lines = fh.read().splitlines()
        start = next(
            n
            for n, l in enumerate(lines)
            if "FINAL ENERGY EVALUATION AT THE STATIONARY POINT" in l
        )
        red = next(
            n
            for n in range(start, len(lines))
            if "MULLIKEN REDUCED ORBITAL CHARGES" in lines[n]
        )
        loew = next(
            n for n in range(red, len(lines)) if "LOEWDIN POPULATION" in lines[n]
        )
        # Repeating the per-atom block stands in for a ~45-atom molecule
        block = lines[red + 2 : loew - 3]
        return lines[: loew - 3] + block * extra_blocks + lines[loew - 3 :]

    def test_energy_is_found_past_1500_lines(self):
        lines = self._padded_acetone(12)
        parser = OrcaParser()
        parser.load_from_memory("\n".join(lines), "acetone-big.out")
        final = parser.data["scan_steps"][-1]
        self.assertEqual(final["type"], "opt_final")
        self.assertAlmostEqual(final["energy"], -192.895872364447, places=9)

    def test_energy_is_not_taken_from_a_later_cycle(self):
        lines = self._padded_acetone(0)
        start = next(
            n
            for n, l in enumerate(lines)
            if "FINAL ENERGY EVALUATION AT THE STATIONARY POINT" in l
        )
        end = next(
            n
            for n in range(start, len(lines))
            if "FINAL SINGLE POINT ENERGY" in lines[n]
        )
        # A job killed during the final evaluation, then restarted in place
        cut = lines[: end - 1] + ["GEOMETRY OPTIMIZATION CYCLE   1"] + lines[end:]
        parser = OrcaParser()
        parser.load_from_memory("\n".join(cut), "acetone-cut.out")
        finals = [s for s in parser.data["scan_steps"] if s["type"] == "opt_final"]
        self.assertEqual(len(finals), 1)
        self.assertIsNone(finals[0]["energy"])


if __name__ == "__main__":
    unittest.main()
