"""
tests/test_bugfix_orca_spectra.py
Regression tests for wrong-result bugs in the spectrum dialogs (IR/Raman,
TD-DFT, NMR).
"""

import math
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness

N = gui_harness.load_isolated("nmr_analysis")
NP = sys.modules[N.__package__ + ".nmr_plot"]


class _FakeProgress:
    """QProgressDialog stand-in that never cancels."""

    def __init__(self, *a, **k):
        self.canceled = MagicMock()

    def __getattr__(self, name):
        return MagicMock()


def _shift_data(shieldings):
    return [
        {"atom_idx": i, "atom_sym": "H", "shielding": s}
        for i, s in enumerate(shieldings)
    ]


class TestSimulatedNMRPeakHeights(unittest.TestCase):
    """Simulated lines are sampled finely enough to keep their true heights."""

    def setUp(self):
        import matplotlib.figure as mf

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        host = MagicMock()
        # A CH3 group (merged, 3 H) and a lone CH (1 H), no couplings
        self.data = _shift_data([29.80, 29.80, 29.80, 24.53])
        self.dlg = N.NMRDialog(host, self.data, couplings=[], file_path=None)
        self.dlg.parent_dlg = host
        self.dlg.settings_file = os.path.join(self._tmp.name, "settings.json")
        self.dlg.merged_peaks_file = os.path.join(self._tmp.name, "merges.json")
        self.dlg.merged_peaks = [{"indices": [0, 1, 2]}]
        self.dlg.displayed_data = list(self.data)
        self.dlg.current_nucleus = "H"
        self.dlg.delta_ref = 0.0
        self.dlg.sigma_ref = 31.80
        self.dlg.selected_peak_indices = set()
        self.dlg.highlight_artists = []
        self.dlg.peaks_metadata = []
        self.dlg.figure = mf.Figure()
        self.dlg.canvas = MagicMock()
        self.dlg.sel_timer = MagicMock()
        chk_real = MagicMock()
        chk_real.isChecked.return_value = True
        self.dlg.chk_real_spectrum = chk_real
        chk_auto = MagicMock()
        chk_auto.isChecked.return_value = False
        self.dlg.chk_auto_x = chk_auto
        self.dlg.spin_x_max.setValue(12.0)
        self.dlg.spin_x_min.setValue(-1.0)
        self.dlg.spin_mhz.setValue(400.0)
        self.dlg.spin_real_width.setValue(1.0)
        for p in (
            patch.object(NP, "first_order_multiplet", lambda sig, cpl: [sig]),
            patch.object(NP, "QProgressDialog", _FakeProgress),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _height_near(self, delta, half_window=0.05):
        line = self.dlg.figure.axes[0].lines[0]
        x, y = line.get_xdata(), line.get_ydata()
        return max(yy for xx, yy in zip(x, y) if abs(xx - delta) < half_window)

    def test_merged_peak_is_three_times_the_single_one(self):
        self.dlg.plot_spectrum()
        h3 = self._height_near(31.80 - 29.80)
        h1 = self._height_near(31.80 - 24.53)
        self.assertAlmostEqual(h3 / h1, 3.0, delta=0.15)

    def test_isolated_lines_keep_equal_heights_wherever_they_fall(self):
        # Equal singlets at arbitrary positions must draw equally tall
        shieldings = [31.80 - (1.0 + 0.137 * k) for k in range(12)]
        self.dlg.data = _shift_data(shieldings)
        self.dlg.displayed_data = list(self.dlg.data)
        self.dlg.merged_peaks = []
        self.dlg.plot_spectrum()
        heights = [self._height_near(31.80 - s, 0.02) for s in shieldings]
        self.assertGreater(min(heights) / max(heights), 0.95)


F = gui_harness.load_isolated("freq_analysis")


def _ir_modes():
    return [{"freq": 0.0, "ir": 0.0, "raman": 0.0, "vector": []}] * 6 + [
        {"freq": 1700.0, "ir": 100.0, "raman": 0.0, "vector": []}
    ]


class TestIRSigmaIsTheStandardDeviation(unittest.TestCase):
    """The IR/Raman window's "Sigma" is the band's Gaussian standard deviation."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        saved = F.__file__
        F.__file__ = os.path.join(self._tmp.name, "freq_analysis.py")
        self.addCleanup(lambda: setattr(F, "__file__", saved))
        mw = MagicMock()
        mw.init_manager.current_file_path = os.path.join(self._tmp.name, "job.out")
        self.dlg = F.FrequencyDialog(
            mw, _ir_modes(), ["C"], [[0.0, 0.0, 0.0]], MagicMock()
        )
        self.dlg.settings_file = os.path.join(self._tmp.name, "settings.json")
        self.win = F.FreqSpectrumWindow(self.dlg, _ir_modes())

    def _drawn_fwhm(self):
        path = os.path.join(self._tmp.name, "ir.csv")
        self.win.chk_auto_x.setChecked(True)
        self.win.spectrum.set_auto_x_range()
        self.assertTrue(self.win.spectrum.save_csv(path))
        import csv

        with open(path, encoding="utf-8") as f:
            rows = [(float(a), float(b)) for a, b in list(csv.reader(f))[1:]]
        top = max(y for _, y in rows)
        above = [x for x, y in rows if y >= top / 2]
        return max(above) - min(above)

    def test_default_sigma_draws_its_fwhm(self):
        sigma = self.win.spin_sigma.value()
        fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma
        self.assertAlmostEqual(self._drawn_fwhm(), fwhm, delta=0.05 * fwhm)

    def test_a_changed_sigma_draws_its_fwhm(self):
        self.win.spin_sigma.setValue(8.0)
        self.win.spin_sigma.valueChanged.emit(8.0)
        fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * 8.0
        self.assertAlmostEqual(self._drawn_fwhm(), fwhm, delta=0.05 * fwhm)


T = gui_harness.load_isolated("tddft_analysis")


class _QtRoundingSpinBox(T.QDoubleSpinBox):
    """QDoubleSpinBox that rounds to its decimals (2 unless set), as Qt does."""

    def setDecimals(self, d):
        self.__dict__["_decimals"] = d

    def decimals(self):
        return self.__dict__.get("_decimals", 2)

    def setValue(self, v):
        super().setValue(round(v, self.decimals()))


class TestTDDFTBroadeningInEV(unittest.TestCase):
    """Switching the FWHM to eV must not round the band width."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        excitations = [
            {"state": 1, "energy_nm": 250.0, "energy_cm": 40000.0, "osc": 0.1}
        ]
        with patch.object(T, "QDoubleSpinBox", _QtRoundingSpinBox):
            self.dlg = T.TDDFTDialog(MagicMock(), excitations)
        self.dlg.settings_file = os.path.join(self._tmp.name, "settings.json")
        self.dlg.spin_sigma.setValue(3000.0)
        self.dlg.update_spectrum_sigma()

    def _fwhm_cm(self):
        return self.dlg.spectrum.sigma * T.FWHM_TO_SIGMA

    def test_switching_to_ev_keeps_the_drawn_fwhm(self):
        self.dlg.combo_sigma_unit.setCurrentIndex(1)
        self.dlg.on_sigma_unit_changed()
        self.assertAlmostEqual(self._fwhm_cm(), 3000.0, delta=1.0)

    def test_a_round_trip_restores_the_wavenumber_value(self):
        self.dlg.combo_sigma_unit.setCurrentIndex(1)
        self.dlg.on_sigma_unit_changed()
        self.dlg.combo_sigma_unit.setCurrentIndex(0)
        self.dlg.on_sigma_unit_changed()
        self.assertAlmostEqual(self.dlg.spin_sigma.value(), 3000.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
