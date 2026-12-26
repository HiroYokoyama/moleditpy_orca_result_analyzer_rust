"""
tests/test_nmr_plot.py
Coverage for _NMRPlotMixin: peak building (_get_current_peaks,
_calculate_peak_selection_from_atoms, _remap_selection_to_new_peaks),
highlight helpers, external-selection polling, label-shift toggle, and the
clear/toggle-all-labels helpers.

All state-holding methods are exercised directly on the mixin class via a
minimal stand-in that carries only the attributes the mixin reads.  3D-viewer
and Qt-drawing calls are replaced with MagicMocks so the test stays headless.

NMR plot-rendering paths (plot_spectrum, plot_real_spectrum,
highlight_selected_peaks) are exercised at the matplotlib-object level only;
the canvas/renderer is not involved.
"""

import io
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness

# Load the nmr_analysis module through the harness (which also loads the
# nmr_plot and nmr_export siblings as package members).
N = gui_harness.load_isolated("nmr_analysis")
NMRDialog = N.NMRDialog

# ------------------------------------------------------------------
# Minimal stand-in for the dialog state _NMRPlotMixin reads
# ------------------------------------------------------------------


def _data():
    return [
        {"atom_idx": 0, "atom_sym": "C", "shielding": 150.0},
        {"atom_idx": 1, "atom_sym": "H", "shielding": 30.0},
        {"atom_idx": 2, "atom_sym": "H", "shielding": 30.5},
        {"atom_idx": 3, "atom_sym": "H", "shielding": 31.0},
    ]


def _couplings():
    return [
        {"atom_idx1": 1, "atom_idx2": 2, "coupling": 7.5},
        {"atom_idx1": 1, "atom_idx2": 3, "coupling": 1.2},
    ]


class _DialogBase(unittest.TestCase):
    def setUp(self):
        import tempfile

        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = self._tmpdir.name
        self.addCleanup(self._tmpdir.cleanup)

        host = MagicMock()
        host.file_path = os.path.join(self.tmp, "job.out")
        self.dlg = NMRDialog(host, _data(), couplings=_couplings(), file_path=None)
        self.dlg.parent_dlg = host
        self.dlg.settings_file = os.path.join(self.tmp, "settings.json")
        self.dlg.merged_peaks_file = os.path.join(self.tmp, "merges.json")
        self.dlg.merged_peaks = []

        self._pp = patch.object(self.dlg, "plot_spectrum")
        self._pp.start()
        self.addCleanup(self._pp.stop)


# ===========================================================================
# _get_current_peaks
# ===========================================================================


class TestGetCurrentPeaks(_DialogBase):
    def setUp(self):
        super().setUp()
        self.dlg.delta_ref = 0.0
        self.dlg.sigma_ref = 31.8
        self.dlg.displayed_data = list(_data())

    def test_returns_one_peak_per_displayed_atom_when_no_merges(self):
        peaks = self.dlg._get_current_peaks()
        self.assertEqual(len(peaks), 4)

    def test_peaks_are_sorted_descending_by_shift(self):
        peaks = self.dlg._get_current_peaks()
        shifts = [p[0] for p in peaks]
        self.assertEqual(shifts, sorted(shifts, reverse=True))

    def test_shift_formula_delta_ref_plus_sigma_ref_minus_shielding(self):
        peaks = self.dlg._get_current_peaks()
        all_shifts = {round(p[0], 2) for p in peaks}
        self.assertIn(-118.2, all_shifts)
        self.assertIn(1.8, all_shifts)

    def test_individual_peak_has_intensity_one(self):
        peaks = self.dlg._get_current_peaks()
        for p in peaks:
            if not p[2]:
                self.assertEqual(p[1], 1.0)

    def test_individual_peak_is_not_marked_merged(self):
        peaks = self.dlg._get_current_peaks()
        for p in peaks:
            self.assertFalse(p[2])

    def test_merged_group_collapses_into_one_peak(self):
        self.dlg.merged_peaks = [{"indices": [1, 2, 3]}]
        peaks = self.dlg._get_current_peaks()
        self.assertEqual(len(peaks), 2)

    def test_merged_peak_intensity_equals_group_size(self):
        self.dlg.merged_peaks = [{"indices": [1, 2, 3]}]
        peaks = self.dlg._get_current_peaks()
        merged = [p for p in peaks if p[2]]
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0][1], 3.0)

    def test_merged_peak_is_flagged_as_merged(self):
        self.dlg.merged_peaks = [{"indices": [1, 2, 3]}]
        peaks = self.dlg._get_current_peaks()
        merged = [p for p in peaks if p[2]]
        self.assertTrue(merged[0][2])

    def test_merged_peak_shift_is_average_of_group_shieldings(self):
        self.dlg.merged_peaks = [{"indices": [1, 2, 3]}]
        peaks = self.dlg._get_current_peaks()
        merged = [p for p in peaks if p[2]][0]
        self.assertAlmostEqual(merged[0], 1.3, places=5)

    def test_group_with_atoms_absent_from_data_is_skipped(self):
        self.dlg.merged_peaks = [{"indices": [98, 99]}]
        peaks = self.dlg._get_current_peaks()
        self.assertEqual([p for p in peaks if p[2]], [])

    def test_group_not_in_displayed_data_is_excluded(self):
        self.dlg.merged_peaks = [{"indices": [1, 2, 3]}]
        self.dlg.displayed_data = [d for d in _data() if d["atom_sym"] == "C"]
        peaks = self.dlg._get_current_peaks()
        self.assertEqual([p for p in peaks if p[2]], [])

    def test_group_partially_in_displayed_data_is_still_included(self):
        self.dlg.merged_peaks = [{"indices": [1, 2, 3]}]
        self.dlg.displayed_data = [d for d in _data() if d["atom_idx"] in {0, 1, 2}]
        peaks = self.dlg._get_current_peaks()
        self.assertEqual(len([p for p in peaks if p[2]]), 1)

    def test_empty_displayed_data_returns_no_peaks(self):
        self.dlg.displayed_data = []
        self.assertEqual(self.dlg._get_current_peaks(), [])

    def test_each_peak_carries_a_list_of_atom_indices(self):
        peaks = self.dlg._get_current_peaks()
        for p in peaks:
            self.assertIsInstance(p[3], list)
            self.assertTrue(all(isinstance(i, int) for i in p[3]))


# ===========================================================================
# _calculate_peak_selection_from_atoms
# ===========================================================================


class TestCalculatePeakSelectionFromAtoms(_DialogBase):
    def _metadata(self):
        return [
            (100.0, 1.0, False, [0]),
            (1.8, 3.0, True, [1, 2, 3]),
        ]

    def test_empty_peaks_metadata_returns_empty_set(self):
        self.dlg.peaks_metadata = []
        self.assertEqual(self.dlg._calculate_peak_selection_from_atoms({0}), set())

    def test_absent_peaks_metadata_returns_empty_set(self):
        self.dlg.peaks_metadata = None
        self.assertEqual(self.dlg._calculate_peak_selection_from_atoms({0}), set())

    def test_matching_single_atom_selects_its_peak(self):
        self.dlg.peaks_metadata = self._metadata()
        self.assertEqual(self.dlg._calculate_peak_selection_from_atoms({0}), {0})

    def test_atom_in_merged_group_selects_that_group_peak(self):
        self.dlg.peaks_metadata = self._metadata()
        self.assertEqual(self.dlg._calculate_peak_selection_from_atoms({2}), {1})

    def test_atoms_spanning_two_peaks_select_both(self):
        self.dlg.peaks_metadata = self._metadata()
        self.assertEqual(self.dlg._calculate_peak_selection_from_atoms({0, 3}), {0, 1})

    def test_unknown_atom_selects_nothing(self):
        self.dlg.peaks_metadata = self._metadata()
        self.assertEqual(self.dlg._calculate_peak_selection_from_atoms({99}), set())

    def test_string_index_is_coerced_to_int(self):
        self.dlg.peaks_metadata = self._metadata()
        self.assertEqual(self.dlg._calculate_peak_selection_from_atoms({"2"}), {1})

    def test_empty_target_set_selects_nothing(self):
        self.dlg.peaks_metadata = self._metadata()
        self.assertEqual(self.dlg._calculate_peak_selection_from_atoms(set()), set())


# ===========================================================================
# _remap_selection_to_new_peaks
# ===========================================================================


class TestRemapSelectionToNewPeaks(_DialogBase):
    def _meta(self):
        return [
            (100.0, 1.0, False, [0]),
            (1.8, 1.0, True, [1, 2, 3]),
        ]

    def test_remap_empty_selection_is_noop(self):
        old = self._meta()
        self.dlg.peaks_metadata = old
        self.dlg.selected_peak_indices = set()
        self.dlg._remap_selection_to_new_peaks(old)
        self.assertEqual(self.dlg.selected_peak_indices, set())

    def test_remap_follows_atoms_when_rows_reordered(self):
        old = self._meta()
        self.dlg.peaks_metadata = old
        self.dlg.selected_peak_indices = {1}
        self.dlg.peaks_metadata = [old[1], old[0]]
        self.dlg._remap_selection_to_new_peaks(old)
        self.assertEqual(self.dlg.selected_peak_indices, {0})

    def test_remap_drops_peaks_that_disappeared(self):
        old = self._meta()
        self.dlg.selected_peak_indices = {1}
        self.dlg.peaks_metadata = [old[0]]
        self.dlg._remap_selection_to_new_peaks(old)
        self.assertEqual(self.dlg.selected_peak_indices, set())

    def test_remap_ignores_out_of_range_old_indices(self):
        old = self._meta()
        self.dlg.peaks_metadata = old
        self.dlg.selected_peak_indices = {99}
        self.dlg._remap_selection_to_new_peaks(old)
        self.assertEqual(self.dlg.selected_peak_indices, set())


# ===========================================================================
# _shift_labels_enabled
# ===========================================================================


class TestShiftLabelsEnabled(_DialogBase):
    def test_default_stub_checkbox_returns_false(self):
        # The harness supplies a _CheckBox stub (unchecked by default)
        self.assertFalse(self.dlg._shift_labels_enabled())

    def test_checked_checkbox_returns_true(self):
        chk = MagicMock()
        chk.isChecked.return_value = True
        self.dlg.chk_label_shifts = chk
        self.assertTrue(self.dlg._shift_labels_enabled())

    def test_unchecked_checkbox_returns_false(self):
        chk = MagicMock()
        chk.isChecked.return_value = False
        self.dlg.chk_label_shifts = chk
        self.assertFalse(self.dlg._shift_labels_enabled())

    def test_checkbox_raising_runtime_error_returns_false(self):
        chk = MagicMock()
        chk.isChecked.side_effect = RuntimeError("deleted")
        self.dlg.chk_label_shifts = chk
        self.assertFalse(self.dlg._shift_labels_enabled())


# ===========================================================================
# on_label_shifts_toggled
# ===========================================================================


class TestOnLabelShiftsToggled(_DialogBase):
    def test_calls_update_selected_labels_when_selection_nonempty(self):
        self.dlg.selected_peak_indices = {0}
        with patch.object(self.dlg, "update_selected_labels") as upd:
            self.dlg.on_label_shifts_toggled()
        upd.assert_called_once_with(is_external_sync=True)

    def test_does_nothing_when_selection_empty(self):
        self.dlg.selected_peak_indices = set()
        with patch.object(self.dlg, "update_selected_labels") as upd:
            self.dlg.on_label_shifts_toggled()
        upd.assert_not_called()


# ===========================================================================
# select_peaks_by_atom_indices
# ===========================================================================


class TestSelectPeaksByAtomIndices(_DialogBase):
    def setUp(self):
        super().setUp()
        self.dlg.peaks_metadata = [
            (100.0, 1.0, False, [0]),
            (1.8, 3.0, True, [1, 2, 3]),
        ]
        self.dlg.selected_peak_indices = set()
        self.dlg.highlight_selected_peaks = MagicMock()
        self.dlg.update_selected_labels = MagicMock()

    def test_matching_atom_updates_selection_and_highlights(self):
        self.dlg.select_peaks_by_atom_indices({1})
        self.assertEqual(self.dlg.selected_peak_indices, {1})
        self.dlg.highlight_selected_peaks.assert_called_once()

    def test_no_change_skips_redraw(self):
        self.dlg.selected_peak_indices = {1}
        self.dlg.select_peaks_by_atom_indices({1})
        self.dlg.highlight_selected_peaks.assert_not_called()

    def test_unknown_atom_clears_selection(self):
        self.dlg.selected_peak_indices = {0}
        self.dlg.select_peaks_by_atom_indices({99})
        self.assertEqual(self.dlg.selected_peak_indices, set())


# ===========================================================================
# _check_external_selection
# ===========================================================================


class TestCheckExternalSelection(_DialogBase):
    def _host_with_atoms(self, selected_3d=(), meas_atoms=()):
        host = MagicMock()
        e3d = MagicMock()
        e3d.selected_atoms_3d = set(selected_3d)
        e3d.selected_atoms_for_measurement = list(meas_atoms)
        e3d.measurement_mode = False
        host.mw.edit_3d_manager = e3d
        return host

    def setUp(self):
        super().setUp()
        self.dlg.peaks_metadata = [
            (100.0, 1.0, False, [0]),
            (1.8, 3.0, True, [1, 2, 3]),
        ]
        self.dlg.selected_peak_indices = set()
        self.dlg._last_synced_mw_selection = None
        self.dlg.highlight_selected_peaks = MagicMock()
        self.dlg.update_selected_labels = MagicMock()
        self.dlg.clear_peak_selection = MagicMock()

    def test_no_mw_attribute_is_a_noop(self):
        host = MagicMock(spec=[])
        self.dlg.parent_dlg = host
        self.dlg._check_external_selection()

    def test_unchanged_3d_selection_is_a_noop(self):
        host = self._host_with_atoms(selected_3d={1})
        self.dlg.parent_dlg = host
        self.dlg._last_synced_mw_selection = frozenset({1})
        self.dlg._check_external_selection()
        self.dlg.highlight_selected_peaks.assert_not_called()

    def test_new_atom_selection_updates_peak_selection(self):
        host = self._host_with_atoms(selected_3d={0})
        self.dlg.parent_dlg = host
        self.dlg._last_synced_mw_selection = frozenset()
        self.dlg._check_external_selection()
        self.assertEqual(self.dlg.selected_peak_indices, {0})

    def test_cleared_3d_selection_calls_clear_peak_selection(self):
        host = self._host_with_atoms(selected_3d=set())
        self.dlg.parent_dlg = host
        self.dlg.selected_peak_indices = {0}
        self.dlg._last_synced_mw_selection = frozenset({0})
        self.dlg._check_external_selection()
        self.dlg.clear_peak_selection.assert_called_once()

    def test_measurement_atoms_are_included_in_selection(self):
        host = self._host_with_atoms(selected_3d=set(), meas_atoms=[2])
        self.dlg.parent_dlg = host
        self.dlg._last_synced_mw_selection = frozenset()
        self.dlg._check_external_selection()
        self.assertEqual(self.dlg.selected_peak_indices, {1})


# ===========================================================================
# clear_peak_selection
# ===========================================================================


class TestClearPeakSelection(_DialogBase):
    def setUp(self):
        super().setUp()
        self.dlg.selected_peak_indices = {0, 1}
        self.dlg.highlight_artists = []
        self.dlg._atom_labels = []
        self.dlg._nmr_label_names = []
        self.dlg._nmr_sphere_actors = []
        self.dlg.clear_atom_labels = MagicMock()

    def test_clears_selected_indices(self):
        self.dlg.clear_peak_selection()
        self.assertEqual(len(self.dlg.selected_peak_indices), 0)

    def test_calls_clear_atom_labels(self):
        self.dlg.clear_peak_selection()
        self.dlg.clear_atom_labels.assert_called_once()

    def test_calls_canvas_draw_idle_when_canvas_present(self):
        canvas = MagicMock()
        self.dlg.canvas = canvas
        self.dlg.clear_peak_selection()
        canvas.draw_idle.assert_called()

    def test_tolerates_failing_highlight_artist_remove(self):
        artist = MagicMock()
        artist.remove.side_effect = RuntimeError("already gone")
        self.dlg.highlight_artists = [artist]
        self.dlg.clear_peak_selection()
        self.assertEqual(self.dlg.highlight_artists, [])

    def test_syncs_3d_selection_clear_when_mw_present(self):
        host = MagicMock()
        e3d = MagicMock()
        e3d.selected_atoms_3d = {1}
        host.mw.edit_3d_manager = e3d
        self.dlg.parent_dlg = host
        self.dlg.clear_peak_selection()
        self.assertEqual(len(e3d.selected_atoms_3d), 0)


# ===========================================================================
# toggle_all_labels
# ===========================================================================


class TestToggleAllLabels(_DialogBase):
    def setUp(self):
        super().setUp()
        self.dlg.peaks_metadata = [
            (1.0, 1.0, False, [1]),
            (2.0, 1.0, False, [2]),
        ]
        self.dlg.selected_peak_indices = set()
        self.dlg.highlight_selected_peaks = MagicMock()
        self.dlg.update_selected_labels = MagicMock()
        self.dlg.clear_peak_selection = MagicMock()

    def _checked_chk(self, checked):
        chk = MagicMock()
        chk.isChecked.return_value = checked
        return chk

    def test_show_all_true_sets_show_all_mode(self):
        self.dlg.chk_show_all_labels = self._checked_chk(True)
        self.dlg.toggle_all_labels()
        self.assertTrue(self.dlg.show_all_mode)

    def test_show_all_true_selects_every_peak(self):
        self.dlg.chk_show_all_labels = self._checked_chk(True)
        self.dlg.toggle_all_labels()
        self.assertEqual(self.dlg.selected_peak_indices, {0, 1})

    def test_show_all_false_clears_selection(self):
        self.dlg.chk_show_all_labels = self._checked_chk(False)
        self.dlg.show_all_mode = True
        self.dlg.toggle_all_labels()
        self.assertFalse(self.dlg.show_all_mode)
        self.dlg.clear_peak_selection.assert_called_once()

    def test_show_all_falls_back_to_displayed_data_when_no_peaks_metadata(self):
        self.dlg.peaks_metadata = None
        self.dlg.displayed_data = [{"atom_idx": 0}, {"atom_idx": 1}, {"atom_idx": 2}]
        self.dlg.chk_show_all_labels = self._checked_chk(True)
        self.dlg.toggle_all_labels()
        self.assertEqual(self.dlg.selected_peak_indices, {0, 1, 2})


# ===========================================================================
# plot_spectrum — smoke test via a real matplotlib Figure (no renderer)
# ===========================================================================


class TestPlotSpectrumSmoke(_DialogBase):
    def _figure(self):
        import matplotlib.figure as mf

        return mf.Figure()

    def setUp(self):
        super().setUp()
        # Stop the patch so the real plot_spectrum runs
        self._pp.stop()

        self.dlg.delta_ref = 0.0
        self.dlg.sigma_ref = 31.8
        self.dlg.merged_peaks = []
        self.dlg.displayed_data = list(_data())
        self.dlg.selected_peak_indices = set()
        self.dlg.highlight_artists = []
        self.dlg.peaks_metadata = []
        self.dlg.current_shifts = []
        self.dlg.show_all_mode = False
        self.dlg.figure = self._figure()
        self.dlg.canvas = MagicMock()

        chk_real = MagicMock()
        chk_real.isChecked.return_value = False
        self.dlg.chk_real_spectrum = chk_real

        chk_auto = MagicMock()
        chk_auto.isChecked.return_value = True
        self.dlg.chk_auto_x = chk_auto

    def tearDown(self):
        # Re-start the patch so _DialogBase.tearDown does not error
        try:
            self._pp.start()
        except RuntimeError:
            pass
        super().tearDown()

    def test_stick_spectrum_populates_axes(self):
        self.dlg.plot_spectrum()
        self.assertEqual(len(self.dlg.figure.axes), 1)

    def test_no_peaks_writes_no_data_text(self):
        self.dlg.displayed_data = []
        self.dlg.plot_spectrum()
        ax = self.dlg.figure.axes[0]
        texts = [t.get_text() for t in ax.texts]
        self.assertTrue(any("No data" in t for t in texts))

    def test_peaks_produce_stem_lines(self):
        self.dlg.plot_spectrum()
        ax = self.dlg.figure.axes[0]
        self.assertGreater(len(ax.lines) + len(ax.collections), 0)

    def test_title_includes_nmr(self):
        self.dlg.plot_spectrum()
        ax = self.dlg.figure.axes[0]
        self.assertIn("NMR", ax.get_title())

    def test_x_axis_is_reversed_in_auto_mode(self):
        self.dlg.plot_spectrum()
        ax = self.dlg.figure.axes[0]
        xleft, xright = ax.get_xlim()
        self.assertGreater(xleft, xright)


# ===========================================================================
# Coupling simulation — worker thread and cancel
# ===========================================================================


class _FakeProgress:
    """Model Qt cancellation both from the button and from closing the dialog."""

    press_cancel = False

    def __init__(self, *a, **k):
        self._on_cancel = None
        self.canceled = MagicMock()
        self.canceled.connect.side_effect = self._connect
        self.canceled.disconnect.side_effect = self._disconnect
        self.closed = False

    def _connect(self, slot):
        self._on_cancel = slot

    def _disconnect(self, slot):
        if self._on_cancel == slot:
            self._on_cancel = None

    def show(self):
        if self.press_cancel and self._on_cancel:
            self._on_cancel()

    def close(self):
        self.closed = True
        if self._on_cancel:
            self._on_cancel()

    def __getattr__(self, name):
        return MagicMock()


class TestSimulateLineshape(unittest.TestCase):
    def setUp(self):
        self.NP = sys.modules[N.__package__ + ".nmr_plot"]

    def _lines(self, couplings, **kw):
        x, y = self.NP.first_order_multiplet((1000.0, 8.0), couplings, **kw)
        return [(round(a - 1000.0, 6), round(b, 6)) for a, b in zip(x, y)]

    def test_a_quartet_and_a_doublet_of_triplets(self):
        self.assertEqual(self._lines([]), [(0.0, 8.0)])
        self.assertEqual(
            self._lines([(7.0, 3)]),
            [(-10.5, 1.0), (-3.5, 3.0), (3.5, 3.0), (10.5, 1.0)],
        )
        expected = [(-6.0, 1.0), (-4.0, 2.0), (-2.0, 1.0)]
        expected += [(-x, y) for x, y in reversed(expected)]
        self.assertEqual(self._lines([(2.0, 2), (8.0, 1)]), expected)
        self.assertEqual(self._lines([(8.0, 1), (2.0, 2)]), expected)

    def test_lines_match_the_direct_sum_over_all_spin_states(self):
        import itertools
        from collections import Counter

        js = [7.1, 7.1, 5.3, 3.3, 1.2, 1.1]
        expected = Counter()
        for spins in itertools.product((-0.5, 0.5), repeat=len(js)):
            expected[round(sum(m * j for m, j in zip(spins, js)), 6)] += 8.0 / 64
        got = self._lines([(7.1, 2), (5.3, 1), (3.3, 1), (1.2, 1), (1.1, 1)])
        self.assertEqual({x + 0.0: y for x, y in got}, dict(expected))

    def test_many_couplings_keep_the_number_of_lines_bounded(self):
        import numpy as np

        couplings = [(1.0 + 0.137 * k, 1) for k in range(30)]
        x, y = self.NP.first_order_multiplet((1000.0, 2.0), couplings, 0.01)
        self.assertLessEqual(len(x), sum(j for j, _ in couplings) / 0.01 + 2)
        self.assertAlmostEqual(y.sum(), 2.0)
        self.assertAlmostEqual((x * y).sum() / 2.0, 1000.0, places=6)
        # Each spin-1/2 partner adds J^2/4 to the second moment.
        moment = ((x - 1000.0) ** 2 * y).sum() / 2.0
        np.testing.assert_allclose(
            moment, sum(j * j for j, _ in couplings) / 4, rtol=1e-4
        )

    def test_lineshape_is_the_sum_of_the_lorentzians(self):
        import threading
        import numpy as np

        x = np.linspace(1150.0, 1250.0, 2048)
        specs = [(1200.0, 2.0, [(7.0, 2)]), (1180.0, 1.0, [])]
        y = self.NP._simulate_lineshape(specs, x, 1.0, threading.Event())
        lines = [(1193.0, 0.5), (1200.0, 1.0), (1207.0, 0.5), (1180.0, 1.0)]
        expected = sum(i * 0.5 / np.pi / (0.25 + (x - v) ** 2) for v, i in lines)
        np.testing.assert_allclose(y, expected, rtol=1e-9)

    def test_returns_none_once_cancelled(self):
        import threading
        import numpy as np

        cancel = threading.Event()
        cancel.set()
        y = self.NP._simulate_lineshape(
            [(100.0, 1.0, [])], np.linspace(0, 200, 64), 1.0, cancel
        )
        self.assertIsNone(y)


class TestCouplingSimulationDialog(TestPlotSpectrumSmoke):
    def setUp(self):
        super().setUp()
        self.NP = sys.modules[N.__package__ + ".nmr_plot"]
        chk = self.dlg.chk_real_spectrum
        chk.isChecked.return_value = True
        chk.setChecked.side_effect = lambda v: setattr(chk.isChecked, "return_value", v)
        self.dlg.sel_timer = MagicMock()
        self.dlg.current_nucleus = "H"
        patches = [
            patch.object(self.NP, "QProgressDialog", _FakeProgress),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(setattr, _FakeProgress, "press_cancel", False)

    def test_simulation_draws_the_coupled_spectrum(self):
        with patch.object(self.NP, "notify") as status:
            self.dlg.plot_spectrum()
        status.assert_not_called()
        ax = self.dlg.figure.axes[0]
        self.assertGreater(max(ax.lines[0].get_ydata()), 0)
        self.assertTrue(self.dlg.chk_real_spectrum.isChecked())

    def test_selection_poller_is_paused_and_restarted(self):
        self.dlg.plot_spectrum()
        self.dlg.sel_timer.stop.assert_called()
        self.dlg.sel_timer.start.assert_called_with(200)

    def test_cancel_unticks_simulation_and_falls_back_to_sticks(self):
        _FakeProgress.press_cancel = True
        with patch.object(self.NP, "notify") as status:
            self.dlg.plot_spectrum()
        status.assert_called_once_with(self.dlg, "Coupling simulation cancelled.", 5000)
        self.assertFalse(self.dlg.chk_real_spectrum.isChecked())
        ax = self.dlg.figure.axes[0]
        self.assertIn("NMR", ax.get_title())


class TestSecondOrderDialog(_DialogBase):
    """Three H atoms, 1-2 and 2-3 coupled, through the real plot code."""

    def setUp(self):
        super().setUp()
        self._pp.stop()
        self.NP = sys.modules[N.__package__ + ".nmr_plot"]
        self.SO = sys.modules[N.__package__ + ".nmr_second_order"]
        self.dlg.data = [
            {"atom_idx": k, "atom_sym": "H", "shielding": 28.0 + 0.02 * k}
            for k in range(3)
        ]
        self.dlg.displayed_data = self.dlg.data
        self.dlg.couplings = [
            {"atom_idx1": 0, "atom_idx2": 1, "coupling": 8.0},
            {"atom_idx1": 1, "atom_idx2": 2, "coupling": -11.0},
        ]
        self.dlg.current_nucleus = "H"
        self.dlg.delta_ref, self.dlg.sigma_ref = 0.0, 31.8
        for name in ("chk_real_spectrum", "chk_second_order", "chk_auto_x"):
            setattr(self.dlg, name, self._box(True))
        self.dlg.btn_calculate = MagicMock()
        self.dlg.spin_mhz.setValue(400.0)
        self.dlg.spin_real_width.setValue(1.0)
        progress = patch.object(self.NP, "QProgressDialog", _FakeProgress)
        progress.start()
        self.addCleanup(progress.stop)
        self.addCleanup(setattr, _FakeProgress, "press_cancel", False)
        solve = patch.object(
            self.SO,
            "second_order_multiplets",
            side_effect=self.SO.second_order_multiplets,
        )
        self.solve = solve.start()
        self.addCleanup(solve.stop)

    @staticmethod
    def _box(checked):
        box = MagicMock()
        box.isChecked.return_value = checked
        box.isEnabled.return_value = True
        box.setChecked.side_effect = lambda v: setattr(box.isChecked, "return_value", v)
        return box

    def _curve(self):
        self.dlg.plot_spectrum()
        return self.dlg.figure.axes[0].lines[0].get_ydata()

    def test_it_differs_from_the_first_order_and_keeps_the_sign_of_j(self):
        second = self._curve()
        peaks, links = self.solve.call_args.args[:2]
        # Peaks go from high to low shift, here in the order of the atoms.
        self.assertEqual(links, {(0, 1): 8.0, (1, 2): -11.0})
        self.assertEqual([p[1:] for p in peaks], [(1.0, 1, "H")] * 3)
        self.dlg.chk_second_order.setChecked(False)
        first = self._curve()
        self.assertEqual(self.solve.call_count, 1)
        self.assertGreater(abs(second - first).max(), 0.1)

    def test_a_repeated_spectrum_comes_from_the_cache(self):
        first = self._curve()
        self.dlg.delta_ref = 1.0
        self.dlg.spin_real_width.setValue(1.5)
        self.assertGreater(abs(self._curve() - first).max(), 0)
        self.assertEqual(self.solve.call_count, 1)
        self.dlg.spin_mhz.setValue(600.0)
        self._curve()
        self.assertEqual(self.solve.call_count, 2)
        for mhz in range(100, 1300, 100):
            self.dlg.spin_mhz.setValue(float(mhz))
            self._curve()
        self.assertEqual(len(self.dlg._second_order_cache()), self.SO.CACHED_SPECTRA)

    def test_cancel_goes_back_to_the_first_order(self):
        class CancelOnce(_FakeProgress):
            def show(self):
                if self._on_cancel and not CancelOnce.used:
                    CancelOnce.used = True
                    self._on_cancel()

        CancelOnce.used = False
        with (
            patch.object(self.NP, "QProgressDialog", CancelOnce),
            patch.object(self.NP, "notify") as status,
        ):
            self.dlg.plot_spectrum()
        self.assertEqual(
            status.call_args.args[1], "Second-order calculation cancelled."
        )
        self.assertFalse(self.dlg.chk_second_order.isChecked())
        self.assertTrue(self.dlg.chk_real_spectrum.isChecked())

    def test_a_large_system_waits_for_the_button(self):
        with patch.object(self.NP, "MAX_PAIRS_UNASKED", 1):
            self._curve()
            self.solve.assert_not_called()
            self.dlg.btn_calculate.setEnabled.assert_called_with(True)
            texts = [t.get_text() for t in self.dlg.figure.axes[0].texts]
            self.assertTrue(any("2 coupled pairs" in t for t in texts))
            self.dlg.calculate_second_order()
            self.assertEqual(self.solve.call_count, 1)
            self.dlg.btn_calculate.setEnabled.assert_called_with(False)
            self._curve()  # cached now: drawn without another click
            self.assertEqual(self.solve.call_count, 1)
            self.dlg.spin_mhz.setValue(500.0)
            self._curve()
            self.assertEqual(self.solve.call_count, 1)

    def _reopened(self, folder, **changes):
        """Close the window, and a second one of the same output."""
        self.dlg.second_order_file = os.path.join(folder, "a-nmr_second_order.npz")
        self.dlg.combo_ref = MagicMock()
        self.dlg.combo_ref.currentText.return_value = "TMS"
        self.dlg.plot_spectrum()
        for name, value in changes.items():
            getattr(self.dlg, name).setChecked(value)
        self.dlg.save_second_order()
        first = self.dlg
        super().setUp()
        self._pp.stop()
        for name in (
            "data displayed_data couplings current_nucleus delta_ref sigma_ref "
            "second_order_file"
        ).split():
            setattr(self.dlg, name, getattr(first, name))
        for name in ("chk_real_spectrum", "chk_second_order", "chk_auto_x"):
            setattr(self.dlg, name, self._box(False))
        self.dlg.btn_calculate = MagicMock()
        self.dlg.combo_ref = MagicMock()
        self.dlg.combo_ref.findText.return_value = 1
        self.dlg.nucleus_buttons = {"H": MagicMock()}
        self.dlg.restore_second_order()
        return first

    def test_the_latest_spectrum_and_its_conditions_come_back(self):
        self.dlg.spin_mhz.setValue(90.0)
        self.dlg.spin_real_width.setValue(0.7)
        with tempfile.TemporaryDirectory() as folder:
            self._reopened(folder)
            self.assertEqual(os.listdir(folder), ["a-nmr_second_order.npz"])
        self.dlg.nucleus_buttons["H"].setChecked.assert_called_once_with(True)
        self.dlg.combo_ref.setCurrentIndex.assert_called_once_with(1)
        self.assertEqual(self.dlg.spin_mhz.value(), 90.0)
        self.assertEqual(self.dlg.spin_real_width.value(), 0.7)
        self.assertTrue(self.dlg.chk_real_spectrum.isChecked())
        self.assertTrue(self.dlg.chk_second_order.isChecked())
        self._curve()
        self.assertEqual(self.solve.call_count, 1)

    def test_fluorine_is_a_spin_of_the_system(self):
        self.dlg.data = self.dlg.data + [
            {"atom_idx": k, "atom_sym": "F", "shielding": 200.0 + k} for k in (3, 4)
        ]
        self.dlg.couplings += [
            {"atom_idx1": 0, "atom_idx2": 3, "coupling": -20.0},
            {"atom_idx1": 1, "atom_idx2": 4, "coupling": 5.0},
            {"atom_idx1": 3, "atom_idx2": 4, "coupling": 36.0},
        ]
        self._curve()
        peaks, links = self.solve.call_args.args[:2]
        self.assertEqual([p[1:] for p in peaks[3:]], [(0.0, 1, "F")] * 2)
        self.assertAlmostEqual(peaks[3][0] - peaks[4][0], 400 * 251.662 / 267.522)
        self.assertEqual(
            links,
            {(0, 1): 8.0, (1, 2): -11.0, (0, 3): -20.0, (1, 4): 5.0, (3, 4): 36.0},
        )

    def test_the_file_keeps_the_conditions_of_its_lines(self):
        self.dlg.spin_mhz.setValue(400.0)
        with tempfile.TemporaryDirectory() as folder:
            self.dlg.second_order_file = os.path.join(folder, "a.npz")
            self.dlg.combo_ref = MagicMock()
            self.dlg.combo_ref.currentText.return_value = "TMS"
            self.dlg.plot_spectrum()
            with patch.object(self.NP, "MAX_PAIRS_UNASKED", 0):
                self.dlg.spin_mhz.setValue(500.0)  # waits for Calculate
                self.dlg.plot_spectrum()
            self.dlg.save_second_order()
            conditions = self.SO.load_spectrum(self.dlg.second_order_file)[2]
        self.assertEqual((conditions["mhz"], conditions["shown"]), (400.0, True))

    def test_the_values_of_a_custom_reference_come_back(self):
        self.dlg.sigma_ref = 31.5
        with tempfile.TemporaryDirectory() as folder:
            self.dlg.second_order_file = os.path.join(folder, "a.npz")
            self.dlg.combo_ref = MagicMock()
            self.dlg.combo_ref.currentText.return_value = "Custom"
            self.dlg.plot_spectrum()
            self.dlg.sigma_ref = 0.0
            self.dlg.nucleus_buttons = {"H": MagicMock()}
            self.dlg.combo_ref.findText.return_value = 2
            self.dlg.restore_second_order()
        self.assertEqual(self.dlg.spin_sigma_ref.value(), 31.5)

    def test_a_spectrum_left_off_stays_off(self):
        with tempfile.TemporaryDirectory() as folder:
            self._reopened(folder, chk_second_order=False)
        self.assertFalse(self.dlg.chk_second_order.isChecked())
        self.assertFalse(self.dlg.chk_real_spectrum.isChecked())

    def test_opening_does_not_calculate_when_the_output_has_changed(self):
        with tempfile.TemporaryDirectory() as folder:
            self._reopened(folder)
        self.dlg.couplings = [dict(c, coupling=5.0) for c in self.dlg.couplings]
        self.dlg._restoring = True
        self._curve()
        self.assertEqual(self.solve.call_count, 1)
        self.dlg.btn_calculate.setEnabled.assert_called_with(True)

    def test_a_damaged_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            self.dlg.second_order_file = os.path.join(folder, "a.npz")
            import numpy as np

            array = io.BytesIO()
            np.save(array, np.zeros(3))
            for content in (b"", b"PK broken", b"[]", array.getvalue()):
                with open(self.dlg.second_order_file, "wb") as f:
                    f.write(content)
                with self.assertLogs(level="WARNING"):
                    self.dlg.restore_second_order()
            self.assertEqual(self.dlg._second_order_cache(), {})

    def test_it_is_off_by_default(self):
        dlg = NMRDialog(MagicMock(), _data(), couplings=_couplings(), file_path=None)
        self.assertFalse(dlg.chk_second_order.isChecked())
        self.assertFalse(dlg.btn_calculate.isEnabled())


class TestCouplingControls(_DialogBase):
    def test_toggle_controls_and_switch_to_all_view(self):
        self.dlg.current_nucleus = "H"
        self.dlg.displayed_data = [d for d in _data() if d["atom_sym"] == "H"]
        self.dlg.recalc()
        self.assertTrue(self.dlg.chk_real_spectrum.isEnabled())
        for checked in (True, False, True):
            self.dlg.chk_real_spectrum.setChecked(checked)
            self.dlg.toggle_simulation_controls()
            self.assertEqual(self.dlg.spin_real_width.isEnabled(), checked)
            self.assertEqual(self.dlg.spin_mhz.isEnabled(), checked)
        self.dlg.current_nucleus = "All"
        self.dlg.recalc()
        self.assertFalse(self.dlg.chk_real_spectrum.isEnabled())
        self.assertFalse(self.dlg.chk_real_spectrum.isChecked())
        self.assertFalse(self.dlg.spin_real_width.isEnabled())
        self.assertFalse(self.dlg.spin_mhz.isEnabled())


# ===========================================================================
# on_peak_click
# ===========================================================================


class TestOnPeakClick(_DialogBase):
    def setUp(self):
        super().setUp()
        self.dlg.current_shifts = [5.0, 3.0, 1.0]
        self.dlg.selected_peak_indices = set()
        self.dlg._last_highlight_atoms = set()
        self.dlg.highlight_selected_peaks = MagicMock()
        self.dlg.update_selected_labels = MagicMock()
        # QApplication is imported at module level in nmr_plot.py, not nmr_analysis
        self._NP = sys.modules[N.__package__ + ".nmr_plot"]

    def _event(self, button=1, xdata=5.0, xlim=(10.0, 0.0)):
        ev = MagicMock()
        ev.button = button
        ev.xdata = xdata
        ev.inaxes.get_xlim.return_value = xlim
        return ev

    def test_non_left_click_is_ignored(self):
        ev = self._event(button=3)
        self.dlg.on_peak_click(ev)
        self.dlg.highlight_selected_peaks.assert_not_called()

    def test_click_outside_axes_xdata_none_is_ignored(self):
        ev = self._event(xdata=None)
        self.dlg.on_peak_click(ev)
        self.dlg.highlight_selected_peaks.assert_not_called()

    def test_click_far_from_any_peak_is_ignored(self):
        ev = self._event(xdata=9.9)
        self.dlg.on_peak_click(ev)
        self.dlg.highlight_selected_peaks.assert_not_called()

    def test_click_on_unselected_peak_selects_it(self):
        with patch.object(self._NP.QApplication, "keyboardModifiers", return_value=0):
            self.dlg.on_peak_click(self._event(xdata=5.0))
        self.assertEqual(self.dlg.selected_peak_indices, {0})

    def test_click_on_only_selected_peak_deselects_it(self):
        self.dlg.selected_peak_indices = {0}
        with patch.object(self._NP.QApplication, "keyboardModifiers", return_value=0):
            self.dlg.on_peak_click(self._event(xdata=5.0))
        self.assertEqual(self.dlg.selected_peak_indices, set())

    def test_ctrl_click_adds_to_selection(self):
        self.dlg.selected_peak_indices = {0}
        ctrl = self._NP.Qt.KeyboardModifier.ControlModifier
        with patch.object(
            self._NP.QApplication, "keyboardModifiers", return_value=ctrl
        ):
            self.dlg.on_peak_click(self._event(xdata=3.0))
        self.assertIn(1, self.dlg.selected_peak_indices)

    def test_ctrl_click_on_selected_peak_removes_it(self):
        self.dlg.selected_peak_indices = {0, 1}
        ctrl = self._NP.Qt.KeyboardModifier.ControlModifier
        with patch.object(
            self._NP.QApplication, "keyboardModifiers", return_value=ctrl
        ):
            self.dlg.on_peak_click(self._event(xdata=5.0))
        self.assertNotIn(0, self.dlg.selected_peak_indices)


if __name__ == "__main__":
    unittest.main()


class TestNucleusSimulationFrequency(_DialogBase):
    def _simulated_center_frequency(self, symbol):
        import numpy as np

        self.dlg.current_nucleus = symbol
        self.dlg.data = [{"atom_idx": 0, "atom_sym": symbol, "shielding": 0}]
        self.dlg.displayed_data = self.dlg.data
        self.dlg.spin_mhz.setValue(400)
        self.dlg._get_current_peaks = lambda: [(1.0, 1.0, False, [0])]
        with (
            patch.object(
                self.dlg, "_run_coupling_simulation", return_value=np.ones(8192)
            ) as simulate,
        ):
            self.dlg.plot_real_spectrum(MagicMock())
        return simulate.call_args.args[0][0][0]

    def _assert_frequency(self, symbol, isotope):
        expected = 400 * abs(self.dlg.GAMMA[isotope]) / self.dlg.GAMMA["H"]
        self.assertAlmostEqual(self._simulated_center_frequency(symbol), expected)

    def test_two_letter_and_explicit_isotope_frequencies(self):
        for symbol, isotope in [
            ("Si", "29Si"),
            ("Cl", "35Cl"),
            ("Na", "23Na"),
            ("15N", "15N"),
            ("2H", "2H"),
        ]:
            with self.subTest(symbol=symbol):
                self._assert_frequency(symbol, isotope)

    def test_elements_with_only_isotope_gamma_entries(self):
        for symbol, isotope in [
            ("Be", "9Be"),
            ("Mg", "25Mg"),
            ("Al", "27Al"),
            ("Sc", "45Sc"),
        ]:
            with self.subTest(symbol=symbol):
                self.assertNotIn(symbol, self.dlg.GAMMA)
                self._assert_frequency(symbol, isotope)

    def test_element_case_and_whitespace_variants(self):
        for symbol in ["SI", "si", "29si", " Si "]:
            with self.subTest(symbol=symbol):
                self._assert_frequency(symbol, "29Si")

    def test_unknown_nucleus_keeps_default_frequency(self):
        self.assertAlmostEqual(self._simulated_center_frequency("Xx"), 400.0)
