"""The 2D scan map, its graph settings and the trajectory window that shows them."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_harness as H  # noqa: E402

try:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    Figure().add_subplot(111).scatter([0, 1], [0, 1])
    HAS_MATPLOTLIB = isinstance(FigureCanvasAgg, type)
except Exception:  # a stub left by another test module
    HAS_MATPLOTLIB = False

M = H.load_isolated("scan_map")
D = H.load_isolated("scan_map_dialog")


def grid_steps(xs=(1.3, 1.4, 1.5), ys=(90.0, 110.0)):
    """Relaxed points of a 2D scan; the energy tells the point apart."""
    return [
        {
            "energy": -1.0 + 0.1 * i + 0.01 * j,
            "scan_step_id": i * len(ys) + j,
            "scan_coord": x,
            "scan_coord2": y,
            "scan_labels": ("R", "D"),
        }
        for i, x in enumerate(xs)
        for j, y in enumerate(ys)
    ]


def cube_steps(xs=(1.3, 1.4), ys=(90.0, 110.0), zs=(98.0, 101.0, 104.0)):
    """Points of a scan over three coordinates, the last one changing fastest."""
    return [
        {
            "energy": -1.0 + 0.1 * i + 0.01 * j + 0.001 * k,
            "scan_step_id": (i * len(ys) + j) * len(zs) + k,
            "scan_coord": x,
            "scan_coord2": y,
            "scan_coord3": z,
            "scan_labels": ("R", "D", "A"),
        }
        for i, x in enumerate(xs)
        for j, y in enumerate(ys)
        for k, z in enumerate(zs)
    ]


class TestThreeCoordinates(unittest.TestCase):
    def test_every_pair_can_be_mapped(self):
        self.assertEqual(M.map_planes(cube_steps()), [(0, 1), (0, 2), (1, 2)])

    def test_a_coordinate_with_one_value_gives_no_axis(self):
        self.assertEqual(M.map_planes(cube_steps(ys=(90.0,))), [(0, 2)])

    def test_a_path_changing_all_at_once_is_no_map(self):
        path = [
            {"scan_coord": i, "scan_coord2": 90 + i, "scan_coord3": 5 * i}
            for i in range(4)
        ]
        self.assertEqual(M.map_planes(path), [])
        self.assertFalse(M.is_two_dimensional(path))

    def test_a_plane_holds_the_points_with_its_third_value(self):
        steps = cube_steps()
        plane = M.ScanPlane(steps, (0, 2))
        self.assertTrue(plane.follow(steps[3]))
        self.assertFalse(plane.follow(steps[4]))
        on_it = [s for s in steps if plane.contains(s)]
        self.assertEqual({s["scan_coord2"] for s in on_it}, {110.0})
        self.assertEqual(len(on_it), 6)
        self.assertEqual(plane.held_text(("R", "D", "A")), "D = 110")
        self.assertEqual(M.map_position(steps[3], plane=plane), (1.3, 98.0))
        self.assertIsNone(M.map_position(steps[0], plane=plane))

    def test_all_values_are_named(self):
        self.assertEqual(
            M.coordinate_text(cube_steps()[0], ", "),
            "Coord 1: 1.300000, Coord 2: 90.000000, Coord 3: 98.000000",
        )


class TestCoordinates(unittest.TestCase):
    def test_a_grid_is_two_dimensional(self):
        self.assertTrue(M.is_two_dimensional(grid_steps()))

    def test_one_varying_coordinate_is_not(self):
        self.assertFalse(M.is_two_dimensional(grid_steps(ys=(90.0,))))

    def test_steps_without_a_second_coordinate_are_not(self):
        self.assertFalse(M.is_two_dimensional([{"scan_coord": 1.0}, {"scan_coord": 2}]))

    def test_print_noise_does_not_make_a_second_grid_line(self):
        self.assertFalse(M.is_two_dimensional(grid_steps(ys=(90.0, 90.0004))))

    def test_a_very_fine_scan_keeps_every_grid_line(self):
        steps = grid_steps(xs=(1.0, 1.001, 1.002, 1.003), ys=(90.0, 91.0))
        self.assertEqual(len(M._grid_lines([s["scan_coord"] for s in steps])), 4)
        self.assertFalse(M.coordinate_repeats(steps[::2]))

    def test_a_path_changing_both_coordinates_is_not_a_grid(self):
        path = [{"scan_coord": 1 + 0.1 * i, "scan_coord2": 90 + i} for i in range(5)]
        self.assertFalse(M.is_two_dimensional(path))

    def test_an_unfinished_second_row_is_already_a_grid(self):
        self.assertTrue(M.is_two_dimensional(grid_steps()[:3]))

    def test_repeated_coordinates_are_noticed(self):
        self.assertTrue(M.coordinate_repeats(grid_steps()))
        self.assertFalse(M.coordinate_repeats(grid_steps(ys=(90.0,))))

    def test_position_can_be_swapped(self):
        step = {"scan_coord": 0.0, "scan_coord2": 5.0}
        self.assertEqual(M.map_position(step), (0.0, 5.0))
        self.assertEqual(M.map_position(step, swap=True), (5.0, 0.0))

    def test_text_names_both_coordinates(self):
        text = M.coordinate_text({"scan_coord": 0.0, "scan_coord2": 5.0}, ", ")
        self.assertEqual(text, "Coord 1: 0.000000, Coord 2: 5.000000")
        self.assertEqual(M.coordinate_text({"dist": 0.0}), "Coord: 0.000000")
        self.assertEqual(M.coordinate_text({}), "")


class TestOptions(unittest.TestCase):
    def test_unusable_saved_values_fall_back(self):
        got = M.merged_options(
            {"colormap": "nope", "levels": 0, "fill": 1, "font_size": True, "x": 3}
        )
        self.assertEqual(got["colormap"], "viridis")
        self.assertEqual(got["levels"], 2)
        self.assertIs(got["fill"], True)
        self.assertEqual(got["font_size"], 10)
        self.assertNotIn("x", got)

    def test_saved_numbers_are_brought_into_range(self):
        got = M.merged_options(
            {
                "font_size": -5,
                "marker_size": 10**30,
                "line_width": float("nan"),
                "max_energy": float("inf"),
            }
        )
        for key, (low, high) in M.LIMITS.items():
            self.assertTrue(low <= got[key] <= high, key)

    def test_usable_saved_values_are_kept(self):
        got = M.merged_options({"colormap": "turbo", "levels": 7, "max_energy": 50})
        self.assertEqual(
            (got["colormap"], got["levels"], got["max_energy"]), ("turbo", 7, 50)
        )


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
class TestDrawing(unittest.TestCase):
    def setUp(self):
        self.fig = Figure()
        FigureCanvasAgg(self.fig)
        self.axes = self.fig.add_subplot(111)

    def draw(self, steps, energies=None, **options):
        energies = energies or [s["energy"] for s in steps]
        return M.draw_scan_map(
            self.fig, self.axes, steps, energies, "E", {**M.DEFAULT_OPTIONS, **options}
        )

    def test_every_point_is_drawn_at_its_coordinates(self):
        steps = grid_steps()
        scatter, indices, _bar = self.draw(steps)
        self.assertEqual(indices, list(range(6)))
        self.assertEqual(
            [tuple(p) for p in scatter.get_offsets()],
            [(s["scan_coord"], s["scan_coord2"]) for s in steps],
        )
        self.assertEqual((self.axes.get_xlabel(), self.axes.get_ylabel()), ("R", "D"))

    def test_only_the_points_of_the_plane_are_drawn(self):
        steps = cube_steps()
        plane = M.ScanPlane(steps, (1, 2))
        plane.follow(steps[-1])
        scatter, indices, _bar = M.draw_scan_map(
            self.fig,
            self.axes,
            steps,
            [s["energy"] for s in steps],
            "E",
            plane=plane,
        )
        self.assertEqual(indices, [6, 7, 8, 9, 10, 11])
        self.assertEqual(
            [tuple(p) for p in scatter.get_offsets()],
            [(s["scan_coord2"], s["scan_coord3"]) for s in steps[6:]],
        )
        self.assertEqual(self.axes.get_xlabel(), "D")
        self.assertEqual(self.axes.get_title(), "Energy Map at R = 1.4")

    def test_the_last_step_of_a_point_is_the_one_drawn(self):
        steps = grid_steps()
        steps.insert(0, {**steps[0], "energy": 9.0})
        scatter, indices, _bar = self.draw(steps)
        self.assertEqual(indices, [1, 2, 3, 4, 5, 6])
        self.assertLess(max(scatter.get_array()), 0.0)

    def test_an_unfinished_grid_is_drawn_with_a_gap(self):
        _scatter, indices, _bar = self.draw(grid_steps()[:-1])
        self.assertEqual(len(indices), 5)

    def test_equal_energies_draw_without_contours(self):
        steps = grid_steps()
        self.draw(steps, [1.0] * len(steps))
        self.assertEqual(self.axes.get_xlabel(), "R")

    def test_energies_equal_but_for_rounding_can_be_drawn(self):
        energies = [-13127498.1975] * 6
        energies[2] -= 1.9e-9
        self.assertLess(energies[2], energies[0])
        self.draw(grid_steps(), energies)
        self.assertEqual(self.axes.get_xlabel(), "R")

    def test_contour_labels_tell_absolute_energies_apart(self):
        steps = grid_steps()
        energies = [-262500.0 + 10 * i for i in range(6)]
        self.draw(steps, energies, line_labels=True, levels=5)
        texts = [t.get_text() for t in self.axes.texts]
        self.assertGreater(len(texts), 1)
        for text in texts:
            self.assertAlmostEqual((float(text) + 262500.0) % 10, 0.0)

    def test_contour_lines_of_negative_energies_are_solid(self):
        self.draw(grid_steps())
        lines = [
            c for c in self.axes.collections if getattr(c, "filled", None) is False
        ]
        self.assertTrue(lines)
        for style in lines[0].get_linestyle():
            self.assertIsNone(style[1])

    def test_swapped_axes_swap_points_and_labels(self):
        scatter, _indices, _bar = self.draw(grid_steps(), swap_axes=True)
        self.assertEqual(tuple(scatter.get_offsets()[0]), (90.0, 1.3))
        self.assertEqual(self.axes.get_xlabel(), "D")

    def test_the_energy_limit_caps_the_colors(self):
        scatter, _indices, bar = self.draw(
            grid_steps(), limit_energy=True, max_energy=0.05
        )
        self.assertAlmostEqual(scatter.get_clim()[1], -0.95)
        self.assertEqual(bar.extend, "max")

    def test_hidden_points_can_still_be_picked(self):
        scatter, _indices, _bar = self.draw(grid_steps(), points=False)
        self.assertEqual(scatter.get_alpha(), 0.0)
        self.assertEqual(len(scatter.get_offsets()), 6)

    def test_redrawing_keeps_the_width_of_the_plot(self):
        widths = []
        for _ in range(4):
            bar = self.draw(grid_steps(), line_labels=True, fill=False)[2]
            widths.append(self.axes.get_position().width)
            bar.remove()
            self.axes.clear()
        self.assertAlmostEqual(widths[0], widths[-1])

    def test_a_profile_follows_its_options(self):
        options = {**M.DEFAULT_OPTIONS, "line_color": "green", "line_width": 3.0}
        options.update(limit_energy=True, max_energy=2.0)
        scatter = M.draw_profile(self.axes, [0, 1, 2], [1.0, 9.0, 0.0], options)
        (line,) = self.axes.get_lines()
        self.assertEqual((line.get_color(), line.get_linewidth()), ("green", 3.0))
        self.assertAlmostEqual(self.axes.get_ylim()[1], 2.0)
        self.assertEqual(len(scatter.get_offsets()), 3)

    def test_the_energy_limit_fills_the_profile(self):
        options = {**M.DEFAULT_OPTIONS, "limit_energy": True, "max_energy": 10.0}
        M.draw_profile(self.axes, [0, 1], [-5.0, 995.0], options)
        self.assertEqual(self.axes.get_ylim(), (-5.5, 5.0))

    def test_a_limit_above_every_point_changes_nothing(self):
        M.draw_profile(self.axes, [0, 1], [0.0, 1.0], M.DEFAULT_OPTIONS)
        expected = self.axes.get_ylim()
        self.axes.clear()
        options = {**M.DEFAULT_OPTIONS, "limit_energy": True, "max_energy": 100.0}
        M.draw_profile(self.axes, [0, 1], [0.0, 1.0], options)
        self.assertEqual(self.axes.get_ylim(), expected)

    def test_a_label_with_unfinished_math_is_drawn_as_typed(self):
        for text in (r"$\alph$", "$_$", "$", r"$\alpha$"):
            M.apply_text(self.axes, {**M.DEFAULT_OPTIONS, "title": text})
            self.fig.canvas.draw()
        self.assertEqual(self.axes.get_title(), r"$\alpha$")

    def test_a_profile_without_its_line_keeps_the_points(self):
        options = {**M.DEFAULT_OPTIONS, "lines": False}
        M.draw_profile(self.axes, [0, 1], [0.0, 1.0], options, log_scale=True)
        self.assertEqual(len(self.axes.get_lines()), 0)
        self.assertEqual(self.axes.get_yscale(), "log")

    def test_own_labels_replace_the_automatic_ones(self):
        self.draw(grid_steps())
        M.apply_text(self.axes, {**M.DEFAULT_OPTIONS, "title": "Mine"})
        self.assertEqual(self.axes.get_title(), "Mine")
        self.assertEqual(self.axes.get_xlabel(), "R")


class TestSettingsDialog(unittest.TestCase):
    def setUp(self):
        self.changes = []

    def dialog(self):
        return D.GraphSettingsDialog(None, dict(M.DEFAULT_OPTIONS), self.changes.append)

    def test_it_shows_the_options_it_was_given(self):
        shown = self.dialog().options()
        # The unit has its own control in the trajectory window.
        self.assertEqual({**shown, "unit": "kJ/mol"}, M.DEFAULT_OPTIONS)
        self.assertEqual(self.changes, [])

    def test_a_change_reaches_the_plot(self):
        dialog = self.dialog()
        dialog._widgets["levels"].setValue(8)
        dialog._changed()
        self.assertEqual(self.changes[-1]["levels"], 8)

    def test_reset_returns_the_defaults(self):
        dialog = self.dialog()
        dialog._widgets["fill"].setChecked(False)
        dialog.reset()
        self.assertIs(self.changes[-1]["fill"], True)


class TestTrajectoryWindow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.T = H.load_isolated("traj_analysis")
        self.T.__file__ = os.path.join(self.tmp.name, "traj_analysis.py")

    def window(self, steps):
        return self.T.TrajectoryResultDialog(None, steps)

    def test_a_two_dimensional_scan_opens_as_a_relative_map(self):
        window = self.window(grid_steps())
        self.assertTrue(window.show_map)
        self.assertTrue(window.show_relative)
        self.assertFalse(window.show_coord_x)

    def test_a_scan_over_three_coordinates_opens_as_a_plane(self):
        window = self.window(cube_steps())
        self.assertTrue(window.show_map)
        self.assertFalse(window.radio_coord.isEnabled())
        self.assertEqual(window._map_indices, [0, 3, 6, 9])
        window.on_step_changed(1)
        self.assertEqual(window._map_indices, [1, 4, 7, 10])

    def test_other_axes_and_values_can_be_chosen(self):
        window = self.window(cube_steps())
        window.on_graph_options_changed({"xlabel": "Bond"})
        selector = window.plane_selector
        selector.combo_pair.setCurrentIndex(1)
        selector.on_pair_changed()
        self.assertEqual(window.graph_options["xlabel"], "")
        self.assertEqual(window._map_indices, [0, 1, 2, 6, 7, 8])
        ((_label, combo),) = selector._held
        combo.setCurrentIndex(1)
        selector.on_held_changed()
        self.assertEqual(window._map_indices, [3, 4, 5, 9, 10, 11])
        self.assertEqual(window.slider.value(), 3)

    def test_values_no_point_has_yet_draw_no_map(self):
        window = self.window(cube_steps()[:5])
        window.plane_selector.combo_pair.setCurrentIndex(0)
        window.plane_selector.plane.held = {2: 1}
        window.steps = window.steps[:1]
        window.plot_data()
        self.assertEqual(window._map_indices, [])

    def test_the_csv_lists_every_coordinate(self):
        window = self.window(cube_steps())
        path = os.path.join(self.tmp.name, "scan.csv")
        self.T.QFileDialog.getSaveFileName = lambda *_args: (path, "")
        window.save_csv()
        with open(path, encoding="utf-8") as fh:
            rows = [line.strip().split(",") for line in fh]
        self.assertEqual(
            rows[0][:4], ["Step", "Coordinate", "Coordinate_2", "Coordinate_3"]
        )
        self.assertEqual(rows[2][:4], ["2", "1.3", "90.0", "101.0"])

    def test_a_one_dimensional_scan_opens_on_its_coordinate(self):
        steps = grid_steps(ys=(90.0,))
        for step in steps:
            del step["scan_coord2"]
        window = self.window(steps)
        self.assertFalse(window.show_map)
        self.assertTrue(window.show_coord_x)

    def test_repeated_coordinates_open_on_the_step_axis(self):
        steps = grid_steps()
        for step in steps:
            del step["scan_coord2"]
        window = self.window(steps)
        self.assertFalse(window.show_map)
        self.assertFalse(window.show_coord_x)

    def test_changed_settings_are_kept_but_not_the_labels(self):
        window = self.window(grid_steps())
        window.on_graph_options_changed({"colormap": "turbo", "title": "Mine"})
        self.assertEqual(window.graph_options["title"], "Mine")
        again = self.window(grid_steps())
        self.assertEqual(again.graph_options["colormap"], "turbo")
        self.assertEqual(again.graph_options["title"], "")

    def test_the_unit_is_kept(self):
        self.window(grid_steps()).on_unit_changed("eV")
        again = self.window(grid_steps())
        self.assertEqual(again.current_unit, "eV")
        self.assertAlmostEqual(again.display_energies[1], 0.01 * 27.211386246)

    def test_unselect_lasts_until_a_step_is_picked(self):
        window = self.window(grid_steps())
        self.assertIsNotNone(window._highlight_marker)
        window.clear_selection()
        window.plot_data()
        window.on_step_changed(0)
        self.assertIsNone(window._highlight_marker)
        window.on_step_selected(2)
        self.assertIsNotNone(window._highlight_marker)

    def test_playback_and_gif_frames_do_not_undo_unselect(self):
        window = self.window(grid_steps())
        for flag in ("is_playing", "_gif_saving"):
            window.clear_selection()
            setattr(window, flag, True)
            window.on_step_selected(2)
            self.assertIsNone(window._highlight_marker, flag)
            setattr(window, flag, False)

    def test_going_to_the_current_step_marks_it_again(self):
        window = self.window(grid_steps())
        window.clear_selection()
        window.go_to_first_frame()
        self.assertIsNotNone(window._highlight_marker)

    def test_windows_keep_each_others_changes(self):
        one, two = self.window(grid_steps()), self.window(grid_steps())
        one.on_graph_options_changed({"colormap": "turbo"})
        two.on_graph_options_changed({"font_size": 12})
        with open(two.settings_file, encoding="utf-8") as fh:
            saved = json.load(fh)["trajectory_graph"]
        self.assertEqual((saved["colormap"], saved["font_size"]), ("turbo", 12))

    def test_typed_labels_stay_with_their_coordinate(self):
        window = self.window(grid_steps())
        window.on_graph_options_changed({"xlabel": "Bond", "ylabel": "Angle"})
        window.on_graph_options_changed({"swap_axes": True})
        labels = [window.graph_options[k] for k in ("xlabel", "ylabel")]
        self.assertEqual(labels, ["Angle", "Bond"])

    def test_map_labels_are_not_put_on_the_profile(self):
        window = self.window(grid_steps())
        window.sender = lambda: None
        window.on_graph_options_changed({"title": "Mine", "ylabel": "Angle"})
        for to_map, ylabel in ((False, ""), (True, "Angle")):
            window.radio_map.setChecked(to_map)
            window.on_x_axis_mode_changed()
            self.assertEqual(window.graph_options["ylabel"], ylabel)
            self.assertEqual(window.graph_options["title"], "Mine")

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_the_lowest_point_is_marked_on_a_log_scale(self):
        window = self.window(grid_steps())
        window.show_map, window.use_log_scale = False, True
        window.plot_data()
        self.assertGreater(window._highlight_marker.get_ydata()[0], 0.0)


REAL_WINDOW = r"""
import gc, importlib, os, sys, tempfile, weakref
root, package = sys.argv[1:]
sys.path.insert(0, root)
sys.dont_write_bytecode = True
errors = []
sys.excepthook = lambda kind, value, trace: errors.append(repr(value))
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMainWindow
app = QApplication([])
T = importlib.import_module(package + ".traj_analysis")
folder = tempfile.TemporaryDirectory()
T.__file__ = os.path.join(folder.name, "traj_analysis.py")
steps = [
    {"energy": -1.0 + 0.1 * i + 0.01 * j - 0.001 * c, "scan_step_id": 3 * i + j,
     "scan_coord": 1.3 + 0.1 * i, "scan_coord2": 90.0 + 10 * j,
     "type": "opt_cycle", "atoms": ["H"], "coords": [[0.0, 0.0, 0.0]]}
    for i in range(3) for j in range(3) for c in range(2)
]
w = T.TrajectoryResultDialog(QMainWindow(), steps)
w.show()
QTest.qWait(30)
settings = w.graph_settings
w.show_graph_settings()

title = settings._widgets["title"]
title.setText("Mine")
QTest.keyClick(title, Qt.Key.Key_Return)
assert w.graph_options["title"] == "Mine", "Enter pressed Reset"
QTest.keyClick(w.spin_fps, Qt.Key.Key_Return)
assert w.is_playing, "Enter pressed Unselect"
w.toggle_play()

limits = w.canvas.axes.get_xlim(), w.canvas.axes.get_ylim()
w.radio_idx.click()
w.chk_log.setChecked(True)
w.radio_map.click()
w.radio_full.click()
assert (w.canvas.axes.get_xlim(), w.canvas.axes.get_ylim()) == limits, "map shrank"

w.toolbar.push_current()
w.canvas.axes.set_xlim(1.35, 1.45)
w.toolbar.push_current()
w.radio_idx.click()
limits = w.canvas.axes.get_xlim()
w.toolbar.home()
assert w.canvas.axes.get_xlim() == limits, "Home used the zoom of the map"

w.close()
assert not settings.isVisible(), "the settings outlived the window"
gone = weakref.ref(w)
del w, settings, title
gc.collect()
assert gone() is None, "a closed window is kept"

cube = [
    {"energy": -1.0 + 0.1 * i + 0.01 * j + 0.001 * k, "scan_step_id": 9 * i + 3 * j + k,
     "scan_coord": 1.3 + 0.1 * i, "scan_coord2": 90.0 + 10 * j, "scan_coord3": 98.0 + k,
     "type": "opt_cycle", "atoms": ["H"], "coords": [[0.0, 0.0, 0.0]]}
    for i in range(3) for j in range(3) for k in range(3)
]
w = T.TrajectoryResultDialog(QMainWindow(), cube)
w.show()
QTest.qWait(30)
selector = w.plane_selector
assert selector.isVisible(), "no choice of the plane"
selector.combo_pair.setCurrentIndex(2)
((_label, combo),) = selector._held
combo.setCurrentIndex(1)
assert w._map_indices == list(range(9, 18)), w._map_indices
assert w.slider.value() == 9, "the step shown is not on the map"
w.slider.setValue(26)
assert combo.currentIndex() == 2, "the map did not follow the step"
w.radio_idx.click()
assert not selector.isVisible(), "the plane is offered beside a profile"
w.close()
assert not errors, errors
"""


class TestRealWindow(unittest.TestCase):
    def test_the_window_under_real_qt(self):
        environment = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
        probe = "import PySide6.QtTest, PySide6.QtWidgets, matplotlib"
        if subprocess.run(
            [sys.executable, "-c", probe], env=environment, capture_output=True
        ).returncode:
            self.skipTest("PySide6 or matplotlib is not installed")
        root, package = os.path.split(os.path.abspath(H._PKG_DIR))
        done = subprocess.run(
            [sys.executable, "-c", REAL_WINDOW, root, package],
            env=environment,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            check=False,
        )
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
