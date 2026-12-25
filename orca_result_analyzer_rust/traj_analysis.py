"""Trajectory/scan dialog: energy profile plot, structure playback, MEP loading and export."""

import csv
import os
import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QRadioButton,
    QComboBox,
    QPushButton,
    QSpinBox,
    QFormLayout,
    QDialogButtonBox,
    QCheckBox,
    QFileDialog,
    QMessageBox,
    QApplication,
    QButtonGroup,
)
from PySide6.QtCore import Qt, QTimer
from .parser import OrcaParser
from .gif_export import Image, HAS_PIL, encode_frames_to_gif
from .graph_tooltip import place_tooltip, point_under_mouse
from .scan_map import (
    DEFAULT_OPTIONS,
    LOG_FLOOR,
    TEXT_OPTIONS,
    UNITS,
    ScanPlane,
    apply_text,
    coordinate_repeats,
    coordinate_text,
    draw_profile,
    draw_scan_map,
    is_two_dimensional,
    map_position,
    merged_options,
    scan_coordinates,
)
from .scan_map_dialog import GraphSettingsDialog, PlaneSelector
from .settings import load_section, save_section
from .utils import (
    get_default_export_path,
    normalize_atom_symbol,
    determine_bonds_without_dummies,
    notify,
)
import logging

try:
    from rdkit import Chem
    from rdkit.Geometry import Point3D
except ImportError:
    Chem = None
    Point3D = None


class MplCanvas(FigureCanvasQTAgg):
    """Matplotlib canvas embedding a single figure/axes for the energy profile plot."""

    def __init__(self, parent=None, width=5, height=4, dpi=100):  # pylint: disable=unused-argument
        # parent is unused: layout.addWidget() reparents the canvas once it is added.
        """Create the figure and single subplot backing this canvas."""
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)


class TrajectoryResultDialog(QDialog):
    """Trajectory/scan dialog: energy profile plot, structure playback and MEP/export controls."""

    show_map = False
    _map_indices = None
    _map_colorbar = None
    plane_selector = None  # only for a scan over more than two coordinates
    graph_options = DEFAULT_OPTIONS
    _unselected = False
    _other_labels = ("", "")  # axis labels typed for the view not shown

    # pylint: disable=attribute-defined-outside-init
    # Qt pattern: widget attributes are set in init_ui(), called from __init__.

    def __init__(
        self,
        gl_widget,
        steps,
        charge=0,
        title="Trajectory Analysis",
        base_dir=None,
        output_path=None,
        predicted_trj=None,
        context=None,
    ):
        super().__init__()
        self.setWindowTitle(title)
        self.resize(800, 600)
        self.base_dir = base_dir
        self.gl_widget = gl_widget
        self.context = context
        # Filter out steps with zero energy (incomplete cycles in running calculations)
        steps = [
            s for s in steps if s.get("energy") is not None and abs(s["energy"]) > 1e-9
        ]
        self.steps = steps  # Current steps to display
        self.charge = charge
        self.output_path = output_path
        self.predicted_trj = predicted_trj

        # Filtering setup
        self.all_steps = steps
        self.scan_points = self.compute_scan_points(steps)
        self.showing_scan_points = False

        # Default logic: prefer scan points if available
        if len(self.scan_points) < len(self.all_steps) and len(self.scan_points) > 0:
            self.steps = self.scan_points
            self.showing_scan_points = True
        # Detection for NEB / Path analysis
        is_neb = any(
            s.get("type", None) in ["neb_image", "neb_step"] for s in self.all_steps
        )
        is_irc = any(s.get("type") == "irc_point" for s in self.all_steps)

        self.show_relative = self.showing_scan_points or is_neb or is_irc

        # Default X-axis to Coordinate for NEB (always) or if scan coord values are present.
        # NEB path distance is always the meaningful x-axis even when dist=0.0 on the first image.
        has_coord_values = any(
            s.get("scan_coord", None) is not None or s.get("dist", None) is not None
            for s in self.all_steps
        )
        self.show_coord_x = is_neb or (
            has_coord_values and not coordinate_repeats(self.scan_points)
        )
        self.show_map = is_two_dimensional(self.scan_points)
        self.show_relative = self.show_relative or self.show_map
        self.settings_file = os.path.join(os.path.dirname(__file__), "settings.json")
        self.graph_options = merged_options(
            load_section(self.settings_file, "trajectory_graph")
        )
        self.use_log_scale = False
        self.is_playing = False
        self.timer = QTimer()
        self.timer.timeout.connect(self.next_frame)
        # pylint: disable-next=no-member
        self._periodic_table = Chem.GetPeriodicTable() if Chem else None

        self.current_unit = self.graph_options["unit"]
        self.global_min_e = (
            min([s["energy"] for s in self.all_steps]) if self.all_steps else 0
        )

        self.recalc_energies()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 15, 15, 15)
        # 1. Matplotlib Canvas
        self.canvas = MplCanvas(self, width=5, height=4, dpi=100)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        # Connect events
        self.canvas.mpl_connect("pick_event", self.on_pick)
        self.canvas.mpl_connect("motion_notify_event", self.on_hover)
        self.canvas.mpl_connect("figure_leave_event", self.hide_tooltip)
        self.canvas.mpl_connect("scroll_event", self.on_scroll)

        self._add_tooltip()

        self.init_ui()
        self.plot_data()
        # Load initial structure into the 3D view (slider starts at 0 and never
        # emits valueChanged, so on_step_changed would not fire otherwise).
        QTimer.singleShot(0, lambda: self.on_step_changed(self.slider.value()))

        # Schedule auto-load check after dialog init
        QTimer.singleShot(10, self.run_auto_load)

    def run_auto_load(self):
        """Attempts to auto-load TRJ if structure is missing."""
        if getattr(self, "_is_closing", False):
            return
        # Strict check: Only auto-load if it looks like an NEB calculation (Path Summary)
        # parser.py tags NEB path summary items with type='neb_image'
        if not self.steps:
            return

        is_neb = self.steps[0].get("type", None) == "neb_image"

        if not self.steps[0].get("atoms", None) and is_neb:
            loaded = False

            # 1. Try Specific Candidates (Parsed or Output-based)
            candidates = []
            if self.base_dir:
                if self.predicted_trj:
                    candidates.append(os.path.join(self.base_dir, self.predicted_trj))
                if self.output_path:
                    # Standard naming: [Basename]_MEP_trj.xyz
                    base = os.path.splitext(os.path.basename(self.output_path))[0]
                    cand = os.path.join(self.base_dir, base + "_MEP_trj.xyz")
                    if cand not in candidates:
                        candidates.append(cand)

            for path in candidates:
                if os.path.exists(path):
                    try:
                        self.load_external_trj(path, silent=True)
                        loaded = True
                        break
                    # Qt slot: a slot must never crash the app (CONTRIBUTING.md 4B)
                    except Exception as e:  # pylint: disable=broad-exception-caught
                        logging.warning(
                            "Trajectory: could not auto-load candidate trajectory file %s: %s",
                            path,
                            e,
                        )

            if not loaded and self.base_dir:
                # 2. Heuristic: look for unique *_MEP_trj.xyz in base_dir
                try:
                    f_cands = [
                        f
                        for f in os.listdir(self.base_dir)
                        if f.endswith("_MEP_trj.xyz")
                    ]
                    if len(f_cands) == 1:
                        full_path = os.path.join(self.base_dir, f_cands[0])
                        self.load_external_trj(full_path, silent=True)
                        loaded = True
                except (OSError, IndexError) as e:
                    logging.warning(
                        "Trajectory: could not scan %s for a unique _MEP_trj.xyz file: %s",
                        self.base_dir,
                        e,
                    )

            if not loaded:
                # 3. Last resort: prompt user
                QTimer.singleShot(200, self.load_mep_trj)

    def init_ui(self):
        """Build the step slider, view/energy/axis toggles and playback/export buttons."""
        # 2. Controls
        ctrl_layout = QHBoxLayout()

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, len(self.steps) - 1)
        self.slider.valueChanged.connect(self.on_step_selected)
        ctrl_layout.addWidget(QLabel("Step:"))
        ctrl_layout.addWidget(self.slider)

        self.lbl_info = QLabel(f"Step 1/{len(self.steps)}")
        ctrl_layout.addWidget(self.lbl_info)

        self.layout().addLayout(ctrl_layout)

        # Toggle Layout (Combined)
        toggle_layout = QHBoxLayout()

        # 1. View Group
        self.view_grp = QButtonGroup(self)
        self.radio_scan = QRadioButton("Scan Points")
        self.radio_full = QRadioButton("All Trajectory")
        self.view_grp.addButton(self.radio_scan)
        self.view_grp.addButton(self.radio_full)

        if self.showing_scan_points:
            self.radio_scan.setChecked(True)
        else:
            self.radio_full.setChecked(True)

        self.radio_full.toggled.connect(self.on_traj_mode_changed)
        self.radio_scan.toggled.connect(self.on_traj_mode_changed)

        # Only enable if distinction exists
        if len(self.scan_points) == len(self.all_steps):
            self.radio_full.setEnabled(False)
            self.radio_scan.setEnabled(False)

        # 2. Energy Group
        self.energy_grp = QButtonGroup(self)
        self.radio_abs = QRadioButton("Absolute")
        self.radio_rel = QRadioButton("Relative")
        self.energy_grp.addButton(self.radio_abs)
        self.energy_grp.addButton(self.radio_rel)

        self.radio_abs.setChecked(not self.show_relative)
        self.radio_rel.setChecked(self.show_relative)
        self.radio_rel.toggled.connect(self.on_toggle_mode)

        self.chk_log = QCheckBox("Log Scale")
        self.chk_log.toggled.connect(self.on_log_changed)
        self.chk_log.setChecked(self.use_log_scale)

        self.combo_unit = QComboBox()
        self.combo_unit.addItems(list(UNITS))
        self.combo_unit.setCurrentText(self.current_unit)
        self.combo_unit.currentTextChanged.connect(self.on_unit_changed)

        # Add to layout
        toggle_layout.addWidget(QLabel("View:"))
        toggle_layout.addWidget(self.radio_full)
        toggle_layout.addWidget(self.radio_scan)

        self.x_axis_grp = QButtonGroup(self)
        self.radio_idx = QRadioButton("Step")
        self.radio_coord = QRadioButton("Coordinate")
        self.x_axis_grp.addButton(self.radio_idx)
        self.x_axis_grp.addButton(self.radio_coord)
        self.radio_map = QRadioButton("2D Map")
        self.radio_map.setToolTip("Energy over both coordinates of a 2D scan")
        self.radio_map.setEnabled(self.show_map)
        self.x_axis_grp.addButton(self.radio_map)

        self.radio_coord.setEnabled(self.show_coord_x)
        if self.show_map:
            self.radio_map.setChecked(True)
        elif self.show_coord_x:
            self.radio_coord.setChecked(True)
        else:
            self.radio_idx.setChecked(True)

        if self.show_map and ScanPlane(self.scan_points).count > 2:
            self.plane_selector = PlaneSelector(
                self.scan_points, self.on_map_plane_changed
            )
            self.layout().addWidget(self.plane_selector)

        self.radio_idx.toggled.connect(self.on_x_axis_mode_changed)
        self.radio_coord.toggled.connect(self.on_x_axis_mode_changed)
        self.radio_map.toggled.connect(self.on_x_axis_mode_changed)

        toggle_layout.addStretch()
        self.btn_unselect = QPushButton("Unselect")
        self.btn_unselect.setToolTip(
            "Hide the mark of the current step, for saving the graph without it"
        )
        self.btn_unselect.clicked.connect(self.clear_selection)
        toggle_layout.addWidget(self.btn_unselect)

        self.btn_graph_settings = QPushButton("Graph Settings...")
        self.btn_graph_settings.clicked.connect(self.show_graph_settings)
        toggle_layout.addWidget(self.btn_graph_settings)
        for button in (self.btn_unselect, self.btn_graph_settings):
            button.setAutoDefault(False)  # Enter in the FPS box would press it
        self.layout().addLayout(toggle_layout)

        # Disable Log Scale by default (if not relative)
        self.chk_log.setEnabled(self.radio_rel.isChecked() and not self.show_map)

        controls = [
            ("Energy:", (self.radio_abs, self.radio_rel, self.chk_log)),
            ("Unit:", (self.combo_unit,)),
        ]
        controls.append(("X axis:", (self.radio_idx, self.radio_coord, self.radio_map)))
        self.graph_settings = GraphSettingsDialog(
            self,
            self.graph_options,
            self.on_graph_options_changed,
            controls,
        )
        self.graph_settings.show_map_options(self.show_map)

        # 3. Buttons (Playback & Export)
        btn_layout = QHBoxLayout()

        self.btn_play = QPushButton("Play")
        self.btn_play.clicked.connect(self.toggle_play)
        # Disable if no structure (NEB Summary)
        if self.steps and not self.steps[0].get("atoms", None):
            self.btn_play.setEnabled(False)
        btn_layout.addWidget(self.btn_play)

        self.btn_first = QPushButton("|<")
        self.btn_first.setFixedWidth(30)
        self.btn_first.setToolTip("Go to first step")
        self.btn_first.clicked.connect(self.go_to_first_frame)
        btn_layout.addWidget(self.btn_first)

        self.btn_prev = QPushButton("<")
        self.btn_prev.setFixedWidth(30)
        self.btn_prev.clicked.connect(self.prev_frame)
        btn_layout.addWidget(self.btn_prev)

        self.btn_next = QPushButton(">")
        self.btn_next.setFixedWidth(30)
        self.btn_next.clicked.connect(self.next_frame)
        btn_layout.addWidget(self.btn_next)

        self.btn_last = QPushButton(">|")
        self.btn_last.setFixedWidth(30)
        self.btn_last.setToolTip("Go to last step")
        self.btn_last.clicked.connect(self.go_to_last_frame)
        btn_layout.addWidget(self.btn_last)

        btn_layout.addWidget(QLabel(" | FPS:"))
        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(1, 60)
        self.spin_fps.setValue(10)
        self.spin_fps.valueChanged.connect(self.on_fps_changed)
        btn_layout.addWidget(self.spin_fps)

        self.chk_loop = QCheckBox("Loop")
        self.chk_loop.setChecked(True)
        btn_layout.addWidget(self.chk_loop)

        btn_layout.addStretch()

        btn_save_graph = QPushButton("Save Graph")
        btn_save_graph.clicked.connect(self.save_graph)
        btn_layout.addWidget(btn_save_graph)

        btn_save_csv = QPushButton("Save CSV")
        btn_save_csv.clicked.connect(self.save_csv)
        btn_layout.addWidget(btn_save_csv)

        self.btn_save_gif = QPushButton("Save GIF")
        self.btn_save_gif.clicked.connect(self.save_gif)
        self.btn_save_gif.setEnabled(HAS_PIL)
        # Disable if no structure (NEB Summary)
        if self.steps and not self.steps[0].get("atoms", None):
            self.btn_save_gif.setEnabled(False)
        btn_layout.addWidget(self.btn_save_gif)

        # Load MEP TRJ Button (Only for NEB)
        is_neb = False
        if self.steps:
            ft = self.steps[0].get("type", None)
            if ft in ["neb_image", "neb_step"]:
                is_neb = True

        if is_neb:
            btn_load_trj = QPushButton("Load MEP TRJ")
            btn_load_trj.clicked.connect(self.load_mep_trj)
            btn_layout.addWidget(btn_load_trj)

        # Auto-launch MEP TRJ loader logic
        # If we have data but no structure (e.g. NEB Summary), try to find the file ourselves
        # This block is now handled in __init__ after init_ui and plot_data

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        btn_layout.addWidget(btn_close)

        self.layout().addLayout(btn_layout)

    def recalc_energies(self):
        """Recompute the raw and display energies (and their baseline) for the current step list."""
        # Extract energies
        self.energies = [s["energy"] for s in self.steps]
        # Absolute and Relative energies in current unit
        # Use context-aware baseline: minimum of currently displayed steps
        # This ensures perfect zero alignment in Scan Points view
        self.min_e = min(self.energies) if self.energies else 0

        self.display_energies = []
        self.update_display_values()

    def compute_scan_points(self, steps):
        """Filter steps to find key scan points (converged geometries)."""
        groups = {}
        has_scan_ids = False

        for s in steps:
            sid = s.get("scan_step_id", None)
            if sid is not None:
                has_scan_ids = True
                if sid not in groups:
                    groups[sid] = []
                groups[sid].append(s)

        if not has_scan_ids:
            return steps

        final_points = []
        sorted_ids = sorted(groups.keys())
        for sid in sorted_ids:
            g_steps = groups[sid]
            # Prefer opt_final (FINAL ENERGY EVALUATION) if present, else last opt_cycle
            opt_final = [x for x in g_steps if x.get("type") == "opt_final"]
            if opt_final:
                final_points.append(opt_final[-1])
            else:
                opt_cycles = [x for x in g_steps if x.get("type") == "opt_cycle"]
                if opt_cycles:
                    final_points.append(opt_cycles[-1])
                else:
                    final_points.append(g_steps[-1])

        return final_points

    def on_traj_mode_changed(self):
        """Switch between showing all trajectory steps and only the converged scan points."""
        # Only trigger on the newly checked button
        if not self.sender().isChecked():
            return

        self.showing_scan_points = self.radio_scan.isChecked()

        if self.is_playing:
            self.toggle_play()

        if self.showing_scan_points:
            self.steps = self.scan_points
            self.show_relative = True
        else:
            self.steps = self.all_steps
            # NEB stays relative; plain optimization goes absolute
            is_neb = any(
                s.get("type", None) in ["neb_image", "neb_step"] for s in self.steps
            )
            self.show_relative = is_neb

        # Update energy radio silently (no signal -> no double plot)
        self.radio_rel.blockSignals(True)
        self.radio_abs.blockSignals(True)
        self.radio_rel.setChecked(self.show_relative)
        self.radio_abs.setChecked(not self.show_relative)
        self.radio_rel.blockSignals(False)
        self.radio_abs.blockSignals(False)
        # Update log scale enable state
        self.chk_log.setEnabled(self.show_relative and not self.show_map)
        if not self.show_relative:
            self.chk_log.blockSignals(True)  # the energies are not updated yet
            self.chk_log.setChecked(False)
            self.chk_log.blockSignals(False)
            self.use_log_scale = False

        self.recalc_energies()
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(self.steps) - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.plot_data()
        self.on_step_changed(0)

    def on_toggle_mode(self):
        """Switch the plotted energy between absolute and relative-to-minimum."""
        self.show_relative = self.radio_rel.isChecked()

        # Disable Log Scale for Absolute Mode (usually negative energies)
        if not self.show_relative:
            self.chk_log.setChecked(False)
            self.chk_log.setEnabled(False)
            self.use_log_scale = False
        else:
            self.chk_log.setEnabled(not self.show_map)
            self.use_log_scale = self.chk_log.isChecked()

        self.update_display_values()
        self.plot_data()
        self.on_step_changed(self.slider.value())

    def show_graph_settings(self):
        """Bring up the graph settings, which apply as they are changed."""
        self.graph_settings.show()
        self.graph_settings.raise_()

    def on_graph_options_changed(self, options):
        """Apply edited graph options to the plot and keep them for the next file."""
        old, options = self.graph_options, {**self.graph_options, **options}
        changed = {k: v for k, v in options.items() if v != old[k]}
        if "swap_axes" in changed:  # typed labels stay with their coordinate
            options.update(xlabel=options["ylabel"], ylabel=options["xlabel"])
            self.graph_settings.set_options(options)
        self.graph_options = options
        self._save_graph_options(changed)
        self.plot_data()

    def _save_graph_options(self, changed):
        """Store the changed options, except the labels written for this file."""
        changed = {k: v for k, v in changed.items() if k not in TEXT_OPTIONS}
        if changed:  # merged, since another window may have saved others
            saved = load_section(self.settings_file, "trajectory_graph")
            save_section(self.settings_file, "trajectory_graph", {**saved, **changed})

    def on_log_changed(self):
        """Toggle log-scale plotting of the energy axis and redraw."""
        self.use_log_scale = self.chk_log.isChecked()
        self.plot_data()

    def on_x_axis_mode_changed(self):
        """Switch the plotted X axis between step index and scan coordinate/path distance."""
        # Trigger fires for both the newly-checked and newly-unchecked button;
        # only act on the newly-checked one.
        sender = self.sender()
        if sender and not sender.isChecked():
            return

        self.show_coord_x = self.radio_coord.isChecked()
        if self.show_map != self.radio_map.isChecked():
            self.show_map = self.radio_map.isChecked()
            shown = (self.graph_options["xlabel"], self.graph_options["ylabel"])
            xlabel, ylabel = self._other_labels
            self._other_labels = shown
            self.graph_options = {
                **self.graph_options,
                "xlabel": xlabel,
                "ylabel": ylabel,
            }
            self.graph_settings.set_options(self.graph_options)
        self.graph_settings.show_map_options(self.show_map)
        if self.plane_selector is not None:
            self.plane_selector.setVisible(self.show_map)
        self.chk_log.setEnabled(self.show_relative and not self.show_map)
        # plot_data handles relim / autoscale / draw / highlight_point internally.
        # on_step_changed is still needed to refresh the info label text.
        self.plot_data()
        self.on_step_changed(self.slider.value())

    def _plane(self):
        """The plane of a scan over more than two coordinates, or None."""
        return self.plane_selector.plane if self.plane_selector is not None else None

    def on_map_plane_changed(self, other_coordinates):
        """Draw the chosen plane and go to its first point if the current is not on it."""
        if other_coordinates:  # typed labels name the coordinates shown before
            self.graph_options = {**self.graph_options, "xlabel": "", "ylabel": ""}
            self.graph_settings.set_options(self.graph_options)
        self.plot_data()
        idx = self.slider.value()
        if self._map_indices and not (
            idx < len(self.steps) and self._plane().contains(self.steps[idx])
        ):
            self._select_step(self._map_indices[0])

    def on_unit_changed(self, unit):
        """Switch the displayed energy unit and refresh the plot and step label."""
        self.current_unit = unit
        self.graph_options = {**self.graph_options, "unit": unit}
        self._save_graph_options({"unit": unit})
        self.update_display_values()
        self.plot_data()
        self.on_step_changed(self.slider.value())

    def update_display_values(self):
        """Recompute the display-unit energies from the raw Hartree values and current unit/mode."""
        factor = 1.0  # default Eh
        # High precision factors (CODATA 2018 / ORCA consistency)
        if self.current_unit == "kJ/mol":
            factor = 2625.4996395
        elif self.current_unit == "kcal/mol":
            factor = 627.50947406
        elif self.current_unit == "eV":
            factor = 27.211386246

        if self.show_relative:
            self.display_energies = [(e - self.min_e) * factor for e in self.energies]
        else:
            self.display_energies = [e * factor for e in self.energies]

    def plot_data(self):
        """Redraw the whole energy-profile plot from the current steps, axis mode and unit."""
        if self._map_colorbar is not None:
            self._map_colorbar.remove()
            self._map_colorbar = None
        self._map_indices = None
        self.canvas.axes.clear()
        self.toolbar.update()  # its zoom history belongs to the previous axes
        self._highlight_marker = None
        self._highlight_line = None

        if not self.steps or not self.display_energies:
            self.scatter = None
            self.canvas.axes.text(
                0.5,
                0.5,
                "No optimization/scan data found",
                ha="center",
                va="center",
                transform=self.canvas.axes.transAxes,
            )
            self.canvas.axes.set_xlabel("Step")
            self.canvas.axes.set_ylabel("Energy")
            self.canvas.axes.set_title("Energy Profile")
            self.canvas.draw_idle()
            return

        if self.show_relative:
            ylabel = f"Relative Energy ({self.current_unit})"
        else:
            ylabel = f"Absolute Energy ({self.current_unit})"

        plane = self._plane()
        if self.show_map and plane and not any(map(plane.contains, self.steps)):
            self.scatter, self._map_indices = None, []
            self.canvas.axes.text(
                0.5,
                0.5,
                "No points at these values",
                ha="center",
                va="center",
                transform=self.canvas.axes.transAxes,
            )
            self._finish_plot()
            return
        if self.show_map and (plane or is_two_dimensional(self.steps)):
            self.scatter, self._map_indices, self._map_colorbar = draw_scan_map(
                self.canvas.fig,
                self.canvas.axes,
                self.steps,
                self.display_energies,
                ylabel,
                self.graph_options,
                plane,
            )
            self._finish_plot()
            return

        if self.show_coord_x:
            x = self._coordinates()
            xlabel = "Scan Coordinate"
            if x is None:
                x, xlabel = list(range(len(self.steps))), "Step"
            elif self.steps and self.steps[0].get("type", None) in [
                "neb_image",
                "neb_step",
            ]:
                xlabel = "Path Distance (Angstrom)"
        else:
            x = list(range(len(self.steps)))
            xlabel = "Step"

        y = self.display_energies

        # Plain lists: some matplotlib versions misread other sequences here.
        self.scatter = draw_profile(
            self.canvas.axes, list(x), list(y), self.graph_options, self.use_log_scale
        )

        self.canvas.axes.set_xlabel(xlabel)
        self.canvas.axes.set_ylabel(ylabel)
        self.canvas.axes.set_title("Energy Profile")

        # Only apply ticklabel_format for non-log scale (it only works with ScalarFormatter)
        if not self.use_log_scale:
            self.canvas.axes.ticklabel_format(useOffset=False, style="plain")

        self._finish_plot()

    def _coordinates(self):
        """Scan value or NEB distance of each step shown, or None.

        None when a step has neither, as the images of a NEB-TS: numbers of
        steps do not belong on the same axis as distances.
        """
        values = [
            s.get("dist") if s.get("scan_coord") is None else s["scan_coord"]
            for s in self.steps
        ]
        return None if None in values else values

    def _finish_plot(self):
        """Put the tooltip and the marker of the current step on the redrawn plot."""
        apply_text(self.canvas.axes, self.graph_options)
        self._add_tooltip()

        self.highlight_point(self.slider.value())
        self.canvas.fig.tight_layout()
        self.canvas.draw()

    def highlight_point(self, idx):
        """Draw the red marker and vertical guide line at the given step's position on the plot."""
        # Remove old markers
        if getattr(self, "_highlight_marker", None) is not None:
            try:
                self._highlight_marker.remove()
            except (AttributeError, ValueError, NotImplementedError) as e:
                logging.debug(
                    "Trajectory: could not remove the old highlight marker: %s", e
                )
        if getattr(self, "_highlight_line", None) is not None:
            try:
                self._highlight_line.remove()
            except (AttributeError, ValueError, NotImplementedError) as e:
                logging.debug(
                    "Trajectory: could not remove the old highlight line: %s", e
                )

        if self._unselected:
            return
        if not self.display_energies or idx < 0 or idx >= len(self.display_energies):
            return
        if not self.steps or idx >= len(self.steps):
            return

        if self._map_indices is not None:
            position = map_position(
                self.steps[idx], self.graph_options["swap_axes"], self._plane()
            )
            if position is not None:
                (self._highlight_marker,) = self.canvas.axes.plot(
                    *position,
                    "o",
                    markersize=14,
                    markerfacecolor="none",
                    markeredgecolor="red",
                    markeredgewidth=3,
                    clip_on=False,
                    zorder=10,
                )
            self.canvas.draw_idle()
            return

        y = self.display_energies[idx]
        if self.use_log_scale:
            y = max(y, LOG_FLOOR)

        coordinates = self._coordinates() if self.show_coord_x else None
        x_val = idx if coordinates is None else coordinates[idx]

        # Red circle
        (self._highlight_marker,) = self.canvas.axes.plot(
            x_val,
            y,
            "ro",
            markersize=12,
            markeredgecolor="black",
            markeredgewidth=2,
            zorder=10,
        )
        # Vertical Line
        self._highlight_line = self.canvas.axes.axvline(
            x=x_val, color="gray", linestyle="--", alpha=0.6
        )

        self.canvas.draw_idle()

    def on_step_selected(self, idx):
        """Mark and show a step the user picked, also after Unselect."""
        if not self.is_playing and not getattr(self, "_gif_saving", False):
            self._unselected = False
        self.on_step_changed(idx)

    def _select_step(self, idx):
        """Pick a step, also when the slider is already there and emits nothing."""
        self._unselected = False
        if idx == self.slider.value():
            self.on_step_changed(idx)
        self.slider.setValue(idx)

    def on_step_changed(self, idx):
        """Update the highlight, info label and 3D structure for a newly selected step index."""
        if getattr(self, "_is_closing", False):
            return
        # Bounds check to prevent IndexError during mode transitions
        if idx < 0 or idx >= len(self.steps) or idx >= len(self.display_energies):
            return

        step = self.steps[idx]
        selector = self.plane_selector
        if selector is not None and selector.follow(step) and self.show_map:
            self.plot_data()
        self.highlight_point(idx)
        val = self.display_energies[idx]
        abs_h = step["energy"]

        coord_info = coordinate_text(step, separator=", ")
        if coord_info:
            coord_info = f" | {coord_info}"
        if step.get("irc_ts"):
            coord_info += " | TS"

        if self.show_relative:
            self.lbl_info.setText(
                f"Step {idx + 1}/{len(self.steps)}{coord_info} | {val:.8f} {self.current_unit} (Abs: {abs_h:.10f} Eh)"
            )
        else:
            self.lbl_info.setText(
                f"Step {idx + 1}/{len(self.steps)}{coord_info} | {val:.8f} {self.current_unit}"
            )

        # NEB Safety: If no atoms (PATH SUMMARY), skip structure update
        if not step.get("atoms", None):
            return

        self.update_structure(step["atoms"], step["coords"])

    def update_structure(self, atoms, coords):
        """Build an RDKit molecule from a step's atoms/coordinates and push it to the 3D view."""
        if not atoms:
            return
        # RDKit build
        if not Chem:
            return
        mol = Chem.RWMol()  # pylint: disable=no-member
        conf = Chem.Conformer()  # pylint: disable=no-member
        try:
            for i, sym in enumerate(atoms):
                rdkit_sym = normalize_atom_symbol(sym)
                mol.AddAtom(Chem.Atom(rdkit_sym))
                conf.SetAtomPosition(
                    i, Point3D(coords[i][0], coords[i][1], coords[i][2])
                )
        except (RuntimeError, AttributeError, IndexError, TypeError, ValueError):
            return

        mol.AddConformer(conf)

        # Determine bonds — skip dummy atoms to avoid RDKit crashes.
        # Skip DetermineBondOrders during animation playback to avoid per-frame
        # latency; connectivity is sufficient while playing.
        determine_bonds_without_dummies(
            mol, charge=self.charge, bond_orders=not self.is_playing
        )

        final_mol = mol.GetMol()

        # Update current molecule in Main Window context (V3 manager architecture)
        if hasattr(self.gl_widget, "current_mol"):
            self.gl_widget.current_mol = final_mol

        if self.context:
            self.context.draw_molecule_3d(final_mol)
        elif hasattr(self.gl_widget, "view_3d_manager"):
            self.gl_widget.view_3d_manager.draw_molecule_3d(final_mol)
        elif hasattr(self.gl_widget, "draw_molecule_3d"):
            self.gl_widget.draw_molecule_3d(final_mol)

    def on_scroll(self, event):
        """Step the slider one frame per mouse-wheel notch over the plot."""
        if event.button == "up":
            self.slider.setValue(max(self.slider.value() - 1, 0))
        elif event.button == "down":
            self.slider.setValue(min(self.slider.value() + 1, len(self.steps) - 1))

    def load_mep_trj(self):
        """Prompt for an MEP trajectory XYZ file and load it to replace the current steps."""
        if getattr(self, "_is_closing", False):
            return
        start_path = self.base_dir if self.base_dir else ""

        # Try to suggest a filename if available
        if self.base_dir:
            if self.predicted_trj:
                start_path = os.path.join(self.base_dir, self.predicted_trj)
            elif self.output_path:
                base = os.path.splitext(os.path.basename(self.output_path))[0]
                start_path = os.path.join(self.base_dir, base + "_MEP_trj.xyz")

        path, _ = QFileDialog.getOpenFileName(
            self, "Open MEP Trajectory", start_path, "XYZ Files (*.xyz);;All Files (*)"
        )
        if not path:
            return
        self.load_external_trj(path)

    def load_external_trj(self, path, silent=False):
        """Parse an external XYZ trajectory file and replace the dialog's steps with it."""
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            parser = OrcaParser()
            steps = parser.parse_xyz_content(content)
            if not steps:
                if not silent:
                    QMessageBox.warning(
                        self, "Error", "No valid steps found in XYZ file."
                    )
                return

            # Filter out steps with zero energy (incomplete cycles in running calculations)
            steps = [
                s
                for s in steps
                if s.get("energy") is not None and abs(s["energy"]) > 1e-9
            ]
            if not steps:
                # Frames without an energy in their comment line are dropped
                # above; with none left the dialog used to empty itself
                # without a word.
                if not silent:
                    QMessageBox.warning(
                        self,
                        "Error",
                        "The XYZ file has no frames with an energy in their "
                        "comment line.",
                    )
                return

            # Merge dist from existing steps into new steps if lengths match
            # (Preserves Path Summary distances even if XYZ lacks them)
            if len(steps) == len(self.steps):
                for i, s in enumerate(steps):
                    if s.get("dist", None) is None:
                        d = self.steps[i].get("dist", None)
                        s["dist"] = d
                        s["scan_coord"] = d

            self.steps = steps
            # Keep all_steps and scan_points consistent with the new data
            self.all_steps = steps
            self.scan_points = self.compute_scan_points(steps)

            # Update View toggles
            has_distinction = len(self.scan_points) < len(self.all_steps)
            self.radio_full.setEnabled(has_distinction)
            self.radio_scan.setEnabled(has_distinction)
            if not has_distinction:
                self.radio_full.blockSignals(True)
                self.radio_scan.blockSignals(True)
                self.radio_full.setChecked(True)
                self.radio_full.blockSignals(False)
                self.radio_scan.blockSignals(False)
                self.showing_scan_points = False
                self.steps = self.all_steps

            # Recalculate global minimum
            self.global_min_e = min(s["energy"] for s in steps) if steps else 0

            self.slider.blockSignals(True)
            self.slider.setMaximum(len(self.steps) - 1)
            self.slider.setValue(0)
            self.slider.blockSignals(False)

            # Re-enable buttons if we now have structure
            if self.steps and self.steps[0].get("atoms", None):
                self.btn_play.setEnabled(True)
                self.btn_save_gif.setEnabled(HAS_PIL)

            # Re-detect coordinate availability for external data.
            # NEB is always coord-based even when XYZ frames lack a dist label in comments.
            is_neb_trj = any(
                s.get("type", None) in ["neb_image", "neb_step"] for s in self.steps
            )
            has_coords = any(
                s.get("scan_coord", None) is not None or s.get("dist", None) is not None
                for s in self.steps
            )
            self.show_coord_x = is_neb_trj or has_coords
            self.show_map = False
            self.radio_map.setEnabled(False)
            if self.plane_selector is not None:
                self.plane_selector.setVisible(False)
                self.plane_selector = None
            self.graph_settings.show_map_options(False)

            # Update X-axis radio buttons
            self.radio_coord.blockSignals(True)
            self.radio_idx.blockSignals(True)
            self.radio_coord.setChecked(self.show_coord_x)
            self.radio_idx.setChecked(not self.show_coord_x)
            self.radio_coord.setEnabled(self.show_coord_x)
            self.radio_coord.blockSignals(False)
            self.radio_idx.blockSignals(False)

            self.recalc_energies()
            self.plot_data()
            self.on_step_changed(0)

            # Request UI update on Main Window (Minimize 2D, Reset Camera)
            mw = self.gl_widget

            # Treat ORCA molecules as XYZ-derived (fixed geometry)
            mw.is_xyz_derived = True

            # Enter 3D mode which enables export/analysis buttons and hides 2D panel
            if hasattr(mw, "ui_manager"):
                if hasattr(mw.ui_manager, "enter_3d_viewer_mode"):
                    try:
                        mw.ui_manager.enter_3d_viewer_mode()
                    except (AttributeError, RuntimeError) as e:
                        logging.warning(
                            "Trajectory: could not switch the main window into 3D viewer mode: %s",
                            e,
                        )
                elif hasattr(mw.ui_manager, "_enter_3d_viewer_ui_mode"):
                    try:
                        mw.ui_manager._enter_3d_viewer_ui_mode()
                    except (AttributeError, RuntimeError) as e:
                        logging.warning(
                            "Trajectory: could not switch the main window into 3D viewer mode: %s",
                            e,
                        )
                else:
                    try:
                        self.context.set_3d_features_enabled(True)
                        if hasattr(mw.ui_manager, "minimize_2d_panel"):
                            mw.ui_manager.minimize_2d_panel()
                    # Qt slot: a slot must never crash the app (CONTRIBUTING.md 4B)
                    except Exception as e:  # pylint: disable=broad-exception-caught
                        logging.warning(
                            "Trajectory: could not enable 3D features / minimize the 2D panel: %s",
                            e,
                        )
            elif hasattr(mw, "init_manager") and hasattr(mw.init_manager, "splitter"):
                # Fallback for manual splitter manipulation if ui_manager is missing
                try:
                    total = mw.init_manager.splitter.width()
                    mw.init_manager.splitter.setSizes([0, total])
                except IndexError as e:
                    logging.warning(
                        "Trajectory: could not resize the main-window splitter for 3D mode: %s",
                        e,
                    )

            # Reset Camera
            if self.context:
                try:
                    self.context.reset_3d_camera()
                except (AttributeError, RuntimeError) as e:
                    logging.warning(
                        "Trajectory: could not reset the 3D camera via the host context: %s",
                        e,
                    )
            elif hasattr(mw, "plotter") and mw.plotter:
                try:
                    mw.plotter.reset_camera()
                except (RuntimeError, AttributeError, KeyError, ValueError) as e:
                    logging.warning("Trajectory: could not reset the 3D camera: %s", e)

            # Only show message if manual load (optional, or just show it)
            # QMessageBox.information(self, "Loaded", f"Loaded {len(steps)} frames from TRJ.")
        # Qt slot: a slot must never crash the app (CONTRIBUTING.md 4B)
        except Exception as e:  # pylint: disable=broad-exception-caught
            if not silent:
                QMessageBox.critical(self, "Error", f"Failed to load TRJ:\n{e}")

    def on_pick(self, event):
        """Jump the slider to the plot point clicked by the user."""
        # Disable pick if current steps have no atoms (NEB Summary)
        if self.steps and not self.steps[0].get("atoms", None):
            return

        # Only allow left-click
        mouseevent = getattr(event, "mouseevent", None)
        if mouseevent is None or mouseevent.button != 1:
            return

        if event.artist and hasattr(event, "ind"):
            idx = event.ind[0]  # Index of point
            if self._map_indices is not None:
                idx = self._map_indices[idx]
            self._select_step(idx)

    def _add_tooltip(self):
        """Put a new, hidden tooltip on the axes, which lose theirs when cleared."""
        self.canvas.axes.set_zorder(1)  # above the color bar of the map
        self.annot = self.canvas.axes.annotate(
            "",
            xy=(0, 0),
            xytext=(0, 0),
            textcoords="offset points",
            bbox=dict(boxstyle="round", fc="w", alpha=0.9),
            arrowprops=dict(arrowstyle="->"),
            zorder=1000,
        )
        self.annot.set_visible(False)

    def hide_tooltip(self, _event=None):
        """Hide the tooltip once the mouse is no longer on a point."""
        if self.annot.get_visible():
            self.annot.set_visible(False)
            self.canvas.draw_idle()

    def on_hover(self, event):
        """Show the tooltip of the point under the mouse, or hide it."""
        if not self.scatter:
            return
        point = idx = point_under_mouse(self.canvas.axes, self.scatter, event)
        if point is not None and self._map_indices is not None:
            idx = self._map_indices[point]
        if idx is None or not 0 <= idx < min(
            len(self.display_energies), len(self.steps)
        ):
            self.hide_tooltip()
            return
        lines = [f"Step {idx}"]
        coord_txt = coordinate_text(self.steps[idx])
        if coord_txt:
            lines.append(coord_txt)
        lines.append(f"{self.display_energies[idx]:.8f} {self.current_unit}")
        if self.show_relative:
            lines.append(f"(Abs: {self.steps[idx]['energy']:.10f} Eh)")
        place_tooltip(self.annot, self.scatter.get_offsets()[point], "\n".join(lines))
        self.canvas.draw_idle()

    def toggle_play(self):
        """Start or stop step-by-step playback of the trajectory."""
        # Disable play if no atoms
        if self.steps and not self.steps[0].get("atoms", None):
            return

        if self.is_playing:
            self.timer.stop()
            self.btn_play.setText("Play")
            self.is_playing = False
            # Re-render current frame with full bond orders now that playback stopped
            idx = self.slider.value()
            if self.steps and 0 <= idx < len(self.steps):
                step = self.steps[idx]
                if step.get("atoms"):
                    self.update_structure(step["atoms"], step["coords"])
        else:
            self.is_playing = True
            # If loop is off and we are at the last frame, start from the beginning
            if (
                not self.chk_loop.isChecked()
                and self.slider.value() >= len(self.steps) - 1
            ):
                self.slider.setValue(0)

            fps = self.spin_fps.value()
            self.timer.start(int(1000 / fps))
            self.btn_play.setText("Pause")

    def on_fps_changed(self):
        """Apply a changed FPS spin box value to the running playback timer."""
        if self.is_playing:
            fps = self.spin_fps.value()
            self.timer.start(int(1000 / fps))

    def next_frame(self):
        """Advance the slider one step, looping or stopping playback at the end per the Loop checkbox."""
        idx = self.slider.value() + 1
        if idx >= len(self.steps):
            if self.chk_loop.isChecked():
                idx = 0
            else:
                idx = len(self.steps) - 1
                if self.is_playing:
                    self.toggle_play()
        self.slider.setValue(idx)

    def prev_frame(self):
        """Step the slider back one frame, wrapping to the last step if Loop is checked."""
        idx = self.slider.value() - 1
        if idx < 0:
            if self.chk_loop.isChecked():
                idx = len(self.steps) - 1
            else:
                idx = 0
        self.slider.setValue(idx)

    def go_to_first_frame(self):
        """Stop playback and jump the slider to the first step."""
        if self.is_playing:
            self.toggle_play()
        self._select_step(0)

    def go_to_last_frame(self):
        """Stop playback and jump the slider to the last step."""
        if self.is_playing:
            self.toggle_play()
        self._select_step(len(self.steps) - 1)

    def save_graph(self):
        """Prompt for a path and save the energy profile plot as an image."""
        # Hide annotation before saving
        was_visible = self.annot.get_visible()
        self.annot.set_visible(False)
        self.canvas.draw()

        default_path = get_default_export_path(
            self.output_path, suffix="_traj_graph", extension=".png"
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Graph", default_path, "Images (*.png *.jpg *.svg)"
        )
        try:
            if path:
                self.canvas.fig.savefig(path, dpi=300)
                notify(self, f"Graph saved to: {os.path.basename(path)}", 5000)
        except (OSError, ValueError, RuntimeError) as exc:
            logging.warning("Trajectory: graph export failed: %s", exc)
            QMessageBox.critical(self, "Export Error", f"Could not save image:\n{exc}")
        finally:
            self.annot.set_visible(was_visible)
            self.canvas.draw()

    def clear_selection(self):
        """Remove the plot's highlight marker/line and clear the step info label."""
        self._unselected = True
        # Remove highlight markers and line
        if getattr(self, "_highlight_marker", None) is not None:
            try:
                self._highlight_marker.remove()
            except (AttributeError, ValueError, NotImplementedError) as e:
                logging.debug(
                    "Trajectory: could not remove the highlight marker on selection clear: %s",
                    e,
                )
            self._highlight_marker = None
        if getattr(self, "_highlight_line", None) is not None:
            try:
                self._highlight_line.remove()
            except (AttributeError, ValueError, NotImplementedError) as e:
                logging.debug(
                    "Trajectory: could not remove the highlight line on selection clear: %s",
                    e,
                )
            self._highlight_line = None

        self.lbl_info.setText("Selection Cleared")
        self.canvas.draw()

    def save_csv(self):
        """Prompt for a path and export the step/energy/coordinate data as CSV."""
        default_path = get_default_export_path(
            self.output_path, suffix="_traj_data", extension=".csv"
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Save CSV", default_path, "CSV Files (*.csv)"
        )
        if path:
            try:
                with open(path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    has_coord = any(
                        s.get("scan_coord") is not None or s.get("dist") is not None
                        for s in self.steps
                    )
                    coordinates = [scan_coordinates(s) for s in self.steps]
                    n_coordinates = max(map(len, coordinates), default=0)
                    header = [
                        "Step",
                        f"Energy_{self.current_unit.replace('/', '_')}",
                        "Mode",
                    ]
                    if has_coord:
                        header.insert(1, "Coordinate")
                    for n in range(1, n_coordinates):
                        header.insert(n + 1, f"Coordinate_{n + 1}")
                    has_ts = any(s.get("irc_ts") for s in self.steps)
                    if has_ts:
                        header.append("TS")
                    writer.writerow(header)
                    mode = "Relative" if self.show_relative else "Absolute"
                    for i, step in enumerate(self.steps):
                        if i >= len(self.display_energies):
                            break
                        row = [i + 1, self.display_energies[i], mode]
                        if has_coord:
                            cv = step.get("scan_coord")
                            if cv is None:
                                cv = step.get("dist")
                            row.insert(1, cv if cv is not None else "")
                        for n in range(1, n_coordinates):
                            known = n < len(coordinates[i])
                            row.insert(n + 1, coordinates[i][n] if known else "")
                        if has_ts:
                            row.append("TS" if step.get("irc_ts") else "")
                        writer.writerow(row)
                notify(self, f"Data saved to: {os.path.basename(path)}", 5000)
            # Qt slot: a slot must never crash the app (CONTRIBUTING.md 4B)
            except Exception as e:  # pylint: disable=broad-exception-caught
                QMessageBox.critical(self, "Error", str(e))

    # pylint: disable=duplicate-code  # Qt setup mirrors freq_analysis.save_gif; gif_export.py stays PySide6-free
    def save_gif(self):
        """Prompt for GIF settings and export a playback loop of all steps as an animated GIF."""
        if not HAS_PIL:
            QMessageBox.warning(self, "Error", "PIL (Pillow) not installed.")
            return
        if getattr(self, "_gif_saving", False):
            return

        # Settings Dialog
        dialog = QDialog(self)
        dialog.setWindowTitle("GIF Settings")
        form = QFormLayout(dialog)

        spin_fps = QSpinBox()
        spin_fps.setRange(1, 60)
        spin_fps.setValue(self.spin_fps.value())
        form.addRow("FPS:", spin_fps)

        chk_trans = QCheckBox()
        chk_trans.setChecked(True)
        form.addRow("Transparent:", chk_trans)

        chk_hq = QCheckBox()
        chk_hq.setChecked(True)
        form.addRow("High Quality (Adaptive):", chk_hq)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dialog.accept)
        btns.rejected.connect(dialog.reject)
        form.addRow(btns)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        fps = spin_fps.value()
        transparent = chk_trans.isChecked()
        use_hq = chk_hq.isChecked()

        default_path = get_default_export_path(
            self.output_path, suffix="_traj_anim", extension=".gif"
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Save GIF", default_path, "GIF Files (*.gif)"
        )
        if not path:
            return
        if not path.lower().endswith(".gif"):
            path += ".gif"

        # Stop playback if running
        was_playing = self.is_playing
        if self.is_playing:
            self.toggle_play()

        # Capture logic
        images = []
        original_idx = self.slider.value()

        # Access Plotter from gl_widget?
        # Ideally gl_widget IS the main window or has controller.
        # The constructor passed 'gl_widget' which in show_scan is 'self.mw'.
        mw = self.gl_widget

        if not hasattr(mw, "plotter"):
            QMessageBox.warning(self, "Error", "Cannot access 3D plotter for capture.")
            return

        self._gif_saving = True
        self.btn_save_gif.setEnabled(False)
        try:
            self.setCursor(Qt.CursorShape.WaitCursor)
            for i in range(len(self.steps)):
                self.slider.setValue(i)
                # Force update
                QApplication.processEvents()
                if getattr(self, "_is_closing", False) is True:
                    return
                mw.plotter.render()

                img_array = mw.plotter.screenshot(
                    transparent_background=transparent, return_img=True
                )
                if img_array is not None:
                    img = Image.fromarray(img_array)
                    images.append(img)

            # Save GIF
            if images:
                encode_frames_to_gif(images, path, fps, transparent, use_hq)
                notify(self, f"GIF saved to: {os.path.basename(path)}", 5000)

        # Qt slot: a slot must never crash the app (CONTRIBUTING.md 4B)
        except Exception as e:  # pylint: disable=broad-exception-caught
            QMessageBox.critical(self, "Error", f"Failed to save GIF:\n{e}")
        finally:
            self.btn_save_gif.setEnabled(True)
            self.setCursor(Qt.CursorShape.ArrowCursor)
            if getattr(self, "_is_closing", False) is not True:
                self.slider.setValue(original_idx)
            self._gif_saving = False
            if getattr(self, "_is_closing", False) is not True:
                if was_playing:
                    self.toggle_play()

    # pylint: enable=duplicate-code

    def reject(self):
        """Route Esc through close() so closeEvent cleanup always runs."""
        # Esc must run closeEvent cleanup (QDialog.reject only hides)
        self.close()

    def closeEvent(self, event):
        """Stop animation, push final structure with full bond orders, then clean up."""
        self._is_closing = True
        self.graph_settings.close()
        if getattr(self, "timer", None) is not None and self.timer.isActive():
            self.timer.stop()
        self.is_playing = False  # ensure bond orders run in update_structure below
        # Re-render current step so main window gets accurate bond types on close
        idx = self.slider.value() if hasattr(self, "slider") else 0
        # File > New has emptied the host already: the old molecule stays out.
        emptied = getattr(self.gl_widget, "current_mol", False) is None
        if not emptied and self.steps and 0 <= idx < len(self.steps):
            step = self.steps[idx]
            if step.get("atoms"):
                self.update_structure(step["atoms"], step["coords"])
        # accept() not super().closeEvent(): QDialog.closeEvent calls reject(),
        # which is routed back through close() and would recurse.
        event.accept()
