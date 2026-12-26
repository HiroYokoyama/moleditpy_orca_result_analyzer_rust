"""Dipole Moment dialog: magnitude/vector display plus a 3D arrow overlay."""

import numpy as np
import os
import pyvista as pv
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QColorDialog,
    QSpinBox,
    QGroupBox,
)
from PySide6.QtGui import QColor
from .settings import load_section, save_section
import logging

#: Points the arrow can be anchored to, as (key, label).
ANCHORS = (
    ("centroid", "Geometric centroid"),
    ("mass", "Center of mass"),
    ("charge", "Center of nuclear charge"),
    ("origin", "Coordinate origin"),
)
#: Which part of the arrow sits on the anchor, as (key, label).
PLACEMENTS = (
    ("center", "Arrow centered on anchor"),
    ("tail", "Tail at anchor"),
    ("head", "Head at anchor"),
)
DEFAULT_ANCHOR = "centroid"
DEFAULT_PLACEMENT = "center"


def _element_weights(atoms, kind):
    """Atomic masses (kind "mass") or numbers ("charge") for ``atoms``."""
    from rdkit.Chem import GetPeriodicTable

    table = GetPeriodicTable()
    weights = []
    for atom in atoms:
        symbol = str(atom).strip()
        symbol = symbol[:1].upper() + symbol[1:].lower()
        if kind == "mass":
            weights.append(float(table.GetAtomicWeight(symbol)))
        else:
            weights.append(float(table.GetAtomicNumber(symbol)))
    return np.array(weights)


def anchor_point(mode, atoms, coords, weights=_element_weights, ghosts=None):
    """The point the arrow is placed relative to, in Angstrom; ghost atoms are left out."""
    if mode == "origin" or not coords:
        return np.zeros(3)
    if ghosts and len(ghosts) == len(coords) and not all(ghosts):
        keep = [i for i, g in enumerate(ghosts) if not g]
        coords = [coords[i] for i in keep]
        if len(atoms) == len(ghosts):
            atoms = [atoms[i] for i in keep]
    xyz = np.asarray(coords, dtype=float)
    if mode in ("mass", "charge") and len(atoms) == len(xyz):
        try:
            w = weights(atoms, mode)
            if w.sum() > 0:
                return (w[:, None] * xyz).sum(axis=0) / w.sum()
        except (ImportError, RuntimeError, ValueError, KeyError, TypeError) as e:
            logging.warning(
                "Dipole: weighting %d atoms for the %s anchor failed, "
                "using the geometric centroid: %s",
                len(atoms),
                mode,
                e,
            )
    return xyz.mean(axis=0)


def arrow_placement(vector, anchor, placement, scale, flip):
    """(start, unit direction, length) of the arrow, or None for no dipole."""
    vec = np.asarray(vector, dtype=float)
    mag = np.linalg.norm(vec)
    if mag < 1e-6:
        return None
    direction = vec / mag
    if flip:
        direction = -direction
    length = mag * scale
    anchor = np.asarray(anchor, dtype=float)
    if placement == "tail":
        start = anchor
    elif placement == "head":
        start = anchor - direction * length
    else:
        start = anchor - direction * (length / 2.0)
    return start, direction, length


def arrow_proportions(length, width):
    """pyvista.Arrow fractions for a shaft ``width`` Angstrom thick."""
    shaft = width / 2.0
    tip_radius = shaft * 2.2
    tip_length = min(0.35 * length, tip_radius * 2.5)
    return {
        "shaft_radius": min(shaft / length, 0.3),
        "tip_radius": min(tip_radius / length, 0.6),
        "tip_length": tip_length / length,
    }


class DipoleDialog(QDialog):
    """Dialog showing the dipole magnitude/vector with a 3D arrow overlay."""

    def __init__(self, parent_dlg, dipole_data, densities=None):
        super().__init__(parent_dlg)
        self.setWindowTitle("Dipole Moment")
        self.resize(380, 360)
        self.parent_dlg = parent_dlg
        self.dipole_data = dipole_data
        self.arrow_actor = None
        self.arrow_color = "cyan"
        self.arrow_res = 20
        self.settings_file = os.path.join(os.path.dirname(__file__), "settings.json")

        main_layout = QVBoxLayout(self)

        # 1. Info Section
        info_group = QGroupBox("Dipole Data")
        info_layout = QVBoxLayout(info_group)
        self.densities = [d for d in densities or [] if d[0]]
        self.combo_density = QComboBox()
        self.combo_density.addItems([label for label, _dipole in self.densities])
        self.combo_density.setToolTip(
            "The electron density this dipole moment belongs to."
        )
        self.combo_density.currentIndexChanged.connect(self.select_density)
        density_row = QHBoxLayout()
        lbl_density = QLabel("Density:")
        density_row.addWidget(lbl_density)
        density_row.addWidget(self.combo_density, 1)
        info_layout.addLayout(density_row)
        lbl_density.setVisible(bool(self.densities))
        self.combo_density.setVisible(bool(self.densities))
        self.lbl_info = QLabel(self._info_text())
        self.lbl_info.setWordWrap(True)
        info_layout.addWidget(self.lbl_info)
        main_layout.addWidget(info_group)

        # 2. 3D Appearance Section
        view_group = QGroupBox("3D Visualization")
        view_layout = QVBoxLayout(view_group)

        self.chk_show = QCheckBox("Show in 3D Viewer")
        self.chk_show.setChecked(False)
        self.chk_show.stateChanged.connect(self.update_view)
        view_layout.addWidget(self.chk_show)

        self.chk_reverse = QCheckBox("Reverse vector (+ → −)")
        self.chk_reverse.setChecked(False)
        self.chk_reverse.setToolTip(
            "The program prints the dipole pointing from negative to positive "
            "charge (physics convention). Flip it to draw the chemistry "
            "convention, pointing toward the negative end."
        )
        self.chk_reverse.stateChanged.connect(self.update_view)
        view_layout.addWidget(self.chk_reverse)

        anchor_row = QHBoxLayout()
        anchor_row.addWidget(QLabel("Anchor:"))
        self.combo_anchor = QComboBox()
        for key, label in ANCHORS:
            self.combo_anchor.addItem(label, key)
        self.combo_anchor.setToolTip(
            "The point the arrow is placed relative to. For a charged molecule "
            "the dipole itself depends on the origin it was computed about."
        )
        self.combo_anchor.currentIndexChanged.connect(self.update_view)
        anchor_row.addWidget(self.combo_anchor, 1)
        view_layout.addLayout(anchor_row)

        place_row = QHBoxLayout()
        place_row.addWidget(QLabel("Position:"))
        self.combo_place = QComboBox()
        for key, label in PLACEMENTS:
            self.combo_place.addItem(label, key)
        self.combo_place.currentIndexChanged.connect(self.update_view)
        place_row.addWidget(self.combo_place, 1)
        view_layout.addLayout(place_row)

        # Scale and Resolution in one row
        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("Scale:"))
        self.spin_scale = QDoubleSpinBox()
        self.spin_scale.setRange(0.1, 10.0)
        self.spin_scale.setSingleStep(0.1)
        self.spin_scale.setValue(2.0)
        self.spin_scale.setSuffix(" Å/D")
        self.spin_scale.valueChanged.connect(self.update_view)
        res_row.addWidget(self.spin_scale)

        res_row.addWidget(QLabel(" Width:"))
        self.spin_width = QDoubleSpinBox()
        self.spin_width.setRange(0.02, 1.0)
        self.spin_width.setSingleStep(0.02)
        self.spin_width.setValue(0.2)
        self.spin_width.setSuffix(" Å")
        self.spin_width.setToolTip(
            "Shaft thickness. It stays the same however long the arrow is."
        )
        self.spin_width.valueChanged.connect(self.update_view)
        res_row.addWidget(self.spin_width)

        res_row.addWidget(QLabel(" Res:"))
        self.spin_res = QSpinBox()
        self.spin_res.setRange(3, 100)
        self.spin_res.setValue(20)
        self.spin_res.valueChanged.connect(self.on_res_changed)
        res_row.addWidget(self.spin_res)
        view_layout.addLayout(res_row)

        # Color picker row
        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Color:"))
        self.btn_color = QPushButton()
        self.btn_color.setFixedWidth(60)
        self.btn_color.setStyleSheet(
            f"background-color: {self.arrow_color}; border: 1px solid gray; height: 20px;"
        )
        self.btn_color.clicked.connect(self.pick_color)
        color_row.addWidget(self.btn_color)

        color_row.addWidget(QLabel(" Alpha:"))
        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(0.05, 1.0)
        self.spin_alpha.setSingleStep(0.05)
        self.spin_alpha.setValue(1.0)
        self.spin_alpha.setToolTip(
            "Arrow opacity. Below 1.0 the structure stays visible through the "
            "arrow, which helps when it points into the molecule."
        )
        self.spin_alpha.valueChanged.connect(self.update_view)
        color_row.addWidget(self.spin_alpha)
        color_row.addStretch()
        view_layout.addLayout(color_row)

        main_layout.addWidget(view_group)

        main_layout.addStretch()

        # 3. Actions
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        main_layout.addWidget(btn_close)

        self.load_settings()

    def _info_text(self):
        """The components and the magnitude of the dipole shown, as HTML."""
        dipole = self.dipole_data
        vec = dipole.get("vector_debye", dipole.get("vector", [0.0, 0.0, 0.0]))
        mag = dipole.get("magnitude_debye", dipole.get("magnitude", 0.0))
        vec_au = dipole.get("vector_au", None)
        mag_au = dipole.get("magnitude_au", None)

        text = (
            f"Vector (X, Y, Z):<br>"
            f"<b>{vec[0]:.4f}, {vec[1]:.4f}, {vec[2]:.4f}</b> Debye<br><br>"
            f"Magnitude: <b>{mag:.4f} Debye</b>"
        )
        if vec_au is not None and mag_au is not None:
            text += (
                f"<br><br><span style='color:#666;'>"
                f"a.u.: {vec_au[0]:.5f}, {vec_au[1]:.5f}, {vec_au[2]:.5f}"
                f" &nbsp;(|μ| = {mag_au:.5f})</span>"
            )
        return text

    def select_density(self, index):
        """Show the dipole of another density."""
        if not 0 <= index < len(self.densities):
            return
        self.dipole_data = self.densities[index][1]
        self.lbl_info.setText(self._info_text())
        self.update_view()

    @staticmethod
    def _select(combo, key):
        for i in range(combo.count()):
            if combo.itemData(i) == key:
                combo.setCurrentIndex(i)
                return

    def update_view(self):
        """Redraw the dipole arrow in 3D from the current settings, or hide it."""
        # Clear old
        if self.arrow_actor:
            try:
                self.parent_dlg.mw.plotter.remove_actor(self.arrow_actor)
            except (RuntimeError, AttributeError, KeyError, ValueError) as e:
                logging.debug(
                    "Dipole analysis: could not remove the old dipole arrow actor: %s",
                    e,
                )
            self.arrow_actor = None

        if not self.chk_show.isChecked():
            self.parent_dlg.mw.plotter.render()
            return

        try:
            mw = self.parent_dlg.mw
            data = self.parent_dlg.parser.data
            anchor = anchor_point(
                self.combo_anchor.currentData() or DEFAULT_ANCHOR,
                data.get("atoms", []),
                data.get("coords", []),
                ghosts=data.get("atom_ghost"),
            )
            # Debye throughout, so the arrow length matches the number shown.
            placed = arrow_placement(
                self.dipole_data.get(
                    "vector_debye", self.dipole_data.get("vector", [0.0, 0.0, 0.0])
                ),
                anchor,
                self.combo_place.currentData() or DEFAULT_PLACEMENT,
                self.spin_scale.value(),
                self.chk_reverse.isChecked(),
            )
            if placed is None:
                return
            start, direction, length = placed

            arrow = pv.Arrow(
                start=start,
                direction=direction,
                scale=length,
                shaft_resolution=self.arrow_res,
                tip_resolution=self.arrow_res,
                **arrow_proportions(length, self.spin_width.value()),
            )
            self.arrow_actor = mw.plotter.add_mesh(
                arrow,
                color=self.arrow_color,
                opacity=self.spin_alpha.value(),
                name="dipole_vector",
            )
            mw.plotter.render()

        # C++ library boundary: RDKit/VTK/pyvista exceptions do not map to Python types
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.warning("Error drawing dipole: %s", e)

    def pick_color(self):
        """Open a color picker and apply the chosen color to the arrow."""
        color = QColorDialog.getColor(
            QColor(self.arrow_color), self, "Select Arrow Color"
        )
        if color.isValid():
            self.arrow_color = color.name()
            self.btn_color.setStyleSheet(f"background-color: {self.arrow_color};")
            self.update_view()

    def on_res_changed(self, val):
        """Update the arrow's tessellation resolution and redraw it."""
        self.arrow_res = val
        self.update_view()

    def reject(self):
        """Route Esc through close() so closeEvent cleanup always runs."""
        # Esc must run closeEvent cleanup (QDialog.reject only hides)
        self.close()

    def closeEvent(self, event):
        """Remove the 3D arrow, clear the parent's reference and save settings."""
        if self.arrow_actor:
            try:
                self.parent_dlg.mw.plotter.remove_actor(self.arrow_actor)
                self.parent_dlg.mw.plotter.render()
            except (RuntimeError, AttributeError, KeyError, ValueError) as e:
                logging.debug(
                    "Dipole analysis: could not remove the dipole arrow actor on close: %s",
                    e,
                )
        # Clean up reference in parent
        if hasattr(self.parent_dlg, "dipole_dlg"):
            self.parent_dlg.dipole_dlg = None

        self.save_settings()
        event.accept()

    def load_settings(self):
        """Restore the arrow's appearance, placement and toggle state."""
        if os.path.exists(self.settings_file):
            settings = load_section(self.settings_file, "dipole_settings")
            try:
                if "res" in settings:
                    self.spin_res.setValue(int(settings["res"]))

                if "color" in settings:
                    self.arrow_color = settings["color"]
                    self.btn_color.setStyleSheet(
                        f"background-color: {self.arrow_color}; border: 1px solid gray; height: 20px;"
                    )

                if "alpha" in settings:
                    self.spin_alpha.setValue(float(settings["alpha"]))

                if "width" in settings:
                    self.spin_width.setValue(float(settings["width"]))

                if "show" in settings:
                    self.chk_show.setChecked(bool(settings["show"]))

                if "reverse" in settings:
                    self.chk_reverse.setChecked(bool(settings["reverse"]))

                if "anchor" in settings:
                    self._select(self.combo_anchor, settings["anchor"])

                if "placement" in settings:
                    self._select(self.combo_place, settings["placement"])

            except (TypeError, ValueError) as e:
                logging.warning("Error loading dipole settings: %s", e)

    def save_settings(self):
        """Persist the arrow's appearance, placement and toggle state."""
        dipole_settings = {
            "res": self.spin_res.value(),
            "color": self.arrow_color,
            "alpha": self.spin_alpha.value(),
            "width": self.spin_width.value(),
            "show": self.chk_show.isChecked(),
            "reverse": self.chk_reverse.isChecked(),
            "anchor": self.combo_anchor.currentData() or DEFAULT_ANCHOR,
            "placement": self.combo_place.currentData() or DEFAULT_PLACEMENT,
        }

        save_section(self.settings_file, "dipole_settings", dipole_settings)
