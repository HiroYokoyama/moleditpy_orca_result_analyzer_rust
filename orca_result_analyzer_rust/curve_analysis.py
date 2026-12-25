"""Curve windows: the density of states and the vibronic spectrum of an ESD run."""

import logging
import math
import os
from datetime import datetime

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

from .bond_analysis import _make_table
from .energy_diag import HARTREE_TO_EV
from .parser_results import EV_NM
from .result_tables import write_csv
from .spectrum_widget import MplCanvas
from .utils import get_default_export_path, notify


def density_of_states(energies, grid, fwhm, weights=None):
    """States per eV on *grid*: one normalised Gaussian of width *fwhm* per level.

    *weights*, such as occupations, replace the 1 of each level.
    """
    grid = np.asarray(grid, dtype=float)
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    total = np.zeros_like(grid)
    for energy, weight in zip(energies, weights or [1.0] * len(energies)):
        total += weight * np.exp(-0.5 * ((grid - energy) / sigma) ** 2)
    return total / (sigma * math.sqrt(2.0 * math.pi))


def orbital_levels(orbitals):
    """{spin: [(energy in eV, occupation)]} with restricted, alpha and beta keys."""
    levels = {}
    for orbital in orbitals or []:
        energy = orbital.get("energy_ev")
        if energy is None:
            hartree = orbital.get("energy_eh", orbital.get("energy"))
            if hartree is None:
                continue
            energy = hartree * HARTREE_TO_EV
        occ = orbital.get("occ", orbital.get("occupation", 0.0)) or 0.0
        levels.setdefault(orbital.get("spin") or "restricted", []).append((energy, occ))
    return levels


class _CurveDialog(QDialog):
    """A plot with its toolbar and the PNG / CSV export buttons."""

    def __init__(self, parent, title, source, suffix):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(820, 700)
        self._source = source
        self._suffix = suffix
        self.root = QVBoxLayout(self)
        self.canvas = MplCanvas(self, width=8, height=5, dpi=100)
        self.root.addWidget(self.canvas)
        self.root.addWidget(NavigationToolbar2QT(self.canvas, self))
        self.controls = QHBoxLayout()
        self.root.addLayout(self.controls)

    def _add_buttons(self):
        buttons = QHBoxLayout()
        for label, slot in (("Save PNG", self.save_png), ("Save CSV", self.save_csv)):
            button = QPushButton(label)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        buttons.addStretch()
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        buttons.addWidget(btn_close)
        self.root.addLayout(buttons)

    def curves(self):
        """(column headers, columns) of what is plotted."""
        raise NotImplementedError

    def save_png(self, _checked=False):
        """Save the plot as an image."""
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Graph",
            get_default_export_path(self._source, self._suffix, ".png"),
            "Images (*.png)",
        )
        if not path:
            return
        try:
            self.canvas.figure.savefig(path, dpi=300)
        except (OSError, ValueError, RuntimeError) as e:
            logging.warning("Could not save the plot to %s: %s", path, e)
            QMessageBox.critical(self, "Export Error", f"Could not save image:\n{e}")

    def save_csv(self, _checked=False):
        """Save the plotted curves."""
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Data",
            get_default_export_path(self._source, self._suffix, ".csv"),
            "CSV Files (*.csv)",
        )
        headers, columns = self.curves()
        rows = [
            ["" if np.isnan(v) else f"{v:.8g}" for v in row] for row in zip(*columns)
        ]
        if path and write_csv(self, path, headers, rows):
            notify(self, f"Data saved to: {os.path.basename(path)}", 5000)


class DosDialog(_CurveDialog):
    """Total density of states of the last orbital list, spin channels mirrored.

    *cut* says that ORCA printed the first virtual orbitals only. The density above
    the last of them is then unknown, not zero, and is left out.
    """

    cut = False

    def __init__(self, parent, orbitals, source=None, cut=False):
        super().__init__(parent, "Density of States", source, "_dos")
        self.cut = cut
        self.levels = orbital_levels(orbitals)
        every = [e for spin in self.levels.values() for e in spin]
        occupied = [e for e, occ in every if occ > 0.1]
        self.homo = max(occupied) if occupied else None
        centre = self.homo if self.homo is not None else min(e for e, _occ in every)

        self.spin_fwhm = self._spin("FWHM (eV):", 0.5, 0.01, 10.0)
        self.spin_min = self._spin("From (eV):", round(centre - 15.0, 1), -1e5, 1e5)
        self.spin_max = self._spin("to:", round(centre + 15.0, 1), -1e5, 1e5)
        self.chk_shift = QCheckBox("HOMO at 0")
        self.chk_shift.setEnabled(self.homo is not None)
        self.chk_shift.toggled.connect(self.on_shift)
        self.controls.addWidget(self.chk_shift)
        self.chk_levels = QCheckBox("Levels")
        self.chk_levels.setChecked(True)
        self.chk_levels.toggled.connect(self.redraw)
        self.controls.addWidget(self.chk_levels)
        self.controls.addStretch()
        if cut:
            note = QLabel(
                "ORCA printed only the first virtual orbitals, so the DOS ends at the "
                "last of them. %output Print[P_OrbEn] 2 end prints all."
            )
            note.setWordWrap(True)
            self.root.addWidget(note)
        self._add_buttons()
        self.redraw()

    def _spin(self, label, value, low, high):
        self.controls.addWidget(QLabel(label))
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(2)
        spin.setSingleStep(0.1)
        spin.setValue(value)
        spin.valueChanged.connect(self.redraw)
        self.controls.addWidget(spin)
        return spin

    def on_shift(self, checked):
        """Keep the same energy window when the zero moves."""
        delta = -self.homo if checked else self.homo
        for spin in (self.spin_min, self.spin_max):
            spin.blockSignals(True)
            spin.setValue(spin.value() + delta)
            spin.blockSignals(False)
        self.redraw()

    def _origin(self):
        return (
            self.homo if self.homo is not None and self.chk_shift.isChecked() else 0.0
        )

    def curves(self):
        """Energy, then total and occupied DOS of each spin channel."""
        low, high = sorted((self.spin_min.value(), self.spin_max.value()))
        high = high if high > low else low + 1.0
        fwhm = self.spin_fwhm.value()
        # Ten points per width, or narrow levels fall between the points.
        count = min(50_000, max(2000, int(10 * (high - low) / fwhm)))
        grid = np.linspace(low, high, count)
        headers, columns = ["Energy (eV)"], [grid]
        for spin, levels in self.levels.items():
            # A restricted level holds one state of each spin.
            weight = 2.0 if spin == "restricted" else 1.0
            name = "" if spin == "restricted" else f" {spin}"
            shifted = [(e - self._origin(), occ) for e, occ in levels]
            headers += [f"DOS{name} (1/eV)", f"Occupied{name} (1/eV)"]
            total = weight * density_of_states([e for e, _o in shifted], grid, fwhm)
            if self.cut:
                total[grid > max(e for e, _o in shifted)] = np.nan
            columns += [
                total,
                density_of_states(
                    [e for e, _o in shifted], grid, fwhm, [o for _e, o in shifted]
                ),
            ]
        return headers, columns

    def redraw(self, _value=None):
        """Recompute and draw the curves."""
        _headers, columns = self.curves()
        grid = columns[0]
        axes = self.canvas.axes
        axes.clear()
        for k, (spin, levels) in enumerate(self.levels.items()):
            sign = -1.0 if spin == "beta" else 1.0
            color = {"alpha": "#c0392b", "beta": "#1f5fa8"}.get(spin, "#333333")
            total, occupied = columns[1 + 2 * k], columns[2 + 2 * k]
            label = "Total" if spin == "restricted" else spin.capitalize()
            axes.plot(grid, sign * total, color=color, lw=1.4, label=label)
            axes.fill_between(grid, 0.0, sign * occupied, color=color, alpha=0.2, lw=0)
            if self.chk_levels.isChecked():
                x = [e - self._origin() for e, _o in levels]
                x = [e for e in x if grid[0] <= e <= grid[-1]]
                # A strip along the edge of the plot, on the side of its channel.
                base = 0.97 if spin == "alpha" else 0.0
                axes.vlines(
                    x,
                    base,
                    base + 0.03,
                    color=color,
                    lw=0.8,
                    transform=axes.get_xaxis_transform(),
                )
        axes.axhline(0.0, color="#888888", lw=0.6)
        axes.set_xlim(grid[0], grid[-1])
        axes.set_xlabel(
            "E - E(HOMO) (eV)" if self.chk_shift.isChecked() else "Energy (eV)"
        )
        axes.set_ylabel("DOS (states/eV)")
        axes.legend(loc="upper left", frameon=False)
        self.canvas.draw_idle()


def _file_label(path):
    """Name and date of a file."""
    try:
        written = datetime.fromtimestamp(os.path.getmtime(path))
    except (OSError, ValueError, OverflowError) as e:
        logging.warning("Could not read the date of %s: %s", path, e)
        return os.path.basename(path)
    return f"{os.path.basename(path)}, written {written:%Y-%m-%d %H:%M}"


class EsdDialog(_CurveDialog):
    """Spectrum, rate constant and settings of an ORCA_ESD run."""

    UNITS = ("nm", "eV", "cm⁻¹")

    def __init__(self, parent, esd, source=None):
        name = (esd["kind"] or "ESD").capitalize()
        super().__init__(parent, f"Vibronic Spectrum - {name}", source, "_esd")
        self.esd = esd
        self.controls.addWidget(QLabel("X axis:"))
        self.combo_unit = QComboBox()
        self.combo_unit.addItems(list(self.UNITS))
        self.combo_unit.currentIndexChanged.connect(self.redraw)
        self.controls.addWidget(self.combo_unit)
        self.chk_parts = QCheckBox("Franck-Condon / Herzberg-Teller parts")
        self.chk_parts.toggled.connect(self.redraw)
        self.controls.addWidget(self.chk_parts)
        self.chk_norm = QCheckBox("Normalise")
        self.chk_norm.toggled.connect(self.redraw)
        self.controls.addWidget(self.chk_norm)
        self.controls.addStretch()
        if (esd.get("spectrum") or {}).get("parts", ["FC"])[0] != "FC":
            self.chk_parts.setText("Parts of the intensity")
            self.combo_unit.setCurrentIndex(self.UNITS.index("cm⁻¹"))  # Raman shift
        rows = list(esd["rows"])
        if esd.get("spectrum"):  # another run may have left a file of the same name
            rows.append(["Spectrum file", _file_label(esd["path"])])
        if rows:
            table = _make_table(["Quantity", "Value"], rows)
            table.setMaximumHeight(200)
            self.root.addWidget(table)
        self._add_buttons()
        self.redraw()

    def curves(self):
        """The x axis in the chosen unit, then the total, FC and HT intensities."""
        spectrum = self.esd["spectrum"]
        if not spectrum:
            return ["Energy"], [np.array([])]
        wavenumber = np.asarray(spectrum["energy"])
        keep = wavenumber > 0
        wavenumber = wavenumber[keep]
        unit = self.UNITS[max(0, self.combo_unit.currentIndex())]
        x = {
            "cm⁻¹": wavenumber,
            "eV": wavenumber * EV_NM * 1e-7,
            "nm": 1e7 / wavenumber,
        }[unit]
        columns = [np.asarray(spectrum[k])[keep] for k in ("total", "fc", "ht")]
        peak = np.max(np.abs(columns[0])) if len(x) else 0.0
        if self.chk_norm.isChecked() and peak > 0:
            columns = [c / peak for c in columns]
        names = spectrum.get("parts") or ["FC", "HT"]
        return [f"Energy ({unit})", "Total", *names], [x] + columns

    def redraw(self, _value=None):
        """Draw the spectrum, or say which file is missing."""
        axes = self.canvas.axes
        axes.clear()
        headers, columns = self.curves()
        if len(columns) == 1:
            axes.text(
                0.5,
                0.5,
                f"Keep {self.esd['file']} beside the output\nto plot the spectrum."
                if self.esd["file"]
                else "This run saved no spectrum.",
                ha="center",
                va="center",
                transform=axes.transAxes,
            )
            axes.set_axis_off()
            self.canvas.draw_idle()
            return
        axes.plot(columns[0], columns[1], color="#333333", lw=1.4, label="Total")
        if self.chk_parts.isChecked():
            axes.plot(columns[0], columns[2], color="#1f5fa8", lw=1.0, label=headers[2])
            axes.plot(columns[0], columns[3], color="#c0392b", lw=1.0, label=headers[3])
            axes.legend(frameon=False)
        # Open on the bands; the file covers a much wider range.
        strong = np.abs(columns[1]) > 0.002 * np.max(np.abs(columns[1]))
        if np.any(strong):
            axes.set_xlim(np.min(columns[0][strong]), np.max(columns[0][strong]))
        axes.set_xlabel(
            headers[0].replace("Energy", "Wavelength")
            if "nm" in headers[0]
            else headers[0]
        )
        axes.set_ylabel(
            "Intensity (normalised)" if self.chk_norm.isChecked() else "Intensity"
        )
        self.canvas.draw_idle()
