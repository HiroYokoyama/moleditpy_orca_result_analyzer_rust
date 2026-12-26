"""NMR dialog mixin: stick/simulated spectrum plotting, highlighting and 3D labels."""

import math
import re
import logging
import threading
from PySide6.QtWidgets import QApplication, QProgressDialog
from PySide6.QtCore import Qt
import pyvista as pv
import numpy as np

from matplotlib.ticker import MaxNLocator

from .utils import notify
from .nmr_merge import usable_merge_groups
from .nmr_multiplets import first_order_multiplet, lorentzians
from .nmr_second_order import (
    MAX_PAIRS_UNASKED,
    SecondOrder,
    load_spectrum,
    save_spectrum,
)

# Grid spacing as a fraction of the line width, and the grid size bounds
_POINTS_PER_WIDTH = 10
_MIN_POINTS = 8192
_MAX_POINTS = 2**19


def _simulate_lineshape(specs, x_grid, width_hz, cancel):
    """Sum first-order multiplets as Lorentzians on x_grid; None if cancelled.

    specs is [(centre_hz, intensity, [(J, n_nuclei), ...]), ...].
    """
    multiplets = []
    for centre, intensity, couplings in specs:
        if cancel.is_set():
            return None
        multiplets.append(
            first_order_multiplet((centre, intensity), couplings, width_hz / 100)
        )
    return _draw(multiplets, x_grid, width_hz, cancel)


def _draw(multiplets, x_grid, width_hz, cancel):
    lines, heights = (np.concatenate(part) for part in zip(*multiplets))
    return lorentzians(lines, heights, x_grid, width_hz, cancel.is_set)


# Import RDKit for VDW radii calculation
try:
    from rdkit import Chem

    _pt = Chem.GetPeriodicTable()  # pylint: disable=no-member
    # Base VDW radii (scaled by 0.3 as in moledit core)
    VDW_RADII = {_pt.GetElementSymbol(i): _pt.GetRvdw(i) * 0.3 for i in range(1, 119)}
except ImportError:
    VDW_RADII = {"H": 1.2 * 0.3, "C": 1.7 * 0.3, "N": 1.55 * 0.3, "O": 1.52 * 0.3}


def splits(peak, partner):
    """Whether nuclei of element *partner* split the peaks of element *peak*.

    19F and 31P are spin 1/2 at about 100% abundance. 1H would split the other
    nuclei too, but their spectra are usually recorded with 1H decoupled.
    """
    peak, partner = ((s or "").strip().upper() for s in (peak, partner))
    return bool(peak) and (partner == peak or partner in ("F", "P"))


class _NMRPlotMixin:
    def reset_zoom(self, event):
        """Reset plot zoom on double click"""
        if event.dblclick:
            self.toolbar.home()

    def plot_spectrum(self):
        """Draw the NMR stick spectrum"""
        self._second_order_drawn = None
        self.figure.clear()
        ax = self.figure.add_subplot(111)

        # Simulation mode is drawn by a separate method
        if (
            getattr(self, "chk_real_spectrum", None) is not None
            and self.chk_real_spectrum.isChecked()
        ):
            self.plot_real_spectrum(ax)
            return

        # Peaks come from the shared builder
        old_metadata = getattr(self, "peaks_metadata", None) or []
        self.peaks_metadata = self._get_current_peaks()
        self._remap_selection_to_new_peaks(old_metadata)
        self.current_shifts = [p[0] for p in self.peaks_metadata]

        if not self.peaks_metadata:
            ax.text(
                0.5,
                0.5,
                "No data to display",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=14,
            )
            self.canvas.draw_idle()
            return

        # Split the peak tuples into the two series matplotlib wants
        shifts = [p[0] for p in self.peaks_metadata]
        intensities = [p[1] for p in self.peaks_metadata]

        self.current_shifts = shifts

        # X-axis range and padding
        min_shift, max_shift = min(shifts), max(shifts)
        padding = (
            max(0.5, (max_shift - min_shift) * 0.15) if max_shift > min_shift else 5.0
        )

        _markerline, stemlines, baseline = ax.stem(
            shifts, intensities, linefmt="b-", markerfmt="None", basefmt="k-"
        )
        stemlines.set_linewidth(2.5)
        stemlines.set_alpha(0.8)
        baseline.set_alpha(0.3)

        if self.chk_auto_x.isChecked():
            ax.set_xlim(max_shift + padding, min_shift - padding)
        else:
            ax.set_xlim(self.spin_x_max.value(), self.spin_x_min.value())

        ax.set_ylim(0, max(intensities) * 1.2)
        ax.set_xlabel("Chemical Shift δ (ppm)", fontsize=10, fontweight="bold")
        ax.set_ylabel(
            f"{self.current_nucleus} Count"
            if self.current_nucleus != "All"
            else "Atom Count",
            fontsize=10,
            fontweight="bold",
        )
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, alpha=0.2, linestyle="--")

        display_nuc = self.get_nucleus_key(self.current_nucleus)
        ax.set_title(
            f"{display_nuc} NMR Stick Spectrum", fontsize=12, fontweight="bold", pad=20
        )

        # Redraw the highlight for the current selection
        if self.selected_peak_indices:
            self.highlight_selected_peaks()

        self.figure.tight_layout()
        self.canvas.draw_idle()

    def highlight_selected_peaks(self):
        """Add red highlights and labels to selected peaks"""
        if not getattr(self, "current_shifts", None):
            # Clear highlights if no selection
            for artist in self.highlight_artists:
                try:
                    artist.remove()
                except (RuntimeError, AttributeError, KeyError, ValueError) as e:
                    logging.debug(
                        "NMR: could not remove a peak-highlight artist: %s", e
                    )
            self.highlight_artists = []
            self.canvas.draw_idle()
            return

        ax = self.figure.axes[0] if self.figure.axes else None
        if not ax:
            return

        # Clear old highlights and labels
        for artist in self.highlight_artists:
            try:
                artist.remove()
            except (RuntimeError, AttributeError, KeyError, ValueError) as e:
                logging.debug("NMR: could not remove a peak-highlight artist: %s", e)
        self.highlight_artists = []

        # Add red highlights and text labels for selected peaks
        for idx in self.selected_peak_indices:
            if idx < len(self.current_shifts):
                shift = self.current_shifts[idx]

                # Draw red line over selected peak (only if not in show_all_mode)
                if not self.show_all_mode:
                    line = ax.axvline(
                        shift,
                        ymin=0,
                        ymax=1,
                        color="red",
                        linewidth=3.5,
                        alpha=0.7,
                        zorder=10,
                    )
                    self.highlight_artists.append(line)

                # Add text label above the peak
                if idx < len(self.peaks_metadata):
                    # Get peak metadata
                    _, _, _is_merged, atom_indices = self.peaks_metadata[idx]

                    # Build label text from all atoms in this peak
                    label_parts = []
                    for atom_idx in atom_indices:
                        atom_item = next(
                            (
                                d
                                for d in self.data
                                if d.get("atom_idx", None) == atom_idx
                            ),
                            None,
                        )
                        if atom_item:
                            atom_sym = atom_item.get("atom_sym", "?")
                            label_parts.append(f"{atom_sym}{atom_idx}")

                    label_text = ",".join(label_parts) if label_parts else "?"

                    # Position label above the peak
                    label_color = "black" if self.show_all_mode else "red"
                    text = ax.text(
                        shift,
                        1.1,
                        label_text,
                        ha="center",
                        va="bottom",
                        fontsize=10,
                        fontweight="bold",
                        color=label_color,
                        zorder=11,
                    )
                    self.highlight_artists.append(text)

        self.canvas.draw_idle()

    def _get_current_peaks(self):
        """
        Build the peak list shared by the plot and the analysis views, honouring
        the current nucleus filter, merge groups and reference values.
        Returns: List of (delta, intensity, is_merged, atom_indices)
        """
        # Fast atom-index -> data lookup
        atom_map = {d["atom_idx"]: d for d in self.data}
        # Atoms currently on screen for this nucleus
        displayed_indices = {d["atom_idx"] for d in self.displayed_data}

        peaks = []
        processed_indices = set()

        # 1. Merged groups
        for group in usable_merge_groups(self.merged_peaks, self.data):
            indices = group["indices"]
            # Include the group only if one of its atoms is on screen
            if any(idx in displayed_indices for idx in indices):
                total_sigma = 0.0
                valid_count = 0
                for idx in indices:
                    atom = atom_map.get(idx, None)
                    if atom:
                        total_sigma += atom.get("shielding", 0.0)
                        valid_count += 1

                if valid_count > 0:
                    avg_sigma = total_sigma / valid_count
                    avg_delta = self.delta_ref + (self.sigma_ref - avg_sigma)
                    # Intensity is the number of merged atoms (the integral)
                    peaks.append((avg_delta, float(len(indices)), True, indices))
                    processed_indices.update(indices)

        # 2. Individual, unmerged atoms
        for item in self.displayed_data:
            idx = item.get("atom_idx", None)
            if idx not in processed_indices:
                sigma = item.get("shielding", 0.0)
                delta = self.delta_ref + (self.sigma_ref - sigma)
                peaks.append((delta, 1.0, False, [idx]))

        # Descending chemical shift, the NMR convention
        return sorted(peaks, key=lambda x: x[0], reverse=True)

    def _check_external_selection(self):
        """Poll main window for 3D selection changes"""
        if not hasattr(self.parent_dlg, "mw"):
            return

        mw = self.parent_dlg.mw

        # 0. Check if Selection Mode is active (Optimization: Don't hijack selection if user is doing something else)
        # Assuming mw has a 'current_mode' or we check if 'SelectionTool' is active if that structure exists.
        # Fallback: If mw has 'selection_enabled' flag.
        # 0. Check if Selection Mode is active
        # We removed the mw.scene.mode check because it refers to the 2D editor mode.
        # 3D selection should be allowed unless we are in a specific conflicting mode like Measurement.

        if (
            getattr(mw.edit_3d_manager, "measurement_mode", False)
            if hasattr(mw, "edit_3d_manager")
            else False
        ):
            # Measurement mode uses a different selection list
            pass

        indices = set()

        e3d = getattr(mw, "edit_3d_manager", None)

        # Check standard 3D selection
        if e3d and e3d.selected_atoms_3d:
            indices.update(e3d.selected_atoms_3d)

        # Check measurement selection
        if e3d and e3d.selected_atoms_for_measurement:
            for item in e3d.selected_atoms_for_measurement:
                if isinstance(item, int):
                    indices.add(item)

        # 1. State Tracking for Stability
        # Compare current 3D selection with what we LAST knew about/set.
        # If they are identical, NO CHANGE has happened, so we do nothing.
        # This prevents the "Echo" loop where we clear the selection (setting it to empty)
        # and then this poller sees "Empty" vs "My Internal Selection" and clears the graph.

        current_mw_selection_frozen = frozenset(indices)

        # Initialize tracker if missing
        if getattr(self, "_last_synced_mw_selection", None) is None:
            self._last_synced_mw_selection = frozenset()

        # If the 3D selection HAS NOT CHANGED from what we last saw/set, STOP.
        if current_mw_selection_frozen == self._last_synced_mw_selection:
            return

        # Update our tracker to the new state
        self._last_synced_mw_selection = current_mw_selection_frozen

        # Calculate what the NMR selection SHOULD be based on the current 3D selection
        # Note: We use the "Any Member" rule for selecting, but by not expanding the 3D set,
        # unselection of the specific clicked atom correctly clears the indices.
        new_peak_selection = self._calculate_peak_selection_from_atoms(indices)

        # Only update if the peak selection itself has changed
        if new_peak_selection != self.selected_peak_indices:
            # If 3D selection is empty, force clear
            if not indices:
                self.clear_peak_selection()
            else:
                self.selected_peak_indices = new_peak_selection
                self.highlight_selected_peaks()
                # Update visual labels and spheres (Yellow),
                # but tell it NOT to sync back to the main window's selection set (Green).
                self.update_selected_labels(is_external_sync=True)

    def _calculate_peak_selection_from_atoms(self, target_atoms):
        """Helper to determine which peaks should be selected based on atom set"""
        if not getattr(self, "peaks_metadata", None):
            return set()

        new_selection = set()
        target_atoms = {int(i) for i in target_atoms}

        for peak_idx, metadata in enumerate(self.peaks_metadata):
            # metadata: (shift, intensity, is_merged, atom_indices)
            _, _, _, peak_atoms = metadata
            peak_atoms_set = {int(i) for i in peak_atoms}

            # Selection Rule: A peak is selected if ANY of its atoms are in the 3D selection set.
            # This is stable and prevents the "flicker" caused by switching between ANY and SUBSET.
            if not peak_atoms_set.isdisjoint(target_atoms):
                new_selection.add(peak_idx)
        return new_selection

    def _remap_selection_to_new_peaks(self, old_metadata):
        """Re-derive selected_peak_indices after peaks_metadata is rebuilt.

        The selection stores positions into peaks_metadata; a rebuild
        (nucleus filter, reference change, merge/unmerge) reorders that
        list, so the same numbers would silently point at different peaks
        — and a later Merge/Unmerge would then destroy the wrong groups.
        """
        if not self.selected_peak_indices:
            return
        selected_atoms = set()
        for idx in self.selected_peak_indices:
            if isinstance(idx, int) and 0 <= idx < len(old_metadata):
                selected_atoms.update(old_metadata[idx][3])
        self.selected_peak_indices = self._calculate_peak_selection_from_atoms(
            selected_atoms
        )

    def select_peaks_by_atom_indices(self, atom_indices):
        """Deprecated/Legacy: Now uses _check_external_selection logic directly"""
        # Kept for potential internal calls, but redirected to robust logic
        new_peaks = self._calculate_peak_selection_from_atoms(atom_indices)
        if new_peaks != self.selected_peak_indices:
            self.selected_peak_indices = new_peaks
            self.highlight_selected_peaks()
            self.update_selected_labels()

    def on_peak_click(self, event):
        """Handle clicking on a peak in the spectrum"""
        # Only allow left-click
        if (
            getattr(event, "button", None) != 1
            or event.inaxes is None
            or not getattr(self, "current_shifts", None)
        ):
            return

        click_x = event.xdata
        if click_x is None:
            return

        # Find nearest peak within tolerance (relative to current x-axis range)
        xlim = event.inaxes.get_xlim()
        x_range = abs(xlim[1] - xlim[0])
        tolerance = x_range * 0.01  # 1% of view width

        distances = [abs(shift - click_x) for shift in self.current_shifts]
        min_distance = min(distances)

        if min_distance > tolerance:
            return  # Click too far from any peak

        # Find the clicked peak index
        peak_idx = distances.index(min_distance)

        # Check for Shift or Ctrl key (using Qt modifiers)
        modifiers = QApplication.keyboardModifiers()
        is_multi = bool(
            modifiers
            & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier)
        )

        if peak_idx < len(self.current_shifts):
            if not is_multi:
                # Normal click
                if (
                    len(self.selected_peak_indices) == 1
                    and peak_idx in self.selected_peak_indices
                ):
                    # User clicked the ONLY selected peak -> Toggle OFF (Deselect)
                    self.selected_peak_indices = set()
                else:
                    # New peak, or switching from multi-selection -> Select ONLY this peak
                    self.selected_peak_indices = {peak_idx}
            else:
                # Shift or Ctrl + Click: Toggle selection
                if peak_idx in self.selected_peak_indices:
                    self.selected_peak_indices.remove(peak_idx)
                else:
                    self.selected_peak_indices.add(peak_idx)

            # Force a fresh draw on next poll if desired
            self._last_highlight_atoms = set()

            # Update highlights
            self.highlight_selected_peaks()

            # Update 3D labels for all selected peaks
            self.update_selected_labels()

    def clear_peak_selection(self):
        """Clear all selected peaks and their labels"""
        # Clear selected peaks
        self.selected_peak_indices.clear()

        # Clear highlights
        for artist in self.highlight_artists:
            try:
                artist.remove()
            except (RuntimeError, AttributeError, KeyError, ValueError) as e:
                logging.debug(
                    "NMR: could not remove a peak-highlight artist while clearing selection: %s",
                    e,
                )
        self.highlight_artists = []

        # Clear 3D labels
        self.clear_atom_labels()

        # [Commented out to avoid doubled spheres]
        if hasattr(self.parent_dlg, "mw"):
            mw = self.parent_dlg.mw
            e3d = getattr(mw, "edit_3d_manager", None)
            if e3d:
                e3d.selected_atoms_3d.clear()
                try:
                    e3d.update_3d_selection_display()
                except (AttributeError, RuntimeError) as e:
                    logging.warning(
                        "NMR: could not update the 3D selection display after clearing peaks: %s",
                        e,
                    )

        # Redraw spectrum
        if getattr(self, "canvas", None) is not None:
            self.canvas.draw_idle()

    def _second_order_cache(self):
        """Lines of the last second-order spectra of this window, by their key."""
        return self.__dict__.setdefault("_second_order_lines", {})

    def calculate_second_order(self):
        """Calculate a second-order spectrum that was too large to start unasked."""
        self._second_order_asked = True
        try:
            self.plot_spectrum()
        finally:
            self._second_order_asked = False

    def _second_order_conditions(self):
        """The settings of the window that belong to a second-order spectrum."""
        return {
            "nucleus": self.current_nucleus,
            "reference": self.combo_ref.currentText(),
            "delta_ref": self.delta_ref,
            "sigma_ref": self.sigma_ref,
            "auto_range": self.chk_auto_x.isChecked(),
            "x_max": self.spin_x_max.value(),
            "x_min": self.spin_x_min.value(),
            "mhz": self.spin_mhz.value(),
            "width": self.spin_real_width.value(),
        }

    def save_second_order(self):
        """Keep the latest second-order spectrum and its conditions beside the output."""
        path = getattr(self, "second_order_file", None)
        key = self.__dict__.get("_second_order_latest")
        lines = self._second_order_cache().get(key)
        if not path or lines is None:
            return
        # Another field or nucleus may be on screen by now: keep those of the lines.
        if self.__dict__.get("_second_order_drawn") == key:
            self._second_order_kept = self._second_order_conditions()
        shown = self.chk_real_spectrum.isChecked() and self.chk_second_order.isChecked()
        state = (key, dict(self._second_order_kept, shown=shown))
        if state == self.__dict__.get("_second_order_saved"):
            return
        try:
            save_spectrum(path, key, lines, state[1])
            self._second_order_saved = state
        except (OSError, TypeError, ValueError) as e:
            logging.warning("NMR: keeping the spectrum in %s failed: %s", path, e)

    def restore_second_order(self):
        """Show the spectrum kept by save_second_order again, without calculating."""
        kept = load_spectrum(getattr(self, "second_order_file", None))
        if kept is None:
            return
        key, lines, conditions = kept
        button = self.nucleus_buttons.get(conditions.get("nucleus"))
        if button is None:
            return
        self._second_order_cache()[key] = lines
        self._second_order_latest = key
        self._second_order_saved = (key, conditions)
        self._second_order_kept = conditions
        self._restoring = True
        try:
            button.setChecked(True)
            index = self.combo_ref.findText(str(conditions.get("reference")))
            if index >= 0:
                self.combo_ref.setCurrentIndex(index)
            reference = [
                float(conditions.get(name, getattr(self, name)))
                for name in ("delta_ref", "sigma_ref")
            ]
            if reference != [self.delta_ref, self.sigma_ref]:
                self.combo_ref.setCurrentIndex(self.combo_ref.findText("Custom"))
                self.spin_delta_ref.setValue(reference[0])
                self.spin_sigma_ref.setValue(reference[1])
            for name, spin in (
                ("x_max", self.spin_x_max),
                ("x_min", self.spin_x_min),
                ("mhz", self.spin_mhz),
                ("width", self.spin_real_width),
            ):
                spin.setValue(float(conditions.get(name, spin.value())))
            self.chk_auto_x.setChecked(bool(conditions.get("auto_range")))
            if conditions.get("shown") and self.chk_real_spectrum.isEnabled():
                # The spectrum is drawn once, by the second of the two.
                self.chk_second_order.setChecked(True)
                self.chk_real_spectrum.setChecked(True)
        except (TypeError, ValueError) as e:
            logging.warning(
                "NMR: restoring the conditions %s failed: %s", conditions, e
            )
        finally:
            self._restoring = False

    def _run_coupling_simulation(self, specs, x_grid, width_hz, second_order=None):
        """Simulate on a worker thread behind a cancellable dialog; None if cancelled."""
        cancel = threading.Event()
        done = threading.Event()
        result = {}
        progress = {}
        cache = self._second_order_cache()

        def work():
            try:
                if second_order is None:
                    result["y"] = _simulate_lineshape(specs, x_grid, width_hz, cancel)
                    return
                multiplets = second_order.solve(cache, cancel, progress)
                if multiplets is not None:
                    result["y"] = _draw(multiplets, x_grid, width_hz, cancel)
            # worker-thread top level: an uncaught error would leave the dialog spinning
            except Exception as e:  # pylint: disable=broad-exception-caught
                logging.error(
                    "NMR: coupling simulation of %d multiplets failed: %s",
                    len(specs),
                    e,
                )
            finally:
                done.set()

        busy = QProgressDialog(
            "Simulating J-coupling...\n"
            "Large molecules and merged peaks can take a while."
            if second_order is None
            else "Calculating the second-order spectrum...\n"
            f"{len(second_order.peaks)} peaks, {len(second_order.links)} coupled pairs",
            "Cancel",
            0,
            0,
            self,
        )
        busy.setWindowTitle("Simulating NMR Spectrum")
        busy.setWindowModality(Qt.WindowModality.WindowModal)
        busy.setMinimumDuration(0)
        busy.setAutoClose(False)
        busy.setAutoReset(False)
        # A signal, not wasCanceled(): a permissive test stub's MagicMock is truthy
        busy.canceled.connect(cancel.set)

        # The selection poller would redraw over a half-built spectrum
        sel_timer = getattr(self, "sel_timer", None)
        if sel_timer is not None:
            sel_timer.stop()
        threading.Thread(target=work, name="nmr-coupling-sim", daemon=True).start()
        busy.show()
        try:
            while not done.wait(0.03) and not cancel.is_set():
                if progress.get("total", 0) > 1:
                    busy.setMaximum(progress["total"])
                    busy.setValue(progress["done"])
                QApplication.processEvents()
        finally:
            # Qt emits canceled when close() dismisses the dialog too. Only
            # user cancellation during the calculation should discard its result.
            busy.canceled.disconnect(cancel.set)
            busy.close()
            if sel_timer is not None:
                sel_timer.start(200)

        if cancel.is_set():
            return None
        if second_order is not None and second_order.key in cache:
            self._second_order_drawn = second_order.key
            if self.__dict__.get("_second_order_latest") != second_order.key:
                self._second_order_latest = second_order.key
                self.save_second_order()
        if "y" not in result:
            notify(self, "The coupling simulation failed. See the log.", 5000)
        return result.get("y", np.zeros_like(x_grid))

    def _cancel_coupling_simulation(self, second_order=False):
        """Go back to the first order, or to the sticks, after the user cancelled."""
        box = self.chk_second_order if second_order else self.chk_real_spectrum
        box.blockSignals(True)
        box.setChecked(False)
        box.blockSignals(False)
        self.toggle_simulation_controls()
        notify(
            self,
            "Second-order calculation cancelled."
            if second_order
            else "Coupling simulation cancelled.",
            5000,
        )
        self.plot_spectrum()

    def _peak_couplings(self, atom_indices, by_atom, symbols, group_of):
        """{first atom of the partner: (mean J with its sign, nuclei)} of one peak."""
        own = set(atom_indices)
        nucleus = symbols.get(atom_indices[0])
        values, sizes = {}, {}
        for atom in atom_indices:
            for other, j in by_atom.get(atom, ()):
                if other in own or other not in symbols:
                    continue
                if splits(nucleus, symbols[other]):
                    group = group_of.get(other, [other])
                    values.setdefault(min(group), []).append(j)
                    sizes[min(group)] = len(group)
        # The mean of the couplings that are printed: often only a part of them
        # is (selected nuclei, symmetry), and a sum over all pairs is too small.
        # With the sign: the splitting is the size of the mean, not the mean size.
        return {k: (sum(v) / len(v), sizes[k]) for k, v in values.items()}

    def plot_real_spectrum(self, ax):
        """Draw the spectrum with J-coupling applied"""

        # 1. Peaks come from the shared builder
        peaks_to_simulate = self._get_current_peaks()

        if not peaks_to_simulate:
            self.peaks_metadata = []
            self.current_shifts = []
            self.selected_peak_indices.clear()
            ax.text(
                0.5,
                0.5,
                "No data to simulate",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            self.canvas.draw_idle()
            return

        # 2. Keep them on the instance for click hit-testing and highlighting
        old_metadata = getattr(self, "peaks_metadata", None) or []
        self.peaks_metadata = peaks_to_simulate
        self._remap_selection_to_new_peaks(old_metadata)
        self.current_shifts = [p[0] for p in peaks_to_simulate]

        # 3. Nucleus symbol
        target_nuc_sym = self.current_nucleus
        if target_nuc_sym == "All":
            if self.displayed_data:
                target_nuc_sym = self.displayed_data[0].get("atom_sym", "H")
            else:
                target_nuc_sym = "H"

        # 4. Frequency and gyromagnetic ratio
        base_freq_mhz = (
            self.spin_mhz.value()
            if getattr(self, "spin_mhz", None) is not None
            else 400.0
        )

        ratio = 1.0
        lookup_sym = target_nuc_sym.strip()
        if lookup_sym not in self.GAMMA:
            lookup_sym = self.get_nucleus_key(lookup_sym)

        element_only = re.sub(r"[^A-Za-z]", "", lookup_sym).capitalize()

        if lookup_sym in self.GAMMA:
            ratio = abs(self.GAMMA[lookup_sym]) / self.GAMMA["H"]
        elif element_only in self.GAMMA:
            ratio = abs(self.GAMMA[element_only]) / self.GAMMA["H"]

        spectrometer_freq = base_freq_mhz * ratio
        width_hz = (
            max(0.1, self.spin_real_width.value())
            if getattr(self, "spin_real_width", None) is not None
            else 0.5
        )

        # --- J-coupling and multiplet construction ---
        coupled = (
            getattr(self, "chk_real_spectrum", None) is not None
            and self.chk_real_spectrum.isChecked()
        )
        by_atom = {}
        for c in self.couplings if coupled else ():
            a, b = c["atom_idx1"], c["atom_idx2"]
            by_atom.setdefault(a, []).append((b, c["coupling"]))
            by_atom.setdefault(b, []).append((a, c["coupling"]))
        symbols = {d["atom_idx"]: d.get("atom_sym") for d in self.data}
        group_of = {
            idx: g["indices"]
            for g in usable_merge_groups(self.merged_peaks, self.data)
            for idx in g["indices"]
        }
        peak_of = {idx: k for k, p in enumerate(peaks_to_simulate) for idx in p[3]}
        all_multiplets, second_order_peaks, links = [], [], {}
        others = {}  # {first atom: its couplings} of the 19F and 31P partners
        for k, (shift, intensity, _is_merged, atoms) in enumerate(peaks_to_simulate):
            found = {
                partner: (j, count)
                for partner, (j, count) in self._peak_couplings(
                    atoms, by_atom, symbols, group_of
                ).items()
                if abs(j) > 0.1
            }
            centre = shift * spectrometer_freq
            all_multiplets.append(
                (centre, intensity, [(abs(j), count) for j, count in found.values()])
            )
            for partner, (j, _count) in found.items():
                if partner not in peak_of:
                    others.setdefault(partner, {})[k] = j
                    continue
                links[tuple(sorted((k, peak_of[partner])))] = j
            second_order_peaks.append(
                (centre, intensity, len(atoms), symbols.get(atoms[0]))
            )
        # They mix the drawn peaks too, so they are spins of the system as well.
        sigma = {d["atom_idx"]: d.get("shielding", 0.0) for d in self.data}
        place = {atom: len(peaks_to_simulate) + n for n, atom in enumerate(others)}
        for atom, own in others.items():
            atoms = group_of.get(atom, [atom])
            element = symbols[atom]
            field = base_freq_mhz * abs(self.GAMMA[element]) / self.GAMMA["H"]
            centre = -field * sum(sigma[a] for a in atoms) / len(atoms)
            second_order_peaks.append((centre, 0.0, len(atoms), element))
            links.update({(k, place[atom]): j for k, j in own.items()})
            for partner, (j, _count) in self._peak_couplings(
                atoms, by_atom, symbols, group_of
            ).items():
                if partner in place:
                    links[tuple(sorted((place[atom], place[partner])))] = j

        second_order, waiting = None, False
        second_order_box = getattr(self, "chk_second_order", None)
        if links and second_order_box is not None:
            # "is True": the box of a test stub answers with a truthy mock.
            if second_order_box.isChecked() is True:
                second_order = SecondOrder(second_order_peaks, links, width_hz)
                # Opening a window must not start a calculation of any size.
                limit = 0 if getattr(self, "_restoring", False) else MAX_PAIRS_UNASKED
                waiting = (
                    len(links) > limit
                    and second_order.key not in self._second_order_cache()
                    and not getattr(self, "_second_order_asked", False)
                )
        if getattr(self, "btn_calculate", None) is not None:
            self.btn_calculate.setEnabled(waiting)
        if waiting:
            second_order = None

        # --- Plot range ---
        if self.chk_auto_x.isChecked():
            shifts_all_sim = [p[0] for p in peaks_to_simulate]
            min_s, max_s = min(shifts_all_sim), max(shifts_all_sim)
            padding = max(0.5, (max_s - min_s) * 0.15) if max_s > min_s else 5.0
            x_limit_max, x_limit_min = max_s + padding, min_s - padding
        else:
            x_limit_max, x_limit_min = self.spin_x_max.value(), self.spin_x_min.value()

        # Simulation range
        l_low = min(x_limit_min, x_limit_max) * spectrometer_freq
        l_high = max(x_limit_min, x_limit_max) * spectrometer_freq
        if l_low > l_high:
            l_low, l_high = l_high, l_low
        span = l_high - l_low
        if span == 0:
            span = 100
        l_low_sim = l_low - span * 0.1
        l_high_sim = l_high + span * 0.1

        # A grid coarser than the line width misses the Lorentzian maxima
        points = int(
            min(
                _MAX_POINTS,
                max(
                    _MIN_POINTS,
                    math.ceil((l_high_sim - l_low_sim) * _POINTS_PER_WIDTH / width_hz)
                    + 1,
                ),
            )
        )
        x_hz_grid = np.linspace(l_low_sim, l_high_sim, points)
        y_total = np.zeros_like(x_hz_grid)
        gamma = width_hz / 2.0

        # --- Multiplets, or plain Lorentzians when none is in view ---
        simulated = False
        if all_multiplets:
            extra = {} if second_order is None else {"second_order": second_order}
            y_sim = self._run_coupling_simulation(
                all_multiplets, x_hz_grid, width_hz, **extra
            )
            if y_sim is None:
                self._cancel_coupling_simulation(**{k: True for k in extra})
                return
            y_total = y_sim
            if np.max(y_total) >= 1e-9:
                simulated = True

        if not simulated:
            all_peaks = []
            for p in peaks_to_simulate:
                freq = p[0] * spectrometer_freq
                intensity = p[1]
                all_peaks.append((freq, intensity))

            if all_peaks:
                vs = np.array([p[0] for p in all_peaks])
                is_ = np.array([p[1] for p in all_peaks])
                chunk_size = 100
                for i in range(0, len(vs), chunk_size):
                    v_chunk = vs[i : i + chunk_size]
                    i_chunk = is_[i : i + chunk_size]
                    for v, inten in zip(v_chunk, i_chunk):
                        y_total += inten * (
                            gamma / (np.pi * ((x_hz_grid - v) ** 2 + gamma**2))
                        )

        # Normalise the heights
        max_p = max(p[1] for p in peaks_to_simulate) if peaks_to_simulate else 1.0
        if np.max(y_total) > 0:
            y_total = y_total / np.max(y_total) * max_p

        ax.plot(x_hz_grid / spectrometer_freq, y_total, "b-", linewidth=1.2)
        if waiting:
            ax.text(
                0.5,
                0.97,
                f"First order shown: {len(links)} coupled pairs. "
                'Press "Calculate" for the second order.',
                ha="center",
                va="top",
                fontsize=8,
                transform=ax.transAxes,
            )
        if np.max(y_total) > 0:
            ax.set_ylim(0, np.max(y_total) * 1.3)

        ax.set_xlim(x_limit_max, x_limit_min)
        ax.set_xlabel("Chemical Shift δ (ppm)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Intensity", fontsize=10, fontweight="bold")
        ax.tick_params(axis="both", which="major", labelsize=8)

        current_nucleus_title = self.current_nucleus
        display_nuc = self.get_nucleus_key(current_nucleus_title)
        ref_name_title = (
            self.combo_ref.currentText()
            if getattr(self, "combo_ref", None) is not None
            else "Custom"
        )

        ax.set_title(
            f"{display_nuc} NMR Spectrum", fontsize=12, fontweight="bold", pad=20
        )
        ref_text = f"Ref: {ref_name_title} (δ_ref = {self.delta_ref:.2f} ppm, σ_ref = {self.sigma_ref:.1f} ppm)"
        ax.text(
            0.5,
            1.02,
            ref_text,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=9,
        )

        ax.yaxis.set_visible(True)
        ax.grid(True, alpha=0.25, linestyle="--", axis="x", linewidth=0.8)
        ax.grid(True, alpha=0.15, linestyle=":", axis="y", linewidth=0.5)

        self.figure.tight_layout()

        # Redraw the highlight for the current selection
        if self.selected_peak_indices:
            self.highlight_selected_peaks()

        self.canvas.draw_idle()

    def update_selected_labels(self, is_external_sync=False):
        """Update 3D labels and spheres for all selected peaks"""
        # 1. Clear existing labels
        self.clear_atom_labels()

        # 2. Add labels for each selected peak
        all_peak_indices = set()

        for peak_idx in sorted(self.selected_peak_indices):
            if peak_idx < len(self.peaks_metadata):
                # Get metadata for this peak (shift, intensity, is_merged, atom_indices)
                peak_shift, _, is_merged, atom_indices = self.peaks_metadata[peak_idx]

                # Add label for each atom in this peak (handles both merged and individual)
                for atom_idx in atom_indices:
                    all_peak_indices.add(atom_idx)
                    # Find atom symbol from data
                    atom_item = next(
                        (d for d in self.data if d.get("atom_idx", None) == atom_idx),
                        None,
                    )
                    if atom_item:
                        atom_sym = atom_item.get("atom_sym", "?")
                        shift_text = None
                        if self._shift_labels_enabled():
                            # Per-atom original shift; for merged peaks show
                            # both the atom's own value and the merged
                            # (averaged) one.
                            own_delta = getattr(self, "delta_ref", 0.0) + (
                                getattr(self, "sigma_ref", 0.0)
                                - atom_item.get("shielding", 0.0)
                            )
                            if is_merged:
                                shift_text = f"δ {own_delta:.2f} → {peak_shift:.2f}"
                            else:
                                shift_text = f"δ {own_delta:.2f}"
                        self.add_atom_label(atom_idx, atom_sym, shift_text)

        # 3. Synchronize with Main Window
        if hasattr(self.parent_dlg, "mw"):
            mw = self.parent_dlg.mw

            # If this is a sync FROM 3D (user clicked in viewer), we should NOT clear the 3D selection!
            # We only clear it if the user clicked in the Graph (internal sync), to replace Green with Yellow.
            if not is_external_sync:
                # Ensure we don't have double spheres (Green + Yellow).
                # We clear the global selection so ONLY our internal Yellow spheres are visible.
                e3d = getattr(mw, "edit_3d_manager", None)
                if e3d:
                    e3d.selected_atoms_3d.clear()

                # CRITICAL: Update our sync tracker so the polling loop knows WE did this
                # and doesn't interpret the empty set as a user unselection.
                self._last_synced_mw_selection = frozenset()

                # Sync to MW if we are the originator (internal sync)
                e3d = getattr(mw, "edit_3d_manager", None)
                if e3d:
                    try:
                        e3d.update_3d_selection_display()
                    except (AttributeError, RuntimeError) as e:
                        logging.warning(
                            "NMR: could not sync the 3D selection display to the main window: %s",
                            e,
                        )

            # Draw yellow highlights for NMR selection
            self.draw_custom_nmr_highlights_3d(all_peak_indices)

            # Render once after all labels added
            v3d = getattr(self.parent_dlg.mw, "view_3d_manager", None)
            if v3d and hasattr(v3d, "plotter"):
                v3d.plotter.render()

    def _shift_labels_enabled(self):
        """Whether 3D labels should include chemical shift values.

        Uses an explicit isinstance-free truthiness contract: the checkbox may
        be absent on test fakes, in which case shifts stay hidden (the
        default).
        """
        chk = getattr(self, "chk_label_shifts", None)
        try:
            return bool(chk is not None and chk.isChecked())
        except (RuntimeError, AttributeError):
            return False

    def on_label_shifts_toggled(self):
        """Re-render the current selection's labels with/without shifts."""
        # is_external_sync=True: only refresh labels, never clear the 3D
        # selection the user may have made in the viewer.
        if self.selected_peak_indices:
            self.update_selected_labels(is_external_sync=True)

    def add_atom_label(self, atom_idx, atom_sym, shift_text=None):
        """Add a single atom label to 3D viewer.

        shift_text: optional second label line with the chemical shift
        (e.g. "δ 7.26" or, for merged peaks, "δ 7.10 → 7.26").
        """
        # Check if parent has plotter
        v3d = (
            getattr(self.parent_dlg.mw, "view_3d_manager", None)
            if hasattr(self.parent_dlg, "mw")
            else None
        )
        if not v3d or not hasattr(v3d, "plotter"):
            return

        # Get coordinates from 3D viewer to match current view
        if hasattr(v3d, "atom_positions_3d") and atom_idx < len(v3d.atom_positions_3d):
            pos = v3d.atom_positions_3d[atom_idx]
        else:
            # Fallback to parser data
            coords = self.parent_dlg.parser.data.get("coords", [])
            if not coords or atom_idx >= len(coords):
                return
            pos = coords[atom_idx]

        try:
            label_pos = [pos[0], pos[1], pos[2] + 0.4]  # Offset above atom

            label_text = f"{atom_sym}{atom_idx}"
            if shift_text:
                label_text += f"\n{shift_text}"

            label_name = f"nmr_label_{atom_idx}"
            actor = v3d.plotter.add_point_labels(
                [label_pos],
                [label_text],
                font_size=12,
                text_color="cyan",
                point_size=0,
                always_visible=True,
                bold=True,
                name=label_name,
            )
            self._atom_labels.append(actor)
            self._nmr_label_names.append(label_name)
        # C++ library boundary: RDKit/VTK/pyvista exceptions do not map to Python types
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.warning(
                "NMR: could not add the shift label for atom %d to the 3D view: %s",
                atom_idx,
                e,
            )

    def highlight_atom_in_3d(self, atom_idx, atom_sym):
        """Highlight selected atom with a label in 3D viewer (legacy - now uses update_selected_labels)"""
        # This is now handled by update_selected_labels

    def toggle_all_labels(self):
        """Toggle showing all atom labels on the spectrum graph"""
        show_all = self.chk_show_all_labels.isChecked()

        if show_all:
            # Enable show all mode (labels without red highlights)
            self.show_all_mode = True
            self.selected_peak_indices.clear()

            # Select all peaks to show labels
            # Use peaks_metadata length if available, otherwise displayed_data as fallback
            count = (
                len(self.peaks_metadata)
                if getattr(self, "peaks_metadata", None) is not None
                else len(self.displayed_data)
            )
            for i in range(count):
                self.selected_peak_indices.add(i)

            # Update graph with labels only (no red highlights)
            self.highlight_selected_peaks()

            # For "Show All", we also want to update the 3D view to reflect "All"
            # or at least clear the specific "red" selection we had.
            # If we want to show labels for ALL atoms in 3D:
            self.update_selected_labels()
        else:
            # Disable show all mode
            self.show_all_mode = False
            # Clear all selections (graph and 3D)
            self.clear_peak_selection()

    def clear_atom_labels(self):
        """Remove all atom labels and custom selection spheres from 3D viewer"""
        v3d = (
            getattr(self.parent_dlg.mw, "view_3d_manager", None)
            if hasattr(self.parent_dlg, "mw")
            else None
        )
        if not v3d or not hasattr(v3d, "plotter"):
            return

        plotter = v3d.plotter

        # 1. Clear custom NMR selection spheres by name (most reliable in PyVista)
        try:
            plotter.remove_actor("nmr_selection_highlights")
        except (RuntimeError, AttributeError, KeyError, ValueError) as e:
            logging.debug("NMR: could not remove the selection-highlight actor: %s", e)

        # 2. Clear labels by tracked name
        if getattr(self, "_nmr_label_names", None) is not None:
            for name in self._nmr_label_names:
                try:
                    plotter.remove_actor(name)
                except (RuntimeError, AttributeError, KeyError, ValueError) as e:
                    logging.debug("NMR: could not remove label actor %s: %s", name, e)
            self._nmr_label_names = []

        # 3. Fallback: Clear labels by list reference
        for actor in self._atom_labels:
            try:
                plotter.remove_actor(actor)
            except (RuntimeError, AttributeError, KeyError, ValueError) as e:
                logging.debug("NMR: could not remove a tracked atom-label actor: %s", e)
        self._atom_labels = []

        # 4. Clean up private spheres actor list
        if getattr(self, "_nmr_sphere_actors", None) is not None:
            for actor in self._nmr_sphere_actors:
                try:
                    plotter.remove_actor(actor)
                except (RuntimeError, AttributeError, KeyError, ValueError) as e:
                    logging.debug(
                        "NMR: could not remove a selection-sphere actor: %s", e
                    )
            self._nmr_sphere_actors = []

        try:
            plotter.render()
        except (RuntimeError, AttributeError, KeyError, ValueError) as e:
            logging.debug(
                "NMR: could not render the plotter after clearing atom labels: %s", e
            )

    def draw_custom_nmr_highlights_3d(self, atom_indices):
        """Draw yellow highlight spheres for selected atoms in 3D viewer"""
        mw = self.parent_dlg.mw if hasattr(self.parent_dlg, "mw") else None
        v3d = getattr(mw, "view_3d_manager", None) if mw else None
        if not v3d or not hasattr(v3d, "plotter"):
            return

        plotter = v3d.plotter

        # ALWAYS clear existing custom highlights first to prevent stacking/phantom spheres
        try:
            plotter.remove_actor("nmr_selection_highlights")
        except (RuntimeError, AttributeError, KeyError, ValueError) as e:
            logging.debug(
                "NMR: could not remove the previous selection-highlight actor: %s", e
            )

        # Clear tracker list to prevent stale references
        self._nmr_sphere_actors = []

        # If no indices provided, just render the cleared state and return
        if not atom_indices or not hasattr(v3d, "atom_positions_3d"):
            try:
                plotter.render()
            except (RuntimeError, AttributeError, KeyError, ValueError) as e:
                logging.debug(
                    "NMR: could not render the plotter after clearing highlights: %s", e
                )
            return

        indices = list(atom_indices)
        valid_indices = [
            i for i in indices if i < len(mw.view_3d_manager.atom_positions_3d)
        ]

        if not valid_indices:
            return

        try:
            # Get positions
            selected_positions = mw.view_3d_manager.atom_positions_3d[valid_indices]

            # Highlight sphere size: 40% (1.4x) relative to VDW radii per user request
            radii = []

            for i in valid_indices:
                try:
                    # Try to match the exact radius used by the 3D viewer
                    base_r = float(mw.view_3d_manager.glyph_source["radii"][i])
                    if base_r < 0.1:
                        raise ValueError("Radius too small")
                except (
                    RuntimeError,
                    AttributeError,
                    KeyError,
                    IndexError,
                    TypeError,
                    ValueError,
                ):
                    # Fallback to calculated radius if not available
                    atom_item = next(
                        (d for d in self.data if i == d.get("atom_idx", None)), None
                    )
                    sym = atom_item.get("atom_sym", "C") if atom_item else "C"
                    # Strip isotopes like "13C" -> "C"
                    clean_sym = re.sub(r"[^A-Za-z]", "", sym)
                    base_r = VDW_RADII.get(clean_sym, 0.4)

                # Use 1.4x scaling factor (40% larger)
                r = base_r * 1.4
                radii.append(r)

            # Create glyphs for highlights
            highlight_source = pv.PolyData(selected_positions)
            highlight_source["radii"] = np.array(radii)

            highlight_glyphs = highlight_source.glyph(
                scale="radii",
                geom=pv.Sphere(radius=1.0, theta_resolution=16, phi_resolution=16),
                orient=False,
            )

            # Add to plotter and track actor
            actor = plotter.add_mesh(
                highlight_glyphs,
                color="yellow",
                opacity=0.3,
                name="nmr_selection_highlights",
            )
            self._nmr_sphere_actors.append(actor)
            plotter.render()

        # C++ library boundary: RDKit/VTK/pyvista exceptions do not map to Python types
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.warning(
                "NMR: could not draw selection-highlight spheres for atoms %s: %s",
                atom_indices,
                e,
            )
