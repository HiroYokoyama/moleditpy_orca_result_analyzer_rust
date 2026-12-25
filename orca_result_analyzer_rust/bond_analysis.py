"""Bond Analysis panel: Mayer bond orders and NBO results.

Tabs are shown only for the data present in the file:
  - Mayer bond orders
  - NBO orbitals (NATURAL BOND ORBITALS summary)
  - NBO second-order perturbation (donor -> acceptor E(2))
  - NBO population breakdown, natural electron configurations,
    NAO occupancies and NHO bond bending, with the Lewis / non-Lewis
    totals as a summary line above the tabs

Selecting a row highlights the relevant bond / atoms in the host 3D editor:
a Mayer bond row highlights that bond; an NBO orbital row highlights the
atom(s) it spans.
"""

import logging
import re

from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence


def _hyb_percent(hybrids):
    """Compact percent-only hybridization summary for the table column."""
    out = []
    for h in hybrids:
        seg = f"{h['atom_sym']} {h['s_pct']:.0f}s {h['p_pct']:.0f}p"
        if h.get("d_pct", 0.0) >= 1.0:
            seg += f" {h['d_pct']:.0f}d"
        out.append(seg)
    return "   ·   ".join(out)


def _shell_sort_key(label):
    """Order shell labels as 1s < 2s < 2p < 3s < 3p < 3d < 4f."""
    m = re.match(r"(\d+)([spdf])", label)
    if not m:
        return (99, 9, label)
    return (int(m.group(1)), "spdf".index(m.group(2)), label)


def _nbo_totals_text(totals):
    """The Lewis / non-Lewis summary line, from whichever totals were read.

    The non-Lewis total is printed on its own line in the NBO output, so an
    output cut off before it still has the Lewis total; the line then shows
    what is known instead of failing. Returns "" without a Lewis total.
    """
    if not totals or totals.get("lewis") is None:
        return ""
    spin = f" ({totals['spin']} spin set)" if totals.get("spin") else ""
    text = f"NBO Lewis structure{spin}: {totals['lewis']:.5f} e"
    if totals.get("lewis_pct") is not None:
        text += f" ({totals['lewis_pct']:.2f}%)"
    parts = [
        f"{label} {totals[key]:.5f}"
        for label, key in (
            ("valence", "valence_nonlewis"),
            ("Rydberg", "rydberg_nonlewis"),
        )
        if totals.get(key) is not None
    ]
    total = totals.get("total_nonlewis")
    if total is None and len(parts) == 2:
        total = totals["valence_nonlewis"] + totals["rydberg_nonlewis"]
    if total is not None:
        text += f" · non-Lewis: {total:.5f} e"
        if parts:
            text += f" ({' + '.join(parts)})"
    elif parts:
        text += f" · non-Lewis: {' + '.join(parts)}"
    return text


def _with_spin(headers, rows, entries):
    """Prefix a Spin column when the entries are an open-shell job's spin sets."""
    if not any(e.get("spin") for e in entries):
        return headers, rows
    return ["Spin"] + headers, [
        [e.get("spin", "")] + row for row, e in zip(rows, entries)
    ]


def _nbo_atom_number(hybrid):
    """NBO's own 1-based atom number for a hybrid, matching the orbital's label."""
    idx = hybrid.get("atom_idx")
    return idx + 1 if isinstance(idx, int) else "?"


def _dev(value):
    """Format a bond-bending deviation, '--' when NBO printed none."""
    return f"{value:.1f}" if value is not None else "--"


class _CopyableTable(QTableWidget):
    """Read-only table whose selection copies (Ctrl+C) as multi-line TSV text.

    Optionally distributes column widths by per-column weights (so e.g. the
    Hybridization column can be wider than the rest).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._col_weights = None

    def set_column_weights(self, weights):
        """Store the per-column width weights and re-apply them immediately."""
        self._col_weights = list(weights)
        self._apply_weights()

    def _apply_weights(self):
        """Resize each column proportionally to its stored weight."""
        if not self._col_weights:
            return
        total = sum(self._col_weights)
        if total <= 0:
            return
        width = self.viewport().width()
        for c, w in enumerate(self._col_weights):
            if c < self.columnCount():
                self.setColumnWidth(c, max(48, int(width * w / total)))

    def resizeEvent(self, event):
        """Re-apply the stored column weights when the table is resized."""
        super().resizeEvent(event)
        self._apply_weights()

    def keyPressEvent(self, event):
        """Copy the current selection as TSV on Ctrl+C, otherwise defer to Qt."""
        if event.matches(QKeySequence.StandardKey.Copy):
            self._copy_selection()
            return
        super().keyPressEvent(event)

    def _copy_selection(self):
        """Put the selected cells on the clipboard as tab-separated rows."""
        items = self.selectedItems()
        if not items:
            return
        rows = {}
        for it in items:
            rows.setdefault(it.row(), {})[it.column()] = it.text()
        lines = [
            "\t".join(cols[c] for c in sorted(cols)) for _, cols in sorted(rows.items())
        ]
        QApplication.clipboard().setText("\n".join(lines))


_TABLE_STYLE = """
    QTableWidget { gridline-color: #e6e6e6; background: #ffffff; }
    QTableWidget::item { padding: 7px 16px; }
    QTableWidget::item:selected { background: #cfe5ff; color: #000; }
    QHeaderView::section {
        background-color: #f3f3f3;
        padding: 7px 16px;
        border: none;
        border-bottom: 1px solid #cccccc;
        font-weight: bold;
    }
"""


def _make_table(headers, rows, weights=None):
    table = _CopyableTable(len(rows), len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.setStyleSheet(_TABLE_STYLE)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            item = QTableWidgetItem(str(value))
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            table.setItem(r, c, item)
    table.verticalHeader().setDefaultSectionSize(32)
    header = table.horizontalHeader()
    header.setHighlightSections(False)
    if weights:
        # Width distributed by weight (e.g. a wider Hybridization column).
        for c in range(len(headers)):
            header.setSectionResizeMode(c, QHeaderView.ResizeMode.Interactive)
        table.set_column_weights(weights)
    else:
        for c in range(len(headers)):
            header.setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch)
    return table


try:
    from rdkit.Chem import GetPeriodicTable

    _PERIODIC_TABLE = GetPeriodicTable()
except ImportError:
    _PERIODIC_TABLE = None

# Highlight halo radius as a fraction of the van der Waals radius.
_VDW_FRACTION = 0.40


def _vdw(sym):
    """van der Waals radius (Angstrom) for an element symbol, via RDKit."""
    if _PERIODIC_TABLE is not None:
        try:
            return _PERIODIC_TABLE.GetRvdw(sym)
        except (RuntimeError, AttributeError, ValueError):
            logging.debug(
                "vdW radius lookup failed for '%s'; using default", sym, exc_info=True
            )
    return 1.70


class BondAnalysisDialog(QDialog):
    """Dialog showing Mayer bond orders and NBO results with 3D highlighting."""

    def __init__(self, parent, data):
        super().__init__(parent)
        self.parent_dlg = parent  # OrcaResultAnalyzerDialog (has .mw, .parser)
        self.setWindowTitle("Bond Analysis")
        self.resize(900, 640)

        self._actors = []
        self._mbo = data.get("mayer_bond_orders", [])
        self._nbo = data.get("nbo_orbitals", [])
        pert = data.get("nbo_perturbation", [])

        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        # Switching tabs clears any active 3D highlight.
        tabs.currentChanged.connect(lambda _i: self._clear_highlight())

        if self._mbo:
            rows = [
                [
                    f"{b['atom_idx1']} {b['atom_sym1']}",
                    f"{b['atom_idx2']} {b['atom_sym2']}",
                    f"{b['order']:.4f}",
                ]
                for b in self._mbo
            ]
            t = _make_table(["Atom 1", "Atom 2", "Bond Order"], rows)
            t.itemSelectionChanged.connect(lambda tbl=t: self._on_mayer_selected(tbl))
            tabs.addTab(t, f"Mayer Bond Orders ({len(self._mbo)})")

        if self._nbo:
            rows = [
                [
                    str(o["index"]),
                    o["type"],
                    " ".join(o["atoms"].split()),
                    f"{o['occupancy']:.5f}",
                    f"{o['energy']:.5f}",
                    _hyb_percent(o.get("hybrids", [])),
                ]
                for o in self._nbo
            ]
            headers, rows = _with_spin(
                ["#", "Type", "Atoms", "Occupancy", "Energy (Eh)", "Hybridization"],
                rows,
                self._nbo,
            )
            weights = [1, 1, 1.2, 1, 1, 2.5]
            t = _make_table(headers, rows, weights=[0.8] * (len(headers) - 6) + weights)
            t.itemSelectionChanged.connect(lambda tbl=t: self._on_nbo_selected(tbl))
            t.cellDoubleClicked.connect(lambda r, _c: self._show_nbo_detail(r))
            tabs.addTab(t, f"NBO Orbitals ({len(self._nbo)})")

        if pert:
            rows = [
                [
                    p["donor"],
                    p["acceptor"],
                    f"{p['e2_kcal']:.2f}",
                    f"{p['e_diff']:.2f}",
                    f"{p['fock']:.3f}",
                ]
                for p in pert
            ]
            tabs.addTab(
                _make_table(
                    *_with_spin(
                        [
                            "Donor NBO",
                            "Acceptor NBO",
                            "E(2) kcal/mol",
                            "ΔE a.u.",
                            "F a.u.",
                        ],
                        rows,
                        pert,
                    )
                ),
                f"NBO E(2) ({len(pert)})",
            )

        population = data.get("nbo_population", [])
        if population:
            rows = [
                [
                    f"{p['index']} {p['element']}",
                    f"{p['charge']:.5f}",
                    f"{p['core']:.5f}",
                    f"{p['valence']:.5f}",
                    f"{p['rydberg']:.5f}",
                    f"{p['total']:.5f}",
                ]
                for p in population
            ]
            tabs.addTab(
                _make_table(
                    ["Atom", "Charge", "Core", "Valence", "Rydberg", "Total"], rows
                ),
                f"NBO Population ({len(population)})",
            )

        configs = data.get("nbo_configurations", [])
        if configs:
            shells = sorted(
                {s for c in configs for s in c["orbitals"]}, key=_shell_sort_key
            )
            rows = [
                [f"{c['index']} {c['element']}"]
                + [
                    f"{c['orbitals'][s]:.2f}" if s in c["orbitals"] else ""
                    for s in shells
                ]
                for c in configs
            ]
            tabs.addTab(
                _make_table(["Atom"] + shells, rows),
                f"NBO Configurations ({len(configs)})",
            )

        nao = data.get("nbo_nao", [])
        if nao:
            rows = [
                [
                    str(r["index"]),
                    f"{r['atom']} {r['element']}",
                    r["lang"],
                    f"{r['kind']}( {r['ao']})",
                    f"{r['occupancy']:.5f}",
                    f"{r['energy']:.5f}" if r["energy"] is not None else "",
                ]
                for r in nao
            ]
            tabs.addTab(
                _make_table(
                    ["NAO", "Atom", "l", "Type (AO)", "Occupancy", "Energy (Eh)"],
                    rows,
                ),
                f"NAO ({len(nao)})",
            )

        bending = data.get("nbo_bending", [])
        if bending:
            rows = [
                [
                    f"{b['type']} " + "- ".join(f"{s} {n}" for s, n in b["atoms"]),
                    _dev(b["loc_theta"]),
                    _dev(b["loc_phi"]),
                    _dev(b["h1_theta"]),
                    _dev(b["h1_phi"]),
                    _dev(b["h1_dev"]),
                    _dev(b["h2_theta"]),
                    _dev(b["h2_phi"]),
                    _dev(b["h2_dev"]),
                ]
                for b in bending
            ]
            tabs.addTab(
                _make_table(
                    *_with_spin(
                        [
                            "NBO",
                            "Loc θ",
                            "Loc φ",
                            "H1 θ",
                            "H1 φ",
                            "H1 dev",
                            "H2 θ",
                            "H2 φ",
                            "H2 dev",
                        ],
                        rows,
                        bending,
                    )
                ),
                f"Bond Bending ({len(bending)})",
            )

        if tabs.count() == 0:
            layout.addWidget(QLabel("No bond-analysis data found."))
        else:
            hint = QLabel(
                "Select a row to highlight it in 3D · double-click an NBO row "
                "for raw values · Ctrl+C to copy."
            )
            hint.setStyleSheet("color:#777; font-size:9pt;")
            layout.addWidget(hint)
            totals_text = "\n".join(
                text
                for text in (
                    _nbo_totals_text(data.get("nbo_totals")),
                    _nbo_totals_text(data.get("nbo_totals_beta")),
                )
                if text
            )
            if totals_text:
                summary = QLabel(totals_text)
                summary.setStyleSheet("color:#444; font-size:9.5pt;")
                layout.addWidget(summary)
            layout.addWidget(tabs)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

    # ----- 3D highlighting -------------------------------------------------

    def _coords(self):
        parser = getattr(self.parent_dlg, "parser", None)
        if parser is None:
            return []
        return parser.data.get("coords", [])

    def _atoms(self):
        parser = getattr(self.parent_dlg, "parser", None)
        if parser is None:
            return []
        return parser.data.get("atoms", [])

    def _halo_radius(self, idx, atoms):
        sym = atoms[idx] if 0 <= idx < len(atoms) else "C"
        return _VDW_FRACTION * _vdw(sym)

    def _plotter(self):
        mw = getattr(self.parent_dlg, "mw", None)
        if mw is None or not hasattr(mw, "plotter"):
            return None
        return mw.plotter

    def _clear_highlight(self):
        plotter = self._plotter()
        if plotter is None:
            self._actors = []
            return
        for actor in self._actors:
            try:
                plotter.remove_actor(actor)
            except (RuntimeError, AttributeError, KeyError, ValueError) as e:
                logging.debug("Could not remove a bond-highlight actor: %s", e)
        self._actors = []
        try:
            plotter.render()
        except (RuntimeError, AttributeError, KeyError, ValueError) as e:
            logging.debug(
                "Could not render the plotter after clearing bond highlights: %s", e
            )

    def _highlight_atoms(self, indices):
        self._clear_highlight()
        plotter = self._plotter()
        coords = self._coords()
        atoms = self._atoms()
        if plotter is None or not coords:
            return
        try:
            import pyvista as pv

            for idx in indices:
                if 0 <= idx < len(coords):
                    sphere = pv.Sphere(
                        radius=self._halo_radius(idx, atoms), center=coords[idx]
                    )
                    self._actors.append(
                        plotter.add_mesh(sphere, color="yellow", opacity=0.4)
                    )
            plotter.render()
        except (ImportError, RuntimeError, AttributeError, IndexError) as e:
            logging.warning(
                "Bond analysis: could not highlight atoms %s in the 3D view: %s",
                indices,
                e,
            )

    def _highlight_bond(self, i, j):
        self._clear_highlight()
        plotter = self._plotter()
        coords = self._coords()
        atoms = self._atoms()
        if plotter is None or not coords:
            return
        if not (0 <= i < len(coords) and 0 <= j < len(coords)):
            return
        try:
            import pyvista as pv

            p1, p2 = coords[i], coords[j]
            tube = pv.Line(p1, p2).tube(radius=0.12)
            self._actors.append(plotter.add_mesh(tube, color="yellow", opacity=0.7))
            for idx, p in ((i, p1), (j, p2)):
                sphere = pv.Sphere(radius=self._halo_radius(idx, atoms), center=p)
                self._actors.append(
                    plotter.add_mesh(sphere, color="orange", opacity=0.4)
                )
            plotter.render()
        except (ImportError, RuntimeError, AttributeError, IndexError) as e:
            logging.warning(
                "Bond analysis: could not highlight the bond %d-%d in the 3D view: %s",
                i,
                j,
                e,
            )

    @staticmethod
    def _single_selected_row(table):
        """Return the row index iff exactly one row is selected, else None.

        Multi-row selections (used for copy) clear the 3D highlight rather than
        showing an ambiguous single one.
        """
        rows = table.selectionModel().selectedRows()
        return rows[0].row() if len(rows) == 1 else None

    def _on_mayer_selected(self, table):
        row = self._single_selected_row(table)
        if row is None:
            self._clear_highlight()
            return
        if 0 <= row < len(self._mbo):
            b = self._mbo[row]
            self._highlight_bond(b["atom_idx1"], b["atom_idx2"])

    def _on_nbo_selected(self, table):
        row = self._single_selected_row(table)
        if row is None:
            self._clear_highlight()
            return
        if 0 <= row < len(self._nbo):
            self._highlight_atoms(self._nbo[row].get("atom_indices", []))

    def _show_nbo_detail(self, row):
        """Popup with the raw per-atom hybridization values for one NBO."""
        if not (0 <= row < len(self._nbo)):
            return
        o = self._nbo[row]
        spin = f"  [{o['spin']} spin set]" if o.get("spin") else ""
        lines = [
            f"NBO #{o['index']}:  {o['type']}  ({o['atoms']}){spin}",
            f"Occupancy: {o['occupancy']:.5f}    Energy: {o['energy']:.5f} Eh",
        ]
        hybrids = o.get("hybrids", [])
        if hybrids:
            lines.append("")
            lines.append("Hybridization (%):")
            for h in hybrids:
                weight = f"  weight {h['weight_pct']:.2f}%" if "weight_pct" in h else ""
                lines.append(
                    f"  {h['atom_sym']} {_nbo_atom_number(h)}:"
                    f"  s {h['s_pct']:.2f}%,  p {h['p_pct']:.2f}%,"
                    f"  d {h['d_pct']:.2f}%   [{h['label']}]{weight}"
                )
            if any(h.get("raw") for h in hybrids):
                lines.append("")
                lines.append("Raw (from ORCA output):")
                for h in hybrids:
                    if h.get("raw"):
                        lines.append(
                            f"  {h['atom_sym']} {_nbo_atom_number(h)}:  {h['raw']}"
                        )
        QMessageBox.information(self, f"NBO #{o['index']} detail", "\n".join(lines))

    def reject(self):
        """Route Esc through close() so closeEvent cleanup always runs."""
        # Esc must run closeEvent cleanup (QDialog.reject only hides)
        self.close()

    def closeEvent(self, event):
        """Clear any active 3D highlight before the dialog closes."""
        self._clear_highlight()
        # accept() not super().closeEvent(): QDialog.closeEvent calls reject(),
        # which is routed back through close() and would recurse.
        event.accept()
