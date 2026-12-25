"""Conformers of a GOAT run: Boltzmann populations and their structures in the 3D view."""

import os

from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from .bond_analysis import _make_table
from .result_tables import write_csv
from .utils import get_default_export_path, notify

HEADERS = [
    "Conformer",
    "ΔE (kcal/mol)",
    "Degeneracy",
    "Population (%)",
    "Cumulative (%)",
]


class ConformerDialog(QDialog):
    """The final ensemble; selecting a row draws that conformer."""

    def __init__(self, parent, conformers, source=None):
        super().__init__(parent)
        self.owner = parent
        self.conformers = conformers
        self._source = source
        self.setWindowTitle("Conformers (GOAT)")
        self.resize(640, 560)

        self.rows = [
            [
                r["index"],
                f"{r['energy_kcal']:.3f}",
                r["degeneracy"],
                f"{r['percent']:.2f}",
                f"{r['cumulative']:.2f}",
            ]
            for r in conformers["rows"]
        ]
        layout = QVBoxLayout(self)
        if conformers["structures"]:
            text = "Select a conformer to draw it in the 3D view."
        elif conformers.get("mismatch"):
            text = (
                f"{conformers['file']} beside the output is of another run or "
                "incomplete, so the conformers cannot be drawn."
            )
        else:
            text = (
                f"Keep {conformers['file'] or 'the .finalensemble.xyz file'} beside the "
                "output to draw the conformers."
            )
        hint = QLabel(text)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.table = _make_table(HEADERS, self.rows)
        self.table.itemSelectionChanged.connect(self.on_selected)
        layout.addWidget(self.table)
        for label, value in conformers["notes"]:
            layout.addWidget(QLabel(f"{label}: {value}"))

        buttons = QHBoxLayout()
        btn_csv = QPushButton("Export CSV")
        btn_csv.clicked.connect(self.save_csv)
        buttons.addWidget(btn_csv)
        buttons.addStretch()
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        buttons.addWidget(btn_close)
        layout.addLayout(buttons)

    def on_selected(self):
        """Draw the conformer of the current row."""
        row = self.table.currentRow()
        structures = self.conformers["structures"]
        if 0 <= row < len(structures) and self.owner is not None:
            frame = structures[row]
            self.owner.load_structure_3d(structure=(frame["atoms"], frame["coords"]))

    def save_csv(self, _checked=False):
        """Export the table."""
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Conformers",
            get_default_export_path(self._source, "_conformers", ".csv"),
            "CSV Files (*.csv)",
        )
        if path and write_csv(self, path, HEADERS, self.rows):
            notify(self, f"Table saved to: {os.path.basename(path)}", 5000)
