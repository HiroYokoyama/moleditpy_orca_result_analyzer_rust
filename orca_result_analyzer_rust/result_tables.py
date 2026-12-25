"""Windows that show parsed results as tables, one tab per section of the output.

``*_tabs`` functions turn ``OrcaParser.data`` into ``(title, headers, rows)``
tuples and return [] when the output has no such section, which is also how the
main window decides whether a menu entry is available.
"""

import csv
import logging
import os

from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
)

from .bond_analysis import _make_table
from .utils import get_default_export_path, notify

#: Atomic units of energy in kcal/mol, as ORCA uses it.
HARTREE_TO_KCAL = 627.5096080305927


def _num(value, digits=6):
    """*value* with *digits* decimals; "" for None."""
    return "" if value is None else f"{value:.{digits}f}"


def _energy_rows(entries, first=()):
    """[label, Eh, kcal/mol] rows, the kcal/mol as printed when ORCA prints it."""
    rows = []
    for e in entries:
        printed = e.get("kcal")
        kcal = f"{e['eh'] * HARTREE_TO_KCAL:.3f}" if printed is None else str(printed)
        rows.append(
            [e.get(k, "") for k in first] + [e["label"], f"{e['eh']:.9f}", kcal]
        )
    return rows


def electric_tabs(data):
    """Rotational constants, quadrupole moment and polarizabilities."""
    tabs = []
    rot = data.get("rotational_constants") or {}
    rows = [
        [f"{axis} ({unit})", _num(rot[key][i])]
        for key, unit in (("cm", "cm⁻¹"), ("mhz", "MHz"))
        if key in rot
        for i, axis in enumerate("ABC")
    ]
    if rows:
        tabs.append(("Rotational Constants", ["Constant", "Value"], rows))

    quad = data.get("quadrupole")
    if quad:
        headers = ["", "XX", "YY", "ZZ", "XY", "XZ", "YZ"]
        rows = [
            [label] + [_num(v) for v in quad[key]]
            for key, label in (
                ("total_au", "Total (a.u.)"),
                ("total_buckingham", "Total (Buckingham)"),
            )
            if key in quad
        ]
        rows += [
            [label] + [_num(v) for v in quad[key]] + [""] * 3
            for key, label in (
                ("diagonal_au", "Principal (a.u.)"),
                ("diagonal_buckingham", "Principal (Buckingham)"),
                ("traceless_buckingham", "Traceless principal (Buckingham)"),
            )
            if key in quad
        ]
        if "isotropic" in quad:
            rows.append(["Isotropic (a.u.)", _num(quad["isotropic"])] + [""] * 5)
        tabs.append(("Quadrupole Moment", headers, rows))

    rows = []
    for p in data.get("polarizabilities") or []:
        name = p["method"]
        if p["frequency"] is not None:
            name += f", ω = {p['frequency']:g} a.u."
        for axis, values in zip("xyz", p["tensor"]):
            rows.append([name, axis] + [_num(v) for v in values])
        rows.append([name, "principal"] + [_num(v) for v in p.get("principal", [])])
        rows.append([name, "isotropic", _num(p["isotropic"], 5), "", ""])
    if rows:
        tabs.append(("Polarizability (a.u.)", ["Calculation", "", "x", "y", "z"], rows))
    beta = data.get("hyperpolarizability")
    if beta:
        rows = [
            [a + b] + [_num(beta[a + b + c]) for c in "xyz"]
            for a in "xyz"
            for b in "xyz"
        ]
        tabs.append(("Hyperpolarizability (a.u.)", ["", "x", "y", "z"], rows))
    return tabs


def timing_tabs(data):
    """Time per module."""
    timings = data.get("timings")
    if not timings:
        return []
    rows = [
        [m["label"], _num(m["seconds"], 3), _num(m["percent"], 1)]
        for m in timings["modules"]
    ]
    if timings["total"]:
        rows.append(["Total run time", timings["total"], ""])
    return [("Timings", ["Module", "Time (s)", "%"], rows)]


def epr_tabs(data):
    """g-matrix, zero-field splitting, hyperfine, EFG / Moessbauer and exchange J."""
    tabs = []
    rows = []
    for g in data.get("g_matrices") or []:
        name = g["method"]
        for part in g["contributions"]:
            rows.append(
                [name, part["label"]] + [_num(v, 7) for v in part["values"]] + [""]
            )
        for key, label in (("g", "g"), ("shift", "Δg")):
            if key in g:
                rows.append(
                    [name, label]
                    + [_num(v, 7) for v in g[key]]
                    + [_num(g[f"{key}_iso"], 7)]
                )
    if rows:
        tabs.append(("g-Matrix", ["Method", "", "1", "2", "3", "Isotropic"], rows))

    rows = [
        [z["method"], z["title"], _num(z["D"]), _num(z.get("E_over_D"))]
        for z in data.get("zero_field_splitting") or []
    ]
    if rows:
        tabs.append(
            ("Zero-Field Splitting", ["Method", "Term", "D (cm⁻¹)", "E/D"], rows)
        )

    nuclei = data.get("epr_nuclei") or []
    rows = []
    for n in nuclei:
        atom = f"{n['atom_idx']} {n['atom_sym']}"
        isotope = f"{n.get('isotope', '')}{n['atom_sym']}"
        for label, values in n.get("a_parts", {}).items():
            rows.append(
                [atom, isotope, f"A({label})"] + [_num(v, 4) for v in values] + [""]
            )
        if "a" in n:
            rows.append(
                [atom, isotope, "A(total)"]
                + [_num(v, 4) for v in n["a"]]
                + [_num(n.get("a_iso"), 4)]
            )
    if rows:
        tabs.append(
            (
                "Hyperfine Coupling (MHz)",
                ["Atom", "Isotope", "", "1", "2", "3", "A(iso)"],
                rows,
            )
        )
    keys = ("e2qq_mhz", "eta", "quadrupole_splitting_mm_s", "rho0")
    rows = [
        [f"{n['atom_idx']} {n['atom_sym']}"]
        + [_num(v, 4) for v in n.get("efg", [None] * 3)]
        + [_num(n.get(k)) for k in keys]
        for n in nuclei
        if "efg" in n or "rho0" in n
    ]
    if rows:
        tabs.append(
            (
                "EFG / Mössbauer",
                [
                    "Atom",
                    "V1 (a.u.)",
                    "V2 (a.u.)",
                    "V3 (a.u.)",
                    "e²qQ (MHz)",
                    "η",
                    "ΔEQ (mm/s)",
                    "ρ(0) (a.u.)",
                ],
                rows,
            )
        )
    coupling = data.get("exchange_coupling")
    if coupling:
        tabs.append(
            (
                "Exchange Coupling J (H = -2J SA·SB)",
                ["Quantity", "Value", "Unit"],
                coupling["rows"],
            )
        )
    return tabs


def soc_tabs(data):
    """Spin-orbit matrix elements, corrected transitions and NTO pairs."""
    tabs = []
    rows = [
        [f"T{e['triplet']}", f"S{e['singlet']}"]
        + [f"{e[k][0]:.2f}, {e[k][1]:.2f}" for k in "zxy"]
        + [_num(e["norm"], 2)]
        for e in data.get("socme") or []
    ]
    if rows:
        tabs.append(
            (
                "⟨T|H_SO|S⟩ (cm⁻¹)",
                [
                    "Triplet",
                    "Singlet",
                    "Z (Re, Im)",
                    "X (Re, Im)",
                    "Y (Re, Im)",
                    "√Σ|·|²",
                ],
                rows,
            )
        )
    rows = [
        [
            f"{s['initial']} → {s['state']}",
            _num(s["energy_ev"], 4),
            _num(s["energy_cm"], 1),
            _num(s["energy_nm"], 1),
            _num(s["osc_len"], 9),
            _num(s["rot_len"], 5),
        ]
        for s in data.get("soc_states") or []
    ]
    if rows:
        tabs.append(
            (
                "SOC-Corrected Transitions",
                ["Transition", "eV", "cm⁻¹", "nm", "f (length)", "R (10⁻⁴⁰ cgs)"],
                rows,
            )
        )
    rows = [
        [
            s["state"],
            _num(s["energy_ev"], 3),
            f"{p['from']} → {p['to']}",
            _num(p["n"], 8),
        ]
        for s in data.get("nto") or []
        for p in s["pairs"]
    ]
    if rows:
        tabs.append(
            (
                "Natural Transition Orbitals",
                ["State", "eV", "Orbital pair", "Occupation n"],
                rows,
            )
        )
    return tabs


def solvation_tabs(data):
    """Solvation energy terms, the GSOLV summary and the model's settings."""
    solvation = data.get("solvation")
    if not solvation:
        return []
    tabs = []
    if solvation["gsolv"]:
        tabs.append(
            (
                "Solvation Free Energy",
                ["Term", "Eh", "kcal/mol"],
                _energy_rows([e for e in solvation["gsolv"] if e["kcal"] is not None])
                + [
                    [e["label"], f"{e['eh']:.9f}", ""]
                    for e in solvation["gsolv"]
                    if e["kcal"] is None
                ],
            )
        )
    energies = [{"label": k, "eh": v} for k, v in solvation["energies"].items()]
    if energies:
        tabs.append(
            ("Energy Terms", ["Term", "Eh", "kcal/mol"], _energy_rows(energies))
        )
    rows = [["Model", solvation["model"] or ""]]
    rows += [[k, v] for k, v in solvation["settings"].items()]
    tabs.append(("Model", ["Setting", "Value"], rows))
    return tabs


def interaction_tabs(data):
    """EDA-NOCV terms and channels, and the LED terms."""
    tabs = []
    eda = data.get("eda")
    if eda:
        headers = ["Term", "Eh", "kcal/mol"]
        tabs.append(("EDA", headers, _energy_rows(eda["terms"])))
        rows = []
        for spin in dict.fromkeys(n["spin"] for n in eda["nocv"]):
            name = f" {spin}" if spin else ""
            channels = [n for n in eda["nocv"] if n["spin"] == spin]
            rows += [
                [f"{k}{name}", _num(n["negative"]), _num(n["positive"])]
                + [_num(n[c], 2) for c in ("de", "dt", "dv")]
                for k, n in enumerate(channels, start=1)
            ]
            if spin in eda["nocv_sums"]:
                total = [_num(v, 2) for v in eda["nocv_sums"][spin]]
                rows.append([f"Sum{name}", "", ""] + total)
        if rows:
            tabs.append(
                (
                    "NOCV",
                    [
                        "Channel",
                        "Eigenvalue (-)",
                        "Eigenvalue (+)",
                        "ΔE (kcal/mol)",
                        "ΔT (kcal/mol)",
                        "ΔV (kcal/mol)",
                    ],
                    rows,
                )
            )
        if eda["fragments"]:
            tabs.append(("Fragment Energies", headers, _energy_rows(eda["fragments"])))
    led = data.get("led")
    if led:
        if led["interactions"]:
            tabs.append(
                (
                    "LED Interaction",
                    ["Fragments", "Term", "Eh", "kcal/mol"],
                    _energy_rows(led["interactions"], ("pair",)),
                )
            )
        tabs.append(
            (
                "LED Summary",
                ["Section", "Term", "Eh", "kcal/mol"],
                _energy_rows(led["summary"], ("section",)),
            )
        )
    return tabs


class ResultTableDialog(QDialog):
    """A window of tables that can be copied, or exported one tab at a time."""

    def __init__(self, parent, title, tabs, source=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(860, 520)
        self._tabs = list(tabs)
        self._source = source

        layout = QVBoxLayout(self)
        self.tab_widget = QTabWidget()
        for name, headers, rows in self._tabs:
            self.tab_widget.addTab(_make_table(headers, rows), name)
        layout.addWidget(self.tab_widget)
        layout.addWidget(QLabel("Ctrl+C copies the selection."))

        buttons = QHBoxLayout()
        btn_csv = QPushButton("Export Tab (CSV)")
        btn_csv.clicked.connect(self.save_csv)
        buttons.addWidget(btn_csv)
        buttons.addStretch()
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        buttons.addWidget(btn_close)
        layout.addLayout(buttons)

    def save_csv(self, _checked=False):
        """Export the current tab."""
        index = self.tab_widget.currentIndex()
        if not 0 <= index < len(self._tabs):
            return
        _name, headers, rows = self._tabs[index]
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Table",
            get_default_export_path(self._source, suffix="_table", extension=".csv"),
            "CSV Files (*.csv)",
        )
        if path and write_csv(self, path, headers, rows):
            notify(self, f"Table saved to: {os.path.basename(path)}", 5000)


def write_csv(owner, path, headers, rows):
    """Write a table to *path*; reports a failure and returns whether it worked."""
    try:
        # The BOM makes Excel read the units in the headers as UTF-8.
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            writer.writerows(rows)
    except OSError as e:
        logging.warning("Could not write %s: %s", path, e)
        QMessageBox.critical(owner, "Export Error", f"Could not save the table:\n{e}")
        return False
    return True
