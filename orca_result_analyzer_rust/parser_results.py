"""Parsing mixin for results shown as tables: EPR, SOC, solvation, EDA, LED, GOAT, ESD.

Values are kept as ORCA prints them. The only derived one is the size of a
spin-orbit matrix element, the root of the sum of its squared components.
"""

import logging
import os
import re

_FLOAT = r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?"
_FLOATS = re.compile(_FLOAT)
_RULE = re.compile(r"^\s*-{10,}\s*$")
#: hc in eV·nm.
EV_NM = 1239.84193


def _floats(text):
    """Every decimal number in *text*."""
    return [float(x) for x in _FLOATS.findall(text)]


def read_multi_xyz(path):
    """[{"energy", "atoms", "coords"}] from a multi-structure XYZ file.

    The energy is the first number of the comment line, or None. Returns []
    when the file cannot be read as XYZ.
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError as e:
        logging.warning("Could not read %s: %s", path, e)
        return []
    frames = []
    i = 0
    try:
        while i < len(lines):
            if not lines[i].strip():
                i += 1
                continue
            n = int(lines[i])
            rows = [line.split() for line in lines[i + 2 : i + 2 + n]]
            if n < 1 or len(rows) != n:
                raise ValueError("truncated frame")
            energy = _floats(lines[i + 1])
            frames.append(
                {
                    "energy": energy[0] if energy else None,
                    "atoms": [r[0] for r in rows],
                    "coords": [tuple(float(v) for v in r[1:4]) for r in rows],
                }
            )
            i += 2 + n
    except (IndexError, ValueError) as e:
        logging.warning("%s is not a complete XYZ file: %s", path, e)
        return []
    return frames


def read_esd_spectrum(path, unit=None):
    """{"energy", "total", "fc", "ht"} columns of an ORCA .spectrum file, or None.

    The energy is returned in cm-1. *unit* is the one of the file: "CM-1", "NM" or
    "EV", as in ORCA's UNIT keyword; without it, it is told from the numbers.
    "parts" names the last two columns, which are not FC and HT in a Raman spectrum.
    """
    columns = {"energy": [], "total": [], "fc": [], "ht": []}
    parts = ["FC", "HT"]
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            named = re.findall(r"Intensity(\w+)", next(fh, ""))
            if len(named) == 2:
                parts = named
            for line in fh:
                values = [float(v) for v in line.split()]
                if not values:
                    continue
                if len(values) < 2:
                    raise ValueError("too few columns")
                values += [0.0] * (4 - len(values))
                for key, value in zip(columns, values):
                    columns[key].append(value)
    except (OSError, ValueError) as e:
        logging.warning("Could not read the spectrum %s: %s", path, e)
        return None
    if not columns["energy"]:
        return None
    unit = unit or _axis_unit(columns["energy"])
    if unit == "EV":
        columns["energy"] = [v * 1e7 / EV_NM for v in columns["energy"]]
    elif unit == "NM":
        columns["energy"] = [1e7 / v if v > 0 else 0.0 for v in columns["energy"]]
    columns["parts"] = parts
    return columns


def _axis_unit(values):
    """Unit of the x axis of a .spectrum file, which does not name it.

    ORCA computes the spectrum at even steps of energy, so uneven ones are
    wavelengths; 100 eV would be 800,000 cm-1.
    """
    if max(values) < 100.0:
        return "EV"
    steps = [abs(b - a) for a, b in zip(values, values[1:])]
    return "NM" if steps and max(steps) > 1.01 * min(steps) else "CM-1"


class _ResultTablesParsingMixin:
    """Sections of the output that are shown as tables."""

    def _headings(self, text, pattern=None):
        """Indices of the lines containing *text* (and matching *pattern*)."""
        found = [i for i, line in enumerate(self.lines) if text in line]
        if pattern is None:
            return found
        rx = re.compile(pattern)
        return [i for i in found if rx.search(self.lines[i])]

    def _beside(self, name):
        """Path of the file *name* next to the output, or None if there is none."""
        if not self.filename or not name:
            return None
        path = os.path.join(
            os.path.dirname(os.path.abspath(self.filename)), os.path.basename(name)
        )
        return path if os.path.isfile(path) else None

    # -- electric properties and rotation ---------------------------------

    def parse_orbital_geometry(self):
        """Whether the listed orbitals belong to an earlier geometry than the last.

        An unfinished optimization has printed them for an earlier cycle only.
        """
        self.data["mo_geometry_outdated"] = False
        first = getattr(self, "_mo_start", None)
        starts = self._headings("CARTESIAN COORDINATES (ANGSTROEM)")
        before = [s for s in starts if first is not None and s < first]
        if not before or before[-1] == starts[-1]:
            return

        def read(start):
            rows = []
            for line in self.lines[start + 2 :]:
                values = _floats(line)
                if len(values) < 3:
                    break
                rows.append(values[-3:])
            return rows

        old, new = read(before[-1]), read(starts[-1])
        self.data["mo_geometry_outdated"] = len(old) != len(new) or any(
            abs(a - b) > 1e-4 for p, q in zip(old, new) for a, b in zip(p, q)
        )

    def parse_nuclear_charges(self):
        """Nuclear charges as used, reduced where an ECP replaces the core."""
        self.data["nuclear_charges"] = []
        starts = self._headings("CARTESIAN COORDINATES (A.U.)")
        if not starts:
            return
        charges = []
        for line in self.lines[starts[-1] + 3 :]:
            m = re.match(r"^\s*\d+\s*[A-Za-z]+:?\s+(\d+\.\d+)\*?\s", line)
            if not m:
                break
            charges.append(float(m.group(1)))
        self.data["nuclear_charges"] = charges

    def parse_electric_properties(self):
        """Rotational constants, quadrupole moment and (hyper)polarizabilities."""
        self.data["rotational_constants"] = None
        self.data["quadrupole"] = None
        self.data["polarizabilities"] = []
        self.data["hyperpolarizability"] = None

        constants = {}
        for line in self.lines:
            if line.lstrip().startswith("Rotational constants in"):
                head, _colon, tail = line.partition(":")
                values = _floats(tail)
                if len(values) == 3:
                    constants["mhz" if "MHz" in head else "cm"] = values
        self.data["rotational_constants"] = constants or None

        for start in self._headings("QUADRUPOLE MOMENT", r"^\s*QUADRUPOLE MOMENT\s*$"):
            entry = self._read_quadrupole(start)
            if entry:
                self.data["quadrupole"] = entry

        found = {}
        for start in self._headings(
            "POLARIZABILITY TENSOR",
            r"^\s*(STATIC|DYNAMIC) POLARIZABILITY TENSOR \(Dipole/Dipole\)",
        ):
            entry = self._read_polarizability(start)
            if entry:
                key = (entry["method"], entry["density"], entry["frequency"])
                found.pop(key, None)
                found[key] = entry
        self.data["polarizabilities"] = list(found.values())

        component = re.compile(
            r"^\s*\(\s*([xyz]) ([xyz]) ([xyz])\s*\):\s*(" + _FLOAT + ")"
        )
        for start in self._headings("STATIC HYPERPOLARIZABILITY TENSOR"):
            values = {}
            for line in self.lines[start : start + 60]:
                m = component.match(line)
                if m:
                    values["".join(m.group(1, 2, 3))] = float(m.group(4))
            if len(values) == 27:
                self.data["hyperpolarizability"] = values

    def _read_quadrupole(self, start):
        entry = {}
        diagonal = False
        for line in self.lines[start + 1 : start + 40]:
            if "agonalized tensor" in line:
                diagonal = True
            elif "sotropic quadrupole" in line:
                values = _floats(line)
                if values:
                    entry["isotropic"] = values[0]
                break
            values = _floats(line)
            if not diagonal and len(values) == 6:
                if "TOT" in line:
                    entry["total_au"] = values
                elif "Buckingham" in line:
                    entry["total_buckingham"] = values
            elif diagonal and len(values) == 3 and "(" in line:
                key = "traceless" if "traceless" in line else "diagonal"
                unit = "au" if "a.u." in line else "buckingham"
                entry[f"{key}_{unit}"] = values
        return entry if "total_au" in entry else None

    def _read_polarizability(self, start):
        entry = {"method": "", "density": "", "frequency": None}
        rows = []
        for i in range(start + 1, min(start + 45, len(self.lines))):
            line = self.lines[i]
            if "real frequency" in line:
                values = _floats(line)
                if not values:  # overflowed to asterisks
                    return None
                entry["frequency"] = values[0]
            elif line.startswith("Method "):
                entry["method"] = line.split(":", 1)[1].strip()
            elif line.startswith("Type of density"):
                entry["density"] = line.split(":", 1)[1].strip()
            elif "raw cartesian tensor" in line.lower():
                rows = [_floats(row) for row in self.lines[i + 1 : i + 4]]
            elif "diagonalized tensor" in line.lower():
                entry["principal"] = _floats("".join(self.lines[i + 1 : i + 2]))
            elif "sotropic polarizability" in line:
                values = _floats(line)
                if values:
                    entry["isotropic"] = values[0]
                break
        if len(rows) != 3 or any(len(r) != 3 for r in rows) or "isotropic" not in entry:
            return None
        entry["tensor"] = rows
        return entry

    # -- EPR, Moessbauer and exchange coupling ----------------------------

    def parse_epr(self):
        """g-matrices, zero-field splittings, hyperfine / EFG tensors and J couplings."""
        self.data["g_matrices"] = []
        self.data["zero_field_splitting"] = []
        self.data["epr_nuclei"] = []
        self.data["exchange_coupling"] = None

        level = coupling = ""
        for i, line in enumerate(self.lines):
            if not any(t in line for t in ("QDPT", "G-MATRIX", "ZERO-FIELD")):
                continue
            m = re.match(r"^\s*Doing QDPT with (?:ONLY )?(SOC.*?)!", line)
            if m:
                coupling = m.group(1).replace(" AND ", " + ")
                continue
            m = re.match(r"^\s*QDPT WITH (\S+) DIAGONAL ENERGIES", line)
            if m:
                level = m.group(1)
            elif re.match(r"^\s*ELECTRONIC G-MATRIX", line):
                entry = self._read_g_matrix(i)
                if entry:
                    # A "Method" line belongs to a response property, also when it
                    # follows the QDPT of the same job.
                    if not entry["method"]:
                        entry["method"] = ", ".join(t for t in (level, coupling) if t)
                    self.data["g_matrices"].append(entry)
            elif re.match(r"^\s*ZERO-FIELD[- ]SPLITTING\s*$", line):
                entry = self._read_zfs(i)
                if entry:
                    entry["method"] = entry["method"] or level
                    self.data["zero_field_splitting"].append(entry)

        starts = self._headings("ELECTRIC AND MAGNETIC HYPERFINE STRUCTURE")
        if starts:
            self.data["epr_nuclei"] = self._read_hyperfine(starts[-1])
        for start in self._headings("BROKEN SYMMETRY MAGNETIC COUPLING ANALYSIS"):
            self._read_exchange_coupling(start)

    def _read_g_matrix(self, start):
        entry = {
            "title": self.lines[start].strip(),
            "method": "",
            "contributions": [],
        }
        for line in self.lines[start + 1 : start + 60]:
            stripped = line.strip()
            if line.startswith("Method "):
                entry["method"] = line.split(":", 1)[1].strip()
            elif stripped.startswith("Orientation"):
                break
            m = re.match(r"^\s*(g\w*(?:\(\w+\))?|Delta-g)\s+(.*)$", line)
            values = _floats(m.group(2)) if m else _floats(line)
            if m and m.group(1) == "g(tot)" and len(values) == 4:
                entry["g"], entry["g_iso"] = values[:3], values[3]
            elif m and m.group(1) == "Delta-g" and len(values) == 4:
                entry["shift"], entry["shift_iso"] = values[:3], values[3]
            elif m and len(values) == 3:
                entry["contributions"].append({"label": m.group(1), "values": values})
            elif "iso =" in line and len(values) == 4:
                # The effective-Hamiltonian print: factors first, then shifts.
                key = "g" if "g" not in entry else "shift"
                entry[key], entry[f"{key}_iso"] = values[:3], values[3]
        return entry if "g" in entry else None

    def _read_zfs(self, start):
        entry = {"title": "", "method": ""}
        following = self.lines[start + 1].strip() if start + 1 < len(self.lines) else ""
        if following and not _RULE.match(following):
            entry["title"] = following
        for line in self.lines[start + 1 : start + 120]:
            if line.startswith("Method "):
                entry["method"] = line.split(":", 1)[1].strip()
            m = re.match(r"^\s*(D|E/D)\s*=\s*(" + _FLOAT + ")", line)
            if m:
                entry["D" if m.group(1) == "D" else "E_over_D"] = float(m.group(2))
                if m.group(1) == "E/D":
                    break
        return entry if "D" in entry else None

    def _read_hyperfine(self, start):
        nuclei = []
        header = re.compile(r"^\s*Nucleus\s+(\d+)\s*([A-Z][a-z]?)\s*:")
        nucleus = None
        for line in self.lines[start + 1 :]:
            m = header.match(line)
            if m:
                nucleus = {"atom_idx": int(m.group(1)), "atom_sym": m.group(2)}
                isotope = re.search(r"(?:Isotope|ISTP)=\s*(\d+)", line)
                if isotope:
                    nucleus["isotope"] = int(isotope.group(1))
                nuclei.append(nucleus)
                continue
            if "coupling calculation done" in line or "SUGGESTED CITATIONS" in line:
                break
            if nucleus is None:
                continue
            values = _floats(line)
            m = re.match(r"^\s*A\((\w+)\)\s", line)
            if m and len(values) >= 3:
                if m.group(1).upper() == "TOT":
                    nucleus["a"] = values[:3]
                    if len(values) > 3:
                        nucleus["a_iso"] = values[3]
                else:
                    nucleus.setdefault("a_parts", {})[m.group(1)] = values[:3]
            elif re.match(r"^\s*V\(Tot\)", line) and len(values) == 3:
                nucleus["efg"] = values
            elif re.match(r"^\s*e\*\*2qQ\s*=", line) and values:
                nucleus["e2qq_mhz"] = values[0]
            elif re.match(r"^\s*eta\s*=", line) and values:
                nucleus["eta"] = values[0]
            elif "Delta-EQ=" in line and "mm/s" in line and values:
                nucleus["quadrupole_splitting_mm_s"] = values[-1]
            elif "RHO(0)=" in line and values:
                nucleus["rho0"] = values[0]
        return nuclei

    def _read_exchange_coupling(self, start):
        entry = {"rows": []}
        for line in self.lines[start + 1 : start + 30]:
            m = re.match(
                r"^(S\(High-Spin\)|<S\*\*2>\(\S+\)|E\(High-Spin\)|E\(BrokenSym\))"
                r"\s*=\s*(" + _FLOAT + r")\s*(Eh)?",
                line,
            )
            if m:
                entry["rows"].append([m.group(1), m.group(2), m.group(3) or ""])
            m = re.search(
                r"J\((\d)\)\s*=\s*(" + _FLOAT + r")\s*cm\*\*-1\s*\((.*)\)", line
            )
            if m:
                entry[f"j{m.group(1)}"] = float(m.group(2))
                entry["rows"].append([f"J({m.group(1)})", m.group(2), "cm⁻¹"])
        if "j1" in entry:
            self.data["exchange_coupling"] = entry

    # -- spin-orbit coupling and natural transition orbitals --------------

    def parse_soc(self):
        """Spin-orbit matrix elements and spin-orbit corrected spectra of TD-DFT/CASSCF."""
        self.data["socme"] = []
        self.data["soc_states"] = []

        row = re.compile(r"^\s*(\d+)\s+(\d+)\s+\(")
        starts = self._headings("CALCULATED SOCME BETWEEN TRIPLETS AND SINGLETS")
        if starts:
            for line in self.lines[starts[-1] + 2 :]:
                m = row.match(line)
                values = _floats(line)
                if m and len(values) == 6:
                    entry = {"triplet": int(m.group(1)), "singlet": int(m.group(2))}
                    entry["z"], entry["x"], entry["y"] = (
                        values[0:2],
                        values[2:4],
                        values[4:6],
                    )
                    entry["norm"] = sum(v * v for v in values) ** 0.5
                    self.data["socme"].append(entry)
                elif self.data["socme"]:
                    break

        states, seen = {}, set()
        for i in self._headings(
            "SOC CORRECTED", r"^\s*SOC CORRECTED (ABSORPTION|CD) SPECTRUM"
        ):
            title = self.lines[i].upper()
            # The multipole and semi-classical tables hold other strengths, or the
            # dipole ones with fewer decimals.
            if "COMBINED" in title or "CLASSICAL" in title:
                continue
            kind = "rot" if " CD " in title else "osc"
            key = f"{kind}_{'vel' if 'VELOCITY' in title else 'len'}"
            if key in seen and "EXTENDED" in title:  # the same strengths once more
                continue
            if key in seen:  # printed again, with other energies: the last set counts
                states, seen = {}, set()
            seen.add(key)
            self._read_soc_spectrum(i, key, states)
        self.data["soc_states"] = [states[k] for k in sorted(states)]

    def _read_soc_spectrum(self, start, key, states):
        """Read every transition of one spectrum table into *states*.

        A degenerate ground state gives rows from each of its components, already
        weighted by population. Rows of zero energy, between those components,
        are not bands and are left out.
        """
        for line in self.lines[start + 2 :]:
            if not line.strip():
                break
            m = re.match(
                r"^\s*(\d+)-(\S+?)\s*->\s*(\d+)-(\d+(?:\.\d+)?)\S*\s+(.*)$", line
            )
            if m:
                source, target = int(m.group(1)), int(m.group(3))
                mult = float(m.group(4))
                values = _floats(m.group(5))
                if len(values) < 4:
                    continue
                ev, cm, nm, strength = values[:4]
            else:
                parts = line.split()
                if not parts[0].isdigit() or len(parts) < 4:
                    continue
                # ORCA 5: state number, cm-1, nm and the strength.
                source, target, mult = 0, int(parts[0]), None
                values = _floats(line)
                if len(values) < 3:
                    continue
                cm, nm, strength = values[:3]
                ev = 1239.84193 / nm if nm else 0.0
            if nm <= 0 or cm <= 0:
                continue
            state = states.setdefault(
                (source, target),
                {
                    "initial": source,
                    "state": target,
                    "mult": None,
                    "soc_mult": mult,
                    "energy_ev": ev,
                    "energy_cm": cm,
                    "energy_nm": nm,
                    "osc": None,
                    "osc_len": None,
                    "osc_vel": None,
                    "rotatory_strength": None,
                    "rot_len": None,
                    "rot_vel": None,
                    "transitions": [],
                    "soc": True,
                },
            )
            state[key] = strength
            if key == "osc_len":
                state["osc"] = strength
            elif key == "rot_len":
                state["rotatory_strength"] = strength

    def parse_nto(self):
        """Natural transition orbital pairs of each excited state."""
        self.data["nto"] = []
        states = {}
        pair = re.compile(
            r"^\s*(\d+)([ab])\s*->\s*(\d+)([ab])\s*:\s*n=\s*(" + _FLOAT + ")"
        )
        for start in self._headings(
            "NATURAL TRANSITION ORBITALS",
            r"NATURAL TRANSITION ORBITALS FOR STATE\s+\d+",
        ):
            title = self.lines[start]
            number = int(re.search(r"STATE\s+(\d+)", title).group(1))
            entry = {"state": number, "energy_ev": None, "file": "", "pairs": []}
            for line in self.lines[start + 2 :]:
                m = pair.match(line)
                if m:
                    entry["pairs"].append(
                        {
                            "from": m.group(1) + m.group(2),
                            "to": m.group(3) + m.group(4),
                            "n": float(m.group(5)),
                        }
                    )
                elif "were saved in" in line:
                    entry["file"] = line.split("were saved in", 1)[1].strip()
                elif line.lstrip().startswith("E="):
                    m = re.search(r"(" + _FLOAT + r")\s*eV", line)
                    entry["energy_ev"] = float(m.group(1)) if m else None
                elif entry["pairs"] or _RULE.match(line) and entry["file"]:
                    break
            # Triplets of a closed-shell run may restart the numbering.
            key = (number, entry["file"])
            states.pop(key, None)
            states[key] = entry
        self.data["nto"] = list(states.values())

    # -- energies of interaction and solvation, timings ---------------------

    def parse_solvation(self):
        """Implicit-solvation model, its energy terms and the GSOLV summary."""
        self.data["solvation"] = None
        rows = {}
        model = None
        specs = (
            (r"^Solvent:\s+\.\.\.\s+(\S.*)$", "Solvent"),
            (r"^\s*Epsilon\s+\.\.\.\s+(\S+)", "Epsilon"),
            (r"^\s*Refrac\s+\.\.\.\s+(\S+)", "Refractive index"),
            (r"^Cavity Volume\s+\.\.\.\s+(\S+)", "Cavity volume"),
            (r"^Cavity Surface-area\s+\.\.\.\s+(\S+)", "Cavity surface area"),
        )
        compiled = [(re.compile(p), label) for p, label in specs]
        energy = re.compile(
            r"^(CPCM Dielectric|SMD CDS \(Gcds\)|MOIST Solvation|"
            r"Free-energy \(cav\+disp\)|Outlying charge corr\.)\s*:\s*("
            + _FLOAT
            + r")\s*Eh"
        )
        energies = {}
        for line in self.lines:
            if line.startswith("CPCM SOLVATION MODEL"):
                model = "CPCM"
            elif line.startswith("MOIST SOLVATION MODEL"):
                model = "MOIST"
            elif line.startswith("SMD-CDS solvent descriptors"):
                model = "SMD"
            if "..." not in line and " Eh" not in line:
                continue
            for rx, label in compiled:
                m = rx.match(line)
                if m:
                    rows[label] = m.group(1).strip()
            m = energy.match(line)
            if m:
                energies[m.group(1)] = float(m.group(2))
        free = []
        starts = self._headings("SOLVATION FREE ENERGY (GSOLV)")
        if starts:
            for line in self.lines[starts[-1] + 2 : starts[-1] + 40]:
                if _RULE.match(line):
                    break
                m = re.match(
                    r"^\s*(\S.*?)\s{2,}(" + _FLOAT + r")(?:\s+(" + _FLOAT + "))?$", line
                )
                if m:
                    free.append(
                        {
                            "label": m.group(1),
                            "eh": float(m.group(2)),
                            "kcal": float(m.group(3)) if m.group(3) else None,
                        }
                    )
                elif " : " in line:
                    label, _colon, value = line.partition(" : ")
                    rows[label.strip()] = value.strip()
        if model or free:
            self.data["solvation"] = {
                "model": model,
                "settings": rows,
                "energies": energies,
                "gsolv": free,
            }

    def parse_timings(self):
        """Time spent in each module and the total run time."""
        self.data["timings"] = None
        modules = []
        starts = self._headings("Timings for individual modules")
        if starts:
            for line in self.lines[starts[-1] + 1 :]:
                m = re.match(
                    r"^(\S.*?)\s+\.\.\.\s+("
                    + _FLOAT
                    + r") sec.*?(?:("
                    + _FLOAT
                    + r")\s*%)?\s*$",
                    line,
                )
                if m:
                    modules.append(
                        {
                            "label": m.group(1),
                            "seconds": float(m.group(2)),
                            "percent": float(m.group(3)) if m.group(3) else None,
                        }
                    )
                elif modules:
                    break
        total = None
        for i in self._headings("TOTAL RUN TIME:"):
            total = self.lines[i].split(":", 1)[1].strip()
        if modules or total:
            self.data["timings"] = {"modules": modules, "total": total}

    def parse_interaction_energy(self):
        """EDA-NOCV and local energy decomposition (LED) results."""
        self.data["eda"] = None
        self.data["led"] = None
        starts = self._headings(
            "Energy Decomposition Analysis", r"^\s*Energy Decomposition Analysis\s*$"
        )
        if starts:
            self.data["eda"] = self._read_eda(starts[-1])
        starts = self._headings(
            "FINAL SUMMARY", r"^FINAL SUMMARY DLPNO-\S+ ENERGY DECOMPOSITION"
        )
        if starts:
            self.data["led"] = self._read_led(starts[-1])

    def _read_eda(self, start):
        eda = {"terms": [], "nocv": [], "nocv_sums": {}, "fragments": [], "file": ""}
        section, spin = "terms", ""  # an open-shell run has an alpha and a beta table
        term = re.compile(r"^\s+(\S.*?)\s{2,}(" + _FLOAT + r")\s+(" + _FLOAT + r")\s*$")
        for line in self.lines[start + 1 :]:
            if "NOCV analysis" in line and "EDA" not in line:
                section = "nocv"
                spin = line.split("analysis", 1)[1].strip().lower()
            elif "Dispersion Decomposition" in line:
                section = ""
            elif "Fragments and Adduct Final Energies" in line:
                section = "fragments"
            elif "TIMINGS" in line or "SUGGESTED CITATIONS" in line:
                break
            elif "NOCV were saved in" in line:
                eda["file"] = line.split(":", 1)[1].strip()
            elif section in ("terms", "fragments"):
                m = term.match(line)
                if m:
                    eda[section].append(
                        {
                            "label": m.group(1),
                            "eh": float(m.group(2)),
                            "kcal": float(m.group(3)),
                        }
                    )
            elif section == "nocv":
                values = _floats(line)
                if "Sum_k" in line and len(values) == 3:
                    eda["nocv_sums"][spin] = values
                elif len(values) == 5:
                    channel = zip(("negative", "positive", "de", "dt", "dv"), values)
                    eda["nocv"].append({"spin": spin, **dict(channel)})
        return eda if eda["terms"] else None

    def _read_led(self, start):
        """The final summary, preceded by each pair's total interaction."""
        led = {"interactions": [], "summary": []}
        pair = None
        heads = self._headings("INTER- vs INTRA-FRAGMENT TOTAL ENERGIES")
        first = max((i for i in heads if i < start), default=start)
        for line in self.lines[first:start]:
            m = re.match(r"^Interaction of Fragments\s+(\d+) and\s+(\d+)", line)
            if m:
                pair = f"{m.group(1)} – {m.group(2)}"
                continue
            m = re.match(
                r"^(Interfragment \w+|Total interaction)\s+("
                + _FLOAT
                + r")\s*\(\s*("
                + _FLOAT
                + r") kcal/mol",
                line,
            )
            if m and pair:
                led["interactions"].append(
                    {
                        "pair": pair,
                        "label": m.group(1),
                        "eh": float(m.group(2)),
                        "kcal": float(m.group(3)),
                    }
                )
        section = ""
        for line in self.lines[start + 1 :]:
            stripped = line.strip()
            if stripped.startswith("#") or "TIMINGS" in stripped:
                break
            m = re.match(r"^(\S.*?)\s{2,}(" + _FLOAT + r")\s*$", stripped)
            if m:
                led["summary"].append(
                    {"section": section, "label": m.group(1), "eh": float(m.group(2))}
                )
            elif stripped.endswith(":"):
                section = re.sub(r"\s+", " ", stripped.rstrip(":"))
        return led if led["summary"] else None

    # -- conformers and vibronic spectra ------------------------------------

    def parse_goat(self):
        """Conformers of a GOAT run, with their structures from the ensemble file."""
        self.data["conformers"] = None
        starts = self._headings("# Final ensemble info #")
        if not starts:
            return
        rows = []
        notes = []
        name = ""
        table = re.compile(
            r"^\s*(\d+)\s+("
            + _FLOAT
            + r")\s+(\d+)\s+("
            + _FLOAT
            + r")\s+("
            + _FLOAT
            + r")\s*$"
        )
        for line in self.lines[starts[-1] + 1 :]:
            m = table.match(line)
            if m:
                rows.append(
                    {
                        "index": int(m.group(1)),
                        "energy_kcal": float(m.group(2)),
                        "degeneracy": int(m.group(3)),
                        "percent": float(m.group(4)),
                        "cumulative": float(m.group(5)),
                    }
                )
            elif "Writing final ensemble to" in line:
                name = line.split("Writing final ensemble to", 1)[1].strip()
                break
            elif rows and ":" in line:
                label, _colon, value = line.partition(":")
                notes.append([label.strip(), value.strip()])
            elif "SUGGESTED CITATIONS" in line:
                break
        if not rows:
            return
        structures = []
        path = self._beside(name)
        mismatch = False
        if path:
            structures = read_multi_xyz(path)
            if not self._ensemble_matches(rows, structures):
                logging.warning("%s does not belong to this output; ignored.", path)
                structures = []
                mismatch = True
        self.data["conformers"] = {
            "rows": rows,
            "notes": notes,
            "file": name,
            "structures": structures,
            "mismatch": mismatch,  # the file is there but of another run
        }

    @staticmethod
    def _ensemble_matches(rows, structures):
        """Whether the structures have the relative energies the output lists."""
        if len(rows) != len(structures) or any(s["energy"] is None for s in structures):
            return False
        lowest = structures[0]["energy"]
        return all(
            abs((s["energy"] - lowest) * 627.5095 - r["energy_kcal"]) < 0.01
            for r, s in zip(rows, structures)
        )

    def parse_esd(self):
        """Excited-state dynamics: rates, energies and the vibronic spectrum file."""
        self.data["esd"] = None
        starts = self._headings("ORCA EXCITED STATE DYNAMICS")
        if not starts:
            return
        rows = []
        kind = ""
        name = ""
        wanted = (
            "Lineshape function",
            "Excited state PES",
            "Homogeneous linewidth is",
            "Temperature used",
            "Adiabatic energy difference",
            "0-0 energy difference",
        )
        for line in self.lines[starts[-1] + 1 :]:
            text = line.strip()
            label, _colon, value = text.partition(":")
            value = value.strip().lstrip(".")
            if label == "Requested calculation":
                kind = value
            elif label in wanted:
                rows.append([label.replace(" is", ""), value])
            elif re.match(r"^The calculated .*rate constant", text):
                m = re.match(r"^The calculated (.*?rate constant.*?) is\s+(.*)$", text)
                if m:
                    rows.append([m.group(1)[0].upper() + m.group(1)[1:], m.group(2)])
            elif re.match(r"^with\s+\S+% from FC", text):
                rows.append(["Contributions", text[5:]])
            elif "spectrum was saved in" in text:
                name = text.split("saved in", 1)[1].strip()
            elif "ESD FINISHED" in text:
                break
        path = self._beside(name)
        self.data["esd"] = {
            "kind": kind,
            "rows": rows,
            "file": name,
            "path": path,
            "spectrum": read_esd_spectrum(path, self._esd_unit()) if path else None,
        }

    def _esd_unit(self):
        """The UNIT of the spectrum file in the echoed input, or None."""
        unit = None
        for line in self.lines:
            m = re.match(r"^\|\s*\d+>[^#]*\bUNIT\s+(CM-1|NM|EV)\b", line, re.IGNORECASE)
            if m:
                unit = m.group(1).upper()
        return unit
