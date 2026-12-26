"""Parsing mixin for dipole, atomic charges, NBO, Mayer bonds and energy components."""

import math
import re
import logging


#: 1 atomic unit of electric dipole moment (e*a0) in Debye.
AU_TO_DEBYE = 2.541746473


def _has_spin_column(lines, start):
    """Whether the population table headed at *start* is open-shell and carries spins."""
    return start != -1 and "SPIN POPULATIONS" in lines[start].upper()


def _starts_nbo_run(line):
    """Whether *line* is the banner opening an NBO program run."""
    return "N A T U R A L   A T O M I C   O R B I T A L" in line.upper()


def _first_in_last_nbo_run(lines, title):
    """Index of the first *title* line within the last NBO run that has one, or None."""
    title = title.lower()
    start = None
    found_in_run = False
    for i, line in enumerate(lines):
        if _starts_nbo_run(line):
            found_in_run = False
        elif not found_in_run and title in line.lower():
            start = i
            found_in_run = True
    return start


_NBO_SPIN_BANNER = re.compile(r"^\s*\*{3,}\s*(Alpha|Beta)\s+spin orbitals\s*\*{3,}\s*$")
_NBO_TOTAL = re.compile(
    r"^\s*(Total Lewis|Valence non-Lewis|Rydberg non-Lewis|Total non-Lewis)"
    r"\s+(\d+\.\d+)\s+\(\s*(\d+\.\d+)%"
)


def _split_atom_label(line):
    """Split a table row, separating a fused label such as "Cl101" from 100 on."""
    return re.sub(r"^\s*([A-Z][a-z]?)(\d+)(?=\s)", r"\1 \2", line).split()


_TDDFT_POPULATION = re.compile(r"CIS.*DENSITY POPULATION ANALYSIS")
_TDDFT_POPULATION_END = (
    "FINAL SINGLE POINT ENERGY",
    "GEOMETRY OPTIMIZATION CYCLE",
    "FINAL ENERGY EVALUATION",
)


def split_tddft_populations(lines):
    """(lines without the TD-DFT populations, {label: lines of its last population}).

    A gradient of a TD-DFT root adds a population analysis of its density, with
    the same table headers as that of the reference.
    """
    reference, roots = [], {}
    label = None
    for i, line in enumerate(lines):
        if _TDDFT_POPULATION.search(line):
            root = re.search(r"IROOT\s+(\d+)", " ".join(lines[i + 1 : i + 3]))
            label = f"TDDFT root {root.group(1)}" if root else "TDDFT"
            roots[label] = []
        elif label and any(end in line for end in _TDDFT_POPULATION_END):
            label = None
        (roots[label] if label else reference).append(line)
    return reference, roots


def dipole_density(lines, idx):
    """(label, belongs to one state) of the density behind the dipole at line *idx*."""
    fields = {}
    for line in lines[max(0, idx - 14) : idx]:
        if line.strip() == "DIPOLE MOMENT":
            fields = {}
        key, colon, value = line.partition(":")
        if colon:
            fields[key.strip()] = value.strip()
    method, state = fields.get("Method", ""), fields.get("State", "")
    if re.search(r"CIS|TDA|TD-?DFT", method):
        return f"TDDFT root {state}".strip(), True
    if method == "CASSCF":
        return f"CASSCF state {state}, multiplicity {fields.get('Multiplicity')}", True
    return " ".join([method, fields.get("Level", "").lower()]).strip(), False


class _PropertyParsingMixin:
    """Dipole, charge, NBO, Mayer and energy-component parsing for OrcaParser."""

    def parse_dipole(self) -> None:
        """Extract the total dipole moment, and those of single states, into self.data.

        "dipole_densities" lists (label, dipole) with the one of the molecule first.
        """
        self.data["dipoles"] = None
        self.data["dipole"] = None
        self.data["dipole_densities"] = []

        whole, states = None, {}
        for i, line in enumerate(self.lines):
            if "TOTAL DIPOLE MOMENT" not in line.upper() or ":" not in line:
                continue
            dipole = self._read_dipole(i)
            if dipole is None:
                continue
            label, one_state = dipole_density(self.lines, i)
            if one_state:
                states[label] = dipole
            else:
                whole = (label, dipole)
        found = ([whole] if whole else []) + list(states.items())
        if found:
            self.data["dipole_densities"] = found
            self.data["dipoles"] = self.data["dipole"] = found[0][1]

    def _read_dipole(self, idx):
        """The dipole of the "Total Dipole Moment" line *idx*, or None."""
        line = self.lines[idx]
        parts = line.split(":")
        if len(parts) > 1:
            try:
                vec_str = parts[1].strip().split()
                if len(vec_str) >= 3:
                    x, y, z = float(vec_str[0]), float(vec_str[1]), float(vec_str[2])

                    mag_au = None
                    mag_debye = None
                    for k in range(idx + 1, min(idx + 7, len(self.lines))):
                        lk = self.lines[k]
                        if "Magnitude" in lk and ":" in lk:
                            try:
                                val = float(lk.split(":")[1].strip())
                                if "Debye" in lk:
                                    mag_debye = val
                                else:
                                    mag_au = val
                            except (IndexError, TypeError, ValueError):
                                logging.debug(
                                    "Unparseable dipole magnitude line: %r",
                                    lk,
                                    exc_info=True,
                                )
                    # ORCA prints the components in atomic units (e*a0) and
                    # the magnitudes separately in both a.u. and Debye. Keep
                    # them apart: reporting the a.u. vector as Debye put the
                    # components and the magnitude on different scales.
                    if mag_au is None:
                        mag_au = math.sqrt(x * x + y * y + z * z)
                    if mag_debye is None:
                        mag_debye = mag_au * AU_TO_DEBYE

                    # Prefer ORCA's own pair of magnitudes for the scale factor
                    # so the vector stays consistent with what it printed.
                    if mag_au > 1e-12:
                        to_debye = mag_debye / mag_au
                    else:
                        to_debye = AU_TO_DEBYE

                    return {
                        "vector_au": (x, y, z),
                        "vector_debye": (x * to_debye, y * to_debye, z * to_debye),
                        "magnitude_au": mag_au,
                        "magnitude_debye": mag_debye,
                        # Back-compat aliases (Debye, matching the UI labels).
                        "vector": (x * to_debye, y * to_debye, z * to_debye),
                        "magnitude": mag_debye,
                    }
            except (AttributeError, KeyError, IndexError, TypeError, ValueError) as e:
                logging.warning(
                    "Dipole moment: could not parse the dipole vector block: %s", e
                )
        return None

    def parse_spin_contamination(self):
        """Extract the UHF/UKS spin expectation value <S**2>.

        ORCA prints, for open-shell calculations:
            Expectation value of <S**2>     :     2.007028
            Ideal value S*(S+1) for S=1.0   :     2.000000

        Stores {actual, ideal, contamination} (contamination = actual - ideal),
        or None for restricted/closed-shell jobs that print no such block. The
        last occurrence wins (final geometry in an optimization).
        """
        self.data["spin_s2"] = None
        actual = None
        ideal = None
        for line in self.lines:
            if "Expectation value of <S**2>" in line and ":" in line:
                try:
                    actual = float(line.split(":")[1].strip().split()[0])
                except (IndexError, TypeError, ValueError) as e:
                    logging.warning(
                        "Spin contamination: could not parse the actual <S**2> value from %r: %s",
                        line,
                        e,
                    )
            elif "Ideal value" in line and "S*(S+1)" in line and ":" in line:
                try:
                    ideal = float(line.split(":")[1].strip().split()[0])
                except (IndexError, TypeError, ValueError) as e:
                    logging.warning(
                        "Spin contamination: could not parse the ideal S*(S+1) value from %r: %s",
                        line,
                        e,
                    )
        if actual is not None:
            self.data["spin_s2"] = {
                "actual": actual,
                "ideal": ideal,
                "contamination": (actual - ideal) if ideal is not None else None,
            }

    def parse_dispersion(self):
        """Extract the London dispersion correction energy (DFT-D3/D4), if present.

        ORCA prints e.g.:  "Dispersion correction           -0.000882087"
        Stored as a float (Eh) or None. The case-sensitive match avoids the
        prose line "... London dispersion correction". Last occurrence wins.
        """
        self.data["dispersion"] = None
        for line in self.lines:
            m = re.search(
                r"Dispersion correction\s+(-?\d+\.\d+(?:[eE][-+]?\d+)?)", line
            )
            if m:
                try:
                    self.data["dispersion"] = float(m.group(1))
                except (KeyError, IndexError, TypeError, ValueError) as e:
                    logging.warning(
                        "Dispersion correction: could not parse value from %r: %s",
                        m.group(1),
                        e,
                    )

    def parse_energy_components(self):
        """Parse post-HF correlation energy components (MP2 / CCSD(T) / ...).

        Captures whichever labels are present, e.g.:
            MP2 CORRELATION ENERGY   :   -0.201139520 Eh
            MP2 TOTAL ENERGY:            -76.162123498 Eh
            E(0)                  ...    -75.960983979
            E(CORR)(corrected)    ...     -0.210803526
            Triples Correction (T)...     -0.002885334
            Final correlation energy ...  -0.213688859
            E(CCSD)               ...    -76.171787504
            E(CCSD(T))            ...    -76.174672838
            T1 diagnostic         ...      0.005944123
        Stored (in this order) as a list of {label, value, dimensionless}.
        Matching is case-sensitive so DLPNO's "SL-MP2 correlation energy"
        intermediate lines do not collide with canonical "MP2 CORRELATION
        ENERGY". The last occurrence of each label wins.
        """
        self.data["energy_components"] = []
        specs = [
            ("E(0)", "Reference energy E(0)", False),
            ("MP2 CORRELATION ENERGY", "MP2 correlation energy", False),
            ("MP2 TOTAL ENERGY", "MP2 total energy", False),
            ("E(CORR)(corrected)", "CCSD correlation energy", False),
            ("Triples Correction (T)", "(T) triples correction", False),
            ("Final correlation energy", "Total correlation energy", False),
            ("E(CCSD)", "E(CCSD)", False),
            ("E(CCSD(T))", "E(CCSD(T))", False),
            ("T1 diagnostic", "T1 diagnostic", True),
        ]
        float_re = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][-+]?\d+)?")
        found = {}
        for line in self.lines:
            for sub, label, dimensionless in specs:
                if sub in line:
                    nums = float_re.findall(line.split(sub, 1)[1])
                    if nums:
                        try:
                            found[label] = (
                                float(nums[-1].replace("D", "E").replace("d", "e")),
                                dimensionless,
                            )
                        except ValueError:
                            logging.debug(
                                "Unparseable energy component value in line: %r",
                                line,
                                exc_info=True,
                            )
        self.data["energy_components"] = [
            {"label": label, "value": found[label][0], "dimensionless": found[label][1]}
            for _sub, label, _dim in specs
            if label in found
        ]

    def parse_mayer_bond_orders(self):
        """Parse the Mayer bond-order matrix.

        ORCA prints, after the Mayer population analysis:
            Mayer bond orders larger than 0.100000
            B(  0-C ,  1-C ) :   1.3925 B(  0-C ,  5-C ) :   1.3924 ...
            B(  1-C ,  2-C ) :   1.3927 ...

        Stored as a list of {atom_idx1, atom_sym1, atom_idx2, atom_sym2, order}
        with atom_idx1 < atom_idx2 (0-based), or [] if absent. The last block
        wins (final geometry in an optimization).
        """
        self.data["mayer_bond_orders"] = []

        lines, roots = split_tddft_populations(self.lines)
        if not any("Mayer bond orders" in line for line in lines) and roots:
            lines = list(roots.values())[-1]

        start = -1
        for i, line in enumerate(lines):
            if "Mayer bond orders" in line:
                start = i

        if start == -1:
            return

        pattern = re.compile(
            r"B\(\s*(\d+)-(\w+)\s*,\s*(\d+)-(\w+)\s*\)\s*:\s*(-?\d+\.\d+)"
        )

        bonds = []
        for j in range(start + 1, len(lines)):
            line = lines[j]
            if not line.strip():
                break
            matches = pattern.findall(line)
            if not matches:
                if bonds:
                    break
                continue
            for idx1, sym1, idx2, sym2, order in matches:
                a1, s1, a2, s2 = int(idx1), sym1, int(idx2), sym2
                if a1 > a2:
                    a1, s1, a2, s2 = a2, s2, a1, s1
                bonds.append(
                    {
                        "atom_idx1": a1,
                        "atom_sym1": s1,
                        "atom_idx2": a2,
                        "atom_sym2": s2,
                        "order": float(order),
                    }
                )

        self.data["mayer_bond_orders"] = bonds

    def _nbo_spin_ranges(self):
        """(spin, first, end) line ranges whose NBO tables belong together.

        An open-shell job analyses the alpha and the beta set separately, each
        under its own banner in the last NBO run; spin is then "alpha" or
        "beta". A closed-shell job has one range, the whole file, spin None.
        """
        runs = [i for i, line in enumerate(self.lines) if _starts_nbo_run(line)] or [0]
        # A last run cut before its spin sets leaves those of the run before it.
        for run, run_end in reversed(list(zip(runs, runs[1:] + [len(self.lines)]))):
            banners = [
                (i, match.group(1).lower())
                for i in range(run, run_end)
                for match in [_NBO_SPIN_BANNER.match(self.lines[i])]
                if match
            ]
            if banners:
                ends = [i for i, _spin in banners[1:]] + [run_end]
                return [(spin, i, end) for (i, spin), end in zip(banners, ends)]
            if self._last_with("NATURAL BOND ORBITALS (Summary)", run, run_end):
                break
        return [(None, 0, len(self.lines))]

    def _last_with(self, text, first, end):
        """Index of the last line in [first, end) containing *text*, or None."""
        for i in range(end - 1, first - 1, -1):
            if text in self.lines[i]:
                return i
        return None

    def parse_nbo_orbitals(self):
        """Parse the "NATURAL BOND ORBITALS (Summary)" table (NBO analysis).

        One NBO per line, e.g.:
            1. CR ( 1) O  1             1.99996   -18.75648
            4. BD ( 1) O  1- H  2       1.99864    -0.60737  23(v)
            6. BD*( 1) O  1- H  2       0.00013     0.38562
        Stored as a list of {index, type, atoms, occupancy, energy}, or []; an
        open-shell job's entries also carry their "spin" set.
        Types: CR (core), LP (lone pair), BD (bond), BD* (antibond),
        RY/RY* (Rydberg), LV (lone vacancy).

        If the section appears more than once (e.g. multiple NBO analyses
        across an optimization/scan job), the last occurrence wins.
        """
        pattern = re.compile(
            r"^\s*(\d+)\.\s+(\S+?)\s*\(\s*\d+\)\s*(.+?)\s{2,}(\d+\.\d+)\s+(-?\d+\.\d+)"
        )
        orbitals = []
        for spin, first, end in self._nbo_spin_ranges():
            start = self._last_with("NATURAL BOND ORBITALS (Summary)", first, end)
            if start is None:
                continue
            found = False
            for line in self.lines[start + 1 : end]:
                if "NBO analysis completed" in line or (
                    found and "Total Lewis" in line
                ):
                    break
                m = pattern.match(line)
                if not m:
                    continue
                found = True
                atoms_str = m.group(3).strip()
                orbital = {
                    "index": int(m.group(1)),
                    "type": m.group(2),
                    "atoms": atoms_str,
                    "atom_indices": [int(n) - 1 for n in re.findall(r"\d+", atoms_str)],
                    "occupancy": float(m.group(4)),
                    "energy": float(m.group(5)),
                }
                if spin:
                    orbital["spin"] = spin
                orbitals.append(orbital)
        self.data["nbo_orbitals"] = orbitals

    def parse_nbo_perturbation(self):
        """Parse NBO second-order perturbation theory donor->acceptor analysis.

        Lines under "SECOND ORDER PERTURBATION THEORY ANALYSIS ...":
            2. LP ( 1) O  1            18. RY ( 2) H  2            1.95    1.87   0.054
        giving donor NBO, acceptor NBO, E(2) [kcal/mol], E(NL)-E(L) [a.u.],
        and F(L,NL) [a.u.]. Stored as a list of
        {donor, acceptor, e2_kcal, e_diff, fock}, or [].

        If the section appears more than once (e.g. multiple NBO analyses
        across an optimization/scan job), the last occurrence wins.
        """
        pattern = re.compile(
            r"^\s*(\d+)\.\s+(\S.*?\S)\s+(\d+)\.\s+(\S.*?\S)\s+"
            r"(\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$"
        )
        inter = []
        for spin, first, end in self._nbo_spin_ranges():
            start = self._last_with(
                "SECOND ORDER PERTURBATION THEORY ANALYSIS", first, end
            )
            if start is None:
                continue
            for line in self.lines[start + 1 : end]:
                if (
                    "NATURAL BOND ORBITALS (Summary)" in line
                    or "NBO analysis completed" in line
                ):
                    break
                m = pattern.match(line)
                if not m:
                    continue
                entry = {
                    "donor": f"{m.group(1)}. {m.group(2)}",
                    "acceptor": f"{m.group(3)}. {m.group(4)}",
                    "e2_kcal": float(m.group(5)),
                    "e_diff": float(m.group(6)),
                    "fock": float(m.group(7)),
                }
                if spin:
                    entry["spin"] = spin
                inter.append(entry)
        self.data["nbo_perturbation"] = inter

    def parse_nbo_totals(self):
        """Lewis / non-Lewis occupancy totals of the last NBO summary.

        The footer under the "NATURAL BOND ORBITALS (Summary)" table, e.g.:
            Total Lewis    9.98992  ( 99.8992%)
            Valence non-Lewis    0.00027  (  0.0027%)
            Rydberg non-Lewis    0.00982  (  0.0982%)
        Stored as {"lewis", "lewis_pct", "valence_nonlewis",
        "valence_nonlewis_pct", "rydberg_nonlewis", "rydberg_nonlewis_pct"}
        (occupancies in electrons, percents of the total), or None when the
        job printed no NBO summary. The same lines also appear in the NPA
        summary block; the first occurrence of each label in the last NBO
        run wins, consistent with the NPA charge reader. Open-shell jobs print
        one footer per spin set: nbo_totals then holds the alpha set's and
        nbo_totals_beta the beta set's, each with its "spin".
        """
        self.data["nbo_totals_beta"] = None
        ranges = self._nbo_spin_ranges()
        self.data["nbo_totals"] = None
        for spin, first, end in ranges:
            totals = self._nbo_totals_from(self.lines[first:end])
            if totals and spin:
                totals["spin"] = spin
            self.data["nbo_totals_beta" if spin == "beta" else "nbo_totals"] = totals

    @staticmethod
    def _nbo_totals_from(lines):
        """Lewis / non-Lewis totals of the last NBO run in *lines*, or None."""
        keys = {
            "Total Lewis": "lewis",
            "Valence non-Lewis": "valence_nonlewis",
            "Rydberg non-Lewis": "rydberg_nonlewis",
            "Total non-Lewis": "total_nonlewis",
        }
        found = {}
        new_run = False
        for line in lines:
            if _starts_nbo_run(line):
                new_run = True
                continue
            match = _NBO_TOTAL.match(line)
            if match and new_run:
                found = {}
                new_run = False
            if match and keys[match.group(1)] not in found:
                found[keys[match.group(1)]] = (
                    float(match.group(2)),
                    float(match.group(3)),
                )
        totals = None
        if "lewis" in found:
            totals = {}
            for key, (occupancy, pct) in found.items():
                totals[key] = occupancy
                totals[f"{key}_pct"] = pct
        return totals

    def parse_nbo_population(self):
        """Per-atom NPA breakdown: charge, Core, Valence, Rydberg, Total.

        Reads the last NBO run's first "Summary of Natural Population Analysis" table —
        the same table parse_charges takes the NBO charges from, keeping
        its remaining columns. The first table is the spin-summed one in
        open-shell jobs (per-spin tables follow it). Each entry is
        {"index", "element", "charge", "core", "valence", "rydberg",
        "total"} with electron counts; [] when no table was printed.
        """
        row_pattern = re.compile(
            r"^\s*([A-Z][a-z]?)\s*(\d+)\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s+"
            r"(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)(?:\s+-?\d+\.\d+)?\s*$"
        )
        rows = []
        start = _first_in_last_nbo_run(
            self.lines, "Summary of Natural Population Analysis"
        )
        if start is not None:
            for line in self.lines[start:]:
                match = row_pattern.match(line)
                if match:
                    rows.append(
                        {
                            "index": int(match.group(2)),
                            "element": match.group(1),
                            "charge": float(match.group(3)),
                            "core": float(match.group(4)),
                            "valence": float(match.group(5)),
                            "rydberg": float(match.group(6)),
                            "total": float(match.group(7)),
                        }
                    )
                elif rows:
                    break  # the "====" rule under the last atom
        self.data["nbo_population"] = rows

    def parse_nbo_configurations(self):
        """Natural electron configuration of each atom.

        The "Natural Electron Configuration" table, e.g.
        ``O  1  [core]2s( 1.75)2p( 5.12)3p( 0.01)`` becomes
        {"index", "element", "core": True,
         "orbitals": {"2s": 1.75, "2p": 5.12, "3p": 0.01},
         "raw": "[core]2s( 1.75)2p( 5.12)3p( 0.01)"}.
        The last run's first table wins, as for parse_nbo_population; [] when absent.
        """
        orbital_pattern = re.compile(
            r"(\d+[a-z][a-z0-9]*)\(\s*(\d+\.\d+)\)", re.IGNORECASE
        )
        configs = []
        start = _first_in_last_nbo_run(self.lines, "Natural Electron Configuration")
        if start is not None:
            for line in self.lines[start + 1 :]:
                match = re.match(r"^\s*([A-Z][a-z]?)\s*(\d+)\s+(\S.*)$", line)
                if match:
                    orbitals = {
                        label.lower(): float(occ)
                        for label, occ in orbital_pattern.findall(match.group(3))
                    }
                    if orbitals:
                        configs.append(
                            {
                                "index": int(match.group(2)),
                                "element": match.group(1),
                                "core": "[core]" in match.group(3),
                                "orbitals": orbitals,
                                "raw": match.group(3).strip(),
                            }
                        )
                        continue
                if configs:
                    break
        self.data["nbo_configurations"] = configs

    def parse_nbo_nao(self):
        """Natural atomic orbital (NAO) occupancies and energies.

        Reads the last NBO run's first "Natural atomic orbital occupancies" table.
        Each entry is {"index", "element", "atom", "lang", "kind",
        "ao", "occupancy", "energy"} where kind is Cor/Val/Ryd and ao
        the orbital label inside the parentheses (e.g. "2p"). The first
        table is the spin-summed one in open-shell jobs, with a spin density
        in place of the energy, so energy is None for its rows.
        [] when no table was printed.
        """
        row_pattern = re.compile(
            r"^\s*(\d+)\s+([A-Z][a-z]?)\s*(\d+)\s+(\S+)\s+"
            r"(Cor|Val|Ryd)\(\s*([^)]+)\)\s+(\d+\.\d+)(?:\s+(-?\d+\.\d+))?\s*$"
        )
        rows = []
        start = _first_in_last_nbo_run(self.lines, "natural atomic orbital occupancies")
        if start is not None:
            gap = 0
            has_energy = True
            for line in self.lines[start + 1 :]:
                if not rows and "Occupancy" in line:
                    has_energy = "Energy" in line
                if rows and "natural atomic orbital occupancies" in line.lower():
                    break  # the next (per-spin) NAO table begins
                match = row_pattern.match(line)
                if match:
                    gap = 0
                    rows.append(
                        {
                            "index": int(match.group(1)),
                            "element": match.group(2),
                            "atom": int(match.group(3)),
                            "lang": match.group(4),
                            "kind": match.group(5),
                            "ao": match.group(6).strip(),
                            "occupancy": float(match.group(7)),
                            "energy": (
                                float(match.group(8))
                                if match.group(8) and has_energy
                                else None
                            ),
                        }
                    )
                elif rows:
                    # Atom blocks inside the table are separated by
                    # blank lines; tolerate a few before giving up.
                    gap += 1
                    if gap > 10:
                        break
        self.data["nbo_nao"] = rows

    def parse_nbo_bending(self):
        """NHO directionality / bond-bending deviations.

        Reads the last "NHO Directionality and Bond Bending" table that
        prints any rows (it belongs to the final NBO analysis, like the
        summary; open-shell jobs print one table per spin set, and a set
        with no above-threshold rows prints an empty table). Each
        entry is {"index", "type", "atoms", "loc_theta", "loc_phi",
        "h1_theta", "h1_phi", "h1_dev", "h2_theta", "h2_phi",
        "h2_dev"} in degrees, with None where the table prints "--"
        (e.g. a lone pair has no line of centers). [] when no table
        printed any rows — NBO only prints rows above its thresholds.
        """
        entries = []
        for spin, first, end in self._nbo_spin_ranges():
            rows = self._nbo_bending_rows(first, end)
            if spin:
                for row in rows:
                    row["spin"] = spin
            entries.extend(rows)
        self.data["nbo_bending"] = entries

    def _nbo_bending_rows(self, first, end):
        """Rows of the last bending table in lines [first, end) that has any."""
        row_pattern = re.compile(
            r"^\s*(\d+)\.\s+(.+?)\s{2,}"
            r"((?:--|-?\d+\.\d+)(?:\s+(?:--|-?\d+\.\d+)){7})\s*$"
        )
        entries = []
        starts = [
            i
            for i in range(first, end)
            if "nho directionality" in self.lines[i].lower()
        ]
        for start in reversed(starts):
            entries = []
            i = start
            while i < end and "====" not in self.lines[i]:
                i += 1
            for line in self.lines[i + 1 : end]:
                match = row_pattern.match(line)
                if not match:
                    if entries:
                        break
                    continue
                descriptor = match.group(2).strip()
                head = re.match(
                    r"^(CR|LP|LV|BD\*|BD|RY\*|RY)\s*\(\s*(\d+)\)\s*(.*)$",
                    descriptor,
                )
                if not head:
                    if entries:
                        break
                    continue
                values = [
                    None if token == "--" else float(token)
                    for token in match.group(3).split()
                ]
                entries.append(
                    {
                        "index": int(match.group(1)),
                        "type": head.group(1),
                        "atoms": [
                            (element, int(number))
                            for element, number in re.findall(
                                r"([A-Z][a-z]?)\s*(\d+)", head.group(3)
                            )
                        ],
                        "loc_theta": values[0],
                        "loc_phi": values[1],
                        "h1_theta": values[2],
                        "h1_phi": values[3],
                        "h1_dev": values[4],
                        "h2_theta": values[5],
                        "h2_phi": values[6],
                        "h2_dev": values[7],
                    }
                )
            if entries:
                break
        return entries

    def parse_nbo_hybrids(self):
        """Augment nbo_orbitals with per-atom hybridization (%s / %p / %d).

        From the detailed "(Occupancy) Bond orbital / Coefficients / Hybrids"
        block, e.g.:
            1. (1.99996) CR ( 1) O  1            s(100.00%)
            2. (1.99698) LP ( 1) O  1            s(  0.00%)p 1.00( 99.92%) ...
            4. (1.99864) BD ( 1) O  1- H  2
                       ( 72.35%)   0.8506* O  1 s( 22.56%)p 3.43( 77.29%) ...
                       ( 27.65%)   0.5258* H  2 s( 99.76%)p 0.00(  0.24%)
        Adds a "hybrids" list to each matching NBO: one component per atom with
        {atom_sym, atom_idx, s_pct, p_pct, d_pct, weight_pct?, label}.

        If the section appears more than once, the last occurrence wins (it
        corresponds to the same NBO analysis run as nbo_orbitals/
        nbo_perturbation, which both already pick their last occurrence).
        """
        orbitals = self.data.get("nbo_orbitals", [])
        if not orbitals:
            return
        for orb in orbitals:
            orb["hybrids"] = []
        for spin, first, end in self._nbo_spin_ranges():
            start = self._last_with("Bond orbital / Coefficients / Hybrids", first, end)
            if start is None:
                continue
            hybrids = self._nbo_hybrid_rows(start, end)
            for orb in orbitals:
                if orb.get("spin") == spin:
                    orb["hybrids"] = hybrids.get(orb["index"], [])

    def _nbo_hybrid_rows(self, start, end):
        """{NBO index: hybrid components} from the block at *start*."""
        s_re = re.compile(r"s\(\s*([\d.]+)%\)")
        p_re = re.compile(r"p\s*[\d.]*\(\s*([\d.]+)%\)")
        d_re = re.compile(r"d\s*[\d.]*\(\s*([\d.]+)%\)")
        header_re = re.compile(
            r"^\s*(\d+)\.\s*\(\s*[\d.]+\)\s*\S+?\s*\(\s*\d+\)\s*(.*)$"
        )
        pol_re = re.compile(
            r"^\s*\(\s*([\d.]+)%\)\s+[-\d.]+\*?\s*([A-Za-z]+)\s*(\d+)\s+(.*)$"
        )

        def _label(s_pct, p_pct, d_pct):
            # Below ~5% s the sp^n ratio explodes and is meaningless (typical of
            # diffuse Rydberg orbitals); fall back to the dominant character.
            if s_pct < 5.0:
                return "d" if d_pct > p_pct else "p"
            if p_pct <= 1.0 and d_pct <= 1.0:
                return "s"
            base = f"sp{p_pct / s_pct:.2f}" if p_pct > 1.0 else "s"
            # Annotate d only when chemically meaningful (> ~1%).
            if d_pct > 1.0:
                base += f"d{d_pct / s_pct:.2f}"
            return base

        def _extract(text, atom_sym=None, atom_num=None, weight=None):
            sm = s_re.search(text)
            if not sm:
                return None
            pm = p_re.search(text)
            dm = d_re.search(text)
            s_pct = float(sm.group(1))
            p_pct = float(pm.group(1)) if pm else 0.0
            d_pct = float(dm.group(1)) if dm else 0.0
            comp = {
                "atom_sym": atom_sym,
                "atom_idx": (atom_num - 1) if atom_num is not None else None,
                "s_pct": s_pct,
                "p_pct": p_pct,
                "d_pct": d_pct,
                "label": _label(s_pct, p_pct, d_pct),
                "raw": text[sm.start() :].rstrip(),
            }
            if weight is not None:
                comp["weight_pct"] = weight
            return comp

        hybrids = {}  # nbo index -> list of components
        current_idx = None
        end_markers = (
            "SECOND ORDER PERTURBATION",
            "NATURAL BOND ORBITALS (Summary)",
            "NBO analysis completed",
        )
        for line in self.lines[start + 1 : end]:
            if any(mk in line for mk in end_markers):
                break

            hm = header_re.match(line)
            if hm:
                current_idx = int(hm.group(1))
                rest = hm.group(2)
                comp = _extract(rest)
                if comp is not None:
                    am = re.match(r"\s*([A-Za-z]+)\s*(\d+)", rest)
                    if am:
                        comp["atom_sym"] = am.group(1)
                        comp["atom_idx"] = int(am.group(2)) - 1
                    hybrids.setdefault(current_idx, []).append(comp)
                continue

            pm = pol_re.match(line)
            if pm and current_idx is not None:
                comp = _extract(
                    pm.group(4), pm.group(2), int(pm.group(3)), float(pm.group(1))
                )
                if comp is not None:
                    hybrids.setdefault(current_idx, []).append(comp)

        return hybrids

    def parse_charges(self):
        """Extract every atomic-charge scheme into self.data["charges"].

        Those of a TD-DFT density carry its root in the name of the scheme.
        """
        reference, roots = split_tddft_populations(self.lines)
        self.data["charges"] = self._read_charges(reference)
        for label, lines in roots.items():
            for scheme, rows in self._read_charges(lines).items():
                self.data["charges"][f"{scheme} ({label})"] = rows

    @staticmethod
    def _read_charges(lines):
        """The charge schemes in *lines*: name -> list of {atom_idx, atom_sym, charge}."""
        charges = {}

        # Section Markers
        mulliken_start = -1
        loewdin_start = -1
        hirshfeld_start = -1
        mayer_start = -1
        nbo_start = -1
        nbo_run_read = False
        chelpg_start = -1
        mbis_start = -1
        resp_start = -1
        fmo_start = -1

        for i, line in enumerate(lines):
            uu = line.upper()
            if "MULLIKEN ATOMIC CHARGES" in uu:
                mulliken_start = i
            elif "LOEWDIN ATOMIC CHARGES" in uu:
                loewdin_start = i
            elif "HIRSHFELD ANALYSIS" in uu:
                hirshfeld_start = i
            elif "MAYER POPULATION ANALYSIS" in uu:
                mayer_start = i
            elif _starts_nbo_run(line):
                nbo_run_read = False
            elif "NATURAL POPULATIONS" in uu and not nbo_run_read:
                # The first table of an NBO run is the spin-summed one; an
                # open-shell run follows it with alpha and beta tables.
                nbo_start = i
                nbo_run_read = True
            elif (
                "CHELPG CHARGES" in uu
                and "GENERATION" not in uu
                and "CALCULATED" not in uu
            ):
                # Real ORCA prints the table header as "CHELPG Charges"
                # (not "CHELPG ATOMIC CHARGES"); exclude the surrounding
                # "CHELPG CHARGES GENERATION" / "CHELPG charges calculated"
                # status lines that also contain the phrase.
                chelpg_start = i
            elif "MBIS ANALYSIS" in uu:
                mbis_start = i
            elif (
                "RESP CHARGES" in uu
                and "GENERATION" not in uu
                and "CALCULATED" not in uu
            ):
                # Real ORCA 6 prints the table header as "RESP Charges"
                # (not "RESP ATOMIC CHARGES"); exclude the surrounding
                # "RESP CHARGES GENERATION" / "RESP charges calculated" lines.
                resp_start = i
            elif "FRONTIER MOLECULAR ORBITAL POPULATION ANALYSIS" in uu:
                fmo_start = i

        def parse_standard_block(start_idx, header_lines=2, spin=False, mbis=False):
            res = []
            if start_idx == -1:
                return res
            curr = start_idx + header_lines
            while curr < len(lines):
                line = lines[curr].strip()
                if any(
                    marker in line.upper()
                    for marker in (
                        "ATOMIC CHARGES",
                        "HIRSHFELD ANALYSIS",
                        "MBIS ANALYSIS",
                        "MAYER POPULATION ANALYSIS",
                        "NATURAL POPULATIONS",
                        "CHELPG CHARGES",
                        "RESP CHARGES",
                    )
                ):
                    break
                if not line or "---" in line or "Sum of" in line:
                    if res:
                        break
                    curr += 1
                    continue

                parts = line.split()
                if len(parts) >= 2:
                    try:
                        # Handle merged "0C" case
                        first_part = parts[0]
                        match = re.match(r"^(\d+)([a-zA-Z]+)$", first_part)
                        if match:
                            idx_str = match.group(1)
                            sym = match.group(2)
                            values = parts[1:]
                        else:
                            idx_str = first_part.strip(":")
                            # If "0 C", sym is parts[1]
                            sym = parts[1].strip(":")
                            values = parts[2:]

                        if values and values[0] == ":":
                            values = values[1:]

                        val = float(values[0])

                        atom_data = {
                            "atom_idx": int(idx_str),
                            "atom_sym": sym,
                            "charge": val,
                        }

                        # Spin column: open-shell Mulliken/Loewdin, Hirshfeld, MBIS
                        if spin:
                            if len(values) >= 2:
                                atom_data["spin"] = float(values[1])
                        elif mbis:
                            if len(values) >= 2:
                                # ATOM CHARGE POPULATION [SPIN]
                                atom_data["population"] = float(values[1])
                            if len(values) >= 3:
                                atom_data["spin"] = float(values[2])

                        res.append(atom_data)
                    except (
                        AttributeError,
                        KeyError,
                        IndexError,
                        TypeError,
                        ValueError,
                    ) as e:
                        # The block is scanned line by line and the numeric
                        # conversion is what separates data rows from the
                        # headers and blank lines around them, so failing
                        # here is the normal case, not a problem to report.
                        logging.debug("Not a charge row: %r (%s)", line.strip(), e)
                curr += 1
            return res

        charges["Mulliken"] = parse_standard_block(
            mulliken_start, spin=_has_spin_column(lines, mulliken_start)
        )
        charges["Loewdin"] = parse_standard_block(
            loewdin_start, spin=_has_spin_column(lines, loewdin_start)
        )
        charges["Hirshfeld"] = parse_standard_block(hirshfeld_start, spin=True)
        charges["CHELPG"] = parse_standard_block(chelpg_start)
        charges["MBIS"] = parse_standard_block(mbis_start, header_lines=3, mbis=True)
        charges["RESP"] = parse_standard_block(resp_start)

        # Clean up empty entries
        charges = {k: v for k, v in charges.items() if v}

        # Mayer Parsing (QA is Mulliken charge)
        if mayer_start != -1:
            mayer_res = []
            curr = mayer_start + 1
            while curr < len(lines) and curr < mayer_start + 15:
                if "ATOM" in lines[curr] and "QA" in lines[curr]:
                    curr += 1
                    break
                curr += 1

            while curr < len(lines):
                line = lines[curr].strip()
                if not line or "---" in line or "Mayer bond" in line:
                    break
                parts = line.split()
                # QA lives at parts[4], so a >= 4 guard let a short row through
                # to an IndexError that the blanket handler below swallowed --
                # the row just vanished from the table with no trace.
                if len(parts) >= 5:
                    try:
                        idx = int(parts[0])
                        sym = parts[1]
                        # NA, ZA, QA, VA, BVA, FA
                        # parts[2] = NA
                        # parts[3] = ZA (Atomic Number)
                        # parts[4] = QA (Charge)
                        qa = float(parts[4])

                        # Extra Mayer Indices
                        extra = {}
                        if len(parts) >= 8:
                            extra["valency"] = float(parts[5])  # VA
                            extra["bonded_valency"] = float(parts[6])  # BVA
                            extra["free_valency"] = float(parts[7])  # FA

                        mayer_res.append(
                            {"atom_idx": idx, "atom_sym": sym, "charge": qa, **extra}
                        )
                    except (
                        AttributeError,
                        KeyError,
                        IndexError,
                        TypeError,
                        ValueError,
                    ) as e:
                        # Log the row, not `sym`: if int(parts[0]) fails on the
                        # first row, `sym` is unbound and the handler itself
                        # raised UnboundLocalError out of parse_all.
                        logging.warning(
                            "Mayer charges: could not parse the valency row %r: %s",
                            line,
                            e,
                        )
                curr += 1
            if mayer_res:
                charges["Mayer"] = mayer_res
                if not charges.get("Mulliken", None):
                    charges["Mulliken"] = mayer_res

        # NBO Parsing
        if nbo_start != -1:
            nbo_charges = []

            # 1. Try to find Detailed Summary Table first
            # "Summary of Natural Population Analysis"
            summary_start = -1
            # The NAO table before it has a row per basis function, so no line limit.
            for i in range(nbo_start, len(lines)):
                if _starts_nbo_run(lines[i]):
                    break
                if "Summary of Natural Population Analysis" in lines[i]:
                    summary_start = i
                    break

            if summary_start != -1:
                # Parse the detailed table
                curr = summary_start + 1
                while curr < len(lines):
                    line = lines[curr].strip()
                    if "Atom No" in line and "Charge" in line and "Core" in line:
                        curr += 1  # Skip header line
                        if curr < len(lines) and "----" in lines[curr]:
                            curr += 1  # Skip separator
                        break
                    curr += 1

                while curr < len(lines):
                    line = lines[curr].strip()
                    if "====" in line or "Total" in line:
                        break
                    if not line:
                        curr += 1
                        continue

                    parts = _split_atom_label(line)
                    # C  1   -0.49495      1.99999     4.48487    0.01009     6.49495
                    if len(parts) >= 7:
                        try:
                            sym = parts[0]
                            idx = int(parts[1])
                            chg = float(parts[2])
                            core = float(parts[3])
                            val = float(parts[4])
                            ryd = float(parts[5])
                            tot = float(parts[6])

                            nbo_charges.append(
                                {
                                    "atom_idx": idx - 1,
                                    "atom_sym": sym,
                                    "charge": chg,
                                    "core": core,
                                    "valence": val,
                                    "rydberg": ryd,
                                    "total": tot,
                                }
                            )
                        except (
                            AttributeError,
                            KeyError,
                            IndexError,
                            TypeError,
                            ValueError,
                        ) as e:
                            logging.warning(
                                "NBO charges: could not parse the summary row %r: %s",
                                line,
                                e,
                            )
                    curr += 1

            # 2. Fallback if no summary found (or parsing failed), try simple block near nbo_start
            if not nbo_charges:
                curr = nbo_start + 1
                while curr < len(lines):
                    line = lines[curr].strip()
                    if "---" in line:
                        curr += 1
                        continue
                    if (
                        "================" in line
                        or "Natural Electron Configuration" in line
                    ):
                        if nbo_charges:
                            break
                        curr += 1
                        continue
                    if not line:
                        if nbo_charges:
                            break  # Stop on empty line if we have data
                        curr += 1
                        continue

                    parts = _split_atom_label(line)
                    if len(parts) >= 3:
                        try:
                            # Simple format: Atom No Charge ...
                            # or format: C 1 -0.123
                            sym = parts[0]
                            idx = int(parts[1])
                            chg = float(parts[2])
                            nbo_charges.append(
                                {"atom_idx": idx - 1, "atom_sym": sym, "charge": chg}
                            )
                        except (IndexError, TypeError, ValueError) as e:
                            logging.warning(
                                "NBO charges: could not parse the fallback-format row %r: %s",
                                line,
                                e,
                            )
                    curr += 1

            if nbo_charges:
                charges["NBO"] = nbo_charges

        # FMO Parsing
        if fmo_start != -1:
            fmo_data = []
            curr = fmo_start + 1

            table_start = False
            # Look for table header
            while curr < len(lines) and curr < fmo_start + 40:
                if "--------" in lines[curr]:
                    # Check previous lines for "Atom" "HOMO" etc.
                    # Usually two or three lines of header, then barrier
                    # Or "Atom   Q(Mulliken) ..."
                    if curr > 0 and "Atom" in lines[curr - 1]:
                        table_start = True
                        curr += 1
                        break
                    if curr > 1 and "HOMO" in lines[curr - 2]:
                        table_start = True
                        curr += 1
                        break
                curr += 1

            if table_start:
                while curr < len(lines):
                    line = lines[curr].strip()
                    if not line or "--------" in line:
                        if fmo_data:
                            break
                        curr += 1
                        continue

                    parts = line.split()
                    # 0-C 0.937 0.906 0.804 0.755
                    if len(parts) >= 5:
                        try:
                            atom_lbl = parts[0]  # 0-C
                            if "-" in atom_lbl:
                                # Split only on first hyphen to handle negative indices or strange names?
                                # Usually ORCA format is 0-C, 1-H etc.
                                p_lbl = atom_lbl.split("-")
                                idx_str = p_lbl[0]
                                sym = p_lbl[1]
                                idx = int(idx_str)
                            else:
                                # Fallback if just C or just 0
                                idx = len(fmo_data)
                                sym = atom_lbl

                            homo_m = float(parts[1])
                            homo_l = float(parts[2])
                            lumo_m = float(parts[3])
                            lumo_l = float(parts[4])

                            fmo_data.append(
                                {
                                    "atom_idx": idx,
                                    "atom_sym": sym,
                                    # Use Mulliken HOMO as primary visual if asked for "charge"
                                    "charge": homo_m,
                                    "homo_mulliken": homo_m,
                                    "homo_loewdin": homo_l,
                                    "lumo_mulliken": lumo_m,
                                    "lumo_loewdin": lumo_l,
                                }
                            )
                        except (
                            AttributeError,
                            KeyError,
                            IndexError,
                            TypeError,
                            ValueError,
                        ) as e:
                            logging.warning(
                                "FMO charges: could not parse the HOMO/LUMO row %r: %s",
                                line,
                                e,
                            )
                    curr += 1

                if fmo_data:
                    charges["FMO"] = fmo_data

        return charges
