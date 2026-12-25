"""Parsing mixin for NMR, TD-DFT, thermochemistry and vibrational frequencies."""

import re
import logging

from .parser_structure import final_energy


#: Imaginary vibrations smaller than this (cm^-1) are counted but marked "soft":
#: often numerical noise (methyl rotors, grid, loose convergence), but not always.
IMAGINARY_FREQ_THRESHOLD = 10.0

#: "7a ->   8b  : ..."; a gradient run also prints "=> Orbital Window: 1...4 -> 5...23".
_TRANSITION = re.compile(r"\d+[ab]?\s*->\s*\d+[ab]?\s*:")

#: CASSCF or NEVPT2 roots of every multiplicity, counted from the lowest one.
_ROOT_TABLE = re.compile(r"^\s*\S+ TRANSITION ENERGIES\s*$")
_LOWEST_ROOT = re.compile(r"^LOWEST ROOT \(ROOT\s+(\d+)\s*,\s*MULT\s+(\d+)\)")
_ROOT_ROW = re.compile(
    r"^\s*(\d+):\s+(\d+)\s+(\d+)\s+-?\d+\.\d+\s+-?\d+\.\d+\s+(-?\d+\.\d+)\s*$"
)


def classify_imaginary(freqs):
    """Every negative frequency, as ORCA flags ***imaginary mode*** and cclib reports it; and the soft ones."""
    imaginary = [f for f in freqs if f < 0]
    soft = [f for f in imaginary if f > -IMAGINARY_FREQ_THRESHOLD]
    return imaginary, soft


def format_imaginary(imaginary, soft):
    """'-521.4, -4.7 cm-1; 1 below 10 cm-1 (may be numerical noise; check the mode)', or '' when there are none."""
    if not imaginary:
        return ""
    text = ", ".join(f"{f:.1f}" for f in imaginary) + " cm-1"
    if soft:
        text += (
            f"; {len(soft)} below {IMAGINARY_FREQ_THRESHOLD:.0f} cm-1"
            " (may be numerical noise; check the mode)"
        )
    return text


def _nearest_multiplicity(s2, reference):
    """Multiplicity whose <S**2> spin is nearest, of the reference's parity."""
    unpaired = (1.0 + 4.0 * s2) ** 0.5 - 1.0
    parity = (reference - 1) % 2
    return 2 * round((unpaired - parity) / 2) + parity + 1


class _SpectraParsingMixin:
    """NMR, TD-DFT, thermochemistry and frequency parsing for OrcaParser."""

    def parse_nmr(self) -> None:
        """Extract NMR shielding and spin-spin coupling values into self.data."""
        self.data[
            "nmr_shielding"
        ] = []  # List of {atom_idx, atom_sym, shielding, shift=None}
        self.data["nmr_couplings"] = []
        self.data["nics"] = []

        # Look for "CHEMICAL SHIELDING SUMMARY (PPM)" or individual nucleus blocks
        # Last block wins, like every other section: an optimization + NMR
        # job, or a compound job, can print more than one summary.
        summary_start = -1
        for i, line in enumerate(self.lines):
            if "CHEMICAL SHIELDING SUMMARY (PPM)" in line.upper():
                summary_start = i

        if summary_start != -1:
            curr = summary_start + 1
            # Skip until we hit the header "N Nucleus Shielding" or similar
            while curr < len(self.lines) and curr < summary_start + 10:
                l_up = self.lines[curr].upper()
                if "N" in l_up and "SHIELDING" in l_up:
                    curr += 1
                    break
                if "NUCLEUS" in l_up and ("ISOTROPIC" in l_up or "ELEMENT" in l_up):
                    curr += 1
                    break
                curr += 1

            while curr < len(self.lines):
                line = self.lines[curr].strip()
                if not line:
                    break
                if "---" in line:
                    if len(self.data["nmr_shielding"]) > 0:
                        break
                    curr += 1
                    continue

                parts = line.split()
                # Format: Index Nucleus Shielding
                if len(parts) >= 3:
                    try:
                        idx = int(parts[0])
                        sym = parts[1]
                        val = float(parts[2])
                        self.data["nmr_shielding"].append(
                            {"atom_idx": idx, "atom_sym": sym, "shielding": val}
                        )
                    except (KeyError, IndexError, TypeError, ValueError) as e:
                        logging.warning(
                            "NMR: could not parse the shielding row %r: %s", line, e
                        )
                curr += 1

        ghosts = self.data.get("atom_ghost") or []
        coords = self.data.get("coords") or []
        for entry in self.data["nmr_shielding"]:
            idx = entry["atom_idx"]
            entry["ghost"] = 0 <= idx < len(ghosts) and ghosts[idx]
            if entry["ghost"]:
                self.data["nics"].append(
                    {
                        "atom_idx": idx,
                        "nics": -entry["shielding"],
                        "coords": coords[idx] if idx < len(coords) else None,
                    }
                )

        # Parse Couplings
        # "SUMMARY OF ISOTROPIC COUPLING CONSTANTS (Hz)"
        header_found = False
        start_idx = -1
        for i, line in enumerate(self.lines):
            # Make (Hz) optional and case-insensitive
            upper_line = line.upper()
            if "SUMMARY OF ISOTROPIC COUPLING CONSTANTS" in upper_line:
                start_idx = i
                header_found = True

        if header_found:
            curr = start_idx + 1
            # Skip until first separator or data
            while curr < len(self.lines):
                if "----------------" in self.lines[curr]:
                    curr += 1  # Skip first separator
                    break
                curr += 1

            # Now we iterate through blocks
            current_col_indices = []  # List of atom indices for current block of columns

            while curr < len(self.lines):
                line = self.lines[curr].strip()
                if not line:
                    curr += 1
                    continue

                if (
                    "Maximum memory used" in line
                    or "Timings" in line
                    or "ORCA TERMINATED" in line
                ):
                    break

                parts = line.split()
                if len(parts) == 0:
                    curr += 1
                    continue

                # Is it a header line?
                is_header = False
                # Header format: "0 C   1 C ..."
                # Row format: "0 C   0.000 ..."

                if len(parts) >= 3:
                    # Check 3rd token (index 2).
                    token3 = parts[2]
                    # In header, token3 is an index (int). In data, it is a value (float).
                    # simple check: isdigit handles positive integers correctly.
                    # 0.000 is not digit. -1.23 is not digit.
                    if token3.isdigit():
                        is_header = True
                    else:
                        is_header = False
                elif len(parts) == 2:
                    # "0 C" only -> could be header of last column block
                    is_header = True

                if is_header:
                    # Parse column indices
                    # ["0", "C", "1", "C", ...]
                    current_col_indices = []
                    p_idx = 0
                    while p_idx < len(parts) - 1:
                        if parts[p_idx].isdigit():
                            current_col_indices.append(int(parts[p_idx]))
                            p_idx += 2
                        else:
                            p_idx += 1
                else:
                    # Parse Row
                    if len(parts) >= 2 and parts[0].isdigit():
                        try:
                            row_atom_idx = int(parts[0])

                            values = parts[2:]
                            for c_i, val_str in enumerate(values):
                                if c_i < len(current_col_indices):
                                    col_atom_idx = current_col_indices[c_i]
                                    val = float(val_str)

                                    # Store unique couplings (J_AB)
                                    if row_atom_idx < col_atom_idx:
                                        self.data["nmr_couplings"].append(
                                            {
                                                "atom_idx1": row_atom_idx,
                                                "atom_idx2": col_atom_idx,
                                                "coupling": val,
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
                                "NMR: could not parse a spin-spin coupling value from %r: %s",
                                line,
                                e,
                            )

                curr += 1

    def _multireference_roots(self):
        """(first line, (mult, root) of the lowest root, states) of the last root table."""
        starts = [i for i, l in enumerate(self.lines) if _ROOT_TABLE.match(l)]
        lowest, states = None, []
        for line in self.lines[starts[-1] + 2 :] if starts else []:
            head = _LOWEST_ROOT.match(line)
            row = _ROOT_ROW.match(line)
            if head:
                lowest = (int(head.group(2)), int(head.group(1)))
            elif row:
                states.append(
                    {
                        "state": int(row.group(1)),
                        "root": int(row.group(2)),
                        "mult": int(row.group(3)),
                        # The eV column has only three decimals.
                        "energy_ev": float(row.group(4)) / 8065.54425,
                        "energy_cm": float(row.group(4)),
                    }
                )
            elif states or line.startswith("---"):
                break
        return (starts[-1] if starts else 0), lowest, states

    def parse_tddft(self):
        """
        Parse TD-DFT/TDA excited states and spectra (Absorption/CD).
        Updated Version:
        - Correctly parses both Length (Electric Dipole) and Velocity gauges.
        - Stores data in 'osc_len', 'osc_vel', 'rot_len', 'rot_vel'.
        - Handles '0-1A -> 1-1A' transition lines and auto-calculates eV from nm.
        - Every state carries 'mult'; states of another multiplicity than the
          ground state (triplets of a closed-shell run) keep zero strengths.
        - A strength is None when the run prints no table of it.
        - CASSCF and NEVPT2 roots carry 'root', ORCA's number within their
          multiplicity, and are excitations from the lowest root of all.
        - Spin-flip states carry 'spin_flip' and are excitations from the lowest
          spin-flip state, as in ORCA's spectrum, not from the high-spin reference.
          That state, and any degenerate with it (zero energy), is not listed.
        """
        self.data["tddft"] = []
        states_dict = {}  # (mult, state_id) -> dict

        # Helper to ensure state dict exists with all gauge keys initialized
        def get_state(idx, mult=None):
            if (mult, idx) not in states_dict:
                states_dict[(mult, idx)] = {
                    "state": idx,
                    "mult": mult,
                    "energy_ev": 0.0,
                    "energy_nm": 0.0,
                    "energy_cm": 0.0,
                    "osc": None,  # Default (usually Length)
                    "osc_len": None,  # Length Gauge
                    "osc_vel": None,  # Velocity Gauge
                    "rotatory_strength": None,  # Default (usually Length)
                    "rot_len": None,  # Length Gauge
                    "rot_vel": None,  # Velocity Gauge
                    "transitions": [],
                }
            return states_dict[(mult, idx)]

        # -------------------------------------------------------------------------
        # PASS 1: Parse Detailed Excited States (Energy + Transitions)
        # -------------------------------------------------------------------------
        current_state_id = -1

        # Only the last TD-DFT run counts (an excited-state optimization
        # prints one per cycle); states from earlier runs used to linger
        # whenever a later run reported fewer roots.
        header_re = re.compile(
            r"^[A-Z0-9/\-\s]*EXCITED STATES(\s*\((SINGLETS|TRIPLETS)\))?$"
        )
        singlet_heads = [
            i
            for i, line in enumerate(self.lines)
            if header_re.match(line.strip()) and "TRIPLETS" not in line
        ]
        run_start = singlet_heads[-1] if singlet_heads else 0

        # Triplets restart at STATE 1 before ORCA 6, so states are keyed by
        # multiplicity too; unrestricted runs label neither and get None.
        ground_mult = self.data.get("mult") or 1
        block_mult = ground_mult
        current_mult = ground_mult
        # An unrestricted run's Mult comes from its contaminated <S**2>, so its
        # states are all listed whatever it says.
        unrestricted = bool(singlet_heads) and "SINGLETS" not in self.lines[run_start]
        spin_flip = unrestricted and self.lines[run_start].strip().startswith("SF-")
        for i in range(run_start, len(self.lines)):
            line = self.lines[i]
            line_strip = line.strip()
            line_upper = line.upper()

            if header_re.match(line_strip):
                if "TRIPLETS" in line_strip:
                    block_mult = 3
                elif "SINGLETS" in line_strip:
                    block_mult = 1
                else:
                    block_mult = ground_mult
                current_state_id = -1
                continue

            # Natural transition orbitals of every state follow the last one.
            if "NATURAL TRANSITION ORBITALS" in line_upper:
                current_state_id = -1
                continue

            # Detect State Header
            match_state = re.search(r"STATE\s+(\d+)\s*:", line_upper)
            if match_state:
                try:
                    current_state_id = int(match_state.group(1))
                    match_mult = re.search(r"\bMULT\s+(\d+)", line_upper)
                    match_s2 = re.search(r"<S\*\*2>\s*=\s*(\d+\.\d+)", line_upper)
                    if match_mult and (spin_flip or not unrestricted):
                        current_mult = int(match_mult.group(1))
                    elif spin_flip and match_s2:
                        # ORCA 5 prints no Mult here.
                        current_mult = _nearest_multiplicity(
                            float(match_s2.group(1)), ground_mult
                        )
                    else:
                        current_mult = block_mult
                    state_entry = get_state(current_state_id, current_mult)

                    # Extract Energies
                    match_ev = re.search(r"([-+]?\d*\.\d+)\s*eV", line, re.IGNORECASE)
                    if match_ev:
                        state_entry["energy_ev"] = float(match_ev.group(1))

                    match_cm = re.search(r"([-+]?\d*\.\d+)\s*cm", line, re.IGNORECASE)
                    if match_cm:
                        state_entry["energy_cm"] = float(match_cm.group(1))

                    match_nm = re.search(r"([-+]?\d*\.\d+)\s*nm", line, re.IGNORECASE)
                    if match_nm:
                        state_entry["energy_nm"] = float(match_nm.group(1))
                except (AttributeError, KeyError, IndexError, TypeError, ValueError):
                    current_state_id = -1

            # Detect Transitions
            elif current_state_id != -1:
                if "-------" in line or "SPECTRUM" in line_upper:
                    pass
                elif _TRANSITION.match(line_strip):
                    parts = line_strip.split(":")
                    if len(parts) >= 2:
                        trans_desc = parts[0].strip()
                        coeff = parts[1].strip()
                        t_str = f"{trans_desc} (coeff: {coeff})"
                        entry = get_state(current_state_id, current_mult)
                        if t_str not in entry["transitions"]:
                            entry["transitions"].append(t_str)

        if spin_flip:
            self._refer_to_spin_flip_ground_state(states_dict)

        lowest_root = None
        if not singlet_heads:
            first, lowest_root, roots = self._multireference_roots()
            run_start = max(run_start, first)
            for root in roots:
                get_state(root["root"], root["mult"]).update(root)

        def table_state(idx, mult):
            # Spin-flip states share one numbering, whatever multiplicity a row has.
            if spin_flip:
                mult = next((m for m, known in states_dict if known == idx), mult)
            return get_state(idx, mult)

        # -------------------------------------------------------------------------
        # PASS 2: Parse Summary Tables (All Gauges)
        # -------------------------------------------------------------------------
        printed = set()  # the strengths this run has a table of

        def parse_summary_table(start_idx, data_key):
            curr = start_idx + 1
            header_found = False

            # 1. Header detection (only confirms the table has started)
            while curr < len(self.lines) and curr < start_idx + 30:
                line = self.lines[curr].strip()
                if not line or "--------" in line:
                    curr += 1
                    continue

                u_line = line.upper()
                # A table needs TRANSITION/STATE plus ENERGY/WAVELENGTH
                if ("TRANSITION" in u_line or "STATE" in u_line) and (
                    "ENERGY" in u_line or "WAVELENGTH" in u_line
                ):
                    header_found = True
                    break

                # Fallback for older output formats
                parts = line.split()
                if len(parts) >= 3 and parts[0].isdigit():
                    header_found = True
                    break

                curr += 1

            if not header_found:
                return
            printed.add(data_key)

            # 2. Parse the data rows
            data_parsing_started = False
            while curr < len(self.lines):
                line = self.lines[curr].strip()
                if not line:
                    curr += 1
                    continue

                # Check for "TOTAL" explicitly (always stop)
                if "TOTAL" in line.upper():
                    break

                # Skip the first separator line encountered (header separator)
                if "--------" in line:
                    if not data_parsing_started:
                        curr += 1
                        # If the very next line is also a separator, skip it too?
                        # Or if we just skipped one and haven't started data, we are now ready.
                        # Let's set a flag to verify we found the header separator.
                        data_parsing_started = True
                        continue
                    else:
                        break  # End of table

                parts = line.split()
                # If we encounter a valid data line (starts with digit), mark as started
                if (len(parts) > 0 and parts[0].isdigit()) or "->" in parts:
                    data_parsing_started = True

                # --- Pattern A: standard format containing the "->" arrow ---
                # e.g. 0-1A  ->  1-1A   2.780   22422   446.0   0.000 ...
                # idx:  0    1     2      3       4       5       6
                if "->" in parts:
                    try:
                        arrow_idx = parts.index("->")
                        # Columns are read relative to the arrow position
                        # arrow+1: Target State (1-1A)
                        # arrow+2: Energy (eV)
                        # arrow+3: Energy (cm-1)
                        # arrow+4: Wavelength (nm)
                        # arrow+5: Value (Strength)

                        if len(parts) > arrow_idx + 5:
                            # 1. State ID. "0-1A -> 1-3A" is a
                            # spin-forbidden triplet whose number clashes
                            # with singlet 1; skip multiplicity changes.
                            target_state_str = parts[arrow_idx + 1]
                            src = re.match(r"^\d+-(\d+)", parts[arrow_idx - 1])
                            dst = re.match(r"^\d+-(\d+)", target_state_str)
                            row_mult = int(dst.group(1)) if dst else ground_mult
                            if lowest_root and src:
                                initial = re.match(r"^(\d+)", parts[arrow_idx - 1])
                                if lowest_root != (
                                    int(src.group(1)),
                                    int(initial.group(1)),
                                ):
                                    curr += 1
                                    continue
                            elif (
                                src
                                and not spin_flip
                                and re.match(r"[1-9]", parts[arrow_idx - 1])
                            ):
                                # From an excited state (DoTrans).
                                curr += 1
                                continue
                            if src and dst and src.group(1) != dst.group(1):
                                match = None
                                if spin_flip:
                                    match = re.search(r"^(\d+)", target_state_str)
                                elif unrestricted:
                                    # Accept the row only for the state it names.
                                    match = re.search(r"^(\d+)", target_state_str)
                                    row_mult = ground_mult
                                    known = states_dict.get(
                                        (ground_mult, int(match.group(1)))
                                    )
                                    ev = float(parts[arrow_idx + 2])
                                    if (
                                        not known
                                        or abs(known["energy_ev"] - ev) > 0.002
                                    ):
                                        match = None
                            else:
                                match = re.search(r"^(\d+)", target_state_str)
                            if match:
                                s_id = int(match.group(1))
                                entry = table_state(s_id, row_mult)

                                # 2. Values (intensity)
                                entry[data_key] = float(parts[arrow_idx + 5])

                                # 3. Energies (fill in when zero / overwrite)
                                # Reading eV here matters when the detailed block (PASS 1) was absent
                                try:
                                    entry["energy_ev"] = float(parts[arrow_idx + 2])
                                except (IndexError, TypeError, ValueError) as e:
                                    logging.debug(
                                        "TD-DFT: could not parse the eV energy for state %d: %s",
                                        s_id,
                                        e,
                                    )

                                try:
                                    entry["energy_cm"] = float(parts[arrow_idx + 3])
                                except (IndexError, TypeError, ValueError) as e:
                                    logging.debug(
                                        "TD-DFT: could not parse the cm**-1 energy for state %d: %s",
                                        s_id,
                                        e,
                                    )

                                try:
                                    entry["energy_nm"] = float(parts[arrow_idx + 4])
                                except (IndexError, TypeError, ValueError) as e:
                                    logging.debug(
                                        "TD-DFT: could not parse the nm wavelength for state %d: %s",
                                        s_id,
                                        e,
                                    )
                    except (
                        AttributeError,
                        KeyError,
                        IndexError,
                        TypeError,
                        ValueError,
                    ):
                        # Skip rows that fail to parse
                        logging.debug("Skipping unparseable TDDFT line", exc_info=True)

                # --- Pattern B: short format, no arrow ---
                #   State  Energy  Wavelength  Value ...
                #   idx 0     1         2        3
                # Column 1 is cm-1 in ORCA <= 5 but eV in some layouts, and
                # both label it only in a second header line. Assuming eV put
                # a ~22000 eV excitation in the table whenever the detailed
                # STATE block was absent, so infer the unit from column 2 (nm),
                # which both layouts agree on.
                elif len(parts) >= 4 and parts[0].isdigit():
                    try:
                        s_id = int(parts[0])
                        entry = table_state(s_id, ground_mult)

                        entry[data_key] = float(parts[3])

                        col1 = float(parts[1])
                        nm = float(parts[2])
                        if entry["energy_nm"] == 0:
                            entry["energy_nm"] = nm

                        if nm > 0.1 and col1 > 0:
                            as_cm = 1e7 / nm
                            as_ev = 1239.84193 / nm
                            col1_is_cm = abs(col1 - as_cm) < abs(col1 - as_ev)
                            if col1_is_cm:
                                if entry["energy_cm"] == 0:
                                    entry["energy_cm"] = col1
                                if entry["energy_ev"] == 0:
                                    entry["energy_ev"] = as_ev
                            elif entry["energy_ev"] == 0:
                                entry["energy_ev"] = col1
                        elif entry["energy_ev"] == 0:
                            entry["energy_ev"] = col1
                    except (
                        AttributeError,
                        KeyError,
                        IndexError,
                        TypeError,
                        ValueError,
                    ) as e:
                        logging.warning(
                            "TD-DFT: could not parse the short-format excitation row %r: %s",
                            line,
                            e,
                        )

                curr += 1

        # Locate tables and parse SPECIFIC gauges, from the last run only.
        # SOC-corrected spectra number spin-orbit states differently and used
        # to overwrite the spin-free strengths of the same index.
        for i in range(run_start, len(self.lines)):
            line_upper = self.lines[i].upper()
            if "SOC" in line_upper or "SPIN ORBIT" in line_upper:
                continue
            # %tddft DoTrans: spectra between excited states, after the normal ones.
            if "TRANSIENT" in line_upper:
                continue

            # Absorption Spectrum
            # The COMBINED (D2+M2+Q2) tables print fosc(D2) to 5 decimals only,
            # and fosc(P2) in their velocity form.
            if "ABSORPTION SPECTRUM" in line_upper and "COMBINED" not in line_upper:
                if "ELECTRIC DIPOLE" in line_upper:
                    # Parse as 'osc_len' AND default 'osc'
                    parse_summary_table(i, "osc_len")
                    parse_summary_table(i, "osc")
                elif "VELOCITY DIPOLE" in line_upper:
                    # Parse as 'osc_vel'
                    parse_summary_table(i, "osc_vel")

            # CD Spectrum
            if "CD SPECTRUM" in line_upper:
                # ORCA 5 titles the length-gauge table plain "CD SPECTRUM".
                if (
                    "ELECTRIC DIPOLE" in line_upper
                    or line_upper.strip() == "CD SPECTRUM"
                ):
                    # Parse as 'rot_len' AND default 'rotatory_strength'
                    parse_summary_table(i, "rot_len")
                    parse_summary_table(i, "rotatory_strength")
                elif "VELOCITY DIPOLE" in line_upper:
                    # Parse as 'rot_vel'
                    parse_summary_table(i, "rot_vel")

        # -------------------------------------------------------------------------
        # FINALIZATION: Fix Missing Units & Sort
        # -------------------------------------------------------------------------
        all_items = list(states_dict.values())

        # A state missing from a printed table is forbidden; without the table
        # its strength is unknown and stays None.
        for item in all_items:
            for key in printed:
                if item[key] is None:
                    item[key] = 0.0

        # 1. Auto-Calculate Missing eV from nm
        for item in all_items:
            if item["energy_ev"] == 0.0:
                if item["energy_nm"] > 0.1:
                    item["energy_ev"] = 1239.84193 / item["energy_nm"]
                elif item["energy_cm"] > 0.1:
                    item["energy_ev"] = item["energy_cm"] / 8065.54425
            if item["energy_ev"] > 0:
                if item["energy_nm"] <= 0:
                    item["energy_nm"] = 1239.84193 / item["energy_ev"]
                if item["energy_cm"] <= 0:
                    item["energy_cm"] = item["energy_ev"] * 8065.54425

        # 2. Filter & Sort
        valid_items = [item for item in all_items if item["energy_ev"] > 0]
        valid_items.sort(key=lambda x: x["energy_ev"])

        self.data["tddft"] = valid_items

    @staticmethod
    def _refer_to_spin_flip_ground_state(states):
        """Drop spin-flip state 1 and count the other states' energies from it."""
        lowest = next((key for key in states if key[1] == 1), None)
        if lowest is None:
            return
        origin = states.pop(lowest)
        for state in states.values():
            state["spin_flip"] = True
            state["energy_cm"] -= origin["energy_cm"]
            # The eV column has only three decimals.
            state["energy_ev"] = state["energy_cm"] / 8065.54425
            state["energy_nm"] = 1e7 / state["energy_cm"] if state["energy_cm"] else 0.0

    def parse_thermal(self):
        """Extract the thermochemistry block (enthalpy, entropy, free energy) into self.data."""
        self.data["thermal"] = {}
        # ORCA Thermochem block
        # Look for "THERMOCHEMISTRY AT 298.15 K"

        start_line = -1
        # Scan for the start of thermochemistry section
        for i, line in enumerate(self.lines):
            line_upper = line.upper()
            if "THERMOCHEMISTRY AT" in line_upper:
                start_line = i

        if start_line != -1:
            curr = start_line

            # Mapping of ORCA labels to JSON keys
            # Using uppercase for case-insensitive matching
            thermal_keys = {
                "ELECTRONIC ENERGY": "electronic_energy",
                "ZERO POINT ENERGY": "zpe",
                "THERMAL VIBRATIONAL CORRECTION": "corr_vib",
                "THERMAL ROTATIONAL CORRECTION": "corr_rot",
                "THERMAL TRANSLATIONAL CORRECTION": "corr_trans",
                "TOTAL THERMAL ENERGY": "thermal_energy",
                "TOTAL THERMAL CORRECTION": "corr_thermal_total",
                "NON-THERMAL (ZPE) CORRECTION": "corr_zpe",
                "TOTAL CORRECTION": "corr_total",
                "TOTAL ENTHALPY": "enthalpy",
                "THERMAL ENTHALPY CORRECTION": "thermal_enthalpy_corr",  # Just RT
                "ELECTRONIC ENTROPY": "s_el",
                "VIBRATIONAL ENTROPY": "s_vib",
                "ROTATIONAL ENTROPY": "s_rot",
                "TRANSLATIONAL ENTROPY": "s_trans",
                "FINAL ENTROPY TERM": "entropy",
                "FINAL GIBBS FREE ENERGY": "gibbs",
                "G-E(EL)": "gibbs_corr",
            }

            while curr < len(self.lines):
                line = self.lines[curr].strip()
                line_upper = line.upper()

                if "TIMINGS FOR INDIVIDUAL MODULES" in line_upper:
                    break

                # Temperature check
                if (
                    "TEMPERATURE" in line_upper
                    and "K" in line_upper
                    and "..." in line_upper
                ):
                    match = re.search(r"(\d+\.\d+)\s*K", line)
                    if match:
                        self.data["thermal"]["temperature"] = float(match.group(1))

                # Iterate through expected keys
                for key_upper, val_key in thermal_keys.items():
                    if key_upper in line_upper:
                        # Extract the numeric value, prioritizing heartrees (Eh)
                        if "Eh" in line:
                            # Split by "Eh" and take the part before it
                            pre_eh = line.split("Eh")[0]
                            # Find the last float-like number in the pre-Eh part
                            val_matches = re.findall(
                                r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?", pre_eh
                            )
                            if val_matches:
                                try:
                                    val = float(val_matches[-1])
                                    self.data["thermal"][val_key] = val
                                except ValueError as e:
                                    logging.warning(
                                        "Thermal: could not parse %s value from %r: %s",
                                        val_key,
                                        pre_eh,
                                        e,
                                    )
                        else:
                            # Fallback: take the last numeric match
                            matches = re.findall(
                                r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?", line
                            )
                            if matches:
                                try:
                                    val = float(matches[-1])
                                    self.data["thermal"][val_key] = val
                                except ValueError as e:
                                    logging.warning(
                                        "Thermal: could not parse %s value from %r: %s",
                                        val_key,
                                        line,
                                        e,
                                    )
                curr += 1

            # Post-processing: Calculate H correction (H - E_el) more accurately
            # ORCA's "Thermal Enthalpy correction" is often just RT.
            # We want the total correction including ZPE and Thermal effects.
            t_data = self.data["thermal"]
            if "enthalpy" in t_data and "electronic_energy" in t_data:
                t_data["enthalpy_corr"] = (
                    t_data["enthalpy"] - t_data["electronic_energy"]
                )
            elif "corr_total" in t_data and "thermal_enthalpy_corr" in t_data:
                # Fallback: H_corr = Total_corr (U-E_el) + RT_corr
                t_data["enthalpy_corr"] = (
                    t_data["corr_total"] + t_data["thermal_enthalpy_corr"]
                )

            # Similarly for Gibbs if not directly found
            if "gibbs" in t_data and "electronic_energy" in t_data:
                t_data["gibbs_corr"] = t_data["gibbs"] - t_data["electronic_energy"]

            freqs = [f.get("freq", 0.0) for f in self.data.get("frequencies", [])]
            imaginary, soft = classify_imaginary(freqs)
            t_data["imaginary_freq_count"] = len(imaginary)
            t_data["imaginary_freqs"] = imaginary
            t_data["soft_imaginary_count"] = len(soft)

            return

        # 2. Final Energy
        for line in reversed(self.lines):
            target = "FINAL SINGLE POINT ENERGY"
            if target in line:
                try:
                    self.data["scf_energy"] = final_energy(line)
                    break
                except (KeyError, IndexError, TypeError, ValueError) as e:
                    logging.warning(
                        "Thermal: could not parse the final single-point energy from %r: %s",
                        line,
                        e,
                    )

    def _read_cartesian_coords(self, header_line):
        """Parse an ORCA CARTESIAN COORDINATES (ANGSTROEM) block starting at header_line."""
        coords = []
        curr = header_line + 2
        while curr < len(self.lines):
            l_geo = self.lines[curr].strip()
            if not l_geo or "---" in l_geo:
                break
            xyz = self._parse_xyz_row(l_geo)
            if xyz is not None:
                coords.append(xyz[1])
            curr += 1
        return coords

    @staticmethod
    def _format_frequency_set_label(index, total, opt_cycle, is_final, modes):
        """Human-readable label for a frequency block in a multi-block job."""
        if is_final and index == total - 1:
            kind = "Final Freq"
        elif opt_cycle is not None:
            kind = f"Opt Cycle {opt_cycle}"
        else:
            kind = f"Freq {index + 1}"
        imaginary, _soft = classify_imaginary([m.get("freq", 0.0) for m in modes])
        return f"#{index + 1}: {kind} ({len(imaginary)} imag)"

    def _parse_frequency_block(self, freq_start, block_end):
        """Parse one VIBRATIONAL FREQUENCIES block and its IR/Raman/normal modes."""
        modes = []
        frequencies_by_id = {}

        curr = freq_start + 1
        # Skip until we find first data line (Index: Value)
        while curr < block_end and curr < freq_start + 10:
            line = self.lines[curr].strip()
            if ":" in line and ("cm**-1" in line or "cm-1" in line):
                break
            curr += 1

        while curr < block_end:
            line = self.lines[curr].strip()
            if "NORMAL MODES" in line or "-------" in line:
                if modes:
                    break

            if not line:
                curr += 1
                continue

            # Format:   0:         0.00 cm**-1
            if ":" in line and ("cm**-1" in line or "cm-1" in line):
                parts = line.split()
                try:
                    val = float(parts[1])
                    mode_id = int(parts[0].rstrip(":"))
                    mode = {"freq": val, "ir": 0.0, "raman": 0.0, "vector": []}
                    modes.append(mode)
                    frequencies_by_id[mode_id] = mode
                except (KeyError, IndexError, TypeError, ValueError) as e:
                    logging.warning(
                        "Frequencies: could not parse the vibrational frequency row %r: %s",
                        line,
                        e,
                    )
            elif modes and ":" not in line:
                break

            curr += 1

        # IR, Raman and normal modes are read only within this frequency block
        # so an earlier block cannot bleed intensities into a later one.
        after_freqs = range(freq_start + 1, block_end)

        # 2. IR Spectrum
        ir_start = -1
        for i in after_freqs:
            if self.lines[i].strip().upper() == "IR SPECTRUM":
                ir_start = i
                break

        has_ir = ir_start != -1
        if has_ir:
            ir_col = self._find_intensity_column(ir_start, ("int", "t**2"), default=3)

            curr = ir_start + 5
            while curr < block_end:
                line = self.lines[curr].strip()
                if "The first frequency" in line or "-----" in line:
                    if "The first frequency" in line:
                        break
                    if "-----" in line and curr > ir_start + 10:
                        break

                parts = line.split()
                if len(parts) > ir_col and ":" in parts[0]:
                    try:
                        idx = int(parts[0].replace(":", ""))
                        inten = float(parts[ir_col])
                        if idx in frequencies_by_id:
                            frequencies_by_id[idx]["ir"] = inten
                            deriv = self._parse_dipole_derivative(line)
                            if deriv is not None:
                                frequencies_by_id[idx]["dipole_deriv"] = deriv
                    except ValueError:
                        logging.debug(
                            "IR row not parsed at column %d: %r", ir_col, line
                        )
                curr += 1

        # 3. Raman
        raman_start = -1
        for i in after_freqs:
            if self.lines[i].strip().upper() == "RAMAN SPECTRUM":
                raman_start = i
                break

        has_raman = raman_start != -1
        if has_raman:
            raman_col = self._find_intensity_column(
                raman_start, ("activity",), default=2
            )
            depol_col = self._find_intensity_column(
                raman_start, ("depolarization",), default=None
            )

            curr = raman_start + 5
            while curr < block_end:
                line = self.lines[curr].strip()
                if "The first frequency" in line or "-----" in line:
                    if "The first frequency" in line:
                        break
                    if "-----" in line and curr > raman_start + 10:
                        break

                parts = line.split()
                if len(parts) > raman_col and ":" in parts[0]:
                    try:
                        idx = int(parts[0].replace(":", ""))
                        act = float(parts[raman_col])
                        if idx in frequencies_by_id:
                            frequencies_by_id[idx]["raman"] = act
                            if depol_col is not None and len(parts) > depol_col:
                                frequencies_by_id[idx]["raman_depol"] = float(
                                    parts[depol_col]
                                )
                    except ValueError:
                        logging.debug(
                            "Raman row not parsed at columns %d/%s: %r",
                            raman_col,
                            depol_col,
                            line,
                        )
                curr += 1

        # 4. VCD, printed by the property step after the vibrational analysis
        row = re.compile(r"^\s*(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
        for i in after_freqs:
            if self.lines[i].strip().upper() != "VCD SPECTRUM CALCULATION":
                continue
            for line in self.lines[i + 1 : block_end]:
                m = row.match(line)
                mode = frequencies_by_id.get(int(m.group(1))) if m else None
                if mode is not None:
                    mode["vcd"] = float(m.group(3))
                elif "Maximum memory" in line or "SUGGESTED CITATIONS" in line:
                    break
            break

        # 5. Normal Modes
        modes_start = -1
        for i in after_freqs:
            if self.lines[i].strip().upper() == "NORMAL MODES":
                modes_start = i
                break

        if modes_start != -1 and self.data["atoms"]:
            n_atoms = len(self.data["atoms"])
            n_coords = n_atoms * 3
            curr = modes_start + 7

            mode_buffer = {}  # m_idx -> [vals]

            while curr < block_end:
                line = self.lines[curr].strip()
                if not line:
                    curr += 1
                    continue
                if "IR SPECTRUM" in line or "--------" in line:
                    break

                try:
                    headers = [int(x) for x in line.split()]
                    start_data = curr + 1
                    for r in range(n_coords):
                        if start_data + r >= block_end:
                            break
                        dline = self.lines[start_data + r]
                        dparts = dline.split()
                        values = [float(x) for x in dparts[1:]]

                        for c, m_idx in enumerate(headers):
                            if m_idx not in mode_buffer:
                                mode_buffer[m_idx] = []
                            if c < len(values):
                                mode_buffer[m_idx].append(values[c])

                    curr = start_data + n_coords
                except ValueError:
                    curr += 1
                    continue

            for m_idx, vec_flat in mode_buffer.items():
                if m_idx in frequencies_by_id and len(vec_flat) == n_coords:
                    vecs = []
                    for k in range(0, len(vec_flat), 3):
                        if k + 2 < len(vec_flat):
                            vecs.append((vec_flat[k], vec_flat[k + 1], vec_flat[k + 2]))
                    frequencies_by_id[m_idx]["vector"] = vecs

        return modes, has_ir, has_raman

    def parse_frequencies(self):
        """Extract all vibrational frequency blocks with their geometries, spectra and vectors."""
        self.data["frequencies"] = []
        self.data["frequency_sets"] = []

        freq_starts = []
        coord_headers = []
        opt_cycles = []
        final_starts = set()  # blocks computed after the optimization converged
        converged = False
        cycle_re = re.compile(r"GEOMETRY OPTIMIZATION CYCLE\s+(\d+)")

        for i, line in enumerate(self.lines):
            upper = line.upper()
            if upper.strip() == "VIBRATIONAL FREQUENCIES":
                freq_starts.append(i)
                if converged:
                    final_starts.add(i)
            elif "CARTESIAN COORDINATES (ANGSTROEM)" in upper:
                coord_headers.append(i)
            elif "GEOMETRY OPTIMIZATION CYCLE" in upper:
                m = cycle_re.search(upper)
                if m:
                    opt_cycles.append((i, int(m.group(1))))
                    converged = False  # the next step of a scan, for example
            elif (
                "THE OPTIMIZATION HAS CONVERGED" in upper
                or "FINAL ENERGY EVALUATION AT THE STATIONARY POINT" in upper
            ):
                converged = True

        if not freq_starts:
            return

        n_atoms = len(self.data.get("atoms") or [])
        default_coords = self.data.get("coords") or []
        total = len(freq_starts)
        frequency_sets = []

        for idx, freq_start in enumerate(freq_starts):
            block_end = freq_starts[idx + 1] if idx + 1 < total else len(self.lines)
            modes, has_ir, has_raman = self._parse_frequency_block(
                freq_start, block_end
            )
            if not modes:
                continue  # only the header is there: the job is still running

            # Link the most recent geometry printed before this frequency block.
            prev_coord_line = None
            for ch in coord_headers:
                if ch < freq_start:
                    prev_coord_line = ch
                else:
                    break
            coords = (
                self._read_cartesian_coords(prev_coord_line)
                if prev_coord_line is not None
                else []
            )
            if not coords or (n_atoms and len(coords) != n_atoms):
                coords = default_coords

            opt_cycle = None
            for cyc_line, cyc_num in opt_cycles:
                if cyc_line < freq_start:
                    opt_cycle = cyc_num
                else:
                    break
            frequency_sets.append(
                {
                    "opt_cycle": opt_cycle,
                    "is_final": freq_start in final_starts,
                    "coords": coords,
                    "frequencies": modes,
                    "has_ir": has_ir,
                    "has_raman": has_raman,
                    "has_vcd": any("vcd" in m for m in modes),
                }
            )

        for index, fset in enumerate(frequency_sets):
            fset["index"] = index
            fset["label"] = self._format_frequency_set_label(
                index,
                len(frequency_sets),
                fset["opt_cycle"],
                fset["is_final"],
                fset["frequencies"],
            )
        self.data["frequency_sets"] = frequency_sets
        if frequency_sets:
            self.data["frequencies"] = frequency_sets[-1]["frequencies"]

    def _find_intensity_column(self, section_start, wanted, default):
        """Index of the first column in `wanted` within a spectrum header.

        ORCA's IR/Raman tables carry a "Mode freq ..." header whose columns
        move between versions. The header names the mode and frequency
        columns too, so its token positions line up with the data rows —
        but only once inline unit tokens are dropped. The Raman header reads
        "Mode freq (cm**-1) Activity Depolarization" while its rows carry no
        unit column, so counting "(cm**-1)" put every lookup one place to the
        right: Raman activity was read from the depolarization column, and
        ORCA 4's "Mode freq (cm**-1) T**2 ..." IR header resolved to TX.

        Falls back to `default` when no header is recognized.
        """
        for i in range(section_start + 1, min(section_start + 6, len(self.lines))):
            tokens = self.lines[i].split()
            if not tokens or tokens[0].lower() != "mode":
                continue
            lowered = [t.lower().strip(":") for t in tokens if not t.startswith("(")]
            for name in wanted:
                if name in lowered:
                    return lowered.index(name)
        return default

    @staticmethod
    def _parse_dipole_derivative(line):
        """The (TX TY TZ) triple an IR row carries, or None.

        ORCA prints the mode's transition dipole derivative in parentheses
        after the intensity columns -- "( 0.040181 -0.009108  0.002223)" --
        in atomic units. Older versions omit it entirely, so a row without
        the group is normal rather than an error. Matched on the parenthesis
        group instead of fixed columns because the leading columns move
        between ORCA versions (the same reason ir_col is looked up).
        """
        m = re.search(r"\(([^)]*)\)", line)
        if not m:
            return None
        parts = m.group(1).split()
        if len(parts) != 3:
            return None
        try:
            return tuple(float(p) for p in parts)
        except ValueError:
            logging.debug("Unparseable dipole derivative group: %r", line)
            return None
