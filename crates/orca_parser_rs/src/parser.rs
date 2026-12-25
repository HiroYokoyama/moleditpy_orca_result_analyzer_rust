// orca_parser_rs — Rust-powered parser for ORCA quantum chemistry output files.
// Exposed to Python via PyO3.  Drop-in replacement for parser.py's OrcaParser.
//
// Public surface:
//   parse_all(content: str) -> dict          — parse a complete ORCA output string
//   parse_xyz_content(content: str) -> list  — parse multi-frame XYZ content

use once_cell::sync::Lazy;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use regex::Regex;
use std::collections::HashMap;

/// 1 atomic unit of electric dipole moment (e*a0) in Debye.
const AU_TO_DEBYE: f64 = 2.541746473;

// ---------------------------------------------------------------------------
// Compiled regex cache (compiled once, reused for every call)
// ---------------------------------------------------------------------------

static RE_FLOAT: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?").unwrap());
/// "[file /path/foo.cpp, line 123]" — an ORCA error signature.
static RE_FILE_LINE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)\[file\s+[^,\]]+,\s*line\s*\d+\]").unwrap());
static RE_DISPERSION: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"Dispersion correction\s+(-?\d+\.\d+(?:[eE][-+]?\d+)?)").unwrap());
static RE_MAYER_BOND: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"B\(\s*(\d+)-(\w+)\s*,\s*(\d+)-(\w+)\s*\)\s*:\s*(-?\d+\.\d+)").unwrap()
});
static RE_COMPONENT_FLOAT: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][-+]?\d+)?").unwrap());
/// The label must be a whole word: without \b the trailing "e" of a preceding
/// word (e.g. "Coordinate 1.2") matches the bare-"E" alternative
/// case-insensitively and steals the wrong number as the energy.
static RE_ENERGY_LABEL: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)\b(?:Energy|E)\b[=:\s]+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)")
        .unwrap()
});
static RE_DIST_LABEL: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)\b(?:Dist(?:ance)?|Coord(?:inate)?|Scan)[=:\s]+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)")
        .unwrap()
});
static RE_SCAN_STEP: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)STEP\s+(\d+)").unwrap());
static RE_FUSED_LABEL: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^\s*([A-Z][a-z]?)(\d+)(\s)").unwrap());
static RE_MERGED_ATOM: Lazy<Regex> = Lazy::new(|| Regex::new(r"^(\d+)([A-Za-z]+)$").unwrap());
static RE_NEB_TRJ: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)Current trajectory will be written to\s*\.+\s*(.+)").unwrap());
static RE_NEB_KEYWORD: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)^\|\s*\d+>\s*!.*\bNEB\b").unwrap());
static RE_NEB_TS_KEYWORD: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)^\|\s*\d+>\s*!.*\bNEB-TS\b").unwrap());
static RE_ORCA_JOB: Lazy<Regex> = Lazy::new(|| Regex::new(r"ORCA-JOB\s+\S+").unwrap());
static RE_FINAL_SP: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)FINAL SINGLE POINT ENERGY\D*?(-?\d+\.\d+)").unwrap());
/// Cycle banner; the max-cycles warning also ends "... number of optimization cycles".
static RE_OPT_CYCLE: Lazy<Regex> = Lazy::new(|| Regex::new(r"OPTIMIZATION CYCLE\s+(\d+)").unwrap());
static RE_CASSCF_CONVERGED: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"CAS-SCF (?:GRADIENT|ENERGY)\s+HAS CONVERGED").unwrap());
static RE_CASSCF_BLOCKS: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^NUMBER OF MULTIPLICITY BLOCKS\s*\.+\s*(\d+)").unwrap());
static RE_CASSCF_BLOCK_MULT: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^MULTIPLICITY\s+\.{3}\s+\d+$").unwrap());
static RE_PROPERTY_STATE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^\s*State\s+:\s+[1-9]").unwrap());
/// The line of dashes under a section title.
static RE_HEADING_RULE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^\s*-{3,}\s*$").unwrap());
static RE_FIVE_DECIMALS: Lazy<Regex> = Lazy::new(|| Regex::new(r"-?\d+\.\d{5}").unwrap());
static RE_AO_LABEL: Lazy<Regex> = Lazy::new(|| Regex::new(r"^\d+[spdfghik]").unwrap());
// ---------------------------------------------------------------------------
// Tiny helpers
// ---------------------------------------------------------------------------

fn parse_f64(s: &str) -> Option<f64> {
    s.trim()
        .replace(['D', 'd'], "E")
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

fn parse_i32(s: &str) -> Option<i32> {
    s.trim().parse::<i32>().ok()
}

// ---------------------------------------------------------------------------
// Internal data structures
// ---------------------------------------------------------------------------

#[derive(Default)]
struct ParsedData {
    scf_energy: Option<f64>,
    converged: bool,
    atoms: Vec<String>,
    coords: Vec<[f64; 3]>,
    charge: i32,
    mult: i32,
    version: Option<String>,
    is_scan: bool,
    is_neb: bool,
    is_neb_ts: bool,
    virtual_orbitals_cut: bool,
    /// Line of the first orbital block, for the check of its geometry.
    mo_start: Option<usize>,
    neb_trj_file: Option<String>,
    irc_trj_file: Option<String>,

    scf_traces: Vec<ScfTrace>,
    orbital_energies: Vec<OrbitalEnergy>,
    charges: HashMap<String, Vec<ChargeEntry>>,
    dipole: Option<Dipole>,
    nmr_shielding: Vec<NmrShielding>,
    nmr_couplings: Vec<NmrCoupling>,
    /// Parallel to `atoms`: true for ghost atoms (zero nuclear charge).
    atom_ghost: Vec<bool>,
    nics: Vec<NicsPoint>,
    all_gradients: Vec<GradientBlock>,
    gradients: Vec<Gradient>,
    basis_set_shells: Vec<BasisShell>,
    mo_coeffs: HashMap<String, MoCoeff>,
    /// Keys of `mo_coeffs` as printed; a HashMap has no order of its own.
    mo_order: Vec<String>,

    termination_status: String,
    dispersion: Option<f64>,
    mayer_bond_orders: Vec<MayerBond>,
    energy_components: Vec<EnergyComponent>,
}

#[derive(Clone)]
struct MayerBond {
    atom_idx1: i32,
    atom_sym1: String,
    atom_idx2: i32,
    atom_sym2: String,
    order: f64,
}

#[derive(Clone)]
struct EnergyComponent {
    label: String,
    value: f64,
    dimensionless: bool,
}

#[derive(Default, Clone)]
struct ScfTrace {
    step: String,
    iterations: Vec<ScfIter>,
}

#[derive(Default, Clone)]
struct ScfIter {
    iter: i32,
    energy: f64,
}

#[derive(Default, Clone)]
struct OrbitalEnergy {
    index: i32,
    occupation: f64,
    energy_eh: f64,
    energy_ev: f64,
    spin: String,
    orb_type: String,
}

#[derive(Default, Clone)]
struct ChargeEntry {
    atom_idx: i32,
    atom_sym: String,
    charge: f64,
    spin: Option<f64>,
    population: Option<f64>,
    valency: Option<f64>,
    bonded_valency: Option<f64>,
    free_valency: Option<f64>,
    core: Option<f64>,
    valence: Option<f64>,
    rydberg: Option<f64>,
    total: Option<f64>,
    homo_mulliken: Option<f64>,
    homo_loewdin: Option<f64>,
    lumo_mulliken: Option<f64>,
    lumo_loewdin: Option<f64>,
}

#[derive(Default, Clone)]
struct Dipole {
    /// Components as ORCA prints them: atomic units (e*a0).
    x: f64,
    y: f64,
    z: f64,
    magnitude_au: f64,
    magnitude_debye: f64,
}

#[derive(Default, Clone)]
struct NmrShielding {
    atom_idx: i32,
    atom_sym: String,
    shielding: f64,
    ghost: bool,
}

#[derive(Default, Clone)]
struct NicsPoint {
    atom_idx: i32,
    nics: f64,
    coords: Option<[f64; 3]>,
}

#[derive(Default, Clone)]
struct NmrCoupling {
    atom_idx1: i32,
    atom_idx2: i32,
    coupling: f64,
}

#[derive(Default, Clone)]
struct GradientBlock {
    line: usize,
    grads: Vec<Gradient>,
}

#[derive(Default, Clone)]
struct Gradient {
    atom_idx: usize,
    atom_sym: String,
    vector: [f64; 3],
}

#[derive(Default, Clone)]
struct BasisShell {
    atom_idx: usize,
    origin: [f64; 3],
    l: i32,
    exps: Vec<f64>,
    coeffs: Vec<f64>,
}

#[derive(Default, Clone)]
struct MoCoeff {
    coeffs: Vec<MoCoeffEntry>,
    spin: String,
    energy: f64,
    occ: f64,
    id: i32,
}

#[derive(Default, Clone)]
struct MoCoeffEntry {
    atom_idx: i32,
    sym: String,
    orb: String,
    coeff: f64,
}

// ---------------------------------------------------------------------------
// Main parser struct
// ---------------------------------------------------------------------------

struct OrcaRustParser<'a> {
    lines: Vec<&'a str>,
}

impl<'a> OrcaRustParser<'a> {
    fn new(content: &'a str) -> Self {
        OrcaRustParser {
            lines: content.lines().collect(),
        }
    }

    fn get(&self, i: usize) -> &str {
        self.lines.get(i).copied().unwrap_or("")
    }

    fn len(&self) -> usize {
        self.lines.len()
    }

    // -----------------------------------------------------------------------
    // parse_all — orchestrates all parsing methods
    // -----------------------------------------------------------------------
    fn parse(&self) -> ParsedData {
        let mut data = ParsedData::default();
        data.mult = 1;
        self.parse_basic(&mut data);
        self.parse_gradients(&mut data);
        self.parse_orbital_energies(&mut data);
        self.parse_mo_coeffs(&mut data);
        self.parse_charges(&mut data);
        self.parse_dipole(&mut data);
        self.parse_nmr(&mut data);
        self.parse_basis_set(&mut data);
        self.parse_scf_trace(&mut data);
        self.parse_termination_status(&mut data);
        self.parse_dispersion(&mut data);
        self.parse_mayer_bond_orders(&mut data);
        self.parse_energy_components(&mut data);
        data
    }

    // -----------------------------------------------------------------------
    // parse_basic
    // -----------------------------------------------------------------------
    fn parse_basic(&self, data: &mut ParsedData) {
        let mut nuclear_charges: Vec<f64> = Vec::new();
        // The last SCF and the last optimization cycle decide, not any before them.
        let mut scf_ok = false;
        let mut opt_pending = false;
        let mut casscf_blocks = 1;
        for (i, &line) in self.lines.iter().enumerate() {
            if line.contains("Program Version") {
                if let Some(v) = line.split("Version").nth(1) {
                    if let Some(tok) = v.trim().split_whitespace().next() {
                        data.version = Some(tok.to_string());
                    }
                }
            }

            let stripped = line.trim();
            let uu = stripped.to_uppercase();

            if uu.contains("FINAL SINGLE POINT ENERGY") {
                // A note may follow the number.
                if let Some(cap) = RE_FINAL_SP.captures(stripped) {
                    if let Some(v) = parse_f64(&cap[1]) {
                        data.scf_energy = Some(v);
                    }
                }
            }
            if uu.contains("TOTAL CHARGE") {
                if let Some(v) = stripped
                    .split_whitespace()
                    .last()
                    .and_then(|s| parse_i32(s))
                {
                    data.charge = v;
                }
            }
            if let Some(cap) = RE_CASSCF_BLOCKS.captures(&uu) {
                casscf_blocks = parse_i32(&cap[1]).unwrap_or(1);
            } else if casscf_blocks > 1 && RE_CASSCF_BLOCK_MULT.is_match(&uu) {
                // An average over several multiplicities keeps the input's.
            } else if uu.starts_with("MULTIPLICITY")
                && i > 0
                && RE_PROPERTY_STATE.is_match(self.get(i - 1))
            {
                // The multiplicity of an excited state's density.
            } else if uu.contains("MULTIPLICITY") {
                if let Some(v) = stripped
                    .split_whitespace()
                    .last()
                    .and_then(|s| parse_i32(s))
                {
                    // A CASSCF property block reports "Multiplicity : -1".
                    if v > 0 {
                        data.mult = v;
                    }
                }
            }
            if uu.contains("SCF CONVERGED") || RE_CASSCF_CONVERGED.is_match(&uu) {
                scf_ok = true;
            } else if uu.contains("SCF NOT CONVERGED") {
                scf_ok = false;
            } else if uu.contains("OPTIMIZATION CONVERGED") || uu.contains("HURRAY") {
                scf_ok = true;
                opt_pending = false;
            } else if RE_OPT_CYCLE.is_match(&uu) || uu.contains("OPTIMIZATION DID NOT CONVERGE") {
                opt_pending = true;
            }
            if uu.contains("RELAXED SURFACE SCAN") {
                data.is_scan = true;
            }
            if uu.contains("NUDGED ELASTIC BAND") || RE_NEB_KEYWORD.is_match(stripped) {
                data.is_neb = true;
            }
            if RE_NEB_TS_KEYWORD.is_match(stripped) {
                data.is_neb_ts = true;
            }
            if uu.contains("CURRENT TRAJECTORY WILL BE WRITTEN TO") {
                if let Some(cap) = RE_NEB_TRJ.captures(line) {
                    data.neb_trj_file = Some(cap[1].trim().to_string());
                } else {
                    data.neb_trj_file = stripped.split_whitespace().last().map(|s| s.to_string());
                }
            }
            if uu.contains("STORING FULL IRC TRAJECTORY IN") {
                if let Some((_, rhs)) = line.split_once("....") {
                    data.irc_trj_file = Some(rhs.trim().to_string());
                }
            }
            if uu.contains("CARTESIAN COORDINATES (ANGSTROEM)") {
                data.atoms.clear();
                data.coords.clear();
                let mut curr = i + 2;
                while curr < self.len() {
                    let lg = self.get(curr).trim();
                    if lg.is_empty() || lg.contains("---") {
                        break;
                    }
                    let parts: Vec<&str> = lg.split_whitespace().collect();
                    if parts.len() >= 4 {
                        if let (Some(x), Some(y), Some(z)) = (
                            parse_f64(parts[1]),
                            parse_f64(parts[2]),
                            parse_f64(parts[3]),
                        ) {
                            data.atoms.push(parts[0].to_string());
                            data.coords.push([x, y, z]);
                        }
                    }
                    curr += 1;
                }
            }
            if uu.contains("CARTESIAN COORDINATES (A.U.)") {
                nuclear_charges = self.read_nuclear_charges(i + 3);
            }
        }
        data.converged = scf_ok && !opt_pending;
        data.atom_ghost = if nuclear_charges.len() == data.atoms.len() {
            nuclear_charges.iter().map(|&za| za == 0.0).collect()
        } else {
            vec![false; data.atoms.len()]
        };
    }

    /// ZA column of an A.U. coordinate table; ghost atoms carry no charge.
    fn read_nuclear_charges(&self, start: usize) -> Vec<f64> {
        let mut charges = Vec::new();
        for k in start..self.len() {
            let parts: Vec<&str> = self.get(k).split_whitespace().collect();
            if parts.len() < 8 || !parts[0].chars().all(|c| c.is_ascii_digit()) {
                break;
            }
            match parse_f64(parts[2]) {
                Some(za) => charges.push(za),
                None => break,
            }
        }
        charges
    }

    // -----------------------------------------------------------------------
    // parse_gradients
    // -----------------------------------------------------------------------
    fn parse_gradients(&self, data: &mut ParsedData) {
        data.gradients.clear();
        data.all_gradients.clear();

        let mut gradient_starts: Vec<usize> = Vec::new();
        for (i, &line) in self.lines.iter().enumerate() {
            let uu = line.trim().to_uppercase();
            if uu.contains("CARTESIAN GRADIENT") && !uu.contains("NORM") {
                gradient_starts.push(i);
            }
        }

        for &start_idx in &gradient_starts {
            let mut block_grads: Vec<Gradient> = Vec::new();
            let mut curr = start_idx + 1;
            let mut found_data = false;

            while curr < self.len() && curr < start_idx + 15 {
                let line = self.get(curr).trim();
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 3 && parts[0].parse::<i32>().is_ok() {
                    found_data = true;
                    break;
                }
                curr += 1;
            }
            if !found_data {
                continue;
            }

            while curr < self.len() {
                let line = self.get(curr).trim();
                if line.contains("-------") || line.contains("Difference to") || line.is_empty() {
                    break;
                }
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 5 {
                    let parsed = if parts.len() >= 6 && parts[2] == ":" {
                        parse_i32(parts[0]).and_then(|idx_raw| {
                            let vx = parse_f64(parts[3])?;
                            let vy = parse_f64(parts[4])?;
                            let vz = parse_f64(parts[5])?;
                            let idx = usize::try_from(idx_raw).ok()?;
                            Some((idx, parts[1].to_string(), vx, vy, vz))
                        })
                    } else {
                        parse_i32(parts[0]).and_then(|idx_raw| {
                            let vx = parse_f64(parts[2])?;
                            let vy = parse_f64(parts[3])?;
                            let vz = parse_f64(parts[4])?;
                            let idx = usize::try_from(idx_raw).ok()?;
                            Some((idx, parts[1].to_string(), vx, vy, vz))
                        })
                    };
                    if let Some((idx, sym, vx, vy, vz)) = parsed {
                        block_grads.push(Gradient {
                            atom_idx: idx,
                            atom_sym: sym,
                            vector: [vx, vy, vz],
                        });
                    }
                }
                curr += 1;
            }

            if !block_grads.is_empty() {
                let offset = usize::from(!block_grads.iter().any(|g| g.atom_idx == 0));
                for grad in &mut block_grads {
                    grad.atom_idx -= offset;
                }
                data.all_gradients.push(GradientBlock {
                    line: start_idx,
                    grads: block_grads,
                });
            }
        }

        if let Some(last) = data.all_gradients.last() {
            data.gradients = last.grads.clone();
        }
    }

    // -----------------------------------------------------------------------
    // parse_orbital_energies
    // -----------------------------------------------------------------------
    fn parse_orbital_energies(&self, data: &mut ParsedData) {
        data.orbital_energies.clear();

        let mut start_indices: Vec<(usize, String)> = Vec::new();
        for (i, &line) in self.lines.iter().enumerate() {
            let uu = line.to_uppercase();
            let next_has_dashes = i + 1 < self.len() && self.get(i + 1).contains("---");
            if uu.trim() == "ORBITAL ENERGIES" && next_has_dashes {
                start_indices.push((i, "restricted".to_string()));
            } else if uu.contains("SPIN UP ORBITALS") {
                start_indices.push((i, "alpha".to_string()));
            } else if uu.contains("SPIN DOWN ORBITALS") {
                start_indices.push((i, "beta".to_string()));
            }
        }

        if let Some(last) = start_indices
            .iter()
            .filter(|(_, spin)| spin == "restricted")
            .map(|(i, _)| *i)
            .max()
        {
            start_indices.retain(|(i, _)| *i >= last);
        }
        // Keep last occurrence of each spin type
        let mut final_map: HashMap<String, usize> = HashMap::new();
        for (idx, spin) in start_indices {
            final_map.insert(spin, idx);
        }
        if final_map.contains_key("alpha") || final_map.contains_key("beta") {
            final_map.remove("restricted");
        }
        let mut filtered: Vec<(usize, String)> =
            final_map.into_iter().map(|(s, i)| (i, s)).collect();
        filtered.sort_by_key(|(i, _)| *i);

        for (start_idx, spin) in filtered {
            let mut curr = start_idx + 1;
            // Find column header
            while curr < self.len() && curr < start_idx + 10 {
                let line = self.get(curr);
                if line.contains("NO")
                    && (line.contains("OCC") || line.contains("E(Eh)") || line.contains("E(eV)"))
                {
                    curr += 1;
                    break;
                }
                curr += 1;
            }
            while curr < self.len() {
                let line = self.get(curr).trim();
                if line.starts_with("*Only the first") {
                    data.virtual_orbitals_cut = true;
                }
                if line.is_empty()
                    || line.contains("---")
                    || line.contains("****")
                    || line.contains("MULLIKEN")
                    || line.to_uppercase().contains("ORBITALS")
                {
                    break;
                }
                if line.starts_with('*') {
                    curr += 1;
                    continue;
                }
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 4 {
                    let first = parts[0].trim_start_matches('-');
                    if let (Some(orb_idx), Some(occ), Some(e_eh), Some(e_ev)) = (
                        parse_i32(first),
                        parse_f64(parts[1]),
                        parse_f64(parts[2]),
                        parse_f64(parts[3]),
                    ) {
                        let orb_type = if occ > 0.1 { "occupied" } else { "virtual" };
                        data.orbital_energies.push(OrbitalEnergy {
                            index: orb_idx,
                            occupation: occ,
                            energy_eh: e_eh,
                            energy_ev: e_ev,
                            spin: spin.clone(),
                            orb_type: orb_type.to_string(),
                        });
                    }
                }
                curr += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // parse_mo_coeffs
    // -----------------------------------------------------------------------
    fn parse_mo_coeffs(&self, data: &mut ParsedData) {
        let mut start_indices: Vec<(usize, String)> = Vec::new();
        for (i, &line) in self.lines.iter().enumerate() {
            let uu = line.to_uppercase();
            let next_has_dashes = i + 1 < self.len() && self.get(i + 1).contains("---");
            if uu.contains("MOLECULAR ORBITALS") && next_has_dashes {
                start_indices.push((i, "restricted".to_string()));
            } else if uu.contains("SPIN UP ORBITALS") && next_has_dashes {
                start_indices.push((i, "alpha".to_string()));
            } else if uu.contains("SPIN DOWN ORBITALS") && next_has_dashes {
                start_indices.push((i, "beta".to_string()));
            }
        }

        if let Some(last) = start_indices
            .iter()
            .filter(|(_, spin)| spin == "restricted")
            .map(|(i, _)| *i)
            .max()
        {
            start_indices.retain(|(i, _)| *i >= last);
        }
        // Keep last occurrence per spin type
        let mut final_map: HashMap<String, usize> = HashMap::new();
        for (idx, spin) in start_indices {
            final_map.insert(spin, idx);
        }
        let mut filtered: Vec<(usize, String)> =
            final_map.into_iter().map(|(s, i)| (i, s)).collect();
        filtered.sort_by_key(|(i, _)| *i);
        data.mo_start = filtered.first().map(|(i, _)| *i);

        for (start_idx, spin) in filtered {
            let mut curr = start_idx + 2;
            let header_line = self.get(start_idx).to_uppercase();
            let mut current_spin = spin.clone();
            if spin == "restricted" && header_line.contains("(UHF)") {
                current_spin = "alpha".to_string();
            }

            let mut current_mos: Vec<i32> = Vec::new();
            let mut last_first_mo_idx: i32 = -1;

            while curr < self.len() {
                let line = self.get(curr).trim();
                if line.is_empty() {
                    curr += 1;
                    continue;
                }
                if line.contains("TIMINGS") || line.starts_with('*') {
                    break;
                }
                if line.contains("--------") {
                    curr += 1;
                    continue;
                }
                // LargePrint puts the density matrix after the orbitals, laid
                // out like another set of them: any section title ends the block.
                if line.starts_with(|c: char| c.is_alphabetic())
                    && curr + 1 < self.len()
                    && RE_HEADING_RULE.is_match(self.get(curr + 1))
                {
                    break;
                }

                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.is_empty() {
                    curr += 1;
                    continue;
                }

                // Check if header line (all integers)
                let all_int = parts.iter().all(|p| p.parse::<i32>().is_ok());
                if all_int && !parts.is_empty() {
                    current_mos = parts.iter().filter_map(|p| parse_i32(p)).collect();

                    // Detect spin switch
                    if let Some(&first) = current_mos.first() {
                        if first <= last_first_mo_idx && last_first_mo_idx != -1 {
                            if current_spin == "alpha" || current_spin == "restricted" {
                                current_spin = "beta".to_string();
                            }
                        }
                        last_first_mo_idx = first;
                    }

                    // Initialize MO storage
                    for &idx in &current_mos {
                        let key = format!("{}_{}", idx, current_spin);
                        if !data.mo_coeffs.contains_key(&key) {
                            data.mo_order.push(key.clone());
                        }
                        data.mo_coeffs.entry(key).or_insert_with(|| MoCoeff {
                            spin: current_spin.clone(),
                            id: idx,
                            ..Default::default()
                        });
                    }

                    // Parse energy / occ lines that follow
                    if curr + 2 < self.len() {
                        let mut next1: Vec<&str> = self.get(curr + 1).split_whitespace().collect();
                        if next1.len() != current_mos.len() {
                            // %10.5f columns touch at or below -1000 Eh, as in
                            // the core orbitals of heavy atoms.
                            next1 = RE_FIVE_DECIMALS
                                .find_iter(self.get(curr + 1))
                                .map(|m| m.as_str())
                                .collect();
                        }
                        let next2: Vec<&str> = self.get(curr + 2).split_whitespace().collect();
                        if next1.len() == current_mos.len() && next2.len() == current_mos.len() {
                            let energies: Option<Vec<f64>> =
                                next1.iter().map(|s| parse_f64(s)).collect();
                            let occs: Option<Vec<f64>> =
                                next2.iter().map(|s| parse_f64(s)).collect();
                            if let (Some(energies), Some(occs)) = (energies, occs) {
                                for (k, &mo_idx) in current_mos.iter().enumerate() {
                                    let key = format!("{}_{}", mo_idx, current_spin);
                                    if let Some(entry) = data.mo_coeffs.get_mut(&key) {
                                        entry.energy = energies[k];
                                        entry.occ = occs[k];
                                    }
                                }
                                curr += 2;
                            }
                        }
                    }
                    curr += 1;
                    continue;
                }

                // Coefficient line
                if parts.len() >= 2 {
                    let (atom_idx, sym, orb, val_strs): (i32, String, String, Vec<&str>) =
                        if let Some(cap) = RE_MERGED_ATOM.captures(parts[0]) {
                            if parts.len() >= 3 {
                                let ai = parse_i32(&cap[1]).unwrap_or(-1);
                                (
                                    ai,
                                    cap[2].to_string(),
                                    parts[1].to_string(),
                                    parts[2..].to_vec(),
                                )
                            } else {
                                curr += 1;
                                continue;
                            }
                        } else if parts.len() >= 3 && parts[0].parse::<i32>().is_ok() {
                            let ai = parse_i32(parts[0]).unwrap_or(-1);
                            (
                                ai,
                                parts[1].to_string(),
                                parts[2].to_string(),
                                parts[3..].to_vec(),
                            )
                        } else {
                            curr += 1;
                            continue;
                        };
                    if !RE_AO_LABEL.is_match(&orb) {
                        // A population-analysis row ("0 C :  0.0164") whose value
                        // count matches a short last block.
                        curr += 1;
                        continue;
                    }

                    let joined = val_strs.join(" ");
                    let values: Vec<&str> =
                        RE_FLOAT.find_iter(&joined).map(|m| m.as_str()).collect();
                    if values.len() == current_mos.len() {
                        for (k, v_str) in values.iter().enumerate() {
                            if let Some(val) = parse_f64(v_str) {
                                let mo_idx = current_mos[k];
                                let key = format!("{}_{}", mo_idx, current_spin);
                                if let Some(entry) = data.mo_coeffs.get_mut(&key) {
                                    entry.coeffs.push(MoCoeffEntry {
                                        atom_idx,
                                        sym: sym.clone(),
                                        orb: orb.clone(),
                                        coeff: val,
                                    });
                                }
                            }
                        }
                    }
                }
                curr += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // parse_charges
    // -----------------------------------------------------------------------
    fn parse_charges(&self, data: &mut ParsedData) {
        let mut mulliken_start: i64 = -1;
        let mut loewdin_start: i64 = -1;
        let mut hirshfeld_start: i64 = -1;
        let mut mayer_start: i64 = -1;
        let mut nbo_start: i64 = -1;
        let mut nbo_run_read = false;
        let mut chelpg_start: i64 = -1;
        let mut mk_start: i64 = -1;
        let mut mbis_start: i64 = -1;
        let mut resp_start: i64 = -1;
        let mut fmo_start: i64 = -1;

        for (i, &line) in self.lines.iter().enumerate() {
            let uu = line.to_uppercase();
            if uu.contains("MULLIKEN ATOMIC CHARGES") {
                mulliken_start = i as i64;
            } else if uu.contains("LOEWDIN ATOMIC CHARGES") {
                loewdin_start = i as i64;
            } else if uu.contains("HIRSHFELD ANALYSIS") {
                hirshfeld_start = i as i64;
            } else if uu.contains("MAYER POPULATION ANALYSIS") {
                mayer_start = i as i64;
            } else if starts_nbo_run(line) {
                nbo_run_read = false;
            } else if uu.contains("NATURAL POPULATIONS") && !nbo_run_read {
                // The first table of an NBO run is the spin-summed one; an
                // open-shell run follows it with alpha and beta tables.
                nbo_start = i as i64;
                nbo_run_read = true;
            } else if (uu.contains("CHELPG ATOMIC CHARGES") || uu.contains("CHELPG CHARGES"))
                && !uu.contains("GENERATION")
                && !uu.contains("CALCULATED")
            {
                chelpg_start = i as i64;
            } else if uu.contains("MERZ-KOLLMAN ATOMIC CHARGES") || uu.contains("MK ATOMIC CHARGES")
            {
                mk_start = i as i64;
            } else if uu.contains("MBIS ANALYSIS") {
                mbis_start = i as i64;
            } else if (uu.contains("RESP ATOMIC CHARGES") || uu.contains("RESP CHARGES"))
                && !uu.contains("GENERATION")
                && !uu.contains("CALCULATED")
            {
                resp_start = i as i64;
            } else if uu.contains("FRONTIER MOLECULAR ORBITAL POPULATION ANALYSIS") {
                fmo_start = i as i64;
            }
        }

        // Standard block parser
        let parse_standard = |start_idx: i64,
                              header_lines: usize,
                              hirshfeld: bool,
                              mbis: bool|
         -> Vec<ChargeEntry> {
            let mut res = Vec::new();
            if start_idx < 0 {
                return res;
            }
            let mut curr = start_idx as usize + header_lines;
            while curr < self.len() {
                let line = self.get(curr).trim();
                let upper = line.to_uppercase();
                if [
                    "ATOMIC CHARGES",
                    "HIRSHFELD ANALYSIS",
                    "MBIS ANALYSIS",
                    "MAYER POPULATION ANALYSIS",
                    "NATURAL POPULATIONS",
                    "CHELPG CHARGES",
                    "RESP CHARGES",
                ]
                .iter()
                .any(|marker| upper.contains(marker))
                {
                    break;
                }
                if line.is_empty() || line.contains("---") || line.contains("Sum of") {
                    if !res.is_empty() {
                        break;
                    }
                    curr += 1;
                    continue;
                }
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    let (idx_str, sym, mut values) =
                        if let Some(cap) = RE_MERGED_ATOM.captures(parts[0]) {
                            (cap[1].to_string(), cap[2].to_string(), &parts[1..])
                        } else {
                            let idx = parts[0].trim_end_matches(':').to_string();
                            let sym = parts[1].trim_end_matches(':').to_string();
                            (idx, sym, &parts[2..])
                        };
                    if values.first() == Some(&":") {
                        values = &values[1..];
                    }
                    if let Some(atom_idx) = parse_i32(&idx_str) {
                        let val = values.first().and_then(|v| parse_f64(v));
                        if let Some(charge) = val {
                            let mut entry = ChargeEntry {
                                atom_idx,
                                atom_sym: sym,
                                charge,
                                ..Default::default()
                            };
                            if hirshfeld {
                                entry.spin = values.get(1).and_then(|v| parse_f64(v));
                            } else if mbis {
                                entry.population = values.get(1).and_then(|v| parse_f64(v));
                                entry.spin = values.get(2).and_then(|v| parse_f64(v));
                            }
                            res.push(entry);
                        }
                    }
                }
                curr += 1;
            }
            res
        };

        let has_spin_col = |start_idx: i64| -> bool {
            start_idx >= 0
                && self
                    .get(start_idx as usize)
                    .to_uppercase()
                    .contains("SPIN POPULATIONS")
        };

        let mulliken = parse_standard(mulliken_start, 2, has_spin_col(mulliken_start), false);
        if !mulliken.is_empty() {
            data.charges.insert("Mulliken".to_string(), mulliken);
        }

        let loewdin = parse_standard(loewdin_start, 2, has_spin_col(loewdin_start), false);
        if !loewdin.is_empty() {
            data.charges.insert("Loewdin".to_string(), loewdin);
        }

        let hirshfeld = parse_standard(hirshfeld_start, 2, true, false);
        if !hirshfeld.is_empty() {
            data.charges.insert("Hirshfeld".to_string(), hirshfeld);
        }

        let chelpg = parse_standard(chelpg_start, 2, false, false);
        if !chelpg.is_empty() {
            data.charges.insert("CHELPG".to_string(), chelpg);
        }

        let mk = parse_standard(mk_start, 2, false, false);
        if !mk.is_empty() {
            data.charges.insert("MK".to_string(), mk);
        }

        let mbis = parse_standard(mbis_start, 3, false, true);
        if !mbis.is_empty() {
            data.charges.insert("MBIS".to_string(), mbis);
        }

        let resp = parse_standard(resp_start, 2, false, false);
        if !resp.is_empty() {
            data.charges.insert("RESP".to_string(), resp);
        }

        // Mayer
        if mayer_start >= 0 {
            let mut mayer_res: Vec<ChargeEntry> = Vec::new();
            let mut curr = mayer_start as usize + 1;
            while curr < self.len() && curr < mayer_start as usize + 15 {
                let l = self.get(curr);
                if l.contains("ATOM") && l.contains("QA") {
                    curr += 1;
                    break;
                }
                curr += 1;
            }
            while curr < self.len() {
                let line = self.get(curr).trim();
                if line.is_empty() || line.contains("---") || line.contains("Mayer bond") {
                    break;
                }
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 4 {
                    if let (Some(idx), Some(qa)) = (
                        parse_i32(parts[0]),
                        parse_f64(parts.get(4).copied().unwrap_or("")),
                    ) {
                        let mut entry = ChargeEntry {
                            atom_idx: idx,
                            atom_sym: parts[1].to_string(),
                            charge: qa,
                            ..Default::default()
                        };
                        if parts.len() >= 8 {
                            entry.valency = parse_f64(parts[5]);
                            entry.bonded_valency = parse_f64(parts[6]);
                            entry.free_valency = parse_f64(parts[7]);
                        }
                        mayer_res.push(entry);
                    }
                }
                curr += 1;
            }
            if !mayer_res.is_empty() {
                if !data.charges.contains_key("Mulliken") {
                    data.charges
                        .insert("Mulliken".to_string(), mayer_res.clone());
                }
                data.charges.insert("Mayer".to_string(), mayer_res);
            }
        }

        // NBO
        if nbo_start >= 0 {
            let mut nbo_charges: Vec<ChargeEntry> = Vec::new();
            let nbo_s = nbo_start as usize;

            // Try summary table first
            let mut summary_start: i64 = -1;
            // The NAO table before it has a row per basis function, so no line limit.
            for i in nbo_s..self.len() {
                if starts_nbo_run(self.get(i)) {
                    break;
                }
                if self
                    .get(i)
                    .contains("Summary of Natural Population Analysis")
                {
                    summary_start = i as i64;
                    break;
                }
            }

            if summary_start >= 0 {
                let mut curr = summary_start as usize + 1;
                while curr < self.len() {
                    let l = self.get(curr);
                    if l.contains("Atom No") && l.contains("Charge") && l.contains("Core") {
                        curr += 1;
                        if curr < self.len() && self.get(curr).contains("----") {
                            curr += 1;
                        }
                        break;
                    }
                    curr += 1;
                }
                while curr < self.len() {
                    let line = self.get(curr).trim();
                    if line.contains("====") || line.contains("Total") {
                        break;
                    }
                    if line.is_empty() {
                        curr += 1;
                        continue;
                    }
                    let owned = split_atom_label(line);
                    let parts: Vec<&str> = owned.iter().map(|p| p.as_str()).collect();
                    if parts.len() >= 7 {
                        if let (Some(idx), Some(chg), Some(core), Some(val), Some(ryd), Some(tot)) = (
                            parse_i32(parts[1]),
                            parse_f64(parts[2]),
                            parse_f64(parts[3]),
                            parse_f64(parts[4]),
                            parse_f64(parts[5]),
                            parse_f64(parts[6]),
                        ) {
                            nbo_charges.push(ChargeEntry {
                                atom_idx: idx - 1,
                                atom_sym: parts[0].to_string(),
                                charge: chg,
                                core: Some(core),
                                valence: Some(val),
                                rydberg: Some(ryd),
                                total: Some(tot),
                                ..Default::default()
                            });
                        }
                    }
                    curr += 1;
                }
            }

            if nbo_charges.is_empty() {
                let mut curr = nbo_s + 1;
                while curr < self.len() {
                    let line = self.get(curr).trim();
                    if line.contains("---") {
                        curr += 1;
                        continue;
                    }
                    if line.contains("================")
                        || line.contains("Natural Electron Configuration")
                    {
                        if !nbo_charges.is_empty() {
                            break;
                        }
                        curr += 1;
                        continue;
                    }
                    if line.is_empty() {
                        if !nbo_charges.is_empty() {
                            break;
                        }
                        curr += 1;
                        continue;
                    }
                    let owned = split_atom_label(line);
                    let parts: Vec<&str> = owned.iter().map(|p| p.as_str()).collect();
                    if parts.len() >= 3 {
                        if let (Some(idx), Some(chg)) = (parse_i32(parts[1]), parse_f64(parts[2])) {
                            nbo_charges.push(ChargeEntry {
                                atom_idx: idx - 1,
                                atom_sym: parts[0].to_string(),
                                charge: chg,
                                ..Default::default()
                            });
                        }
                    }
                    curr += 1;
                }
            }

            if !nbo_charges.is_empty() {
                data.charges.insert("NBO".to_string(), nbo_charges);
            }
        }

        // FMO
        if fmo_start >= 0 {
            let mut fmo_data: Vec<ChargeEntry> = Vec::new();
            let mut curr = fmo_start as usize + 1;
            let mut table_start = false;

            while curr < self.len() && curr < fmo_start as usize + 40 {
                if self.get(curr).contains("--------") {
                    let prev = if curr > 0 { self.get(curr - 1) } else { "" };
                    let prev2 = if curr > 1 { self.get(curr - 2) } else { "" };
                    if prev.contains("Atom") || prev2.contains("HOMO") {
                        table_start = true;
                        curr += 1;
                        break;
                    }
                }
                curr += 1;
            }

            if table_start {
                while curr < self.len() {
                    let line = self.get(curr).trim();
                    if line.is_empty() || line.contains("--------") {
                        if !fmo_data.is_empty() {
                            break;
                        }
                        curr += 1;
                        continue;
                    }
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 5 {
                        // Labels are normally "0-C", but some builds print a
                        // bare symbol. Requiring the '-' dropped those rows
                        // entirely; fall back to the row's position for the
                        // index, as the Python parser does.
                        let atom_lbl = parts[0];
                        let (idx, sym) = match atom_lbl.split_once('-') {
                            Some((i, s)) => (parse_i32(i), s.to_string()),
                            None => (Some(fmo_data.len() as i32), atom_lbl.to_string()),
                        };
                        if let (Some(idx), Some(hm), Some(hl), Some(lm), Some(ll)) = (
                            idx,
                            parse_f64(parts[1]),
                            parse_f64(parts[2]),
                            parse_f64(parts[3]),
                            parse_f64(parts[4]),
                        ) {
                            fmo_data.push(ChargeEntry {
                                atom_idx: idx,
                                atom_sym: sym,
                                charge: hm,
                                homo_mulliken: Some(hm),
                                homo_loewdin: Some(hl),
                                lumo_mulliken: Some(lm),
                                lumo_loewdin: Some(ll),
                                ..Default::default()
                            });
                        }
                    }
                    curr += 1;
                }
                if !fmo_data.is_empty() {
                    data.charges.insert("FMO".to_string(), fmo_data);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // parse_termination_status
    // -----------------------------------------------------------------------
    fn parse_termination_status(&self, data: &mut ParsedData) {
        data.termination_status = "Running".to_string();
        if self.lines.is_empty() {
            return;
        }
        let start = self.len().saturating_sub(100);
        let block: String = self.lines[start..].join(
            "
",
        );
        let uu = block.to_uppercase();

        if uu.contains("ORCA TERMINATED NORMALLY") {
            data.termination_status = "Terminated normally".to_string();
            return;
        }
        if uu.contains("ORCA FINISHED BY ERROR TERMINATION")
            || uu.contains("INPUT ERROR")
            || uu.contains("ERROR !!!")
            || uu.contains("ORCA FINISHED WITH ERROR RETURN")
            || RE_FILE_LINE.is_match(&block)
        {
            data.termination_status = "ERROR".to_string();
        }
    }

    // -----------------------------------------------------------------------
    // parse_dispersion
    // -----------------------------------------------------------------------
    /// London dispersion correction (DFT-D3/D4), in Eh. Case-sensitive so the
    /// prose line "... London dispersion correction" does not match. Last
    /// occurrence wins.
    fn parse_dispersion(&self, data: &mut ParsedData) {
        data.dispersion = None;
        for line in &self.lines {
            if let Some(c) = RE_DISPERSION.captures(line) {
                if let Some(v) = c.get(1).and_then(|m| parse_f64(m.as_str())) {
                    data.dispersion = Some(v);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // parse_mayer_bond_orders
    // -----------------------------------------------------------------------
    /// "B(  0-C ,  1-C ) :   1.3925 B(  0-C ,  5-C ) :   1.3924 ..."
    /// Stored with atom_idx1 < atom_idx2 (0-based). Last block wins.
    fn parse_mayer_bond_orders(&self, data: &mut ParsedData) {
        data.mayer_bond_orders.clear();
        let mut start: Option<usize> = None;
        for (i, line) in self.lines.iter().enumerate() {
            if line.contains("Mayer bond orders") {
                start = Some(i);
            }
        }
        let start = match start {
            Some(s) => s,
            None => return,
        };

        let mut bonds: Vec<MayerBond> = Vec::new();
        for j in (start + 1)..self.len() {
            let line = self.get(j);
            if line.trim().is_empty() {
                break;
            }
            let mut matched = false;
            for c in RE_MAYER_BOND.captures_iter(line) {
                matched = true;
                let (i1, s1, i2, s2, ord) = (
                    c.get(1).and_then(|m| m.as_str().parse::<i32>().ok()),
                    c.get(2).map(|m| m.as_str().to_string()),
                    c.get(3).and_then(|m| m.as_str().parse::<i32>().ok()),
                    c.get(4).map(|m| m.as_str().to_string()),
                    c.get(5).and_then(|m| parse_f64(m.as_str())),
                );
                if let (Some(i1), Some(s1), Some(i2), Some(s2), Some(ord)) = (i1, s1, i2, s2, ord) {
                    let (a1, sy1, a2, sy2) = if i1 > i2 {
                        (i2, s2, i1, s1)
                    } else {
                        (i1, s1, i2, s2)
                    };
                    bonds.push(MayerBond {
                        atom_idx1: a1,
                        atom_sym1: sy1,
                        atom_idx2: a2,
                        atom_sym2: sy2,
                        order: ord,
                    });
                }
            }
            if !matched && !bonds.is_empty() {
                break;
            }
        }
        data.mayer_bond_orders = bonds;
    }

    // -----------------------------------------------------------------------
    // parse_energy_components
    // -----------------------------------------------------------------------
    /// Post-HF correlation components (MP2 / CCSD(T) / ...). Matching is
    /// case-sensitive so DLPNO's "SL-MP2 correlation energy" intermediates do
    /// not collide with the canonical labels. Last occurrence of each wins,
    /// and output order follows the spec table.
    fn parse_energy_components(&self, data: &mut ParsedData) {
        const SPECS: [(&str, &str, bool); 9] = [
            ("E(0)", "Reference energy E(0)", false),
            ("MP2 CORRELATION ENERGY", "MP2 correlation energy", false),
            ("MP2 TOTAL ENERGY", "MP2 total energy", false),
            ("E(CORR)(corrected)", "CCSD correlation energy", false),
            ("Triples Correction (T)", "(T) triples correction", false),
            (
                "Final correlation energy",
                "Total correlation energy",
                false,
            ),
            ("E(CCSD)", "E(CCSD)", false),
            ("E(CCSD(T))", "E(CCSD(T))", false),
            ("T1 diagnostic", "T1 diagnostic", true),
        ];
        let mut found: HashMap<&str, (f64, bool)> = HashMap::new();
        for line in &self.lines {
            for (sub, label, dimensionless) in SPECS.iter() {
                if let Some((_, values)) = line.split_once(sub) {
                    if let Some(v) = RE_COMPONENT_FLOAT
                        .find_iter(values)
                        .last()
                        .and_then(|m| parse_f64(m.as_str()))
                    {
                        found.insert(label, (v, *dimensionless));
                    }
                }
            }
        }
        data.energy_components = SPECS
            .iter()
            .filter_map(|(_, label, _)| {
                found
                    .get(label)
                    .map(|&(value, dimensionless)| EnergyComponent {
                        label: label.to_string(),
                        value,
                        dimensionless,
                    })
            })
            .collect();
    }

    // -----------------------------------------------------------------------
    // parse_dipole
    // -----------------------------------------------------------------------
    fn parse_dipole(&self, data: &mut ParsedData) {
        let candidates: Vec<usize> = self
            .lines
            .iter()
            .enumerate()
            .filter(|(_, l)| {
                let uu = l.to_uppercase();
                uu.contains("TOTAL DIPOLE MOMENT") && l.contains(':')
            })
            .map(|(i, _)| i)
            .collect();

        let idx = match candidates.last() {
            Some(&i) => i,
            None => return,
        };
        let line = self.get(idx);
        if let Some(rest) = line.split(':').nth(1) {
            let parts: Vec<&str> = rest.trim().split_whitespace().collect();
            if parts.len() >= 3 {
                if let (Some(x), Some(y), Some(z)) = (
                    parse_f64(parts[0]),
                    parse_f64(parts[1]),
                    parse_f64(parts[2]),
                ) {
                    // Look up to 7 lines ahead for Magnitude (Debye) or Magnitude (a.u.)
                    let mut mag_debye: Option<f64> = None;
                    let mut mag_au: Option<f64> = None;
                    for k in (idx + 1)..self.len().min(idx + 8) {
                        let lk = self.get(k);
                        if lk.contains("Magnitude") && lk.contains(':') {
                            if let Some(val) =
                                lk.split(':').nth(1).and_then(|s| parse_f64(s.trim()))
                            {
                                if lk.contains("Debye") {
                                    mag_debye = Some(val);
                                } else {
                                    mag_au = Some(val);
                                }
                            }
                        }
                    }
                    // ORCA prints the components in atomic units (e*a0) and
                    // the magnitudes separately in both a.u. and Debye.
                    // Taking whichever magnitude was found and pairing it
                    // with the a.u. vector put the components and the
                    // magnitude on different scales, and the UI labelled
                    // both Debye.
                    let mag_au = mag_au.unwrap_or_else(|| (x * x + y * y + z * z).sqrt());
                    let mag_debye = mag_debye.unwrap_or(mag_au * AU_TO_DEBYE);
                    data.dipole = Some(Dipole {
                        x,
                        y,
                        z,
                        magnitude_au: mag_au,
                        magnitude_debye: mag_debye,
                    });
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // parse_nmr
    // -----------------------------------------------------------------------
    fn parse_nmr(&self, data: &mut ParsedData) {
        // Shielding summary
        let mut summary_start: i64 = -1;
        for (i, &line) in self.lines.iter().enumerate() {
            if line
                .to_uppercase()
                .contains("CHEMICAL SHIELDING SUMMARY (PPM)")
            {
                summary_start = i as i64;
            }
        }

        if summary_start >= 0 {
            let mut curr = summary_start as usize + 1;
            while curr < self.len() && curr < summary_start as usize + 10 {
                let l_up = self.get(curr).to_uppercase();
                if (l_up.contains('N') && l_up.contains("SHIELDING"))
                    || (l_up.contains("NUCLEUS")
                        && (l_up.contains("ISOTROPIC") || l_up.contains("ELEMENT")))
                {
                    curr += 1;
                    break;
                }
                curr += 1;
            }
            while curr < self.len() {
                let line = self.get(curr).trim();
                if line.is_empty() {
                    break;
                }
                if line.contains("---") {
                    if !data.nmr_shielding.is_empty() {
                        break;
                    }
                    curr += 1;
                    continue;
                }
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 3 {
                    if let (Some(idx), Some(val)) = (parse_i32(parts[0]), parse_f64(parts[2])) {
                        data.nmr_shielding.push(NmrShielding {
                            atom_idx: idx,
                            atom_sym: parts[1].to_string(),
                            shielding: val,
                            ghost: false,
                        });
                    }
                }
                curr += 1;
            }
        }

        data.nics.clear();
        for entry in &mut data.nmr_shielding {
            let idx = entry.atom_idx;
            entry.ghost =
                idx >= 0 && (idx as usize) < data.atom_ghost.len() && data.atom_ghost[idx as usize];
            if entry.ghost {
                data.nics.push(NicsPoint {
                    atom_idx: idx,
                    nics: -entry.shielding,
                    coords: data.coords.get(idx as usize).copied(),
                });
            }
        }

        // Couplings
        let mut coupling_start: i64 = -1;
        for (i, &line) in self.lines.iter().enumerate() {
            if line
                .to_uppercase()
                .contains("SUMMARY OF ISOTROPIC COUPLING CONSTANTS")
            {
                coupling_start = i as i64;
                break;
            }
        }

        if coupling_start >= 0 {
            let mut curr = coupling_start as usize + 1;
            while curr < self.len() {
                if self.get(curr).contains("----------------") {
                    curr += 1;
                    break;
                }
                curr += 1;
            }

            let mut current_col_indices: Vec<i32> = Vec::new();
            while curr < self.len() {
                let line = self.get(curr).trim();
                if line.is_empty() {
                    curr += 1;
                    continue;
                }
                if line.contains("Maximum memory used")
                    || line.contains("Timings")
                    || line.contains("ORCA TERMINATED")
                {
                    break;
                }

                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.is_empty() {
                    curr += 1;
                    continue;
                }

                // Header detection: 3rd token is integer
                let is_header = if parts.len() >= 3 {
                    parts[2].parse::<i32>().is_ok()
                } else if parts.len() == 2 {
                    true // "0 C" only
                } else {
                    false
                };

                if is_header {
                    current_col_indices.clear();
                    let mut p_idx = 0;
                    while p_idx + 1 < parts.len() {
                        if parts[p_idx].parse::<i32>().is_ok() {
                            current_col_indices.push(parts[p_idx].parse().unwrap());
                            p_idx += 2;
                        } else {
                            p_idx += 1;
                        }
                    }
                } else if parts.len() >= 2 && parts[0].parse::<i32>().is_ok() {
                    if let Some(row_atom_idx) = parse_i32(parts[0]) {
                        let values = &parts[2..];
                        for (c_i, val_str) in values.iter().enumerate() {
                            if c_i < current_col_indices.len() {
                                let col_atom_idx = current_col_indices[c_i];
                                if let Some(val) = parse_f64(val_str) {
                                    if row_atom_idx < col_atom_idx {
                                        data.nmr_couplings.push(NmrCoupling {
                                            atom_idx1: row_atom_idx,
                                            atom_idx2: col_atom_idx,
                                            coupling: val,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                curr += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // parse_basis_set
    // -----------------------------------------------------------------------
    fn parse_basis_set(&self, data: &mut ParsedData) {
        data.basis_set_shells.clear();
        let start_idx = match self
            .lines
            .iter()
            .rposition(|l| l.trim() == "BASIS SET IN INPUT FORMAT")
        {
            Some(i) => i,
            None => return,
        };

        let mut curr = start_idx + 2;
        let mut basis_defs: HashMap<String, Vec<BasisShell>> = HashMap::new();
        let mut current_sym: Option<String> = None;
        let mut current_shells: Vec<(i32, Vec<f64>, Vec<f64>)> = Vec::new(); // (l, exps, coeffs)

        while curr < self.len() {
            let line = self.get(curr).trim();

            if line.contains("--------") && curr > start_idx + 10 {
                break;
            }
            if line.contains("AUXILIARY BASIS") {
                break;
            }

            if line.starts_with("NewGTO") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let Some(sym) = &current_sym {
                        let shells = current_shells
                            .drain(..)
                            .map(|(l, exps, coeffs)| BasisShell {
                                l,
                                exps,
                                coeffs,
                                ..Default::default()
                            })
                            .collect();
                        basis_defs.insert(sym.clone(), shells);
                    }
                    current_sym = Some(parts[1].to_string());
                    current_shells.clear();
                }
                curr += 1;
                continue;
            }

            if line.starts_with("end") {
                if let Some(sym) = &current_sym {
                    let shells = current_shells
                        .drain(..)
                        .map(|(l, exps, coeffs)| BasisShell {
                            l,
                            exps,
                            coeffs,
                            ..Default::default()
                        })
                        .collect();
                    basis_defs.insert(sym.clone(), shells);
                }
                current_sym = None;
                curr += 1;
                continue;
            }

            let parts: Vec<&str> = line.split_whitespace().collect();
            let l_map: HashMap<&str, i32> = [
                ("S", 0),
                ("P", 1),
                ("D", 2),
                ("F", 3),
                ("G", 4),
                ("H", 5),
                ("I", 6),
                ("K", 7),
            ]
            .iter()
            .cloned()
            .collect();
            if parts.len() >= 2 && l_map.contains_key(parts[0].to_uppercase().as_str()) {
                let sh_type = parts[0].to_uppercase();
                if let Some(&l_val) = l_map.get(sh_type.as_str()) {
                    if let Some(n_prim) = parse_i32(parts[1]) {
                        if n_prim <= 50 {
                            curr += 1;
                            let mut exps = Vec::new();
                            let mut coeffs = Vec::new();
                            for _ in 0..n_prim {
                                if curr >= self.len() {
                                    break;
                                }
                                let pl = self.get(curr).trim();
                                let pp: Vec<&str> = pl.split_whitespace().collect();
                                if pp.len() >= 3 {
                                    if let (Some(e), Some(c)) = (parse_f64(pp[1]), parse_f64(pp[2]))
                                    {
                                        exps.push(e);
                                        coeffs.push(c);
                                    }
                                }
                                curr += 1;
                            }
                            if !exps.is_empty() {
                                current_shells.push((l_val, exps, coeffs));
                            }
                            continue;
                        }
                    }
                }
            }

            curr += 1;
            if curr > start_idx + 5000 {
                break;
            }
        }

        // Expand to actual atoms
        if data.atoms.is_empty() {
            return;
        }
        for (idx, (sym, coord)) in data.atoms.iter().zip(data.coords.iter()).enumerate() {
            if let Some(shells) = basis_defs.get(sym) {
                for s in shells {
                    data.basis_set_shells.push(BasisShell {
                        atom_idx: idx,
                        origin: *coord,
                        l: s.l,
                        exps: s.exps.clone(),
                        coeffs: s.coeffs.clone(),
                    });
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // parse_scf_trace
    // -----------------------------------------------------------------------
    fn parse_scf_trace(&self, data: &mut ParsedData) {
        let mut current_step_label = "Initial".to_string();
        let mut i = 0;

        while i < self.len() {
            let line = self.get(i);
            let uu = line.to_uppercase();

            if let Some(cap) = RE_OPT_CYCLE.captures(&uu) {
                current_step_label = format!("Cycle {}", &cap[1]);
            } else if uu.contains("SCAN STEP") {
                current_step_label = RE_SCAN_STEP
                    .captures(&uu)
                    .map(|cap| format!("Scan Step {}", &cap[1]))
                    .unwrap_or_else(|| "Scan Step".to_string());
            } else if uu.contains("ORCA PROPERTIES") || uu.contains("ORCA PROPERTY") {
                current_step_label = "Property/Final".to_string();
            } else if uu.contains("OPTIMIZATION HAS CONVERGED") {
                current_step_label = "Post-Opt/Final".to_string();
            }

            if uu.contains("SCF ITERATIONS")
                || uu.contains("ORCA LEAN-SCF")
                || uu.contains("INCREMENTAL FOCK MATRIX")
            {
                let mut header_idx: i64 = -1;
                // ORCA 6 prints the Fock-formation line under the DIIS header;
                // searching only forward skipped to the SOSCF header.
                for k in 1..4usize {
                    let back = i.saturating_sub(k);
                    let uu_k = self.get(back).to_uppercase();
                    if uu_k.contains("ITER") && uu_k.contains("ENERGY") {
                        header_idx = back as i64;
                        break;
                    }
                }
                for k in 1..15usize {
                    if header_idx >= 0 {
                        break;
                    }
                    if i + k >= self.len() {
                        break;
                    }
                    let uu_k = self.get(i + k).to_uppercase();
                    if uu_k.contains("ITER") && uu_k.contains("ENERGY") {
                        header_idx = (i + k) as i64;
                        break;
                    }
                }

                if header_idx >= 0 {
                    let mut trace: Vec<ScfIter> = Vec::new();
                    let mut idx = header_idx as usize + 1;
                    if idx < self.len() && self.get(idx).contains("---") {
                        idx += 1;
                    }

                    while idx < self.len() {
                        let l_scf = self.get(idx).trim();
                        // No "---" here: a run that switches DIIS -> SOSCF
                        // prints a separator mid-block, and breaking on it
                        // truncated the trace at the switch (5 of 8
                        // iterations on benzene-opt-ene). Non-numeric lines
                        // are skipped below anyway.
                        if l_scf.is_empty()
                            || l_scf.contains("SUCCESS")
                            || l_scf.contains("Energy Check")
                        {
                            if !trace.is_empty() {
                                break;
                            }
                            idx += 1;
                            continue;
                        }
                        let parts: Vec<&str> = l_scf.split_whitespace().collect();
                        if parts.len() >= 2 {
                            if let (Some(it_no), Some(it_en)) =
                                (parse_i32(parts[0]), parse_f64(parts[1]))
                            {
                                trace.push(ScfIter {
                                    iter: it_no,
                                    energy: it_en,
                                });
                            }
                        }
                        idx += 1;
                    }

                    if !trace.is_empty() {
                        let same_count = data
                            .scf_traces
                            .iter()
                            .filter(|t| t.step.starts_with(&current_step_label))
                            .count();
                        let label = if same_count > 0 {
                            format!("{} ({})", current_step_label, same_count + 1)
                        } else {
                            current_step_label.clone()
                        };
                        data.scf_traces.push(ScfTrace {
                            step: label,
                            iterations: trace,
                        });
                        i = idx;
                        continue;
                    }
                }
            }
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// TDDFT helper — standalone fn avoids closure lifetime issues
// ---------------------------------------------------------------------------

/// Split a table row, separating a fused label such as "Cl101" from 100 on.
fn starts_nbo_run(line: &str) -> bool {
    line.to_uppercase()
        .contains("N A T U R A L   A T O M I C   O R B I T A L")
}

fn split_atom_label(line: &str) -> Vec<String> {
    RE_FUSED_LABEL
        .replace(line, "$1 $2$3")
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

// ---------------------------------------------------------------------------
// XYZ multi-frame parser
// ---------------------------------------------------------------------------

fn do_parse_xyz_content<'py>(py: Python<'py>, content: &str) -> PyResult<Bound<'py, PyList>> {
    let lines: Vec<&str> = content.lines().collect();
    let result = PyList::empty_bound(py);
    let mut i = 0;
    let n_lines = lines.len();

    let re_ts = Regex::new(r"\bTS\b").unwrap();
    let re_ci = Regex::new(r"\bCI\b").unwrap();

    while i < n_lines {
        let line = lines[i].trim();
        if line.is_empty() {
            i += 1;
            continue;
        }

        let natoms = match line.parse::<usize>() {
            Ok(n) if n > 0 => n,
            Ok(_) => {
                i += 1;
                continue;
            }
            Err(_) => {
                i += 1;
                continue;
            }
        };
        i += 1;
        if i >= n_lines {
            break;
        }

        let comment = lines[i].trim();
        // The job name may itself contain "TS" or "CI".
        let upper_comment = RE_ORCA_JOB
            .replace_all(&comment.to_uppercase(), "")
            .into_owned();

        // Filter TS / CI (but not CI-NEB method)
        let is_excluded = re_ts.is_match(&upper_comment)
            || (re_ci.is_match(&upper_comment) && !upper_comment.contains("CI-NEB"));

        if is_excluded {
            i = i.saturating_add(1).saturating_add(natoms).min(n_lines);
            continue;
        }

        // Extract energy
        let energy = RE_ENERGY_LABEL
            .captures(comment)
            .and_then(|c| parse_f64(&c[1]))
            .or_else(|| {
                RE_FLOAT
                    .find_iter(comment)
                    .last()
                    .and_then(|m| parse_f64(m.as_str()))
            })
            .unwrap_or(0.0);

        // Extract distance/coord
        let dist_val = RE_DIST_LABEL
            .captures(comment)
            .and_then(|c| parse_f64(&c[1]));

        i += 1;
        let mut atoms: Vec<String> = Vec::new();
        let mut coords: Vec<[f64; 3]> = Vec::new();

        for _ in 0..natoms {
            if i >= n_lines {
                break;
            }
            let parts: Vec<&str> = lines[i].split_whitespace().collect();
            if parts.len() >= 4 {
                if let (Some(x), Some(y), Some(z)) = (
                    parse_f64(parts[1]),
                    parse_f64(parts[2]),
                    parse_f64(parts[3]),
                ) {
                    atoms.push(parts[0].to_string());
                    coords.push([x, y, z]);
                }
            }
            i += 1;
        }

        let step = PyDict::new_bound(py);
        step.set_item("type", "neb_step")?;
        step.set_item("energy", energy)?;
        step.set_item("dist", dist_val.into_py(py))?;
        step.set_item("scan_coord", dist_val.into_py(py))?;

        let atoms_list = PyList::new_bound(py, &atoms);
        step.set_item("atoms", atoms_list)?;

        let coords_list = PyList::empty_bound(py);
        for c in &coords {
            let row = PyList::new_bound(py, c);
            coords_list.append(row)?;
        }
        step.set_item("coords", coords_list)?;
        result.append(step)?;
    }

    Ok(result)
}

// ---------------------------------------------------------------------------
// Convert ParsedData to Python dict
// ---------------------------------------------------------------------------

fn to_python<'py>(py: Python<'py>, data: &ParsedData) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);

    // Scalars
    d.set_item("scf_energy", data.scf_energy.into_py(py))?;
    d.set_item("converged", data.converged)?;
    d.set_item("charge", data.charge)?;
    d.set_item("mult", data.mult)?;
    d.set_item("version", data.version.clone().into_py(py))?;
    // Only emitted when true, matching the Python parser (absent otherwise).
    if data.is_scan {
        d.set_item("is_scan", true)?;
    }
    if data.is_neb {
        d.set_item("is_neb", true)?;
    }
    if data.is_neb_ts {
        d.set_item("is_neb_ts", true)?;
    }
    if let Some(ref f) = data.neb_trj_file {
        d.set_item("neb_trj_file", f.clone())?;
    }
    d.set_item("virtual_orbitals_cut", data.virtual_orbitals_cut)?;
    // Taken out again by the Python wrapper.
    d.set_item("_mo_start", data.mo_start)?;
    if let Some(ref f) = data.irc_trj_file {
        d.set_item("irc_trj_file", f.clone())?;
    }

    // atoms / coords
    let atoms_list = PyList::new_bound(py, &data.atoms);
    d.set_item("atoms", atoms_list)?;

    let coords_list = PyList::empty_bound(py);
    for c in &data.coords {
        let row = PyList::new_bound(py, c);
        coords_list.append(row)?;
    }
    d.set_item("coords", coords_list)?;

    // scf_traces
    let scf_traces_list = PyList::empty_bound(py);
    for trace in &data.scf_traces {
        let t = PyDict::new_bound(py);
        t.set_item("step", trace.step.clone())?;
        let iters = PyList::empty_bound(py);
        for it in &trace.iterations {
            let it_d = PyDict::new_bound(py);
            it_d.set_item("iter", it.iter)?;
            it_d.set_item("energy", it.energy)?;
            iters.append(it_d)?;
        }
        t.set_item("iterations", iters)?;
        scf_traces_list.append(t)?;
    }
    d.set_item("scf_traces", scf_traces_list)?;

    // orbital_energies + mos (backward compat)
    let oe_list = PyList::empty_bound(py);
    for oe in &data.orbital_energies {
        let od = PyDict::new_bound(py);
        od.set_item("index", oe.index)?;
        od.set_item("id", oe.index)?;
        od.set_item("occupation", oe.occupation)?;
        od.set_item("occ", oe.occupation)?;
        od.set_item("energy_eh", oe.energy_eh)?;
        od.set_item("energy_ev", oe.energy_ev)?;
        od.set_item("energy", oe.energy_eh)?;
        od.set_item("spin", oe.spin.clone())?;
        od.set_item("type", oe.orb_type.clone())?;
        oe_list.append(od)?;
    }
    d.set_item("orbital_energies", &oe_list)?;
    d.set_item("mos", oe_list)?;

    // charges (canonical Python insertion order)
    let charges_dict = PyDict::new_bound(py);
    const CHARGE_ORDER: [&str; 10] = [
        "Mulliken",
        "Loewdin",
        "Hirshfeld",
        "CHELPG",
        "MBIS",
        "MK",
        "RESP",
        "NBO",
        "Mayer",
        "FMO",
    ];
    let mut ordered_charge_keys: Vec<&String> = Vec::with_capacity(data.charges.len());
    for name in &CHARGE_ORDER {
        if let Some((k, _)) = data.charges.get_key_value(*name) {
            ordered_charge_keys.push(k);
        }
    }
    let mut extra_charge_keys: Vec<&String> = data
        .charges
        .keys()
        .filter(|k| !CHARGE_ORDER.contains(&k.as_str()))
        .collect();
    extra_charge_keys.sort();
    ordered_charge_keys.extend(extra_charge_keys);
    for k in ordered_charge_keys {
        let entries = &data.charges[k];
        let el = PyList::empty_bound(py);
        for e in entries {
            let ed = PyDict::new_bound(py);
            ed.set_item("atom_idx", e.atom_idx)?;
            ed.set_item("atom_sym", e.atom_sym.clone())?;
            ed.set_item("charge", e.charge)?;
            if let Some(v) = e.spin {
                ed.set_item("spin", v)?;
            }
            if let Some(v) = e.population {
                ed.set_item("population", v)?;
            }
            if let Some(v) = e.valency {
                ed.set_item("valency", v)?;
            }
            if let Some(v) = e.bonded_valency {
                ed.set_item("bonded_valency", v)?;
            }
            if let Some(v) = e.free_valency {
                ed.set_item("free_valency", v)?;
            }
            if let Some(v) = e.core {
                ed.set_item("core", v)?;
            }
            if let Some(v) = e.valence {
                ed.set_item("valence", v)?;
            }
            if let Some(v) = e.rydberg {
                ed.set_item("rydberg", v)?;
            }
            if let Some(v) = e.total {
                ed.set_item("total", v)?;
            }
            if let Some(v) = e.homo_mulliken {
                ed.set_item("homo_mulliken", v)?;
            }
            if let Some(v) = e.homo_loewdin {
                ed.set_item("homo_loewdin", v)?;
            }
            if let Some(v) = e.lumo_mulliken {
                ed.set_item("lumo_mulliken", v)?;
            }
            if let Some(v) = e.lumo_loewdin {
                ed.set_item("lumo_loewdin", v)?;
            }
            el.append(ed)?;
        }
        charges_dict.set_item(k, el)?;
    }
    d.set_item("charges", charges_dict)?;

    // termination status / dispersion / mayer / energy components
    d.set_item("termination_status", &data.termination_status)?;
    match data.dispersion {
        Some(v) => d.set_item("dispersion", v)?,
        None => d.set_item("dispersion", py.None())?,
    }

    let mayer_list = PyList::empty_bound(py);
    for b in &data.mayer_bond_orders {
        let bd = PyDict::new_bound(py);
        bd.set_item("atom_idx1", b.atom_idx1)?;
        bd.set_item("atom_sym1", &b.atom_sym1)?;
        bd.set_item("atom_idx2", b.atom_idx2)?;
        bd.set_item("atom_sym2", &b.atom_sym2)?;
        bd.set_item("order", b.order)?;
        mayer_list.append(bd)?;
    }
    d.set_item("mayer_bond_orders", mayer_list)?;

    let ec_list = PyList::empty_bound(py);
    for c in &data.energy_components {
        let cd = PyDict::new_bound(py);
        cd.set_item("label", &c.label)?;
        cd.set_item("value", c.value)?;
        cd.set_item("dimensionless", c.dimensionless)?;
        ec_list.append(cd)?;
    }
    d.set_item("energy_components", ec_list)?;

    // dipole
    match &data.dipole {
        None => {
            d.set_item("dipole", py.None())?;
            d.set_item("dipoles", py.None())?;
        }
        Some(dip) => {
            // Prefer ORCA's own pair of magnitudes for the scale factor so
            // the vector stays consistent with what it printed.
            let to_debye = if dip.magnitude_au > 1e-12 {
                dip.magnitude_debye / dip.magnitude_au
            } else {
                AU_TO_DEBYE
            };
            let debye = [dip.x * to_debye, dip.y * to_debye, dip.z * to_debye];
            let dd = PyDict::new_bound(py);
            dd.set_item("vector_au", PyList::new_bound(py, [dip.x, dip.y, dip.z]))?;
            dd.set_item("vector_debye", PyList::new_bound(py, debye))?;
            dd.set_item("magnitude_au", dip.magnitude_au)?;
            dd.set_item("magnitude_debye", dip.magnitude_debye)?;
            // Back-compat aliases (Debye, matching the UI labels).
            dd.set_item("vector", PyList::new_bound(py, debye))?;
            dd.set_item("magnitude", dip.magnitude_debye)?;
            d.set_item("dipole", &dd)?;
            d.set_item("dipoles", dd)?;
        }
    }

    // nmr_shielding
    let nmr_s_list = PyList::empty_bound(py);
    for ns in &data.nmr_shielding {
        let nd = PyDict::new_bound(py);
        nd.set_item("atom_idx", ns.atom_idx)?;
        nd.set_item("atom_sym", ns.atom_sym.clone())?;
        nd.set_item("shielding", ns.shielding)?;
        nd.set_item("ghost", ns.ghost)?;
        nmr_s_list.append(nd)?;
    }
    d.set_item("nmr_shielding", nmr_s_list)?;

    // Ghost atoms and the NICS points they carry
    d.set_item("atom_ghost", PyList::new_bound(py, &data.atom_ghost))?;
    let nics_list = PyList::empty_bound(py);
    for n in &data.nics {
        let nd = PyDict::new_bound(py);
        nd.set_item("atom_idx", n.atom_idx)?;
        nd.set_item("nics", n.nics)?;
        match n.coords {
            Some(c) => nd.set_item("coords", PyList::new_bound(py, c))?,
            None => nd.set_item("coords", py.None())?,
        }
        nics_list.append(nd)?;
    }
    d.set_item("nics", nics_list)?;

    // nmr_couplings
    let nmr_c_list = PyList::empty_bound(py);
    for nc in &data.nmr_couplings {
        let nd = PyDict::new_bound(py);
        nd.set_item("atom_idx1", nc.atom_idx1)?;
        nd.set_item("atom_idx2", nc.atom_idx2)?;
        nd.set_item("coupling", nc.coupling)?;
        nmr_c_list.append(nd)?;
    }
    d.set_item("nmr_couplings", nmr_c_list)?;

    // gradients (last gradient block)
    let grad_list = PyList::empty_bound(py);
    for g in &data.gradients {
        let gd = PyDict::new_bound(py);
        gd.set_item("atom_idx", g.atom_idx)?;
        gd.set_item("atom_sym", g.atom_sym.clone())?;
        let vl = PyList::new_bound(py, &g.vector);
        gd.set_item("vector", vl)?;
        grad_list.append(gd)?;
    }
    d.set_item("gradients", grad_list)?;

    // all_gradients
    let all_grad_list = PyList::empty_bound(py);
    for gb in &data.all_gradients {
        let gbd = PyDict::new_bound(py);
        gbd.set_item("line", gb.line)?;
        let gl = PyList::empty_bound(py);
        for g in &gb.grads {
            let gd = PyDict::new_bound(py);
            gd.set_item("atom_idx", g.atom_idx)?;
            gd.set_item("atom_sym", g.atom_sym.clone())?;
            let vl = PyList::new_bound(py, &g.vector);
            gd.set_item("vector", vl)?;
            gl.append(gd)?;
        }
        gbd.set_item("grads", gl)?;
        all_grad_list.append(gbd)?;
    }
    d.set_item("all_gradients", all_grad_list)?;

    // basis_set_shells
    let bss_list = PyList::empty_bound(py);
    for shell in &data.basis_set_shells {
        let sd = PyDict::new_bound(py);
        sd.set_item("atom_idx", shell.atom_idx)?;
        let ol = PyList::new_bound(py, &shell.origin);
        sd.set_item("origin", ol)?;
        sd.set_item("l", shell.l)?;
        let el = PyList::new_bound(py, &shell.exps);
        sd.set_item("exps", el)?;
        let cl = PyList::new_bound(py, &shell.coeffs);
        sd.set_item("coeffs", cl)?;
        bss_list.append(sd)?;
    }
    d.set_item("basis_set_shells", bss_list)?;

    // mo_coeffs
    let mo_dict = PyDict::new_bound(py);
    for key in &data.mo_order {
        let mo = &data.mo_coeffs[key];
        let md = PyDict::new_bound(py);
        md.set_item("id", mo.id)?;
        md.set_item("spin", mo.spin.clone())?;
        md.set_item("energy", mo.energy)?;
        md.set_item("occ", mo.occ)?;
        let cl = PyList::empty_bound(py);
        for c in &mo.coeffs {
            let cd = PyDict::new_bound(py);
            cd.set_item("atom_idx", c.atom_idx)?;
            cd.set_item("sym", c.sym.clone())?;
            cd.set_item("orb", c.orb.clone())?;
            cd.set_item("coeff", c.coeff)?;
            cl.append(cd)?;
        }
        md.set_item("coeffs", cl)?;
        mo_dict.set_item(key, md)?;
    }
    d.set_item("mo_coeffs", mo_dict)?;

    Ok(d)
}
// PyO3 exported functions
// ---------------------------------------------------------------------------

/// Parse a complete ORCA output file content string.
/// Returns a Python dict with all parsed data (same schema as OrcaParser.data).
#[pyfunction]
fn parse_all(py: Python, content: &str) -> PyResult<PyObject> {
    let parser = OrcaRustParser::new(content);
    let data = parser.parse();
    let d = to_python(py, &data)?;
    Ok(d.into())
}

/// Parse multi-frame XYZ content (e.g. NEB trajectory files).
/// Returns a Python list of step dicts.
#[pyfunction]
fn parse_xyz_content(py: Python, content: &str) -> PyResult<PyObject> {
    let result = do_parse_xyz_content(py, content)?;
    Ok(result.into())
}

// ---------------------------------------------------------------------------
// Module definition
// ---------------------------------------------------------------------------

#[pymodule]
fn orca_parser_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_all, m)?)?;
    m.add_function(wrap_pyfunction!(parse_xyz_content, m)?)?;
    m.add("__version__", "1.0.0")?;
    Ok(())
}
