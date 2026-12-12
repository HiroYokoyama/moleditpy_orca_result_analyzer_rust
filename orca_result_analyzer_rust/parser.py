"""
parser.py — OrcaParser backed by the Rust extension `orca_parser_rs`.

The Rust extension must be compiled before use:
    python build.py

If the extension is absent a RuntimeError is raised with build instructions.
The public API is identical to the original pure-Python parser so all GUI
and analysis modules work without modification.
"""

import logging
import re
import os

from .parser_structure import _StructureParsingMixin, irc_trajectory_steps
from .parser_electronic import _ElectronicParsingMixin
from .parser_properties import _PropertyParsingMixin
from .parser_spectra import (
    _SpectraParsingMixin,
    IMAGINARY_FREQ_THRESHOLD,
    classify_imaginary,
    format_imaginary,
)

__all__ = [
    "AU_TO_DEBYE",
    "IMAGINARY_FREQ_THRESHOLD",
    "OrcaParser",
    "ParseCancelled",
    "classify_imaginary",
    "format_imaginary",
    "irc_trajectory_steps",
]

#: 1 atomic unit of electric dipole moment (e*a0) in Debye.
#: Mirrors the Python plugin's module constant — part of the drop-in surface,
#: and the crate keeps its own copy in sync.
AU_TO_DEBYE = 2.541746473

try:
    from . import orca_parser_rs as _rs
    _RUST_AVAILABLE = True
except (ImportError, SystemError):
    # Fallback: direct file loading (e.g. tests load parser.py without package context)
    try:
        import importlib.util as _ilu
        _pkg_dir = os.path.dirname(os.path.abspath(__file__))
        _exts = [f for f in os.listdir(_pkg_dir)
                 if "orca_parser_rs" in f and f.endswith((".pyd", ".so"))]
        if _exts:
            _spec = _ilu.spec_from_file_location("orca_parser_rs",
                                                  os.path.join(_pkg_dir, _exts[0]))
            _rs = _ilu.module_from_spec(_spec)
            _spec.loader.exec_module(_rs)
            _RUST_AVAILABLE = True
        else:
            _rs = None
            _RUST_AVAILABLE = False
    except (ImportError, SystemError, OSError, AttributeError, TypeError, ValueError):
        _rs = None
        _RUST_AVAILABLE = False


def _rust_required():
    raise RuntimeError(
        "orca_parser_rs extension not found.\n"
        "Build it first:\n"
        "    pip install maturin\n"
        "    python build.py\n"
        "Then restart the plugin."
    )


class ParseCancelled(Exception):
    """Raised by the loading UI before or after the native parsing pass."""


#: Steps run by the shared Python mixins after the native pass.
PYTHON_STEPS = frozenset(
    {
        "parse_irc_path",
        "parse_orca_signs",
        "parse_spin_contamination",
        "parse_nbo_orbitals",
        "parse_nbo_hybrids",
        "parse_nbo_perturbation",
        "parse_nbo_totals",
        "parse_nbo_population",
        "parse_nbo_configurations",
        "parse_nbo_nao",
        "parse_nbo_bending",
    }
)


class OrcaParser(_StructureParsingMixin, _ElectronicParsingMixin, _PropertyParsingMixin, _SpectraParsingMixin):
    """
    Parser for ORCA quantum chemistry output files.
    Parsing is performed by the compiled Rust extension (orca_parser_rs).
    """

    PARSE_STEPS = (
        ("parse_basic", "Reading job information"),
        ("parse_gradients", "Reading gradients"),
        ("parse_trajectory", "Reading trajectory"),
        ("parse_irc_path", "Reading IRC path"),
        ("parse_frequencies", "Reading vibrational frequencies"),
        ("parse_thermal", "Reading thermochemistry"),
        ("parse_mo_coeffs", "Reading MO coefficients"),
        ("parse_orbital_energies", "Reading orbital energies"),
        ("parse_charges", "Reading atomic charges"),
        ("parse_mayer_bond_orders", "Reading Mayer bond orders"),
        ("parse_nbo_orbitals", "Reading NBO orbitals"),
        ("parse_nbo_hybrids", "Reading NBO hybrids"),
        ("parse_nbo_perturbation", "Reading NBO perturbation analysis"),
        ("parse_nbo_totals", "Reading NBO Lewis totals"),
        ("parse_nbo_population", "Reading NBO population breakdown"),
        ("parse_nbo_configurations", "Reading NBO electron configurations"),
        ("parse_nbo_nao", "Reading NAO occupancies"),
        ("parse_nbo_bending", "Reading NBO bond bending"),
        ("parse_dipole", "Reading dipole moment"),
        ("parse_spin_contamination", "Reading spin contamination"),
        ("parse_dispersion", "Reading dispersion correction"),
        ("parse_energy_components", "Reading energy components"),
        ("parse_tddft", "Reading TD-DFT excitations"),
        ("parse_nmr", "Reading NMR data"),
        ("parse_basis_set", "Reading basis set"),
        ("parse_orca_signs", "Converting orbital sign conventions"),
        ("parse_scf_trace", "Reading SCF convergence"),
        ("parse_scan_results_table", "Reading scan results"),
    )

    def __init__(self):
        self.filename = ""
        self.raw_content = ""
        self.lines = []
        self._reset_data()

    def _reset_data(self):
        self.data = {
            "scf_traces": [],
            "converged": False,
            "scf_energy": None,
            "atoms": [],
            "coords": [],
            "charge": 0,
            "mult": 1,
            "frequencies": [],
            "excitation_energies": [],
            "tddft": [],
            "dipole": None,
            "dipoles": None,
            "atom_ghost": [],
            "nmr_shielding": [],
            "nics": [],
            "nmr_couplings": [],
            "charges": {},
            "version": None,
            "orbital_energies": [],
            "mos": [],
            "gradients": [],
            "all_gradients": [],
            "thermal": {},
            "scan_steps": [],
            "all_steps": [],
            "termination_status": "Running",
            "jobs": [],
        }
        self.job_data = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    #: ORCA's banner for each job of a compound or ``$new_job`` input,
    #: framed in ``*`` or ``$`` depending on the version.
    JOB_BANNER = re.compile(r"^\s*[*$]*\s*JOB NUMBER\s+(\d+)\s*[*$]*\s*$")

    def load_from_memory(self, content, filename="", progress=None):
        """Store the ORCA output text and run parse_all on it.

        Top-level keys describe the last job only; ``data["jobs"]`` summarises
        every job of the final run and ``job_data`` holds each job's full dict.
        Same splitting as the Python plugin's parser.
        """
        self._reset_data()
        self.filename = filename
        self.raw_content = content
        lines = content.splitlines()
        # Concatenated runs and compound jobs must not share final properties.
        run_start = 0
        version_line = None
        for i, line in enumerate(lines):
            if re.match(r"^\s*Program Version\s+\d", line):
                run_start = i
                version_line = line
        banners = [
            i for i in range(run_start, len(lines)) if self.JOB_BANNER.match(lines[i])
        ]
        bounds = list(zip(banners, banners[1:] + [len(lines)])) or [
            (run_start, len(lines))
        ]
        keywords = self._job_keywords(
            lines[run_start : banners[0] if banners else None]
        )

        for k, (start, end) in enumerate(bounds):
            job_lines = lines[start:end]
            if version_line and not any("Program Version" in l for l in job_lines):
                job_lines.insert(0, version_line)
            if k < len(bounds) - 1:
                job = OrcaParser()
                job.filename = filename
                job.lines = job_lines
                job.parse_all(progress=self._job_progress(progress, k, len(bounds)))
                if job.data["termination_status"] == "Running":
                    # ORCA only moves on once a job has finished.
                    job.data["termination_status"] = "Terminated normally"
                self.job_data.append(job.data)
            else:
                self.lines = job_lines
                self.parse_all(progress=self._job_progress(progress, k, len(bounds)))
                self.job_data.append(self.data)
        for data in self.job_data:
            self.attach_irc_trajectory(data)
        numbers = [int(self.JOB_BANNER.match(lines[i]).group(1)) for i in banners]
        numbers = numbers or [1]
        self.data["jobs"] = [
            job_summary(n, data, keywords[n - 1] if 0 < n <= len(keywords) else "")
            for n, data in zip(numbers, self.job_data)
        ]

    @staticmethod
    def _job_progress(progress, k, n):
        """Map one job's step progress onto the whole file's."""
        if progress is None or n == 1:
            return progress

        def report(done, total, label):
            prefix = f"Job {k + 1}/{n}: " if done < total or k == n - 1 else ""
            progress(k * total + done, n * total, prefix + label)

        return report

    @staticmethod
    def _job_keywords(echo_lines):
        """The ``!`` keyword lines of each job in the input echo."""
        keywords = [[]]
        for line in echo_lines:
            match = re.match(r"^\|\s*\d+>\s?(.*)$", line)
            if not match:
                continue
            text = match.group(1).strip()
            if text.lower().startswith("$new_job"):
                keywords.append([])
            elif text.startswith("!"):
                keywords[-1].append(text[1:].strip())
        return [" ".join(k) for k in keywords]

    def parse_all(self, progress=None):
        """Native bulk parsing plus the shared NBO/spin compatibility sections.

        The native pass runs once. Cancellation is checked before it and during
        the following Python compatibility steps, not inside the native pass.
        """
        if not _RUST_AVAILABLE:
            _rust_required()
        total = len(self.PARSE_STEPS)
        if progress is not None:
            progress(0, total, self.PARSE_STEPS[0][1])
        content = "\n".join(self.lines) if self.lines else self.raw_content
        self.data = _rs.parse_all(content)
        shared = PYTHON_STEPS
        for done, (method, label) in enumerate(self.PARSE_STEPS):
            if done and progress is not None:
                progress(done, total, label)
            if method in shared:
                getattr(self, method)()
        if progress is not None:
            progress(total, total, "Finished")

    def parse_xyz_content(self, content, skip_marked=True):
        """Parse multi-frame XYZ content; *skip_marked* drops frames marked TS or CI."""
        if not _RUST_AVAILABLE:
            _rust_required()
        if not skip_marked:
            return _StructureParsingMixin.parse_xyz_content(self, content, skip_marked=False)
        return _rs.parse_xyz_content(content)

    # ------------------------------------------------------------------
    # Stub aliases kept for API compatibility with analysis modules
    # that call individual parse_* methods directly.
    # Each simply re-runs the full Rust parse pass.
    # ------------------------------------------------------------------

    def _reparse(self):
        self.parse_all()

    parse_basic            = _reparse
    parse_gradients        = _reparse
    parse_gradient         = _reparse
    parse_trajectory       = _reparse
    parse_scan             = _reparse
    parse_frequencies      = _reparse
    parse_thermal          = _reparse
    parse_mo_coeffs        = _reparse
    parse_orbital_energies = _reparse
    parse_charges          = _reparse
    parse_dipole           = _reparse
    parse_tddft            = _reparse
    parse_nmr              = _reparse
    parse_basis_set        = _ElectronicParsingMixin.parse_basis_set
    parse_scf_trace        = _reparse
    parse_scan_results_table = _reparse
    parse_mayer_bond_orders = _reparse
    parse_dispersion = _reparse
    parse_energy_components = _reparse

    parse_termination_status = _reparse


def job_summary(index, data, keywords=""):
    """The per-job values listed under ``data["jobs"]`` (same as the Python plugin)."""
    all_freqs = [m.get("freq", 0.0) for m in data.get("frequencies") or []]
    freqs = [f for f in all_freqs if f]
    imaginary, soft = classify_imaginary(all_freqs)
    thermal = data.get("thermal") or {}
    s2 = data.get("spin_s2")
    return {
        "index": index,
        "keywords": keywords,
        "scf_energy": data.get("scf_energy"),
        "spin_s2": s2.get("actual") if isinstance(s2, dict) else None,
        "optimized": any(
            step.get("type") == "opt_final" for step in data.get("scan_steps") or []
        )
        or None,
        "thermal": dict(thermal) if thermal else None,
        "n_frequencies": len(freqs),
        "n_imaginary": len(imaginary),
        "n_soft_imaginary": len(soft),
        "imaginary_freqs": imaginary,
        "n_excited_states": len(data.get("tddft") or []),
        "n_nmr_shieldings": len(data.get("nmr_shielding") or []),
        "n_irc_points": len(data.get("irc_path") or []),
    }
