"""Command line: read an output file without a window and print what was found.

``moleditpy -r orca_result_analyzer_rust parse FILE`` prints a summary, and
``--json`` the parsed data that every dialog reads, for scripts and ``jq``;
``xyz FILE`` writes the final structure, and ``xyz --all`` every step, or the
IRC points when ORCA's ``<name>_IRC_Full_trj.xyz`` lies beside the output.
No QApplication is created.
"""

import argparse
import json
import os
import sys
from collections import Counter

from . import PLUGIN_VERSION
from .loading import read_orca_text
from .parser import (
    IMAGINARY_FREQ_THRESHOLD,
    OrcaParser,
    classify_imaginary,
    format_imaginary,
    irc_trajectory_steps,
)

PROGRAM = "ORCA"
_PACKAGE = __package__ or "orca_result_analyzer_rust"
_HARTREE_TO_EV = 27.211386245988


def _prog():
    """The command that started us, so usage text names one that exists."""
    if "moleditpy.plugins.plugin_runner" in sys.modules:
        return f"moleditpy -r {_PACKAGE}"
    return f"python -m {_PACKAGE}"


def _empty(value):
    return value is None or value == [] or value == {} or value == ""


#: Keys the parser fills with a default whatever the file holds.
_ALWAYS_SET = ("termination_status", "charge", "mult", "jobs")


def _found_anything(data):
    """Whether parsing recognised any part of the file; flags do not count."""
    return any(
        not _empty(value) and not isinstance(value, bool)
        for key, value in data.items()
        if key not in _ALWAYS_SET
    )


def parse_file(path, job=None):
    """Read and parse *path*, returning the parser's data dict.

    *job* (1-based, as numbered in ``data["jobs"]``) selects one job of a
    compound or ``$new_job`` run instead of the last; KeyError if absent.
    """
    parser = OrcaParser()
    parser.load_from_memory(read_orca_text(path), path)
    if job is None:
        return parser.data
    for summary, data in zip(parser.data["jobs"], parser.job_data):
        if summary["index"] == job:
            return data
    raise KeyError(job)


def _formula(atoms):
    counts = Counter(atoms)
    order = [s for s in ("C", "H") if s in counts] if "C" in counts else []
    order += sorted(s for s in counts if s not in order)
    return "".join(s + (str(counts[s]) if counts[s] > 1 else "") for s in order)


def real_atoms(data):
    """Symbols of the real atoms, and how many ghost atoms were left out."""
    atoms = data.get("atoms") or []
    ghost = data.get("atom_ghost") or []
    if len(ghost) != len(atoms):
        return list(atoms), 0
    kept = [sym for sym, is_ghost in zip(atoms, ghost) if not is_ghost]
    return kept, len(atoms) - len(kept)


def _optimisation_converged(data):
    """ORCA marks the stationary point it reached with an opt_final step."""
    return any(step.get("type") == "opt_final" for step in data["scan_steps"])


def _frontier(orbitals):
    """HOMO and LUMO energies in Eh, alpha or restricted, or None."""
    homo = lumo = None
    for orb in orbitals or []:
        if orb.get("spin", "restricted") not in ("restricted", "alpha"):
            continue
        energy = orb.get("energy_eh", orb.get("energy"))
        if energy is None:
            continue
        if orb.get("occupation", orb.get("occ", 0)) > 0:
            homo = energy if homo is None else max(homo, energy)
        else:
            lumo = energy if lumo is None else min(lumo, energy)
    return homo, lumo


_TAGGED = (
    "Molecule:",
    "Energy:",
    "<S**2>:",
    "HOMO/LUMO:",
    "Dipole:",
    "Steps:",
    "Optimised:",
    "IRC:",
    "Frequencies:",
    "Gibbs:",
    "Excited:",
    "NMR:",
    "Charges:",
    "NBO:",
)


def _job_lines(jobs):
    """Two lines per job: its keywords, then the values it produced."""
    lines = []
    for job in jobs:
        lines.append(
            f"  Job {job['index']}:     {job.get('keywords') or '(no keywords)'}"
        )
        values = []
        if job.get("scf_energy") is not None:
            values.append(f"E {job['scf_energy']:.10f} Eh")
        if job.get("spin_s2") is not None:
            values.append(f"<S**2> {job['spin_s2']:.4f}")
        if job.get("optimized"):
            values.append("optimised")
        if job.get("n_frequencies"):
            text = f"{job['n_frequencies']} modes ({job['n_imaginary']} imaginary"
            imaginary = job.get("imaginary_freqs") or []
            if imaginary:
                soft = [f for f in imaginary if f > -IMAGINARY_FREQ_THRESHOLD]
                text += ": " + format_imaginary(imaginary, soft)
            values.append(text + ")")
        gibbs = (job.get("thermal") or {}).get("gibbs")
        if gibbs is not None:
            values.append(f"G {gibbs:.8f} Eh")
        if job.get("n_irc_points"):
            values.append(f"{job['n_irc_points']} IRC points")
        if job.get("n_excited_states"):
            values.append(f"{job['n_excited_states']} excited states")
        if job.get("n_nmr_shieldings"):
            values.append(f"{job['n_nmr_shieldings']} NMR shieldings")
        lines.append("             " + (", ".join(values) or "(no results)"))
    return lines


def _irc_lines(data):
    """The IRC path: points, TS and end energies, and where its geometries came from."""
    points = data.get("irc_path") or []
    if not points:
        return []
    text = f"IRC:         {len(points)} points"
    ts = [p for p in points if p.get("ts")]
    if ts and ts[0].get("energy") is not None:
        text += f", TS at point {ts[0]['step']} ({ts[0]['energy']:.6f} Eh)"
    ends = [p for p in (points[0], points[-1]) if p.get("energy") is not None]
    if len(ends) == 2:
        text += (
            f", ends {ends[0]['energy']:.6f} Eh (point {ends[0]['step']}) "
            f"and {ends[1]['energy']:.6f} Eh (point {ends[1]['step']})"
        )
    lines = [text]
    if data.get("irc_trj_path"):
        lines.append(
            f"             geometries from {os.path.basename(data['irc_trj_path'])}"
        )
    elif data.get("irc_trj_warning"):
        lines.append(f"             no geometries: {data['irc_trj_warning']}")
    else:
        name = data.get("irc_trj_file") or "<name>_IRC_Full_trj.xyz"
        lines.append(f"             no geometries: {name} not found beside the output")
    return lines


def summary_lines(path, data):
    """Human-readable lines describing what *data* holds."""
    lines = [f"File:        {path}"]
    version = data.get("version") or "(version not found)"
    if not version.startswith(PROGRAM):
        version = f"{PROGRAM} {version}"
    lines.append(f"Program:     {version}")
    lines.append(f"Status:      {data.get('termination_status') or 'unknown'}")
    atoms, ghosts = real_atoms(data)
    if atoms or ghosts:
        text = f"Molecule:    {_formula(atoms)}, {len(atoms)} atoms"
        if ghosts:
            text += f" (+{ghosts} ghost)"
        lines.append(
            f"{text}, charge {data.get('charge', 0)}, "
            f"multiplicity {data.get('mult', 1)}"
        )
    if data.get("scf_energy") is not None:
        lines.append(f"Energy:      {data['scf_energy']:.10f} Eh (final single point)")
    s2 = data.get("spin_s2")
    if isinstance(s2, dict) and s2.get("actual") is not None:
        lines.append(f"<S**2>:      {s2['actual']:.4f} (ideal {s2.get('ideal')})")
    homo, lumo = _frontier(data.get("orbital_energies"))
    if homo is not None and lumo is not None:
        lines.append(
            f"HOMO/LUMO:   {homo * _HARTREE_TO_EV:.3f} / {lumo * _HARTREE_TO_EV:.3f} eV "
            f"(gap {(lumo - homo) * _HARTREE_TO_EV:.3f} eV)"
        )
    dipole = data.get("dipole")
    if isinstance(dipole, dict) and dipole.get("magnitude_debye") is not None:
        text = f"Dipole:      {dipole['magnitude_debye']:.4f} D"
        others = (data.get("dipole_densities") or [])[1:]
        for label, other in others:
            text += f", {other['magnitude_debye']:.4f} D ({label})"
        lines.append(text)
    steps = data.get("scan_steps") or []
    if steps:
        kinds = Counter(step.get("type", "step") for step in steps)
        lines.append(
            "Steps:       "
            + ", ".join(f"{n} {kind}" for kind, n in sorted(kinds.items()))
        )
        if kinds.get("opt_cycle") and not data.get("is_scan"):
            state = "converged" if _optimisation_converged(data) else "not converged"
            lines.append(f"Optimised:   {state}")
    lines += _irc_lines(data)
    all_freqs = [m.get("freq", 0.0) for m in data.get("frequencies") or []]
    modes = [f for f in all_freqs if f]
    if modes:
        imaginary, soft = classify_imaginary(all_freqs)
        text = f"Frequencies: {len(modes)} modes, {len(imaginary)} imaginary"
        if imaginary:
            text += f" ({format_imaginary(imaginary, soft)})"
        lines.append(text)
    thermal = data.get("thermal") or {}
    if thermal.get("gibbs") is not None:
        lines.append(
            f"Gibbs:       {thermal['gibbs']:.8f} Eh at {thermal.get('temperature', '?')} K"
        )
    excited = data.get("tddft") or data.get("excitation_energies") or []
    if excited:
        by_mult = Counter(s.get("mult") for s in excited if isinstance(s, dict))
        text = f"Excited:     {len(excited)} states"
        if len(by_mult) > 1:
            text += (
                " ("
                + ", ".join(
                    f"{n} mult {m}" for m, n in sorted(by_mult.items(), key=str)
                )
                + ")"
            )
        lines.append(text)
    if data.get("nmr_shielding"):
        nics = len(data.get("nics") or [])
        nuclei = len(data["nmr_shielding"]) - nics
        text = f"NMR:         {nuclei} shieldings"
        if nics:
            text += f", {nics} NICS points (ghost atoms)"
        lines.append(text)
    charges = data.get("charges") or {}
    if charges:
        lines.append("Charges:     " + ", ".join(charges))
    if data.get("nbo_orbitals"):
        lines.append(
            f"NBO:         {len(data['nbo_orbitals'])} orbitals, "
            f"{len(data.get('nbo_perturbation') or [])} E(2) entries"
        )
    jobs = data.get("jobs") or []
    if len(jobs) > 1:
        tag = f"  [job {jobs[-1]['index']}]"
        lines = lines[:3] + [
            line + tag if line.startswith(_TAGGED) else line for line in lines[3:]
        ]
        lines.append(
            f"Jobs:        {len(jobs)} in this run; values above are from job "
            f"{jobs[-1]['index']}, the last"
        )
        lines += _job_lines(jobs)
    present = sorted(key for key, value in data.items() if not _empty(value))
    lines.append("")
    lines.append("Sections:    " + ", ".join(present))
    return lines


def _build_parser():
    parser = argparse.ArgumentParser(
        prog=_prog(),
        description=f"{PROGRAM} Result Analyzer {PLUGIN_VERSION}: analyse {PROGRAM} output "
        "without opening a window.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    parse = commands.add_parser(
        "parse",
        help="read an output file and print a summary or its data",
        description=f"Read an output file from {PROGRAM} and print a summary, or with "
        "--json the parsed data the analysis windows use.",
    )
    parse.add_argument("file", help=f"{PROGRAM} output file")
    parse.add_argument(
        "--json",
        action="store_true",
        help="print the parsed data as JSON instead of the summary",
    )
    parse.add_argument(
        "-s",
        "--section",
        action="append",
        metavar="NAME",
        help="with --json, only this top-level key (repeatable); "
        "the summary lists the keys present",
    )
    parse.add_argument(
        "--job",
        type=int,
        metavar="N",
        help="report job N of a compound or $new_job run instead of the last",
    )
    parse.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="write to PATH instead of standard output",
    )
    parse.add_argument(
        "--indent", type=int, default=1, metavar="N", help="JSON indent (default 1)"
    )
    xyz = commands.add_parser(
        "xyz",
        help="write the final structure, or every step, as XYZ",
        description="Write the final structure as XYZ in Angstrom, or with --all "
        "every step as a multi-frame XYZ: the points of a scan, otherwise the "
        "points of an IRC path, otherwise the optimisation cycles. An IRC output "
        "holds no geometries along the path; they are read from ORCA's "
        "<name>_IRC_Full_trj.xyz beside it.",
    )
    xyz.add_argument("file", help=f"{PROGRAM} output file")
    xyz.add_argument(
        "--all",
        action="store_true",
        help="every scan point, IRC point (from <name>_IRC_Full_trj.xyz) or "
        "optimisation cycle, one frame each with its energy in the comment line",
    )
    xyz.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="write to PATH instead of standard output",
    )
    return parser


def _load(path, job=None):
    """Parse *path*, or report why not; returns (data, None) or (None, status)."""
    try:
        data = parse_file(path, job)
    except OSError as exc:
        print(f"Error: cannot read {path}: {exc}", file=sys.stderr)
        return None, 1
    except KeyError:
        print(f"Error: {path} has no job {job}.", file=sys.stderr)
        return None, 2
    if not _found_anything(data):
        print(f"Error: {path} does not look like {PROGRAM} output.", file=sys.stderr)
        return None, 1
    return data, None


def _write(args, text):
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
    else:
        sys.stdout.write(text + "\n")


def xyz_frame(atoms, coords, comment):
    """One XYZ frame; the comment is kept to a single line."""
    lines = [str(len(atoms)), " ".join(comment.splitlines())]
    lines += [
        f"{symbol:<2} {x:15.8f} {y:15.8f} {z:15.8f}"
        for symbol, (x, y, z) in zip(atoms, coords)
    ]
    return "\n".join(lines)


def _without_ghosts(atoms, coords, ghost):
    """Drop ghost points (ZA = 0), which an XYZ file would read as real atoms."""
    if len(ghost) != len(atoms):
        return atoms, coords
    kept = [(a, c) for a, c, g in zip(atoms, coords, ghost) if not g]
    return [a for a, _ in kept], [c for _, c in kept]


def _step_comment(step):
    if step.get("type") == "irc_point":
        parts = [f"IRC point {step['step']}"]
        if step.get("energy") is not None:
            parts.append(f"E = {step['energy']:.12f} Eh")
        if step.get("irc_ts"):
            parts.append("TS")
        return "  ".join(parts)
    if step.get("type") == "scan_step" and step.get("scan_step_id") is not None:
        parts = [f"point {step['scan_step_id']}"]
    else:
        parts = [f"{step.get('type', 'step')} {step.get('step', '')}".strip()]
    if step.get("energy") is not None:
        parts.append(f"E = {step['energy']:.10f} Eh")
    if step.get("scan_coord") is not None:
        parts.append(f"coordinate = {step['scan_coord']}")
    n = 2
    while step.get(f"scan_coord{n}") is not None:
        parts.append(f"coordinate {n} = {step[f'scan_coord{n}']}")
        n += 1
    return "  ".join(parts)


def trajectory_steps(data):
    """The steps to write: a scan's points, otherwise the IRC points, otherwise every cycle."""
    steps = [
        s for s in data.get("scan_steps") or [] if s.get("atoms") and s.get("coords")
    ]
    points = [s for s in steps if s.get("type") == "scan_step"]
    irc = [
        s
        for s in irc_trajectory_steps(data.get("irc_path"))
        if s["atoms"] and s["coords"]
    ]
    return points or irc or steps


def _xyz_command(args):
    data, status = _load(args.file)
    if data is None:
        return status
    name = os.path.basename(args.file)
    ghost = data.get("atom_ghost") or []
    if args.all:
        steps = trajectory_steps(data)
        if not steps:
            message = f"Error: {name} has no optimisation or scan steps"
            if data.get("irc_path"):
                trj = data.get("irc_trj_file") or "<name>_IRC_Full_trj.xyz"
                reason = data.get("irc_trj_warning") or f"{trj} was not found beside it"
                message += (
                    f", and the geometries of its {len(data['irc_path'])} IRC "
                    f"points are not in the output: {reason}"
                )
            print(message + ".", file=sys.stderr)
            return 1
        frames = [
            xyz_frame(
                *_without_ghosts(s["atoms"], s["coords"], ghost),
                f"{name}  {_step_comment(s)}",
            )
            for s in steps
        ]
    else:
        if not data.get("atoms") or not data.get("coords"):
            print(f"Error: {name} has no structure.", file=sys.stderr)
            return 1
        comment = name
        if data.get("scf_energy") is not None:
            comment += f"  E = {data['scf_energy']:.10f} Eh"
        frames = [
            xyz_frame(*_without_ghosts(data["atoms"], data["coords"], ghost), comment)
        ]
    _write(args, "\n".join(frames))
    return 0


def _parse_command(args):
    if args.section and not args.json:
        print("Error: --section needs --json.", file=sys.stderr)
        return 2
    data, status = _load(args.file, args.job)
    if data is None:
        return status
    if args.json:
        if args.section:
            missing = [name for name in args.section if name not in data]
            if missing:
                print(
                    f"Error: no section {', '.join(missing)}; "
                    f"available: {', '.join(sorted(data))}",
                    file=sys.stderr,
                )
                return 2
            data = {name: data[name] for name in args.section}
        text = json.dumps(data, indent=args.indent, ensure_ascii=False, default=str)
    else:
        text = "\n".join(summary_lines(os.path.abspath(args.file), data))
    _write(args, text)
    return 0


def main(argv=None):
    """Run the command line with *argv* (default sys.argv[1:]); return the status."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "parse":
        return _parse_command(args)
    if args.command == "xyz":
        return _xyz_command(args)
    parser.print_help()
    return 2
