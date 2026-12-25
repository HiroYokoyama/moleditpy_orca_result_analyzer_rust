"""Strip identifying and non-scientific text from an ORCA output before committing it.

ORCA records where a job ran (host name, working directory, start time, process
ID), and NBO prints its licensee's name. Nothing in the parser reads these, so a
fixture carries placeholders instead. The author banner, the citation list and
the timings are dropped, and tests/test_fixture_privacy.py checks the fixtures.

--compact also drops the integral, SCF-iteration, population and internal-
coordinate sections that repeat in every step of an optimization or scan.

Usage: python tools/sanitize_orca_output.py [--compact] INPUT OUTPUT
"""

import re
import sys

_WINDOWS_PATH = re.compile(r"(?:[A-Za-z]:\\|\\\\\w)(?:[^\"\n]*(?=\")|[^\s\"]*)")
_UNIX_PATH = re.compile(
    r"(?:~|/(?:home|Users|mnt|scratch|work|tmp|data|media|opt|root|export))/"
    r"(?:[^\"\n]*(?=\")|[^\s\"]*)"
)
_PRIVATE_ADDRESS = re.compile(
    r"\b(?:10\.\d+|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d+\.\d+\b"
)
_HEADER_FIELD = re.compile(
    r"^(\s*\* (?:Starting time|Host name|Process ID|Working dir\.):\s+)\S.*$"
)
_NBO_LICENSEE = re.compile(r"^(\s*\*{5,}) .+? (\*{5,})\s*$")
_NBO_BANNER = "N A T U R A L   B O N D"
_VERSION = re.compile(r"^\s*Program Version\s+\d")
_DROPPED_LINE = re.compile(
    r"\(\s*\d+\.\d+\s*sec\)|\bsec \(=|^\s*(?:Total time|Total run time|Total SCF time|"
    r"Sum of individual times|TOTAL RUN TIME|Finished .* after)|\d+\.\d+ sec\b|"
    r"Core in use",
    re.IGNORECASE,
)
_CITATIONS = "SUGGESTED CITATIONS FOR THIS RUN"
_TIMINGS = "Timings for individual modules"
_TERMINATED = "ORCA TERMINATED"
#: Titles that open a section --compact drops, and those that end the dropping.
_COMPACT_DROP = re.compile(
    r"^\s*(?:INTERNAL COORDINATES|BASIS SET INFORMATION|AUXILIARY/J BASIS|"
    r"ORCA GTO INTEGRAL|ORCA STARTUP|ORCA LEAN-SCF|SHARK INTEGRAL|ORCA SCF$|"
    r"ORCA PROPERTY|ORCA SCF GRADIENT|TIMINGS|SCF SETTINGS|ORBITAL ENERGIES|"
    r"INITIAL GUESS|Redundant Internal Coordinates|DFT GRID GENERATION|"
    r"CARTESIAN COORDINATES \(A\.U\.\)|\* (?:MULLIKEN|LOEWDIN|MAYER) )"
)
_COMPACT_KEEP = re.compile(
    r"GEOMETRY OPTIMIZATION CYCLE|RELAXED SURFACE SCAN|FINAL SINGLE POINT ENERGY|"
    r"CARTESIAN COORDINATES \(ANGSTROEM\)|^CARTESIAN GRADIENT|SCF CONVERGED AFTER|"
    r"ORCA GEOMETRY RELAXATION STEP|OPTIMIZATION HAS CONVERGED|FINAL ENERGY EVALUATION|"
    r"Geometry convergence|ORCA TERMINATED|Storing optimized geometry"
)


def _compact(lines):
    """*lines* without the sections that no trajectory or energy reader uses."""
    out = []
    dropping = False
    for line in lines:
        if _COMPACT_KEEP.search(line):
            dropping = False
        elif _COMPACT_DROP.match(line):
            dropping = True
        if not dropping:
            out.append(line)
    return out


def _clean_header(lines):
    """The program banner reduced to its version line, then the rest of the file."""
    version = next((i for i, line in enumerate(lines) if _VERSION.match(line)), None)
    start = next(
        (i for i, line in enumerate(lines) if line.strip() == "INPUT FILE"), None
    )
    if version is None or start is None or start < version:
        return lines
    head = [lines[version], ""]
    head += [line for line in lines[version:start] if _HEADER_FIELD.match(line)]
    return head + ["=" * 80] + lines[start:]


def sanitize(text, compact=False):
    """Return *text* with identifying paths, names, banner and timings removed."""
    lines = _clean_header(text.splitlines())
    if compact:
        lines = _compact(lines)
    out = []
    in_citations = False
    for line in lines:
        if _CITATIONS in line:
            in_citations = True
        elif _TERMINATED in line or line.lstrip().startswith(("JOB NUMBER", "$$$$")):
            in_citations = False
        if in_citations or _TIMINGS in line or _DROPPED_LINE.search(line):
            continue
        if any(_NBO_BANNER in previous for previous in out[-3:]):
            line = _NBO_LICENSEE.sub(r"\1 LICENSEE \2", line)
        line = _HEADER_FIELD.sub(r"\1REMOVED", line)
        line = _WINDOWS_PATH.sub("PATH", line)
        line = _UNIX_PATH.sub("PATH", line)
        line = _PRIVATE_ADDRESS.sub("ADDRESS", line)
        out.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)) + "\n"


def main(argv):
    """Sanitize the input named in *argv* into the output named after it."""
    compact = "--compact" in argv
    source, target = [a for a in argv[1:] if a != "--compact"]
    with open(source, encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(sanitize(text, compact))


if __name__ == "__main__":
    main(sys.argv)
