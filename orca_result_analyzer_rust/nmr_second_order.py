"""Second-order spectra that were calculated before: in memory and in a file."""

import json
import logging
import math
import os
import zipfile

import numpy as np

from .nmr_multiplets import second_order_multiplets
from .utils import _replace_with_retry

# Coupled pairs of peaks up to which the second order is calculated unasked
MAX_PAIRS_UNASKED = 100
CACHED_SPECTRA = 8


class SecondOrder:
    """The peaks and couplings of one second-order spectrum, and the key of its lines."""

    def __init__(self, peaks, links, width_hz):
        self.links = links
        # The reference moves the drawn peaks, not those of the other elements.
        self.origin = peaks[0][0]
        self.peaks = [(f - self.origin if i else f, i, n, e) for f, i, n, e in peaks]
        # In decades, so that most changes of the line width keep the lines.
        self.tolerance = 10.0 ** math.floor(math.log10(width_hz / 100))
        # Text, so that a key read from a file equals the one it was made from.
        self.key = json.dumps(
            [
                self.tolerance,
                [(round(f, 4), i, n, e) for f, i, n, e in self.peaks],
                sorted(links.items()),
            ],
            default=float,
        )

    def solve(self, cache, cancel, progress):
        """The lines of all peaks, from *cache* if possible; None if cancelled."""
        if self.key not in cache:

            def report(done, total):
                progress["done"], progress["total"] = done, total

            solved = second_order_multiplets(
                self.peaks, self.links, self.tolerance, cancel.is_set, report
            )
            if solved is None:
                return None
            while len(cache) >= CACHED_SPECTRA:
                del cache[next(iter(cache))]
            cache[self.key] = solved
        return [(self.origin + lines, heights) for lines, heights in cache[self.key]]


def save_spectrum(path, key, multiplets, conditions):
    """Write one spectrum to *path*; the previous file stays until it is complete."""
    lines, heights = (np.concatenate(part) for part in zip(*multiplets))
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "wb") as f:
            np.savez(
                f,
                key=key,
                conditions=json.dumps(conditions),
                sizes=[len(part) for part, _ in multiplets],
                lines=lines,
                heights=heights,
            )
        _replace_with_retry(tmp_path, path)
    except (OSError, TypeError, ValueError):
        try:
            os.remove(tmp_path)
        except OSError:
            logging.debug("Could not remove temp file %s", tmp_path)
        raise


def load_spectrum(path):
    """(key, multiplets, conditions) of *path*, or None without a usable file."""
    if not path or not os.path.isfile(path):
        return None
    try:
        kept = np.load(path, allow_pickle=False)
        if isinstance(kept, np.ndarray):
            raise ValueError("a single array")
        with kept as data:
            conditions = json.loads(str(data["conditions"]))
            ends = np.cumsum(data["sizes"])
            lines, heights = data["lines"], data["heights"]
            if not isinstance(conditions, dict) or not (
                len(lines) == len(heights) == ends[-1]
            ):
                raise ValueError("the parts do not fit together")
            multiplets = zip(np.split(lines, ends[:-1]), np.split(heights, ends[:-1]))
            return str(data["key"]), list(multiplets), conditions
    except (
        OSError,
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        EOFError,
        zipfile.BadZipFile,
    ) as e:
        logging.warning("NMR: reading the spectrum kept in %s failed: %s", path, e)
        return None
