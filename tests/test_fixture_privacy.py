"""Fixtures made with tools/sanitize_orca_output.py must not say who ran them, or where."""

import importlib.util
import lzma
import os
import re
import unittest

HERE = os.path.dirname(__file__)
FOLDERS = [
    os.path.join(HERE, "sample_outputs", name)
    for name in ("job_outputs", "result_tables", "program_grids")
]
# The files of basic/ that were made with the tool.
BASIC = [
    os.path.join(HERE, "sample_outputs", "basic", name + ".out")
    for name in (
        "ethyl-acetate-nmr",
        "ethylene_sf_tddft",
        "h2co_casscf",
        "h2co_nevpt2",
        "h2o2_scan2d",
        "h2o2_simul_scan",
        "hcn_neb_ts_orca7",
        "methyl_nbo_open",
        "no_sf_quartet",
    )
]
TOOL = os.path.join(HERE, "..", "tools", "sanitize_orca_output.py")

_FORBIDDEN = {
    "Windows path": re.compile(r"[A-Za-z]:\\[A-Za-z0-9_.]"),
    "Unix path": re.compile(r"/(?:home|Users|mnt|scratch|work|tmp)/"),
    "machine": re.compile(r"DESKTOP-|LAPTOP-"),
    "header field": re.compile(
        r"\* (?:Starting time|Host name|Process ID|Working dir\.):\s+(?!REMOVED)\S"
    ),
    "licensee": re.compile(r"\*{5,} (?!LICENSEE)[A-Z][^*]+\(\w+\) \*{5,}"),
    "timing": re.compile(r"TOTAL RUN TIME|Total SCF time"),
    "address": re.compile(r"\b(?:192\.168|10\.\d+\.\d+|172\.\d+\.\d+)\.\d+\b"),
}

_RAW = r"""
   A. Author   : some module
                         Program Version 6.1.1  -  RELEASE   -
  * Starting time: Mon Jan  1 00:00:00 2024
  * Host name:     DESKTOP-EXAMPLE
  * Process ID:    4242
  * Working dir.:  /mnt/disk/someone/job.res
================================================================================
                                       INPUT FILE
================================================================================
|  1> %moinp "/home/someone/start.gbw"
|  2> %moinp "C:\Users\Some One\start.gbw"
|  3> # copied from 192.168.0.12
FINAL SINGLE POINT ENERGY       -76.000000000000
             N A T U R A L   A T O M I C   O R B I T A L   A N D
          N A T U R A L   B O N D   O R B I T A L   A N A L Y S I S
 **************************** Some Person (X000000) ****************************
        SUGGESTED CITATIONS FOR THIS RUN
  1. Someone
Timings for individual modules:
                             ****ORCA TERMINATED NORMALLY****
TOTAL RUN TIME: 0 days 0 hours 0 minutes 1 seconds 0 msec
"""


def _load_tool():
    spec = importlib.util.spec_from_file_location("sanitize_orca_output", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestFixturePrivacy(unittest.TestCase):
    def test_no_identifying_text(self):
        paths = BASIC + [
            os.path.join(folder, name)
            for folder in FOLDERS
            for name in sorted(os.listdir(folder))
            if name.endswith((".out", ".spectrum", ".xyz", ".xz"))
        ]
        self.assertGreater(len(paths), 70)
        for path in paths:
            name = os.path.basename(path)
            opener = lzma.open if name.endswith(".xz") else open
            with opener(path, "rt", encoding="utf-8") as handle:
                text = handle.read()
            for label, pattern in _FORBIDDEN.items():
                with self.subTest(fixture=name, kind=label):
                    self.assertIsNone(pattern.search(text))


class TestSanitizer(unittest.TestCase):
    def test_identifying_text_goes_and_results_stay(self):
        clean = _load_tool().sanitize(_RAW)
        for label, pattern in _FORBIDDEN.items():
            with self.subTest(kind=label):
                self.assertIsNotNone(pattern.search(_RAW))
                self.assertIsNone(pattern.search(clean))
        for word in ("Author", "someone", "Someone", "Some", "One", "Person", "4242"):
            self.assertNotIn(word, clean)
        self.assertIn("Program Version 6.1.1", clean)
        self.assertIn("FINAL SINGLE POINT ENERGY       -76.000000000000", clean)
        self.assertIn("ORCA TERMINATED NORMALLY", clean)


if __name__ == "__main__":
    unittest.main()
