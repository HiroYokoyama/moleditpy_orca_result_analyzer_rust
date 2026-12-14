"""Reference tests for ORCA 6-31G(d), cc-pV5Z (h, l=5) and cc-pV6Z (i, l=6).

Checks C^T S C orthonormality and agreement against orca_plot's own cubes
across orca_h2o_631gd, orca_h2o_ccpv5z, and orca_h2o_ccpv6z (including the
h-dominant MO 181 and i-dominant MO 289 cubes).
"""

import gzip
import os
import re
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_harness
import test_mo_orthonormality as _ortho
from _parser_loader import load_standalone_parser

OrcaParser = load_standalone_parser("orca_parser_mo_reference_hi").OrcaParser
E = gui_harness.load_isolated("mo_engine")
_BOHR = 0.529177249

_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "sample_outputs",
    "mo_reference",
)

_JOBS = [
    ("orca_h2o_631gd", 18, 2e-5),
    ("orca_h2o_ccpv5z", 201, 5e-5),
    ("orca_h2o_ccpv6z", 322, 1e-4),
]


def _read_out(job_dir):
    for fn in sorted(os.listdir(job_dir)):
        if fn.endswith(".out.gz"):
            with gzip.open(os.path.join(job_dir, fn), "rt", encoding="utf-8") as fh:
                return fh.read()
        if fn.endswith(".out"):
            with open(os.path.join(job_dir, fn), encoding="utf-8") as fh:
                return fh.read()
    raise FileNotFoundError(f"No .out in {job_dir}")


def _read_cube(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    n_atoms, *origin = lines[2].split()[:4]
    n_atoms = int(n_atoms)
    axis_rows = [lines[3 + i].split() for i in range(3)]
    counts = [int(a[0]) for a in axis_rows]
    axes = np.array([[float(x) for x in a[1:4]] for a in axis_rows])
    row = 6 + abs(n_atoms)
    if n_atoms < 0:
        row += 1
    values = np.array(" ".join(lines[row:]).split(), dtype=float)
    i, j, k = np.meshgrid(*(np.arange(n) for n in counts), indexing="ij")
    steps = np.stack([i.ravel(), j.ravel(), k.ravel()], axis=1)
    pts = np.array(origin, float) + steps @ axes
    return pts, values


def _parse_and_engine(job):
    jdir = os.path.join(_ROOT, job)
    parser = OrcaParser()
    parser.lines = _read_out(jdir).splitlines()
    for item in parser.PARSE_STEPS:
        fn = item[0] if isinstance(item, tuple) else item
        getattr(parser, fn)()
    shells = [
        {
            "type": s["l"],
            "center": np.array(s["origin"], dtype=float) / _BOHR,
            "exps": np.array(s["exps"], dtype=float),
            "coeffs": np.array(s["coeffs"], dtype=float),
            "cartesian": False,
        }
        for s in parser.data["basis_set_shells"]
    ]
    return parser, E.BasisSetEngine(shells)


class TestOrcaReferenceHighL(unittest.TestCase):
    """Verify ORCA 6-31G(d), cc-pV5Z (h), and cc-pV6Z (i) against C^T S C and cubes."""

    def test_orthonormality_and_cubes(self):
        for job, expected_nbasis, ortho_tol in _JOBS:
            jdir = os.path.join(_ROOT, job)
            parser, eng = _parse_and_engine(job)
            self.assertEqual(eng.n_basis, expected_nbasis, job)

            # 1. Analytic C^T S C = I across all orbitals
            funcs = [
                [
                    (float(c), float(a), (comp["l"], comp["m"], comp["n"]), sh["center"])
                    for comp in bf
                    for a, c in zip(sh["exps"], comp["coeffs"])
                ]
                for sh in eng.shells
                for bf in sh["basis_data"]
            ]
            S = _ortho._overlap_matrix(funcs)
            n = eng.n_basis
            C = np.zeros((n, n))
            for mo_idx in range(n):
                C[:, mo_idx] = [
                    x["coeff"]
                    for x in parser.data["mo_coeffs"][f"{mo_idx}_restricted"]["coeffs"]
                ]
            # ORCA prints p as pz, px, py; canonical engine order px, py, pz.
            C = _ortho.canonical_coefficients(eng, C)
            err = float(np.max(np.abs(C.T @ S @ C - np.eye(n))))
            with self.subTest(job=job, check="orthonormality"):
                self.assertLess(err, ortho_tol)

            # 2. Match every orca_plot reference cube (fixed phase, no sign flip)
            cubes = sorted(
                os.path.join(jdir, fn)
                for fn in os.listdir(jdir)
                if fn.endswith(".cube.gz")
            )
            self.assertGreaterEqual(len(cubes), 4, job)
            for cube_path in cubes:
                fn = os.path.basename(cube_path)
                m = re.search(r"\.mo(\d+)a\.cube\.gz$", fn)
                self.assertIsNotNone(m, fn)
                mo_idx = int(m.group(1))
                pts, ref_v = _read_cube(cube_path)
                vals = eng.evaluate_mo_on_grid(mo_idx, pts[::8], C[:, mo_idx])
                sub_ref = ref_v[::8]
                rel_l2 = float(
                    np.linalg.norm(vals - sub_ref) / np.linalg.norm(sub_ref)
                )
                cos = float(
                    np.dot(vals, sub_ref)
                    / (np.linalg.norm(vals) * np.linalg.norm(sub_ref))
                )
                with self.subTest(job=job, cube=fn):
                    self.assertLess(rel_l2, 2e-4)
                    self.assertGreater(cos, 1.0 - 1e-7)


if __name__ == "__main__":
    unittest.main()
