"""What the plugin computes itself, against the same quantity written by ORCA.

- Electron and spin density: every grid point of the cube files that ORCA's %plots
  wrote in the same job.
- Electrostatic potential: the values of orca_vpot at 1,728 points.
- Broadened spectra: every point of the curves drawn by orca_mapspc from the same output.

The jobs in sample_outputs/program_grids (xz-compressed) were run with ORCA 6.1.1 and
7.0.0. ORCA prints coefficients and exponents with a limited number of digits, which
sets the tolerances.
"""

import csv
import io
import lzma
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gui_harness
from _parser_loader import load_standalone_parser

FOLDER = os.path.join(HERE, "sample_outputs", "program_grids")
JOBS = os.path.join(HERE, "sample_outputs", "job_outputs")

#: Job: (electrons, unpaired electrons or None without a beta set)
SYSTEMS = {
    "nh2": (9, 1),  # UKS, def2-SVP
    "h2co": (16, None),  # RHF, def2-TZVPP: s to f
    "oh": (9, 1),  # UHF, cc-pV5Z: s to h
    "feo": (34, 4),  # UKS, def2-QZVP: s to g on a transition metal
    "agcl": (36, None),  # RKS with an effective core potential
    "bzcat": (41, 1),  # UKS radical cation, twelve atoms
    "o2rohf": (16, None),  # ROHF
    "smear": (16, 0),  # UKS with fractional occupations
    "cas": (16, None),  # CASSCF natural orbitals
    "casav": (16, None),  # state-averaged CASSCF
    "mp2": (16, None),  # the reference density
}


def _read(name):
    with lzma.open(os.path.join(FOLDER, name + ".xz"), "rt", encoding="utf-8") as fh:
        return fh.read()


def _parse(text, name):
    parser = load_standalone_parser("orca_tools").OrcaParser()
    parser.load_from_memory(text, name)
    return parser


def _cube(text):
    """(points in Bohr, values, volume element) of a Gaussian cube file."""
    lines = text.split("\n")
    count, *origin = lines[2].split()
    axes = [line.split() for line in lines[3:6]]
    shape = [int(a[0]) for a in axes]
    steps = np.array([[float(x) for x in a[1:4]] for a in axes])
    skip = 6 + abs(int(count)) + (1 if int(count) < 0 else 0)
    values = np.array(" ".join(lines[skip:]).split(), dtype=float)
    points = np.array(origin[:3], dtype=float) + (
        np.indices(shape).reshape(3, -1).T @ steps
    )
    if len(values) != len(points):
        raise AssertionError("incomplete cube file")
    return points, values, abs(np.linalg.det(steps))


class TestDensityAgainstOrcaCubes(unittest.TestCase):
    def setUp(self):
        self.mo = gui_harness.load_isolated("mo_analysis")
        self.density = gui_harness.load_isolated("density")

    def _engine(self, parser):
        """The engine that the MO window builds."""
        dialog = self.mo.MODialog.__new__(self.mo.MODialog)
        dialog.parent_dlg = MagicMock()
        dialog.parent_dlg.parser = parser
        return self.mo.MODialog.get_engine(dialog)

    def _compare(self, name, version, kind, electrons):
        label = f"{name}_orca{version}"
        parser = _parse(_read(label + ".out"), label + ".out")
        rows, weights = self.density.occupied_orbitals(
            parser.data["mo_coeffs"],
            parser.data["orbital_energies"],
            kind == "spindens",
        )
        self.assertAlmostEqual(sum(weights), electrons, 3)
        engine = self._engine(parser)
        matrix = np.column_stack(
            [self.mo.canonical_mo_coeffs(engine, row) for row in rows]
        )
        norms = self.density.orbital_norms(engine, matrix)
        self.assertLess(np.abs(norms - 1.0).max(), 1e-4)
        density = self.density.DensityEngine(engine, matrix, weights)
        points, expected, volume = _cube(_read(f"{label}.{kind}.cube"))
        found = np.concatenate(
            [
                density.evaluate_mo_on_grid("", points[i : i + 8000])
                for i in range(0, len(points), 8000)
            ]
        )
        self.assertEqual(len(found), len(expected))
        difference = np.abs(found - expected)
        if kind == "eldens":
            large = expected > 1e-3
            self.assertLess((difference[large] / expected[large]).max(), 1.5e-4)
            self.assertLess(difference[~large].max(), 1e-6)
        else:
            self.assertLess(difference.max(), 4e-5)
        self.assertAlmostEqual(found.sum() * volume, expected.sum() * volume, 3)

    def test_electron_density_at_every_grid_point(self):
        for name, (electrons, _unpaired) in SYSTEMS.items():
            for version in (6, 7):
                with self.subTest(job=name, orca=version):
                    self._compare(name, version, "eldens", electrons)

    def test_spin_density_at_every_grid_point(self):
        for name, (_electrons, unpaired) in SYSTEMS.items():
            if unpaired is None:
                continue
            for version in (6, 7):
                with self.subTest(job=name, orca=version):
                    self._compare(name, version, "spindens", unpaired)

    def test_electrostatic_potential_at_the_points_of_orca_vpot(self):
        esp = gui_harness.load_isolated("esp")
        for name in ("nh2", "h2co", "oh", "feo", "agcl"):
            for version in (6, 7):
                with self.subTest(job=name, orca=version):
                    label = f"{name}_orca{version}"
                    data = (parser := _parse(_read(label + ".out"), label)).data
                    rows, weights = self.density.occupied_orbitals(
                        data["mo_coeffs"], data["orbital_energies"]
                    )
                    charges = data["nuclear_charges"]
                    self.assertAlmostEqual(sum(charges) - sum(weights), data["charge"])
                    engine = self._engine(parser)
                    matrix = np.column_stack(
                        [self.mo.canonical_mo_coeffs(engine, row) for row in rows]
                    )
                    table = np.loadtxt(io.StringIO(_read(label + ".vpot")), skiprows=1)
                    self.assertEqual(table.shape, (1728, 4))
                    potential = esp.ElectrostaticPotential(
                        engine,
                        matrix,
                        weights,
                        charges,
                        np.array(data["coords"]) / 0.529177249,
                    )
                    found = potential.evaluate(table[:, :3])
                    difference = np.abs(found - table[:, 3])
                    self.assertLess(difference.max(), 1e-5)
                    self.assertLess(np.median(difference), 2e-6)

    def test_matrix_after_the_orbitals_is_not_a_beta_set(self):
        """LargePrint puts the density matrix there, laid out like orbitals."""
        for name in ("o2rohf", "h2co", "agcl"):
            data = _parse(_read(f"{name}_orca7.out"), name).data
            with self.subTest(job=name):
                self.assertEqual(
                    {o["spin"] for o in data["mo_coeffs"].values()}, {"restricted"}
                )
                self.assertEqual(len(data["mo_coeffs"]), len(data["orbital_energies"]))

    def test_spin_density_without_a_beta_set_is_refused(self):
        """ROHF prints one set; summing it would show the electron density."""
        data = _parse(_read("o2rohf_orca7.out"), "o2rohf.out").data
        with self.assertRaises(self.density.IncompleteOrbitalsError):
            self.density.occupied_orbitals(
                data["mo_coeffs"], data["orbital_energies"], True
            )


class TestSpectraAgainstOrcaMapspc(unittest.TestCase):
    def setUp(self):
        self.widget = gui_harness.load_isolated("spectrum_widget")
        self.tddft = gui_harness.load_isolated("tddft_analysis")

    def _curve(self, data, x_key, y_key, x_unit, sigma, limits, **options):
        """The curve that the window exports as CSV."""
        widget = self.widget.SpectrumWidget.__new__(self.widget.SpectrumWidget)
        settings = {
            "data_list": data,
            "x_key": x_key,
            "y_key": y_key,
            "x_unit": x_unit,
            "y_unit": "",
            "sigma": sigma,
            "x_range": limits,
            "normalization_mode": "height",
            "broaden_in_energy": False,
            "scaling_factor": 1.0,
        }
        settings.update(options)
        for key, value in settings.items():
            setattr(widget, key, value)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "curve.csv")
            self.assertTrue(widget.save_csv(path))
            with open(path, encoding="utf-8") as fh:
                rows = list(csv.reader(fh))[1:]
        return np.array(rows, dtype=float).T

    def test_vcd(self):
        for version in (6, 7):
            with self.subTest(orca=version):
                data = _parse(_read(f"vcd_orca{version}.out"), "vcd.out").data
                y = np.loadtxt(io.StringIO(_read(f"vcd_orca{version}.VCD.dat")))[:, 1]
                x = np.linspace(400.0, 4000.0, 3601)
                self.assertEqual(len(y), len(x))
                # orca_mapspc reads the VCD table, which has one decimal.
                modes = [
                    {"freq": round(m["freq"], 1), "vcd": m["vcd"]}
                    for m in data["frequencies"]
                    if "vcd" in m
                ]
                sigma = 50.0 / self.tddft.FWHM_TO_SIGMA
                own_x, own_y = self._curve(
                    modes, "freq", "vcd", "Frequency (cm-1)", sigma, (400, 4000)
                )
                difference = np.abs(np.interp(x, own_x, own_y) - y)
                self.assertLess(difference.max(), 3e-4 * np.abs(y).max())

    def test_absorption_with_and_without_spin_orbit_coupling(self):
        """Molar absorptivity, not only the shape, on the energy grid of orca_mapspc."""
        electronvolt = 8065.543937
        # The .dat file rounds this grid to two decimals.
        x = np.linspace(5.0, 12.0, 1401)
        nm = 1e7 / (x * electronvolt)
        for version in (6, 7):
            name = f"soc_orca{version}.out"
            with open(os.path.join(JOBS, name), encoding="utf-8") as fh:
                data = _parse(fh.read(), name).data
            for kind, states in (("ABS", "tddft"), ("SOCABS", "soc_states")):
                with self.subTest(orca=version, spectrum=kind):
                    y = np.loadtxt(io.StringIO(_read(f"soc_orca{version}.{kind}.dat")))
                    self.assertEqual(len(y), len(x))
                    items = [
                        {**s, "epsilon": s["osc_len"] * 2.315e8} for s in data[states]
                    ]
                    own_x, own_y = self._curve(
                        items,
                        "energy_nm",
                        "epsilon",
                        "Wavelength (nm)",
                        0.4 * electronvolt / self.tddft.FWHM_TO_SIGMA,
                        (nm.min(), nm.max()),
                        broaden_in_energy=True,
                        normalization_mode="area",
                    )
                    own = np.interp(nm, own_x, own_y)
                    difference = np.abs(own - y[:, 1])
                    self.assertLess(difference.max(), 3e-4 * y[:, 1].max())


if __name__ == "__main__":
    unittest.main()
