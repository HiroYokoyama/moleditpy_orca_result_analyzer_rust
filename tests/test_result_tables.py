"""Sections added to the parser for the table, curve and conformer windows.

The outputs in sample_outputs/result_tables were run for this suite with ORCA 6.1.1
and 7.0.0. Expected values are the numbers printed there. What the plugin computes
itself is tested in test_against_orca_tools.py.
"""

import os
import re
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gui_harness
from _parser_loader import load_standalone_parser

FOLDER = os.path.join(HERE, "sample_outputs", "result_tables")
_PARSED = {}


def _data(name):
    if name not in _PARSED:
        parser = load_standalone_parser("result_tables").OrcaParser()
        path = os.path.join(FOLDER, name + ".out")
        with open(path, encoding="utf-8") as handle:
            parser.load_from_memory(handle.read(), path)
        _PARSED[name] = parser.data
    return _PARSED[name]


def _both(name):
    return [(v, _data(f"{name}_orca{v}")) for v in (6, 7)]


class TestElectricProperties(unittest.TestCase):
    def test_static_values(self):
        for version, data in _both("elprop"):
            with self.subTest(orca=version):
                self.assertEqual(len(data["rotational_constants"]["cm"]), 3)
                np.testing.assert_allclose(
                    data["quadrupole"]["total_au"][:3],
                    [-5.234939467, -3.083517588, -4.2455666],
                    atol=2e-6,
                )
                (alpha,) = data["polarizabilities"]
                self.assertIsNone(alpha["frequency"])
                expected = {6: (4.92101, 17.940183), 7: (4.92098, 17.93293)}[version]
                self.assertEqual(alpha["isotropic"], expected[0])
                self.assertEqual(data["hyperpolarizability"]["yyz"], expected[1])

    def test_dynamic_polarizabilities_keep_their_frequency(self):
        found = _data("dynpol_orca6")["polarizabilities"]
        self.assertEqual([p["frequency"] for p in found[:2]], [0.043, 0.077])
        self.assertAlmostEqual(found[0]["isotropic"], 4.94183)


class TestDamagedOutput(unittest.TestCase):
    def test_overflowed_and_cut_sections_do_not_stop_the_parser(self):
        """Fortran prints asterisks for a number too wide for its field."""
        tables = gui_harness.load_isolated("result_tables")
        parser_class = load_standalone_parser("damaged").OrcaParser
        names = (
            "elprop_orca7",
            "dynpol_orca6",
            "epr_orca7",
            "moss2_orca7",
            "smd_orca7",
            "eda_orca7",
        )
        heading = re.compile(
            r"POLARIZABILITY TENSOR|QUADRUPOLE MOMENT|G-MATRIX|HYPERFINE|Delta-EQ|CPCM|EDA|NOCV"
        )
        for name in names:
            with open(os.path.join(FOLDER, name + ".out"), encoding="utf-8") as handle:
                lines = handle.read().split("\n")
            starts = [i for i, line in enumerate(lines) if heading.search(line)]
            for start in starts[:: max(1, len(starts) // 6)]:
                stars = [re.sub(r"\d", "*", x) for x in lines[start : start + 40]]
                for kind, text in (
                    ("cut", lines[: start + 5]),
                    ("overflow", lines[:start] + stars + lines[start + 40 :]),
                ):
                    with self.subTest(output=name, line=start, kind=kind):
                        parser = parser_class()
                        parser.load_from_memory("\n".join(text), name)
                        tables.electric_tabs(parser.data)
                        tables.epr_tabs(parser.data)
                        tables.solvation_tabs(parser.data)
                        tables.interaction_tabs(parser.data)


class TestEpr(unittest.TestCase):
    def test_g_matrix_and_hyperfine(self):
        for version, data in _both("epr"):
            with self.subTest(orca=version):
                g = data["g_matrices"][-1]
                expected = {
                    6: [2.0021660, 2.0035698, 2.0070612],
                    7: [2.0021727, 2.0034175, 2.0068711],
                }[version]
                self.assertEqual(g["g"], expected)
                nitrogen = data["epr_nuclei"][0]
                self.assertEqual((nitrogen["atom_sym"], nitrogen["isotope"]), ("N", 14))
                self.assertAlmostEqual(nitrogen["a_iso"], 82.529, 2)

    def test_zero_field_splitting(self):
        for version, data in _both("zfs"):
            with self.subTest(orca=version):
                self.assertEqual(
                    data["zero_field_splitting"][-1]["D"],
                    {6: 2.692782, 7: 2.701088}[version],
                )

    def test_moessbauer(self):
        for version, data in _both("moss2"):
            with self.subTest(orca=version):
                (iron,) = [n for n in data["epr_nuclei"] if n["atom_sym"] == "Fe"]
                self.assertEqual(
                    iron["quadrupole_splitting_mm_s"],
                    {6: 0.428272, 7: 0.426560}[version],
                )
                self.assertAlmostEqual(iron["rho0"], 11190.7876, 1)

    def test_g_matrices_of_one_job_can_be_told_apart(self):
        for version, data in _both("cas"):
            with self.subTest(orca=version):
                self.assertEqual(
                    [g["method"] for g in data["g_matrices"]],
                    ["CASSCF, SOC", "CASSCF, SOC + SSC"],
                )

    def test_a_repeated_soc_spectrum_replaces_the_first_one(self):
        """As for CASSCF, then NEVPT2 energies: no state may mix the two."""
        with open(os.path.join(FOLDER, "cas_orca7.out"), encoding="utf-8") as fh:
            text = fh.read()
        lines = text.split("\n")
        start = next(i for i, l in enumerate(lines) if "SOC CORRECTED ABSORPTION" in l)
        end = start + 6
        while lines[end].strip():
            end += 1
        row = next(i for i in range(start, end) if "->" in lines[i])
        parts = lines[row].split()
        values = [p for p in parts if re.fullmatch(r"\d+\.\d+", p)]
        changed = lines[row]
        for old, new in zip(
            values[:4], ("9.000000", "72589.9", "137.8", "0.123456789")
        ):
            changed = changed.replace(old, new, 1)
        again = lines[start - 1 : row] + [changed, "", ""]
        parser = load_standalone_parser("soc_twice").OrcaParser()
        parser.load_from_memory("\n".join(lines[: end + 1] + again + lines[end:]), "x")
        states = parser.data["soc_states"]
        found = [s for s in states if s["osc_len"] == 0.123456789]
        self.assertEqual(len(found), 1)
        self.assertEqual((found[0]["energy_ev"], found[0]["energy_nm"]), (9.0, 137.8))

    def test_multipole_job_of_orca_gives_the_dipole_strengths(self):
        """DecomposeFosc and DoFullSemiclassical print nine more SOC tables."""
        for version, data in _both("multipole"):
            path = os.path.join(FOLDER, f"multipole_orca{version}.out")
            with open(path, encoding="utf-8") as fh:
                lines = fh.read().split("\n")
            for kind, title in (
                ("osc_len", "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC"),
                ("osc_vel", "ABSORPTION SPECTRUM VIA TRANSITION VELOCITY"),
                ("rot_len", "CD SPECTRUM VIA TRANSITION ELECTRIC"),
                ("rot_vel", "CD SPECTRUM VIA TRANSITION VELOCITY"),
            ):
                for key, start in (
                    ("soc_states", "SOC CORRECTED " + title),
                    ("tddft", title),
                ):
                    first = next(
                        i for i, l in enumerate(lines) if l.strip().startswith(start)
                    )
                    printed = []
                    for line in lines[first + 5 :]:
                        if "->" not in line:
                            break
                        printed.append(float(line.split("->")[1].split()[4]))
                    states = sorted(data[key], key=lambda s: s["energy_cm"])
                    with self.subTest(orca=version, table=start):
                        self.assertEqual(len(printed), 12 if key == "soc_states" else 6)
                        self.assertEqual([s[kind] for s in states], printed)

    def test_multipole_tables_do_not_replace_the_dipole_strengths(self):
        """Titles and columns as in the One Photon Spectroscopy chapter of the manual."""
        with open(os.path.join(FOLDER, "phosp_orca7.out"), encoding="utf-8") as fh:
            lines = fh.read().split("\n")
        titles = [i for i, l in enumerate(lines) if "SOC CORRECTED CD SPECTRUM" in l]
        end = titles[-1]
        while "->" not in lines[end] or lines[end + 1].strip():
            end += 1
        rule = "-" * 90
        row = "  0-1.0A  ->  1-3.0A    2.878427   23216.1   430.7   0.77000"
        extra = []
        for title in (
            "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS (- Extended -)",
            "ABSORPTION SPECTRUM COMBINED ELECTRIC DIPOLE + MAGNETIC DIPOLE + "
            "ELECTRIC QUADRUPOLE SPECTRUM",
            "ABSORPTION SPECTRUM COMBINED ELECTRIC DIPOLE + MAGNETIC DIPOLE + "
            "ELECTRIC QUADRUPOLE SPECTRUM (Velocity)",
            "ABSORPTION SPECTRUM VIA FULL SEMI-CLASSICAL FORMULATION",
            "CD SPECTRUM VIA FULL SEMI-CLASSICAL FORMULATION",
        ):
            extra += ["", rule, f"      SOC CORRECTED {title}", rule, "Transition", row]
        parser = load_standalone_parser("soc_multipole").OrcaParser()
        text = "\n".join(lines[: end + 1] + extra + [""] + lines[end + 1 :])
        parser.load_from_memory(text, "x.out")
        self.assertEqual(parser.data["soc_states"], _data("phosp_orca7")["soc_states"])
        self.assertIsNotNone(parser.data["soc_states"][0]["rot_vel"])

    def test_transition_without_energy_is_no_band(self):
        """The manual shows such a row with a wavelength of 2927278012.6 nm."""
        parser = load_standalone_parser("soc_zero").OrcaParser()
        rule = "-" * 90
        title = (
            "SOC CORRECTED ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS"
        )
        rows = [
            "  2-5.0A  ->  3-5.0A    0.000000       0.0  2927278012.6   0.000000000",
            "  0-5.0A  ->  5-5.0A    0.012398     100.0  100000.0   0.000000100",
        ]
        text = [rule, title, rule, "Transition", rule, *rows, ""]
        parser.load_from_memory("\n".join(text), "x.out")
        self.assertEqual([s["state"] for s in parser.data["soc_states"]], [5])

    def test_response_g_matrix_after_qdpt_keeps_its_own_method(self):
        with open(os.path.join(FOLDER, "cas_orca7.out"), encoding="utf-8") as fh:
            cas = fh.read()
        with open(os.path.join(FOLDER, "zfs_orca7.out"), encoding="utf-8") as fh:
            zfs = fh.read().split("\n")
        start = zfs.index("ELECTRONIC G-MATRIX")
        parser = load_standalone_parser("g_after").OrcaParser()
        text = cas + "\n" + "\n".join(zfs[start : start + 40])
        parser.load_from_memory(text, "x.out")
        self.assertEqual(
            [g["method"] for g in parser.data["g_matrices"]],
            ["CASSCF, SOC", "CASSCF, SOC + SSC", "SCF"],
        )

    def test_every_initial_state_of_a_degenerate_ground_state_is_kept(self):
        for version, data in _both("cas"):
            with self.subTest(orca=version):
                self.assertAlmostEqual(
                    data["zero_field_splitting"][-1]["D"], 1.001583, 3
                )
                keys = [(s["initial"], s["state"]) for s in data["soc_states"]]
                self.assertEqual(len(keys), len(set(keys)))
                self.assertGreater(len({i for i, _s in keys}), 1)


class TestEnergies(unittest.TestCase):
    def test_solvation(self):
        for version, data in _both("smd"):
            with self.subTest(orca=version):
                self.assertEqual(data["solvation"]["model"], "SMD")
                self.assertAlmostEqual(
                    data["solvation"]["energies"]["SMD CDS (Gcds)"], 0.0022985, 6
                )
        summary = _data("gsolv_orca7")["solvation"]["gsolv"]
        self.assertAlmostEqual(summary[0]["eh"], -76.321119597)
        self.assertAlmostEqual(summary[1]["eh"], -76.329963209)

    def test_eda(self):
        for version, data in _both("eda"):
            with self.subTest(orca=version):
                terms = {t["label"]: t["kcal"] for t in data["eda"]["terms"]}
                self.assertEqual(terms["Pauli Energy"], {6: 157.49, 7: 157.61}[version])
                self.assertEqual(terms["Bond Energy"], {6: -47.01, 7: -46.99}[version])
                self.assertTrue(data["eda"]["nocv"])

    def test_open_shell_nocv_keeps_alpha_and_beta_apart(self):
        tables = gui_harness.load_isolated("result_tables")
        for version, data in _both("eda_open"):
            with self.subTest(orca=version):
                tabs = {t: rows for t, _h, rows in tables.interaction_tabs(data)}
                rows = {r[0]: r[1:] for r in tabs["NOCV"]}
                self.assertEqual(len(rows), len(tabs["NOCV"]))
                alpha, beta = {
                    6: ("-35.27 -289.81 254.54", "-49.89 -154.74 104.85"),
                    7: ("-35.39 -291.01 255.62", "-50.05 -153.50 103.45"),
                }[version]
                self.assertEqual(rows["Sum alpha"][2:], alpha.split())
                self.assertEqual(rows["Sum beta"][2:], beta.split())
                for spin in ("alpha", "beta"):
                    total = sum(float(rows[f"{k} {spin}"][2]) for k in range(1, 10))
                    self.assertAlmostEqual(total, float(rows[f"Sum {spin}"][2]), 1)

    def test_led(self):
        for version, data in _both("led"):
            with self.subTest(orca=version):
                total = data["led"]["interactions"][-1]
                self.assertEqual(total["label"], "Total interaction")
                self.assertAlmostEqual(total["kcal"], -29.406, 2)

    def test_every_pair_of_many_fragments_is_read(self):
        """A cluster prints more than 200 lines between its pairs and the summary."""
        with open(os.path.join(FOLDER, "led_orca7.out"), encoding="utf-8") as fh:
            lines = fh.read().split("\n")
        start = next(
            i for i, l in enumerate(lines) if l.startswith("Interaction of Fragments")
        )
        block = lines[start : start + 7]
        pairs = [(i, j) for i in range(2, 9) for j in range(1, i)]
        many = []
        for i, j in pairs:
            many += [f"Interaction of Fragments {i:3d} and {j:3d}:"] + block[1:]
        parser = load_standalone_parser("led_many").OrcaParser()
        parser.load_from_memory(
            "\n".join(lines[:start] + many + lines[start + 7 :]), "x.out"
        )
        found = [e["pair"] for e in parser.data["led"]["interactions"]]
        self.assertEqual(
            list(dict.fromkeys(found)), [f"{i} \u2013 {j}" for i, j in pairs]
        )

    def test_timings(self):
        parser = load_standalone_parser("result_tables").OrcaParser()
        parser.load_from_memory(
            "Timings for individual modules:\n\n"
            "Sum of individual times          ...        3.000 sec (=   0.050 min)\n"
            "Startup calculation              ...        1.000 sec (=   0.017 min)"
            "  33.3 %\n"
            "SCF iterations                   ...        2.000 sec (=   0.033 min)"
            "  66.7 %\n"
            "                             ****ORCA TERMINATED NORMALLY****\n"
            "TOTAL RUN TIME: 0 days 0 hours 0 minutes 3 seconds 120 msec\n",
            "t.out",
        )
        modules = parser.data["timings"]["modules"]
        self.assertIn(
            ("SCF iterations", 2.0), [(m["label"], m["seconds"]) for m in modules]
        )
        self.assertIn("3 seconds", parser.data["timings"]["total"])


class TestSpectra(unittest.TestCase):
    def test_vcd(self):
        for version, data in _both("vcd"):
            with self.subTest(orca=version):
                vcd = [m.get("vcd") for m in data["frequencies"]][-6:]
                np.testing.assert_allclose(
                    vcd, [197.37, -7.37, 8.27, -6.2, -49.9, 24.4], atol=0.5
                )

    def test_phosphorescence(self):
        esd = _data("phosp_orca7")["esd"]
        self.assertEqual(esd["kind"], "phosphorescence")
        self.assertIn(
            ["Phosphorescence rate constant", "9.974107e-01 s-1"], esd["rows"]
        )
        spectrum = esd["spectrum"]
        peak = int(np.argmax(spectrum["total"]))
        self.assertAlmostEqual(spectrum["energy"][peak], 21362.830044)
        self.assertAlmostEqual(
            spectrum["total"][peak], spectrum["fc"][peak] + spectrum["ht"][peak], 4
        )
        first = _data("phosp_orca7")["socme"][0]
        self.assertEqual((first["triplet"], first["singlet"]), (1, 0))
        self.assertAlmostEqual(first["norm"], 58.97)

    def test_rate_constants(self):
        for name, value in (
            ("phosp_orca6", "8.195425e-01 s-1"),
            ("phosp_orca7", "9.974107e-01 s-1"),
            ("fluor_orca6", "1.834915e+05 s-1"),
            ("fluor_orca7", "1.834913e+05 s-1"),
        ):
            with self.subTest(output=name):
                rows = dict(map(tuple, _data(name)["esd"]["rows"]))
                self.assertIn(value, rows.values())

    def test_date_of_the_spectrum_file_is_shown(self):
        curves = gui_harness.load_isolated("curve_analysis")
        path = _data("phosp_orca7")["esd"]["path"]
        self.assertRegex(
            curves._file_label(path), r"^phosp\.spectrum, written \d{4}-\d\d-\d\d"
        )

    def _spectrum(self, header, rows, unit=None):
        """A .spectrum file beside an ESD output whose input has *unit*."""
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "a.spectrum"), "w") as fh:
                fh.write("\n".join([header] + ["\t".join(map(str, r)) for r in rows]))
            echo = [f"|  5>   UNIT {unit}"] if unit else []
            text = echo + [
                "ORCA EXCITED STATE DYNAMICS",
                "The fluorescence spectrum was saved in\ta.spectrum",
            ]
            parser = load_standalone_parser("esd_unit").OrcaParser()
            parser.load_from_memory("\n".join(text), os.path.join(folder, "a.out"))
            return parser.data["esd"]["spectrum"]

    def test_spectrum_file_in_another_unit(self):
        """%esd UNIT NM or EV writes the x axis of the file in that unit."""
        header = "Energy\tTotalSpectrum\tIntensityFC\tIntensityHT"
        cm = np.arange(1, 400) * 104.719755
        for name, axis in (
            ("CM-1", cm),
            ("nm", 1e7 / cm),
            ("EV", cm * 1239.84193e-7),
        ):
            rows = [(f"{x:.6f}", 1.0, 1.0, 0.0) for x in axis]
            for echoed in (name, None):  # a later job of a file has no input echo
                with self.subTest(unit=name, echoed=echoed):
                    found = self._spectrum(header, rows, echoed)
                    np.testing.assert_allclose(found["energy"], cm, rtol=1e-4)
        # Even wavelengths would look like wavenumbers: here the input decides.
        rows = [(x, 1.0, 1.0, 0.0) for x in (400.0, 401.0, 402.0)]
        found = self._spectrum(header, rows, "NM")
        np.testing.assert_allclose(found["energy"], [25000.0, 24937.66, 24875.62], 1e-6)

    def test_spectrum_files_of_orca_in_nm_and_ev(self):
        """The same fluorescence twice; the band is at 29,657 cm-1 in both files."""
        tables = gui_harness.load_isolated("parser_results")
        for name in ("fl_NM", "fl_EV"):
            from_input = _data(name)["esd"]["spectrum"]
            path = os.path.join(FOLDER, name + ".spectrum")
            for found in (from_input, tables.read_esd_spectrum(path)):
                with self.subTest(file=name):
                    top = int(np.argmax(found["total"]))
                    self.assertAlmostEqual(found["energy"][top], 29656.635, 2)
                    self.assertEqual(found["total"][top], 1.242836e7)

    def test_resonance_raman_of_orca(self):
        """The file has the laser energy in its name; every 16th row is kept here."""
        esd = _data("rr")["esd"]
        self.assertEqual(esd["file"], "rr.spectrum.60000")
        spectrum = esd["spectrum"]
        self.assertEqual(spectrum["parts"], ["O1", "O2"])
        self.assertEqual((spectrum["energy"][0], len(spectrum["energy"])), (0.0, 2048))
        top = int(np.argmax(spectrum["total"]))
        self.assertAlmostEqual(spectrum["energy"][top], 1896.7, delta=5.0)

    def test_raman_orders_are_not_called_franck_condon(self):
        header = "Energy\tTotalSpectrum\tIntensityO1\tIntensityO2"
        rows = [(100.0 * k, 3.0, 2.0, 1.0) for k in range(1, 40)]
        spectrum = self._spectrum(header, rows)
        self.assertEqual(spectrum["parts"], ["O1", "O2"])
        curves = gui_harness.load_isolated("curve_analysis")
        dialog = curves.EsdDialog.__new__(curves.EsdDialog)
        dialog.esd = {"spectrum": spectrum}
        dialog.combo_unit = MagicMock(currentIndex=MagicMock(return_value=2))
        dialog.chk_norm = MagicMock(isChecked=MagicMock(return_value=False))
        self.assertEqual(
            dialog.curves()[0], ["Energy (cm\u207b\u00b9)", "Total", "O1", "O2"]
        )

    def test_missing_spectrum_file_is_named(self):
        esd = _data("fluor_orca7")["esd"]
        self.assertEqual((esd["file"], esd["spectrum"]), ("fluor.spectrum", None))


class TestConformers(unittest.TestCase):
    def test_table_and_structures(self):
        found = _data("goat_orca7")["conformers"]
        self.assertAlmostEqual(found["rows"][1]["energy_kcal"], 0.681)
        self.assertAlmostEqual(found["rows"][1]["percent"], 14.7)
        self.assertEqual(len(found["structures"]), len(found["rows"]))
        self.assertAlmostEqual(found["structures"][0]["energy"], -15.4521546935)
        rows = _data("goat_orca6")["conformers"]["rows"]
        self.assertAlmostEqual(rows[1]["energy_kcal"], 0.681)
        self.assertAlmostEqual(rows[1]["percent"], 14.85)

    def test_ensemble_of_another_run_is_not_used(self):
        # The file beside both outputs belongs to the ORCA 7 one.
        found = _data("goat_orca6")["conformers"]
        self.assertEqual((found["structures"], found["mismatch"]), ([], True))
        self.assertFalse(_data("goat_orca7")["conformers"]["mismatch"])


class TestDensity(unittest.TestCase):
    def setUp(self):
        self.density = gui_harness.load_isolated("density")

    def test_orbitals_of_an_earlier_cycle_are_noticed(self):
        path = os.path.join(FOLDER, "..", "basic", "o2-opt_orb.out")
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().split("\n")
        for count, outdated in ((2600, True), (len(lines), False)):
            with self.subTest(lines=count):
                parser = load_standalone_parser("cut").OrcaParser()
                parser.load_from_memory("\n".join(lines[:count]), "o2.out")
                self.assertTrue(parser.data["mo_coeffs"])
                self.assertIs(parser.data["mo_geometry_outdated"], outdated)

    def test_partial_orbital_list_is_refused(self):
        data = _data("dens_orca7")
        some = dict(list(data["mo_coeffs"].items())[1:])
        with self.assertRaises(self.density.IncompleteOrbitalsError):
            self.density.occupied_orbitals(some, data["orbital_energies"])
        with self.assertRaises(self.density.IncompleteOrbitalsError):
            self.density.occupied_orbitals({}, data["orbital_energies"])


class TestTabs(unittest.TestCase):
    def setUp(self):
        self.tables = gui_harness.load_isolated("result_tables")

    def test_every_row_fills_its_columns(self):
        names = [n[:-4] for n in sorted(os.listdir(FOLDER)) if n.endswith(".out")]
        titles = set()
        for name in names:
            data = _data(name)
            for make in (
                self.tables.electric_tabs,
                self.tables.timing_tabs,
                self.tables.epr_tabs,
                self.tables.soc_tabs,
                self.tables.solvation_tabs,
                self.tables.interaction_tabs,
            ):
                for title, headers, rows in make(data):
                    titles.add(title)
                    with self.subTest(output=name, tab=title):
                        self.assertTrue(rows)
                        self.assertEqual({len(r) for r in rows}, {len(headers)})
        self.assertGreaterEqual(len(titles), 14)

    def test_no_data_means_no_tabs(self):
        for make in (
            self.tables.electric_tabs,
            self.tables.timing_tabs,
            self.tables.epr_tabs,
            self.tables.soc_tabs,
            self.tables.solvation_tabs,
            self.tables.interaction_tabs,
        ):
            self.assertEqual(make({}), [])

    def test_printed_kcal_is_not_recomputed(self):
        tabs = {
            t: rows for t, _h, rows in self.tables.interaction_tabs(_data("eda_orca7"))
        }
        self.assertIn(["Pauli Energy", "0.251167690", "157.61"], tabs["EDA"])


class TestDensityOfStates(unittest.TestCase):
    def setUp(self):
        self.curves = gui_harness.load_isolated("curve_analysis")

    def test_integrates_to_the_number_of_levels(self):
        grid = np.linspace(-20, 20, 8001)
        dos = self.curves.density_of_states([-5.0, 0.0, 3.0], grid, 0.5)
        self.assertAlmostEqual(float(dos.sum() * (grid[1] - grid[0])), 3.0, 6)
        half = self.curves.density_of_states([0.0], [0.0, 0.25], 0.5)
        self.assertAlmostEqual(half[1] / half[0], 0.5)

    def test_occupied_part_counts_electrons(self):
        """A singly occupied ROHF level holds one electron, not two."""
        dialog = self.curves.DosDialog.__new__(self.curves.DosDialog)
        dialog.levels = {"restricted": [(-9.0, 2.0), (-5.0, 1.0), (3.0, 0.0)]}
        dialog.homo = -5.0
        for name, value in (("spin_min", -20), ("spin_max", 15), ("spin_fwhm", 0.5)):
            setattr(dialog, name, MagicMock(value=MagicMock(return_value=value)))
        dialog.chk_shift = MagicMock(isChecked=MagicMock(return_value=False))
        _headers, (grid, total, occupied) = dialog.curves()
        step = grid[1] - grid[0]
        self.assertAlmostEqual(float(total.sum() * step), 6.0, 6)
        self.assertAlmostEqual(float(occupied.sum() * step), 3.0, 6)

    def _dialog(self, levels, low, high, fwhm, cut=False):
        dialog = self.curves.DosDialog.__new__(self.curves.DosDialog)
        dialog.levels, dialog.homo, dialog.cut = levels, None, cut
        for name, value in (("spin_min", low), ("spin_max", high), ("spin_fwhm", fwhm)):
            setattr(dialog, name, MagicMock(value=MagicMock(return_value=value)))
        dialog.chk_shift = MagicMock(isChecked=MagicMock(return_value=False))
        return dialog

    def test_dos_ends_with_the_printed_virtual_orbitals(self):
        """Zero above the last printed level would read as an absence of states."""
        path = os.path.join(FOLDER, "..", "basic", "c33cl-nbo7.out")
        parser = load_standalone_parser("cut_virtuals").OrcaParser()
        with open(path, encoding="utf-8", errors="replace") as fh:
            parser.load_from_memory(fh.read(), path)
        self.assertIs(parser.data["virtual_orbitals_cut"], True)
        self.assertIs(_data("epr_orca7")["virtual_orbitals_cut"], True)
        self.assertIs(_data("dens_orca7")["virtual_orbitals_cut"], False)
        levels = self.curves.orbital_levels(parser.data["orbital_energies"])
        last = max(e for spin in levels.values() for e, _o in spin)
        for cut in (True, False):
            with self.subTest(cut=cut):
                _h, columns = self._dialog(levels, -20, 8, 0.5, cut).curves()
                above = columns[0] > last
                self.assertIs(bool(np.isnan(columns[1][above]).all()), cut)
                self.assertFalse(np.isnan(columns[1][~above]).any())
                self.assertFalse(np.isnan(columns[2]).any())

    def test_narrow_levels_keep_their_height(self):
        levels = {"restricted": [(-5.00314, 2.0)]}
        _h, columns = self._dialog(levels, -20, 10, 0.01).curves()
        peak = 2.0 * 2.0 * np.sqrt(np.log(2.0) / np.pi) / 0.01
        self.assertAlmostEqual(columns[1].max() / peak, 1.0, 2)

    def test_levels_by_spin(self):
        levels = self.curves.orbital_levels(_data("dens_orca7")["orbital_energies"])
        self.assertEqual(set(levels), {"alpha", "beta"})
        self.assertEqual(sum(o for _e, o in levels["alpha"]), 5)
        self.assertEqual(sum(o for _e, o in levels["beta"]), 4)


class TestConformerDialog(unittest.TestCase):
    def test_selected_row_is_drawn(self):
        module = gui_harness.load_isolated("conformer_analysis")
        dialog = module.ConformerDialog.__new__(module.ConformerDialog)
        dialog.owner = MagicMock()
        dialog.conformers = _data("goat_orca7")["conformers"]
        dialog.table = MagicMock()
        dialog.table.currentRow.return_value = 2
        dialog.on_selected()
        frame = dialog.conformers["structures"][2]
        dialog.owner.load_structure_3d.assert_called_once_with(
            structure=(frame["atoms"], frame["coords"])
        )


if __name__ == "__main__":
    unittest.main()
