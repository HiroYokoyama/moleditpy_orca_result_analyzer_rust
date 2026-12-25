"""Regression tests for wrong results found in the ORCA parser modules."""

import contextlib
import io
import os
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(__file__))
from _parser_loader import load_standalone_parser

OrcaParser = load_standalone_parser("orca_parser_bugfix").OrcaParser

SAMPLES = os.path.join(os.path.dirname(__file__), "sample_outputs")


def _read(name):
    with open(os.path.join(SAMPLES, name), encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _parse(text):
    parser = OrcaParser()
    parser.load_from_memory(text)
    return parser.data


def _short_last_mo_block(keep):
    """benzene-opt-ene.out with only *keep* orbitals in its last MO block."""
    lines = _read("basic/benzene-opt-ene.out").splitlines()
    header = [str(n) for n in range(108, 114)]
    h = max(i for i, line in enumerate(lines) if line.split() == header)
    out = lines[:h]
    out.append("   ".join(header[:keep]))
    for k in (1, 2, 3):
        out.append("   ".join(lines[h + k].split()[:keep]))
    i = h + 4
    while lines[i].strip():
        parts = lines[i].split()
        out.append(f"  {parts[0]} {parts[1]}   " + "   ".join(parts[2 : 2 + keep]))
        i += 1
    return "\n".join(out + lines[i:])


class TestShortLastMoBlock(unittest.TestCase):
    """A last MO block of one or two columns used to absorb population rows."""

    def _check(self, keep):
        mos = _parse(_short_last_mo_block(keep))["mo_coeffs"]
        self.assertEqual(len(mos), 108 + keep)
        for key, mo in mos.items():
            self.assertEqual(len(mo["coeffs"]), 114, key)
            self.assertTrue(all(c["orb"][0].isdigit() for c in mo["coeffs"]), key)

    def test_one_column_block_skips_mulliken_charges(self):
        self._check(1)

    def test_two_column_block_skips_reduced_orbital_charges(self):
        self._check(2)


class TestOrca5CdSpectrum(unittest.TestCase):
    """ORCA 5 titles the length-gauge CD table plain "CD SPECTRUM"."""

    def test_length_gauge_rotatory_strengths_are_read(self):
        states = {
            s["state"]: s for s in _parse(_read("basic/benzene-opt-vex_5.out"))["tddft"]
        }
        self.assertAlmostEqual(states[3]["rot_len"], -0.00020)
        self.assertAlmostEqual(states[3]["rotatory_strength"], -0.00020)
        self.assertAlmostEqual(states[4]["rot_len"], 0.00005)
        self.assertAlmostEqual(states[3]["rot_vel"], -0.00008)


class TestNebFlag(unittest.TestCase):
    """Every ORCA header credits "NEB" authors; that is not an NEB job."""

    def test_optimisation_is_not_flagged_as_neb(self):
        self.assertFalse(_parse(_read("basic/acetone-opt.out")).get("is_neb"))

    def test_neb_keyword_in_input_echo_flags_neb(self):
        self.assertTrue(_parse("|  1> ! B3LYP def2-SVP NEB-TS\n").get("is_neb"))


_SPIN_SECTION = """
 *******         {spin} spin orbitals         *******

 NATURAL POPULATIONS:  Natural atomic orbital occupancies

  NAO Atom No lang   Type(AO)    Occupancy      Energy
 -------------------------------------------------------
   1    O  1  s      Cor( 1s)     0.99998     -18.75648

 Summary of Natural Population Analysis:

                                     Natural Population
             Natural    ---------------------------------------------
  Atom No    Charge        Core      Valence    Rydberg      Total
 --------------------------------------------------------------------
    O  1   -0.11111      0.99998     3.43445    0.00798     4.44241
    H  2    0.05555      0.00000     0.27567    0.00313     0.27879
    H  3    0.05556      0.00000     0.27567    0.00313     0.27879
 ====================================================================
"""


class TestOpenShellNboCharges(unittest.TestCase):
    """NBO charges come from the spin-summed table, not the beta one."""

    def test_charges_match_the_spin_summed_population_table(self):
        text = _read("basic/nbo-test.out")
        cut = text.index("    Atom No         Natural Electron Configuration")
        text = (
            text[:cut]
            + _SPIN_SECTION.format(spin="Alpha")
            + _SPIN_SECTION.format(spin="Beta ")
            + text[cut:]
        )
        data = _parse(text)
        charges = [a["charge"] for a in data["charges"]["NBO"]]
        self.assertEqual(charges, [-0.88482, 0.44241, 0.44241])
        self.assertEqual(charges, [r["charge"] for r in data["nbo_population"]])


_WATER_WITH_GHOST = """
                         Program Version 6.1.1  -  RELEASE   -

---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O      0.000000    0.000000    0.117300
  H      0.000000    0.757200   -0.469200
  H      0.000000   -0.757200   -0.469200
  H      0.000000    0.000000    1.117300

----------------------------
CARTESIAN COORDINATES (A.U.)
----------------------------
  NO LB      ZA    FRAG     MASS         X           Y           Z
   0 O     8.0000    0    15.999    0.000000    0.000000    0.221664
   1 H     1.0000    0     1.008    0.000000    1.430918   -0.886656
   2 H     1.0000    0     1.008    0.000000   -1.430918   -0.886656
   3 H     0.0000    0     0.000    0.000000    0.000000    2.111390

FINAL SINGLE POINT ENERGY       -76.000000000000
"""


class TestXyzExportSkipsGhosts(unittest.TestCase):
    """``xyz`` used to write a NICS ghost point as a real hydrogen."""

    def test_final_structure_has_only_real_atoms(self):
        import gui_harness

        cli = gui_harness.load_isolated("cli")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "water-nics.out")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(_WATER_WITH_GHOST)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli.main(["xyz", path])
        self.assertEqual(code, 0)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "3")
        self.assertEqual([line.split()[0] for line in lines[2:]], ["O", "H", "H"])

    def test_every_step_has_only_real_atoms(self):
        """``xyz --all`` writes each optimisation step without the ghosts too."""
        import gui_harness

        cli = gui_harness.load_isolated("cli")
        atoms = ["O", "H", "H", "H"]
        coords = [[0.0, 0.0, 0.0], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47], [0, 0, 1.1]]
        data = {
            "atoms": atoms,
            "coords": coords,
            "atom_ghost": [False, False, False, True],
            "scan_steps": [
                {"type": "opt_cycle", "step": n, "atoms": atoms, "coords": coords}
                for n in (1, 2)
            ],
        }
        out = io.StringIO()
        with (
            patch.object(cli, "_load", return_value=(data, 0)),
            contextlib.redirect_stdout(out),
        ):
            code = cli.main(["xyz", "--all", "water-nics.out"])
        self.assertEqual(code, 0)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2 * (2 + 3))
        for frame in (lines[:5], lines[5:]):
            self.assertEqual(frame[0], "3")
            self.assertEqual([line.split()[0] for line in frame[2:]], ["O", "H", "H"])


class TestFinalEnergyWithANote(unittest.TestCase):
    """ORCA adds a note after the energy when the SCF did not fully converge."""

    def test_the_note_does_not_hide_the_energy(self):
        text = _read("basic/acetone-opt.out")
        plain = _parse(text)
        i = text.rindex("FINAL SINGLE POINT ENERGY")
        end = text.index("\n", i)
        noted = _parse(text[:end] + " (SCF not fully converged!)" + text[end:])
        self.assertEqual(noted["scf_energy"], plain["scf_energy"])
        self.assertEqual(
            [s["energy"] for s in noted["scan_steps"]],
            [s["energy"] for s in plain["scan_steps"]],
        )


class TestNebTs(unittest.TestCase):
    TABLE = """
---------------------------------------------------------------
                         PATH SUMMARY FOR NEB-TS
---------------------------------------------------------------
All forces in Eh/Bohr. Global forces for TS.

Image     E(Eh)   dE(kcal/mol)  max(|Fp|)  RMS(Fp)
  0    -344.08225     0.00       0.00020   0.00010
  1    -344.07675     3.45       0.00150   0.00050
  6    -343.99728    53.32       0.00080   0.00030 <= CI
 TS    -343.99864    52.47       0.00010   0.00002 <= TS
  7    -344.02000    39.07       0.00090   0.00040

"""

    def test_the_summary_without_distances_is_read(self):
        steps = _parse(self.TABLE)["scan_steps"]
        self.assertEqual(
            [s["energy"] for s in steps],
            [-344.08225, -344.07675, -343.99728, -343.99864, -344.02],
        )
        self.assertEqual({s["dist"] for s in steps}, {None})
        ids = [s["scan_step_id"] for s in steps]
        self.assertEqual(ids, sorted(ids))

    def test_the_keyword_is_recognised(self):
        self.assertTrue(_parse("|  1> ! B3LYP NEB-TS Freq\n").get("is_neb_ts"))
        self.assertFalse(_parse("|  1> ! B3LYP NEB-CI\n").get("is_neb_ts"))

    def test_a_job_name_with_ts_or_ci_keeps_its_frames(self):
        parser = OrcaParser()
        for name in ("ts-hcn_MEP", "ci-hcn_MEP"):
            frame = f"1\nCoordinates from ORCA-job {name} E -1.5\nH 0 0 0\n"
            with self.subTest(name):
                self.assertEqual(len(parser.parse_xyz_content(frame * 3)), 3)


class TestQuasiRestrictedOrbitals(unittest.TestCase):
    def test_their_table_does_not_replace_the_orbitals(self):
        title = "Orbital Energies of Quasi-Restricted MO's"
        for name in ("uno_orca6.out", "uno_orca7.out", "bs_tddft_orca6.out"):
            with self.subTest(name):
                text = _read(f"job_outputs/{name}")
                self.assertIn(title, text)
                orbitals = _parse(text)["orbital_energies"]
                self.assertEqual({o["spin"] for o in orbitals}, {"alpha", "beta"})
                self.assertEqual(
                    orbitals, _parse(text.replace(title, "-"))["orbital_energies"]
                )


class OpenShellNboTables(unittest.TestCase):
    """A UKS CH3 radical: NBO prints a total, an alpha and a beta analysis."""

    @classmethod
    def setUpClass(cls):
        cls.data = _parse(_read("basic/methyl_nbo_open.out"))

    def test_the_population_table_is_the_total_not_one_spin(self):
        carbon = self.data["nbo_population"][0]
        self.assertEqual((carbon["charge"], carbon["total"]), (-0.48671, 6.48671))
        self.assertEqual(
            carbon["charge"], round(self.data["charges"]["NBO"][0]["charge"], 5)
        )
        total = sum(row["charge"] for row in self.data["nbo_population"])
        self.assertAlmostEqual(total, 0.0, places=4)

    def test_both_spin_sets_of_orbitals_are_listed(self):
        orbitals = self.data["nbo_orbitals"]
        self.assertEqual(len(orbitals), 58)
        lone = [o for o in orbitals if o["type"] == "LP"]
        self.assertEqual(
            [(o["spin"], o["energy"]) for o in lone], [("alpha", -0.22738)]
        )
        bond = next(o for o in orbitals if o["spin"] == "beta" and o["type"] == "BD")
        self.assertEqual((bond["occupancy"], bond["energy"]), (0.99973, -0.48218))

    def test_hybrids_come_from_the_orbitals_own_spin_set(self):
        shares = {
            o["spin"]: o["hybrids"][0]["s_pct"]
            for o in self.data["nbo_orbitals"]
            if o["type"] == "BD" and o["atom_indices"] == [0, 1]
        }
        self.assertEqual(shares, {"alpha": 33.33, "beta": 33.29})

    def test_interactions_of_the_alpha_set_are_kept(self):
        rows = self.data["nbo_perturbation"]
        self.assertEqual([r["e2_kcal"] for r in rows], [0.33, 0.33, 0.33])
        self.assertEqual({r["spin"] for r in rows}, {"alpha"})
        self.assertEqual([b["spin"] for b in self.data["nbo_bending"]], ["alpha"])

    def test_each_spin_set_has_its_totals(self):
        alpha, beta = self.data["nbo_totals"], self.data["nbo_totals_beta"]
        self.assertEqual((alpha["spin"], alpha["lewis"]), ("alpha", 4.99762))
        self.assertEqual((beta["spin"], beta["lewis"]), ("beta", 3.99915))

    def test_a_last_run_cut_before_its_spin_sets_keeps_the_run_before(self):
        text = _read("basic/methyl_nbo_open.out")
        start = text.index("N A T U R A L   A T O M I C")
        cut = text[start : text.index("Alpha spin orbitals")].rsplit("\n", 2)[0]
        data = _parse(text + cut)
        spins = [o.get("spin") for o in data["nbo_orbitals"]]
        self.assertEqual((spins.count("alpha"), spins.count("beta")), (29, 29))
        self.assertEqual(data["nbo_totals"]["spin"], "alpha")
        self.assertEqual(data["nbo_totals_beta"]["lewis"], 3.99915)

    def test_the_last_of_several_runs_is_used_for_both_spin_sets(self):
        text = _read("basic/methyl_nbo_open.out")
        start = text.index("N A T U R A L   A T O M I C")
        run = text[start : text.index("NBO analysis completed")]
        older = run.replace("0.99997", "0.90000").replace("-0.48671", "-0.40000")
        data = _parse(text[:start] + older + text[start:])
        cores = [o["occupancy"] for o in data["nbo_orbitals"] if o["type"] == "CR"]
        self.assertEqual(cores, [0.99997, 0.99997])
        self.assertEqual(data["nbo_population"][0]["charge"], -0.48671)

    def test_the_spin_density_is_not_an_orbital_energy(self):
        nao = self.data["nbo_nao"][1]
        self.assertEqual(
            (nao["ao"], nao["occupancy"], nao["energy"]), ("2s", 1.20162, None)
        )

    def test_a_closed_shell_run_has_no_spin_sets(self):
        data = _parse(_read("basic/nbo-test.out"))
        self.assertTrue(data["nbo_orbitals"])
        self.assertFalse(any("spin" in o for o in data["nbo_orbitals"]))
        self.assertIsNone(data["nbo_totals_beta"])


class CasscfRun(unittest.TestCase):
    def setUp(self):
        self.text = _read("basic/h2co_casscf.out")

    def test_the_multiplicity_is_not_the_property_blocks_minus_one(self):
        self.assertIn("Multiplicity       :  -1", self.text)
        self.assertEqual(_parse(self.text)["mult"], 1)

    def test_the_last_averaged_block_does_not_set_the_multiplicity(self):
        # ORCA lists the blocks from high to low, so the singlet comes last.
        text = _read("basic/h2co_nevpt2.out")
        self.assertEqual(_parse(text)["mult"], 1)
        scf = "Multiplicity           Mult            ....    "
        self.assertEqual(_parse(text.replace(scf + "1", scf + "3"))["mult"], 3)

    def test_a_nevpt2_run_shows_the_nevpt2_energies(self):
        data = _parse(_read("basic/h2co_nevpt2.out"))
        # The mean over the four averaged states, as ORCA's final energy.
        self.assertEqual(data["scf_energy"], -113.956523665943)
        states = [(s["mult"], s["root"], s["energy_cm"]) for s in data["tddft"]]
        # The triplets have no line in the spectrum, only in the root table.
        self.assertEqual(states, [(3, 0, 31093.2), (1, 1, 34500.7), (3, 1, 51527.2)])
        self.assertAlmostEqual(data["tddft"][0]["energy_ev"], 3.8551, places=4)

    def test_a_casscf_run_lists_the_triplet(self):
        states = _parse(self.text)["tddft"]
        self.assertEqual(
            [(s["state"], s["mult"], s["energy_cm"]) for s in states],
            [(1, 3, 28688.6), (2, 1, 31806.5)],
        )

    def test_a_single_block_sets_the_multiplicity(self):
        text = _read("basic/h2co_casscf.out")
        text = text.replace(
            "multiplicity blocks       ...    2", "multiplicity blocks       ...    1"
        )
        text = text[: text.index("BLOCK  1 WEIGHT")]
        self.assertEqual(_parse(text)["mult"], 3)

    def test_a_converged_casscf_is_converged(self):
        self.assertTrue(_parse(self.text)["converged"])
        unfinished = self.text.replace("THE CAS-SCF GRADIENT HAS CONVERGED", "")
        self.assertFalse(_parse(unfinished)["converged"])


class RelaxedScanOverTwoCoordinates(unittest.TestCase):
    """H2O2 over the O-O bond and the dihedral, three values each."""

    def _points(self, data):
        return [s for s in data["scan_steps"] if s["type"] == "opt_final"]

    def test_each_point_has_both_coordinates(self):
        points = self._points(_parse(_read("basic/h2o2_scan2d.out")))
        self.assertEqual(
            [(p["scan_coord"], p["scan_coord2"]) for p in points],
            [(r, d) for r in (1.35, 1.45, 1.55) for d in (90.0, 110.0, 130.0)],
        )
        self.assertAlmostEqual(points[1]["energy"], -149.83625730, places=7)
        self.assertAlmostEqual(points[8]["energy"], -149.82012232, places=7)
        self.assertEqual(points[0]["scan_labels"], ("Bond (1-0)", "Dihedral (3-1-0-2)"))

    def test_a_scan_still_running_takes_them_from_the_step_boxes(self):
        text = _read("basic/h2o2_scan2d.out")
        text = text[: [m.start() for m in re.finditer("SURFACE SCAN STEP", text)][4]]
        points = self._points(_parse(text))
        self.assertEqual(
            [(p["scan_coord"], p["scan_coord2"]) for p in points],
            [(1.35, 90.0), (1.35, 110.0), (1.35, 130.0), (1.45, 90.0)],
        )

    def test_a_simultaneous_scan_changes_both_at_once(self):
        points = self._points(_parse(_read("basic/h2o2_simul_scan.out")))
        self.assertEqual(
            [(p["scan_coord"], p["scan_coord2"]) for p in points],
            [(1.35, 90.0), (1.45, 110.0), (1.55, 130.0)],
        )
        for point, energy in zip(points, (-149.83520721, -149.83388542, -149.82012232)):
            self.assertAlmostEqual(point["energy"], energy, places=8)

    def test_a_scan_over_one_coordinate_has_no_second(self):
        steps = _parse(_read("basic/ethane-scan.out"))["scan_steps"]
        self.assertTrue(any(s.get("scan_coord") is not None for s in steps))
        self.assertFalse(any("scan_coord2" in s for s in steps))


class RootsOfMultireferenceRuns(unittest.TestCase):
    """The root table lists every multiplicity, the spectrum the ground state's."""

    def _states(self, name):
        return _parse(_read(f"job_outputs/{name}"))["tddft"]

    def test_a_triplet_ground_state(self):
        states = self._states("o2_nevpt2_orca6.out")
        self.assertEqual(
            [(s["state"], s["mult"], s["root"], s["energy_cm"]) for s in states],
            [
                (1, 1, 0, 8157.8),
                (2, 1, 1, 8157.8),
                (3, 1, 2, 14620.8),
                (4, 3, 1, 50483.3),
            ],
        )

    def test_quasi_degenerate_nevpt2(self):
        states = self._states("casscf_qdnevpt2_orca6.out")
        self.assertEqual(
            [(s["mult"], s["root"], s["energy_cm"]) for s in states],
            [
                (3, 0, 30086.8),
                (1, 1, 33527.4),
                (3, 1, 51499.1),
                (3, 2, 69212.3),
                (1, 2, 72257.4),
            ],
        )
        self.assertEqual(states[-1]["osc"], 0.059170847)

    def test_the_spin_orbit_tables_are_not_mixed_in(self):
        for name in ("casscf_soc_orca6.out", "casscf_soc_orca7.out"):
            with self.subTest(name):
                states = self._states(name)
                self.assertEqual(len(states), 5)
                self.assertEqual(states[-1]["osc"], 0.058999904)
                triplets = [s["osc"] for s in states if s["mult"] == 3]
                self.assertEqual(triplets, [0.0] * 3)


class RelaxedScanOverThreeCoordinates(unittest.TestCase):
    """H2O2 over a bond, a dihedral and an angle, two values each."""

    WANT = tuple(
        (r, d, a) for r in (1.4, 1.5) for d in (100.0, 120.0) for a in (98.0, 104.0)
    )

    def _points(self, text):
        points = [s for s in _parse(text)["scan_steps"] if s["type"] == "opt_final"]
        keys = ("scan_coord", "scan_coord2", "scan_coord3")
        return points, [tuple(p[k] for k in keys) for p in points]

    def test_each_point_has_all_coordinates(self):
        points, found = self._points(_read("job_outputs/scan3d_orca6.out"))
        self.assertEqual(found, list(self.WANT))
        self.assertEqual(
            points[0]["scan_labels"],
            ("Bond (1-0)", "Dihedral (3-1-0-2)", "Angle (1-0-2)"),
        )
        self.assertAlmostEqual(points[3]["energy"], -149.83731548, places=7)

    def test_a_scan_still_running_has_them_too(self):
        text = _read("job_outputs/scan3d_orca6.out")
        text = text[: [m.start() for m in re.finditer("SURFACE SCAN STEP", text)][5]]
        self.assertEqual(self._points(text)[1], list(self.WANT[:5]))


class RealNebTsPath(unittest.TestCase):
    def test_the_last_path_holds_the_transition_state(self):
        data = _parse(_read("basic/hcn_neb_ts_orca7.out"))
        path = [s for s in data["scan_steps"] if s["type"] == "neb_image"]
        self.assertEqual([s["dist"] for s in path[:3]], [0.0, 0.372, 0.587])
        last = [(s["id"], s["energy"]) for s in path[8:]]
        self.assertEqual(len(last), 9)
        self.assertEqual(last[3:5], [(3, -93.22428), (3.5, -93.22428)])
        self.assertAlmostEqual(data["scf_energy"], -93.224277, places=5)


class XtbEnergies(unittest.TestCase):
    def test_the_xtb_summary_box_is_not_taken_for_an_scf_total(self):
        text = (
            "GEOMETRY OPTIMIZATION CYCLE   1\n"
            "---------------------------------\n"
            "CARTESIAN COORDINATES (ANGSTROEM)\n"
            "---------------------------------\n"
            "  H      0.000000    0.000000    0.000000\n"
            "  H      0.000000    0.000000    0.740000\n\n"
            "         :: total energy              -0.981983694971 Eh    ::\n"
            "FINAL SINGLE POINT ENERGY        -0.981983690000\n"
        )
        with (
            self.assertNoLogs()
            if hasattr(self, "assertNoLogs")
            else (contextlib.nullcontext())
        ):
            steps = _parse(text)["scan_steps"]
        self.assertEqual(steps[0]["energy"], -0.98198369)


if __name__ == "__main__":
    unittest.main()
