"""Regression coverage for issue #9 using real ORCA 5/6 outputs."""

from pathlib import Path
import re
import pytest
from tests._parser_loader import load_standalone_parser

OrcaParser = load_standalone_parser().OrcaParser
SAMPLES = Path(__file__).parent / "sample_outputs" / "basic"


def output(name):
    return (SAMPLES / name).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "name", ["benzene-opt-ene.out", "benzene-opt-ene_5.out", "benzene-opt-eneQZ.out"]
)
def test_every_mo_has_all_basis_coefficients(name):
    parser = OrcaParser()
    parser.load_from_memory(output(name))
    size = sum(2 * shell["l"] + 1 for shell in parser.data["basis_set_shells"])
    assert size in (114, 522)
    assert len(parser.data["mo_coeffs"]) == size
    assert all(len(mo["coeffs"]) == size for mo in parser.data["mo_coeffs"].values())


@pytest.mark.parametrize(
    "first,last",
    [
        ("benzene-opt-ene.out", "benzene-opt-eneQZ.out"),
        ("o2-opt_orb.out", "benzene-opt-ene.out"),
        ("benzene-opt-ene.out", "o2-opt_orb.out"),
    ],
)
def test_final_job_matches_loading_it_alone(first, last):
    combined, final = OrcaParser(), OrcaParser()
    combined.load_from_memory(output(first) + "\n" + output(last))
    final.load_from_memory(output(last))
    assert combined.data == final.data


def test_latest_equal_sized_basis_parameters():
    parser = OrcaParser()
    parser.data.update(atoms=["H"], coords=[[0, 0, 0]])

    def basis(exponent):
        return f"BASIS SET IN INPUT FORMAT\n--------------------\nNewGTO H\nS 1\n1 {exponent} 1.0\nend;\n"

    parser.lines = (basis(1.0) + basis(2.0)).splitlines()
    parser.parse_basis_set()
    assert parser.data["basis_set_shells"][0]["exps"] == [2.0]


def test_final_basis_and_coefficients_have_matching_size():
    parser = OrcaParser()
    parser.load_from_memory(
        output("benzene-opt-ene.out") + "\n" + output("benzene-opt-eneQZ.out")
    )
    size = sum(2 * shell["l"] + 1 for shell in parser.data["basis_set_shells"])
    assert size == 522
    assert all(len(mo["coeffs"]) == size for mo in parser.data["mo_coeffs"].values())


def test_compound_job_does_not_inherit_previous_results():
    parser = OrcaParser()
    parser.load_from_memory(output("o2-opt_orb.out") + "\nJOB NUMBER 2\n")
    assert parser.data["atoms"] == []
    assert parser.data["mo_coeffs"] == {}
    assert not parser.data.get("spin_s2")
    assert parser.data["version"] == "6.1.1"


def test_repeated_load_resets_all_previous_results():
    parser = OrcaParser()
    parser.load_from_memory(output("acetone-opt.out"))
    assert len(parser.data["scan_steps"]) == 6
    parser.parse_trajectory()
    assert len(parser.data["scan_steps"]) == 6
    parser.load_from_memory("Program Version 6.1.1\n")
    fresh = OrcaParser()
    fresh.load_from_memory("Program Version 6.1.1\n")
    assert parser.data == fresh.data


def test_incomplete_cycle_keeps_geometry_without_inventing_energy():
    text = output("acetone-opt.out")
    start = text.index("GEOMETRY OPTIMIZATION CYCLE   2")
    stop = text.index("CARTESIAN COORDINATES (A.U.)", start)
    parser = OrcaParser()
    parser.load_from_memory(text[:stop])
    step = parser.data["scan_steps"][-1]
    assert step["step"] == 2
    assert len(step["atoms"]) == 10
    assert len(step["coords"]) == 10
    assert step["energy"] is None
    assert parser.data["scan_steps"][0]["energy"] < -192


def parse(text):
    parser = OrcaParser()
    parser.load_from_memory(text)
    return parser.data


# Wording and line break from the ORCA manual (Geometry Optimizations).
MAX_CYCLES = (
    "\n   The optimization did not converge but reached the maximum number of\n"
    "   optimization cycles. Please check your results very carefully.\n"
)


def unconverged_optimization():
    text = output("acetone-opt.out")
    start = text.upper().index("***        THE OPTIMIZATION HAS CONVERGED")
    rest = text[start:].split("\n", 3)[3]
    return text[:start].replace("HURRAY", "") + MAX_CYCLES + rest.replace("HURRAY", "")


def test_optimization_out_of_cycles_is_not_converged():
    assert parse(output("acetone-opt.out"))["converged"] is True
    data = parse(unconverged_optimization())
    assert data["converged"] is False
    # The warning's own "optimization cycles" is not another cycle.
    cycles = [s["step"] for s in data["scan_steps"] if s["type"] == "opt_cycle"]
    assert cycles == [1, 2, 3, 4, 5]


def test_unfinished_optimization_is_not_converged():
    text = output("acetone-opt.out")
    data = parse(text[: text.index("GEOMETRY OPTIMIZATION CYCLE   3")])
    assert data["converged"] is False


@pytest.mark.parametrize(
    "lines,converged",
    [
        ("SCF CONVERGED AFTER  9 CYCLES", True),
        ("SCF CONVERGED AFTER  9 CYCLES\nSCF NOT CONVERGED AFTER 125 CYCLES", False),
        ("SCF NOT CONVERGED AFTER 125 CYCLES\nSCF CONVERGED AFTER  9 CYCLES", True),
        ("", False),
    ],
)
def test_the_last_scf_decides_convergence(lines, converged):
    assert parse(lines)["converged"] is converged


def test_touching_mo_energies_are_split():
    text = output("benzene-opt-ene.out")
    row = "                 -10.18834 -10.18820 -10.18819 -10.18781 -10.18780 -10.18769"
    assert row in text
    fused = "               -1176.18834-1176.18820 -10.18819 -10.18781 -10.18780 -10.18769"
    mos = parse(text.replace(row, fused))["mo_coeffs"]
    assert [mos[f"{i}_restricted"]["energy"] for i in range(3)] == [
        -1176.18834,
        -1176.18820,
        -10.18819,
    ]
    assert mos["0_restricted"]["occ"] == 2.0
    assert len(mos["0_restricted"]["coeffs"]) == 114


def test_combined_multipole_tables_do_not_replace_the_dipole_strengths():
    # Table layouts from the ORCA 6 manual (One Photon Spectroscopy).
    rule = "-" * 100 + "\n"
    head = (
        "     Transition      Energy     Energy  Wavelength fosc     x\n"
        "                      (eV)      (cm-1)    (nm)\n"
    )
    dipole = "  0-1A  ->  1-1A 2507.275000 20222500.5     0.5   0.000011416   0.00086   0.01200  -0.00864   0.02534\n"
    combined = "  0-1A  ->  1-1A 2507.275000 20222500.5     0.5     0.00009   0.49891   0.00010   0.00000049901234   0.00000   0.99980   0.00020\n"
    title = "ABSORPTION SPECTRUM COMBINED ELECTRIC DIPOLE + MAGNETIC DIPOLE + ELECTRIC QUADRUPOLE SPECTRUM"
    text = (
        "TD-DFT/TDA EXCITED STATES (SINGLETS)\n\n"
        "STATE  1:  E=  92.140000 au   2507.275 eV 20222500.5 cm**-1 <S**2> =   0.000000\n"
        "     0a ->   5a  :     0.990000 (c=  0.99498744)\n\n"
        + rule
        + "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS\n"
        + rule + head + rule + dipole + "\n"
    )
    for suffix in ("", " (Velocity)", " (Origin Independent, Velocity)"):
        text += rule + title + suffix + "\n" + rule + head + rule + combined + "\n"
    (state,) = parse(text)["tddft"]
    assert state["osc_len"] == state["osc"] == 0.000011416


def nbo_job():
    text = output("nbo-test.out")
    start = text.index("             N A T U R A L   A T O M I C")
    end = text.index("NBO analysis completed") + 60
    return text[:start], text[start:end], text[end:]


def test_every_nbo_table_comes_from_the_last_run():
    head, last, tail = nbo_job()
    first = re.sub(r"(?m)^(\s+O  1\s+)-\d\.\d+", r"\g<1>-0.11111", last)
    first = first.replace("9.98992", "8.88888").replace("2s( 1.75)", "2s( 1.11)")
    first = re.sub(r"(Cor\( ?1s\)\s+)\d\.\d+", r"\g<1>1.11111", first)
    assert first != last
    alone = parse(head + last + tail)
    both = parse(head + first + "\n" + last + tail)
    for key in (
        "nbo_population",
        "nbo_totals",
        "nbo_configurations",
        "nbo_nao",
        "nbo_orbitals",
    ):
        assert both[key] and both[key] == alone[key], key
    assert both["charges"]["NBO"] == alone["charges"]["NBO"]


def test_nbo_summary_is_found_after_a_long_nao_table():
    text = output("nbo-test.out")
    at = text.index("Summary of Natural Population Analysis")
    data = parse(text[:at] + "\n" * 5000 + text[at:])
    assert data["charges"]["NBO"] == parse(text)["charges"]["NBO"]
    assert data["charges"]["NBO"][0]["core"] == 1.99996


def test_the_phrase_vibrational_frequencies_elsewhere_does_not_hide_the_modes():
    text = output("benzene-opt_5.out")
    noisy = (
        "|  1> # vibrational frequencies of water\n"
        + text
        + "\n  J. Doe, Harmonic vibrational frequencies, 2020\n"
    )
    modes = parse(text)["frequencies"]
    assert modes and parse(noisy)["frequencies"] == modes
