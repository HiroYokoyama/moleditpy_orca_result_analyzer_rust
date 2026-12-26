"""
tests/test_parser_split.py
Asserts the parser.py -> mixin-module decomposition holds: every previously
public parse_* method still resolves on OrcaParser, each mixin owns exactly
its assigned methods, and no method name is duplicated across mixins.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
from _parser_loader import load_standalone_parser

_mod = load_standalone_parser("orca_parser_split_check")
OrcaParser = _mod.OrcaParser
ParseCancelled = _mod.ParseCancelled

_pstruct = sys.modules[f"{_mod.__package__}.parser_structure"]
_pelec = sys.modules[f"{_mod.__package__}.parser_electronic"]
_pprops = sys.modules[f"{_mod.__package__}.parser_properties"]
_pspec = sys.modules[f"{_mod.__package__}.parser_spectra"]

_EXPECTED = {
    "_StructureParsingMixin": (
        _pstruct._StructureParsingMixin,
        [
            "_parse_xyz_row",
            "parse_xyz_content",
            "parse_basic",
            "_read_nuclear_charges",
            "parse_termination_status",
            "parse_irc_path",
            "irc_trajectory_candidates",
            "attach_irc_trajectory",
            "parse_trajectory",
            "parse_scan",
            "parse_gradient",
            "parse_gradients",
            "parse_scan_results_table",
            "_scan_step_headers",
            "_set_scan_position",
        ],
    ),
    "_ElectronicParsingMixin": (
        _pelec._ElectronicParsingMixin,
        [
            "parse_mo_coeffs",
            "parse_orbital_energies",
            "parse_basis_set",
            "orca_component_signs",
            "parse_orca_signs",
            "parse_scf_trace",
        ],
    ),
    "_PropertyParsingMixin": (
        _pprops._PropertyParsingMixin,
        [
            "parse_dipole",
            "_read_dipole",
            "parse_spin_contamination",
            "parse_dispersion",
            "parse_energy_components",
            "parse_mayer_bond_orders",
            "_nbo_spin_ranges",
            "_last_with",
            "_nbo_totals_from",
            "_nbo_bending_rows",
            "_nbo_hybrid_rows",
            "parse_nbo_orbitals",
            "parse_nbo_perturbation",
            "parse_nbo_hybrids",
            "parse_nbo_totals",
            "parse_nbo_population",
            "parse_nbo_configurations",
            "parse_nbo_nao",
            "parse_nbo_bending",
            "parse_charges",
            "_read_charges",
        ],
    ),
    "_SpectraParsingMixin": (
        _pspec._SpectraParsingMixin,
        [
            "parse_nmr",
            "_multireference_roots",
            "parse_tddft",
            "_refer_to_spin_flip_ground_state",
            "parse_thermal",
            "_read_cartesian_coords",
            "_format_frequency_set_label",
            "_parse_frequency_block",
            "parse_frequencies",
            "_find_intensity_column",
            "_parse_dipole_derivative",
        ],
    ),
}


class TestEveryMethodStillResolves(unittest.TestCase):
    def test_all_prior_public_names_resolve_on_orca_parser(self):
        for _clsname, (_cls, names) in _EXPECTED.items():
            for name in names:
                with self.subTest(name=name):
                    self.assertTrue(
                        hasattr(OrcaParser, name),
                        f"OrcaParser lost attribute {name!r}",
                    )

    def test_kept_top_level_names_still_present(self):
        self.assertTrue(hasattr(_mod, "ParseCancelled"))
        self.assertTrue(hasattr(_mod, "OrcaParser"))
        self.assertTrue(issubclass(ParseCancelled, Exception))


class TestMixinsOwnExactlyTheirMethods(unittest.TestCase):
    def test_each_mixin_defines_exactly_its_methods(self):
        for clsname, (cls, names) in _EXPECTED.items():
            with self.subTest(cls=clsname):
                own_methods = {
                    k
                    for k, v in vars(cls).items()
                    if not k.startswith("__") and callable(getattr(cls, k))
                }
                self.assertEqual(own_methods, set(names))

    def test_no_method_defined_in_more_than_one_mixin(self):
        seen = {}
        for clsname, (_cls, names) in _EXPECTED.items():
            for name in names:
                self.assertNotIn(
                    name,
                    seen,
                    f"{name!r} defined in both {seen.get(name)!r} and {clsname!r}",
                )
                seen[name] = clsname


class TestMroOrder(unittest.TestCase):
    def test_orca_parser_inherits_in_the_documented_order(self):
        mro_names = [c.__name__ for c in OrcaParser.__mro__]
        expected_order = [
            "OrcaParser",
            "_StructureParsingMixin",
            "_ElectronicParsingMixin",
            "_PropertyParsingMixin",
            "_SpectraParsingMixin",
        ]
        for name in expected_order:
            self.assertIn(name, mro_names)
        indices = [mro_names.index(n) for n in expected_order]
        self.assertEqual(indices, sorted(indices))


if __name__ == "__main__":
    unittest.main()
