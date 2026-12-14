"""Value-level Cartesian d-i checks through the Rust evaluator.

The shared suite only counts Cartesian components; a transposed monomial
(xz vs yz) would pass it. Each component is compared at an asymmetric
point against the analytic unit-normalized monomial N * x^l y^m z^n.
"""

import math
import unittest

import numpy as np

from tests.test_mo_engine import BasisSetEngine


def _norm_prefactor(alpha, l, m, n):
    fact = [1, 1, 2, 6, 24, 120, 720]
    fact2 = [1, 2, 24, 720, 40320, 3628800, 479001600]
    big_l = l + m + n
    num = (8 * alpha) ** big_l * fact[l] * fact[m] * fact[n]
    den = fact2[l] * fact2[m] * fact2[n]
    return (2 * alpha / math.pi) ** 0.75 * math.sqrt(num / den)


class TestCartesianValues(unittest.TestCase):
    def test_each_monomial_matches_analytic(self):
        alpha = 1.3
        point = np.array([[0.4, -0.7, 1.1]])
        for l_type in range(2, 7):
            shell = {
                "type": l_type,
                "center": np.zeros(3),
                "exps": np.array([alpha]),
                "coeffs": np.array([1.0]),
                "cartesian": True,
            }
            engine = BasisSetEngine([dict(shell)])
            defs = engine.cartesian_definitions[l_type]
            self.assertEqual(engine.n_basis, len(defs))
            r2 = float(np.sum(point**2))
            for i, comp in enumerate(defs):
                (weight, (l, m, n)), = comp
                coeffs = np.zeros(engine.n_basis)
                coeffs[i] = 1.0
                got = engine.evaluate_mo_on_grid(0, point, coeffs)[0]
                expected = (
                    weight
                    * _norm_prefactor(alpha, l, m, n)
                    * point[0, 0] ** l
                    * point[0, 1] ** m
                    * point[0, 2] ** n
                    * math.exp(-alpha * r2)
                )
                self.assertAlmostEqual(got, expected, places=12)


if __name__ == "__main__":
    unittest.main()
