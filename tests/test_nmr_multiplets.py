"""Second-order NMR multiplets and the drawing of their lines (no Qt)."""

import importlib.util
import os
import unittest

import numpy as np

_PATH = os.path.join(
    os.path.dirname(__file__), "..", "orca_result_analyzer_rust", "nmr_multiplets.py"
)
_SPEC = importlib.util.spec_from_file_location("nmr_multiplets_under_test", _PATH)
NM = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(NM)

# Four strongly coupled spins, and their lines from nmrsim 0.7.1 (qm_spinsystem).
_SHIFTS = [5000.0, 5012.5, 5021.0, 5060.0]
_J = {
    (0, 1): 8.1,
    (0, 2): -1.5,
    (0, 3): 0.4,
    (1, 2): -13.2,
    (1, 3): 3.3,
    (2, 3): 6.7,
}
_NMRSIM = """
4995.55854 0.064466 5010.97816 0.266168 5027.96997 0.010895 5055.19334 0.158487
5016.10911 0.157380 5026.36809 0.001811 5055.70884 0.154951 5000.68949 0.124569
5010.94847 0.187156 5017.93142 0.073614 5059.03457 0.130053 4983.69768 0.001834
4993.95666 0.011022 5000.93961 0.131259 5042.04276 0.003091 5061.14608 0.113687
4996.07404 0.072588 5014.81939 0.291054 5033.92271 0.044843 5016.31725 0.164286
5060.54838 0.117859 5072.36886 0.001634 5006.05827 0.087161 5050.28940 0.005053
5062.10988 0.101832 5070.53594 0.005944 4999.07532 0.095626 5043.30645 0.001382
5055.12693 0.011324 5063.55299 0.096793 5020.94865 0.207674 5032.76913 0.018618
5041.19519 0.001711 5002.20330 0.150531 5014.02378 0.104767 5022.44984 0.168987
4983.09998 0.001449 4994.92046 0.032369 5003.34652 0.125026 5065.51510 0.097082
5021.28397 0.233941 5009.46349 0.020537 5001.03743 0.148457
"""


def _peaks(shifts):
    return [(shift, 1.0, 1, "H") for shift in shifts]


def _all_lines(multiplets):
    return tuple(np.concatenate(part) for part in zip(*multiplets))


def _spectrum(lines, heights, x):
    return (np.asarray(heights) / (1 + 4 * (x[:, None] - np.asarray(lines)) ** 2)).sum(
        axis=1
    )


def _direct(shifts, couplings):
    """Lines from the matrices of the complete spin system, built with kron."""
    n = len(shifts)
    z, up = np.diag([0.5, -0.5]), np.array([[0.0, 1.0], [0.0, 0.0]])

    def spin(matrix, k):
        return np.kron(np.kron(np.eye(2**k), matrix), np.eye(2 ** (n - k - 1)))

    hamiltonian = sum(v * spin(z, k) for k, v in enumerate(shifts))
    for (a, b), j in couplings.items():
        flip = spin(up, a) @ spin(up, b).T
        hamiltonian = hamiltonian + j * (spin(z, a) @ spin(z, b) + (flip + flip.T) / 2)
    energies, states = np.linalg.eigh(hamiltonian)
    raising = states.T @ sum(spin(up, k) for k in range(n)) @ states
    heights = raising**2 / 2 ** (n - 1)
    seen = heights > 1e-12
    return (energies[:, None] - energies[None, :])[seen], heights[seen]


class TestSecondOrder(unittest.TestCase):
    x = np.linspace(4960.0, 5100.0, 3000)

    def _assert_same_spectrum(self, got, expected, tolerance):
        got, expected = (_spectrum(*lines, self.x) for lines in (got, expected))
        self.assertLess(np.abs(got - expected).max() / expected.max(), tolerance)

    def test_the_ab_quartet(self):
        shift, j = 10.0, 8.0
        lines, heights = _all_lines(
            NM.second_order_multiplets(_peaks([100.0, 110.0]), {(0, 1): j}, 1e-6)
        )
        root = np.hypot(shift, j)
        seen = np.unique(np.round(lines, 5))
        expected = 105 + np.array([-root - j, -root + j, root - j, root + j]) / 2
        np.testing.assert_allclose(seen, expected, atol=1e-5)
        inner = heights[np.isclose(lines, expected[1], atol=1e-4)].sum()
        outer = heights[np.isclose(lines, expected[0], atol=1e-4)].sum()
        self.assertAlmostEqual(outer, (1 - j / root) / 2)
        self.assertAlmostEqual(inner, (1 + j / root) / 2)

    def test_the_lines_of_nmrsim(self):
        reference = np.array(_NMRSIM.split(), dtype=float).reshape(-1, 2).T
        lines = _all_lines(NM.second_order_multiplets(_peaks(_SHIFTS), _J, 1e-6))
        # nmrsim leaves out the lines below 0.001.
        self._assert_same_spectrum(lines, reference, 2e-3)

    def test_a_live_nmrsim(self):
        try:
            from nmrsim.qm import qm_spinsystem
        except ImportError:
            self.skipTest("nmrsim is not installed")
        rng = np.random.default_rng(1)
        for n in (3, 5, 7):
            shifts = 5000 + np.sort(rng.uniform(0, 60, n))
            j = np.triu(rng.uniform(-14, 14, (n, n)), 1)
            links = {(a, b): j[a, b] for a in range(n) for b in range(a + 1, n)}
            expected = tuple(zip(*qm_spinsystem(shifts, j + j.T, cutoff=1e-9)))
            lines = _all_lines(NM.second_order_multiplets(_peaks(shifts), links, 1e-5))
            self._assert_same_spectrum(lines, expected, 1e-6)

    def test_the_complete_matrices(self):
        lines = _all_lines(NM.second_order_multiplets(_peaks(_SHIFTS), _J, 1e-6))
        self._assert_same_spectrum(lines, _direct(_SHIFTS, _J), 1e-6)

    def test_equivalent_nuclei_equal_their_single_spins(self):
        merged = NM.second_order_multiplets(
            [(5000.0, 3.0, 3, "H"), (5030.0, 2.0, 2, "H"), (5055.0, 1.0, 1, "H")],
            {(0, 1): 7.1, (0, 2): -1.0, (1, 2): 6.0},
            1e-6,
        )
        self.assertEqual([round(h.sum(), 6) for _, h in merged], [3.0, 2.0, 1.0])
        group = [0, 0, 0, 1, 1, 2]
        value = {(0, 1): 7.1, (0, 2): -1.0, (1, 2): 6.0}
        links = {
            (a, b): value[group[a], group[b]]
            for a in range(6)
            for b in range(a + 1, 6)
            if group[a] != group[b]
        }
        shifts = [[5000.0, 5030.0, 5055.0][g] for g in group]
        self._assert_same_spectrum(_all_lines(merged), _direct(shifts, links), 1e-6)

    def test_distant_peaks_are_first_order(self):
        peaks = [(5000.0, 2.0, 2, "H"), (90000.0, 3.0, 3, "H")]
        (lines, heights), _ = NM.second_order_multiplets(peaks, {(0, 1): 7.0}, 1e-3)
        first, sizes = NM.first_order_multiplet((5000.0, 2.0), [(7.0, 3)], 1e-3)
        self._assert_same_spectrum((lines, heights), (first, sizes), 2e-3)

    def _beside_fluorine(self, shifts, fluorines, links, tolerance=1e-6):
        """The 1H lines, and those of the complete matrices with 19F far away."""
        peaks = _peaks(shifts) + [(f, 0.0, 1, "F") for f in fluorines]
        got = NM.second_order_multiplets(peaks, links, 1e-6)
        self.assertEqual(len(got), len(shifts))
        far = [5000.0 + 1e7 + f for f in fluorines]
        lines, heights = _direct([*shifts, *far], links)
        near = lines < 5e4
        self._assert_same_spectrum(
            _all_lines(got), (lines[near], heights[near]), tolerance
        )

    def test_fluorine_mixes_strongly_coupled_protons(self):
        for j in (20.0, -20.0):
            self._beside_fluorine(
                [5000.0, 5010.0], [0.0], {(0, 1): 12.0, (0, 2): j, (1, 2): 5.0}, 1e-4
            )

    def test_coupled_equivalent_fluorines(self):
        cis, trans = 0.7, 33.9  # CH2=CF2
        links = {(0, 1): 4.8, (2, 3): 36.0}
        links.update({(0, 2): cis, (1, 3): cis, (0, 3): trans, (1, 2): trans})
        self._beside_fluorine([5000.0, 5000.0], [0.0, 0.0], links, 1e-4)

    def test_fluorine_is_kept_in_a_part_of_a_large_system(self):
        for name in ("MAX_STATES", "PART_STATES"):
            self.addCleanup(setattr, NM, name, getattr(NM, name))
        NM.MAX_STATES = NM.PART_STATES = 2**3
        peaks = _peaks([5000.0, 5010.0, 5900.0]) + [(0.0, 0.0, 1, "F")]
        j_of = [
            {1: 12.0, 2: 7.0, 3: 20.0},
            {0: 12.0, 3: 5.0},
            {0: 7.0},
            {0: 20.0, 1: 5.0},
        ]
        self.assertEqual(NM._system_around(0, peaks, j_of), (0, 1, 3))
        self.assertEqual(NM._system_around(1, peaks, j_of), (0, 1, 3))

    def test_a_system_solved_in_parts_stays_close_to_the_complete_one(self):
        rng = np.random.default_rng(3)
        shifts = 4980 + np.sort(rng.uniform(0, 100, 8))
        links = {(a, a + 1): float(rng.uniform(2, 9)) for a in range(7)}
        whole = _all_lines(NM.second_order_multiplets(_peaks(shifts), links, 1e-3))
        for name in ("MAX_STATES", "PART_STATES"):
            self.addCleanup(setattr, NM, name, getattr(NM, name))
        NM.MAX_STATES = NM.PART_STATES = 2**7
        parts = NM.second_order_multiplets(_peaks(shifts), links, 1e-3)
        self._assert_same_spectrum(_all_lines(parts), whole, 0.02)
        for _, heights in parts:
            self.assertAlmostEqual(heights.sum(), 1.0, places=4)

    def test_cancel_and_progress(self):
        seen = []
        peaks = _peaks([100.0, 105.0, 300.0])
        done = NM.second_order_multiplets(
            peaks, {(0, 1): 5.0}, 1e-3, report=lambda *step: seen.append(step)
        )
        self.assertEqual((len(done), seen), (3, [(0, 2), (1, 2)]))
        self.assertIsNone(
            NM.second_order_multiplets(peaks, {(0, 1): 5.0}, 1e-3, lambda: True)
        )


class TestLorentzians(unittest.TestCase):
    def test_many_lines_give_the_same_curve_as_the_plain_sum(self):
        rng = np.random.default_rng(0)
        x = np.linspace(0.0, 400.0, 8192)
        # Some of the lines are outside of the grid.
        lines, heights = rng.uniform(-50, 450, 3000), rng.uniform(-0.1, 1, 3000)
        fast = NM.lorentzians(lines, heights, x, 0.8)
        limit = NM._DIRECT_SUM
        self.addCleanup(setattr, NM, "_DIRECT_SUM", limit)
        NM._DIRECT_SUM = 10**9
        plain = NM.lorentzians(lines, heights, x, 0.8)
        self.assertLess(np.abs(fast - plain).max() / plain.max(), 1e-4)

    def test_cancel(self):
        x = np.linspace(0.0, 10.0, 100)
        self.assertIsNone(
            NM.lorentzians(np.array([5.0]), np.ones(1), x, 1.0, lambda: True)
        )


if __name__ == "__main__":
    unittest.main()
