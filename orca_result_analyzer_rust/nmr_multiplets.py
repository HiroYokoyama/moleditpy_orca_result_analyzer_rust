"""Line positions and intensities of first- and second-order NMR multiplets (no Qt)."""

import itertools
import math

import numpy as np

# Spin states of a system that is solved as a whole
MAX_STATES = 2**12
# A larger one is solved around each of its peaks, with this many states: up to
# about 10 % of the largest height off when the peaks are crowded.
PART_STATES = 2**10
# Distance in Hz put between nuclei of different elements, which do not mix
_FAR = 1e7
# Below this ratio of J to the distance of the peaks a coupling is first order.
_WEAK = 1e-5
_NEGLIGIBLE = 1e-9
# Lines x grid points up to which the line shapes are summed one by one
_DIRECT_SUM = 2_000_000
_MAX_FINE_POINTS = 2**23


def _join(lines, heights, tolerance):
    """Join the lines that are within *tolerance*, at their mean position."""
    index = np.round(lines / tolerance)
    index -= index.min()
    if index.max() > 4 * len(lines) + 10_000:  # sparse: number the positions
        index = np.unique(index, return_inverse=True)[1].ravel()
    index = index.astype(int)
    # The weights are positive where there is a line, also if the heights cancel.
    size = np.abs(heights) + 1e-300
    total = np.bincount(index, size)
    used = np.flatnonzero(total)
    return (
        np.bincount(index, size * lines)[used] / total[used],
        np.bincount(index, heights)[used],
    )


def split(lines, heights, couplings, tolerance):
    """Split every line by *couplings*, [(J, n_nuclei), ...] of spin-1/2 partners."""
    for j, count in couplings:
        for _ in range(count):
            lines, heights = _join(
                np.concatenate([lines - j / 2, lines + j / 2]),
                np.concatenate([heights, heights]) / 2,
                tolerance,
            )
    return lines, heights


def first_order_multiplet(signal, couplings, tolerance=1e-6):
    """Lines of a first-order multiplet, as arrays of positions (Hz) and intensities.

    signal is (centre_hz, intensity), couplings [(J, n_nuclei), ...]. Joining the
    lines within *tolerance* keeps their number from doubling with every coupling.
    """
    centre, intensity = signal
    lines, heights = split(np.zeros(1), np.ones(1), couplings, tolerance)
    return centre + lines, intensity * heights


def lorentzians(lines, heights, x_grid, width, cancelled=None):
    """Sum of Lorentzians of unit area on an even grid; None if cancelled.

    Many lines are first put on a finer grid, by cubic interpolation, and then
    convolved with the line shape: the time hardly depends on their number.
    """
    cancelled = cancelled or (lambda: False)
    half = width / 2
    y = np.zeros_like(x_grid)
    step = x_grid[1] - x_grid[0]
    for points in (20, 8):  # per line width; 8 for very wide ranges
        refine = max(1, math.ceil(step / (width / points)))
        fine = step / refine
        before = max(0, math.ceil((x_grid[0] - lines.min()) / fine)) + 2
        after = max(0, math.ceil((lines.max() - x_grid[-1]) / fine)) + 3
        size = before + (len(x_grid) - 1) * refine + 1 + after
        if size <= _MAX_FINE_POINTS:
            break
    if len(lines) * len(x_grid) <= _DIRECT_SUM or size > _MAX_FINE_POINTS:
        chunk = max(1, _DIRECT_SUM // len(x_grid))
        for i in range(0, len(lines), chunk):
            if cancelled():
                return None
            offset = x_grid - lines[i : i + chunk, None]
            y += heights[i : i + chunk] @ (half / math.pi / (half**2 + offset**2))
        return y

    at = (lines - x_grid[0]) / fine + before
    left = np.floor(at).astype(int)
    t = at - left
    sticks = np.zeros(size)
    for shift, part in (
        (-1, -t * (t - 1) * (t - 2) / 6),
        (0, (t + 1) * (t - 1) * (t - 2) / 2),
        (1, -(t + 1) * t * (t - 2) / 2),
        (2, (t + 1) * t * (t - 1) / 6),
    ):
        sticks += np.bincount(left + shift, heights * part, size)
    if cancelled():
        return None
    length = 2 ** math.ceil(math.log2(2 * size))
    distance = np.arange(length)
    distance = np.minimum(distance, length - distance) * fine
    shape = half / math.pi / (half**2 + distance**2)
    total = np.fft.irfft(np.fft.rfft(sticks, length) * np.fft.rfft(shape), length)
    if cancelled():
        return None
    return total[before : before + (len(x_grid) - 1) * refine + 1 : refine]


def second_order_multiplets(peaks, links, tolerance, cancelled=None, report=None):
    """Lines of the peaks from the spin Hamiltonian; None if cancelled.

    peaks is [(centre_hz, intensity, n_nuclei, element), ...] and links {(a, b): J}
    between them, with the sign of J. The nuclei of one peak are magnetically
    equivalent. Peaks of intensity 0 (19F beside 1H, for example) only act on the
    others and are not in the result. *cancelled* is polled, *report* gets
    (done, total).

    The intensity of a line is divided among the peaks by the part each has in
    the transition, so a part can be negative; the sum over the peaks is the
    spectrum.
    """
    j_of = [{} for _ in peaks]
    for (a, b), j in links.items():
        j_of[a][b] = j_of[b][a] = j
    sizes = [n for _, _, n, _ in peaks]
    elements = list(dict.fromkeys(element for *_, element in peaks))
    systems = {}
    for target in (k for k, peak in enumerate(peaks) if peak[1]):
        if cancelled is not None and cancelled():
            return None
        systems.setdefault(_system_around(target, peaks, j_of), []).append(target)

    result = [None] * len(peaks)
    for done, (system, targets) in enumerate(systems.items()):
        if report is not None:
            report(done, len(systems))
        origin = peaks[targets[0]][0]
        solved = _solve(
            [peaks[k][0] - origin + _FAR * elements.index(peaks[k][3]) for k in system],
            [sizes[k] for k in system],
            {
                (a, b): j_of[k][m]
                for a, k in enumerate(system)
                for b, m in enumerate(system)
                if a < b and m in j_of[k]
            },
            [system.index(k) for k in targets],
            tolerance,
            cancelled or (lambda: False),
        )
        if solved is None:
            return None
        for k, (lines, heights) in zip(targets, solved):
            _, intensity, size, element = peaks[k]
            weak = [(j, sizes[m]) for m, j in j_of[k].items() if m not in system]
            lines, heights = split(lines, heights, weak, tolerance)
            place = origin - _FAR * elements.index(element)
            result[k] = (place + lines, heights * intensity / size)
    return [lines for lines in result if lines is not None]


def _system_around(target, peaks, j_of):
    """The peaks to solve together with *target*, as a sorted tuple.

    All that are coupled to it, directly or not, if they fit; otherwise those
    that change its lines most, by J over the distance along the best path. The
    spin of another element shifts a peak by its J: that counts against the
    distance to the peaks this one mixes with.
    """

    def distance(k, other):
        if peaks[k][3] == peaks[other][3]:
            return abs(peaks[k][0] - peaks[other][0])
        return min(
            (
                abs(peaks[k][0] - peaks[m][0])
                for m in j_of[k]
                if peaks[k][3] == peaks[m][3]
            ),
            default=math.inf,
        )

    coupled, queue = {target}, [target]
    while queue:
        for other in j_of[queue.pop()]:
            if other not in coupled:
                coupled.add(other)
                queue.append(other)
    if math.prod(peaks[k][2] + 1 for k in coupled) <= MAX_STATES:
        return tuple(sorted(coupled))

    system, states = [], 1
    mixings = {target: 1.0}  # of the peaks next to the system, along the best path
    while mixings:
        new = max(mixings, key=mixings.get)
        mixing = mixings.pop(new)
        if mixing <= _WEAK or states * 2 > PART_STATES:
            break
        if system and states * (peaks[new][2] + 1) > PART_STATES:
            coupled.discard(new)
            continue
        states *= peaks[new][2] + 1
        system.append(new)
        coupled.discard(new)
        for other, j in j_of[new].items():
            if other in coupled:  # neither taken nor too large
                value = mixing * abs(j) / math.hypot(j, distance(new, other))
                mixings[other] = max(value, mixings.get(other, 0.0))
    return tuple(sorted(system))


def _total_spins(size):
    """[(F, how often)] of *size* equivalent spins 1/2 coupled to a total spin F."""
    return [
        (size / 2 - k, math.comb(size, k) - (math.comb(size, k - 1) if k else 0))
        for k in range(size // 2 + 1)
    ]


def _solve(shifts, sizes, links, targets, tolerance, cancelled):
    """Lines of each target in one spin system, scaled to a sum of its size."""
    parts = [([], []) for _ in targets]
    scale = 0.5 ** (sum(sizes) - 1)
    for combination in itertools.product(*(_total_spins(n) for n in sizes)):
        spins = np.array([f for f, _ in combination])
        weight = scale * math.prod(count for _, count in combination)
        dims = (2 * spins + 1).astype(int)
        # k counts the quanta below m = F of each peak; H conserves their sum.
        k = np.indices(tuple(dims)).reshape(len(dims), -1)
        m = spins[:, None] - k
        strides = [int(np.prod(dims[a + 1 :])) for a in range(len(dims))]
        lowering = np.sqrt((spins * (spins + 1))[:, None] - m * (m - 1))
        energy = np.asarray(shifts) @ m
        flips = []
        for (a, b), j in links.items():
            energy = energy + j * m[a] * m[b]
            start = np.flatnonzero((k[a] < dims[a] - 1) & (k[b] > 0))
            end = start + strides[a] - strides[b]
            flips.append((start, end, j / 2 * lowering[a, start] * lowering[b, end]))

        level = k.sum(axis=0)
        place = np.empty(len(level), dtype=int)
        above = None
        for total in range(level.max() + 1):
            if cancelled():
                return None
            states = np.flatnonzero(level == total)
            place[states] = np.arange(len(states))
            block = np.diag(energy[states])
            for start, end, value in flips:
                inside = level[start] == total
                row, column = place[start[inside]], place[end[inside]]
                block[row, column] += value[inside]
                block[column, row] += value[inside]
            values, vectors = np.linalg.eigh(block)
            if above is not None:
                _transitions(
                    above,
                    (values, vectors),
                    (k, dims, strides, lowering, place),
                    targets,
                    weight,
                    tolerance,
                    parts,
                )
            above = (states, values, vectors)
    return [
        _join(np.concatenate(x), np.concatenate(y), tolerance)
        if x
        else (np.zeros(1), np.zeros(1))
        for x, y in parts
    ]


def _transitions(above, below, system, targets, weight, tolerance, parts):
    """Add the lines between two neighbouring levels to the part of each target."""
    states, upper, upper_vectors = above
    lower, lower_vectors = below
    k, dims, strides, lowering, place = system
    acting = []
    for a, stride in enumerate(strides):
        rows = np.flatnonzero(k[a, states] < dims[a] - 1)
        acting.append((rows, place[states[rows] + stride], lowering[a, states[rows]]))

    lowered = np.zeros((len(lower), len(upper)))
    for rows, ends, value in acting:
        # Each state is lowered to one other: no index repeats in *ends*.
        lowered[ends] += value[:, None] * upper_vectors[rows]
    whole = lower_vectors.T @ lowered
    lines = upper[None, :] - lower[:, None]
    for (all_lines, all_heights), a in zip(parts, targets):
        rows, ends, value = acting[a]
        own = (lower_vectors[ends].T * value) @ upper_vectors[rows]
        heights = weight * own * whole
        seen = np.abs(heights) > _NEGLIGIBLE
        if seen.any():
            x, y = _join(lines[seen], heights[seen], tolerance)
            all_lines.append(x)
            all_heights.append(y)
