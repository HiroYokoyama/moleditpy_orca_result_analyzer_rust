"""Atoms with one chemical shift, from the bonds and the 3D structure (no Qt).

Two atoms are equivalent if some exchange of the atoms keeps every bond and the
arrangement at every centre and rigid bond, or inverts all centres together
(mirror images have the same shift). Single bonds rotate freely, so the hydrogens
of a methyl group are equivalent in any conformer, while those of a CH2 group
beside a stereocentre, or the two methyl groups of DMF, are not.
"""

import numpy as np

# Covalent radii (Angstrom) of the atoms that form rigid bonds
_RADII = {"B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "P": 1.07, "S": 1.05}
# Bond length over the sum of the radii below which a bond does not rotate:
# aromatic C-C 0.92, C-N of an aniline 0.94, biphenyl 0.97
_RIGID = 0.935
# The same for the C-N bond of an amide or thioamide, 0.92 to 0.95
_RIGID_AMIDE = 0.97
# Four neighbours of these form a tetrahedron, those of a metal also a square
_MAIN_GROUP = frozenset("B C N O Al Si P S Ga Ge As Se In Sn Sb Te".split())
# Three-coordinate atoms that keep their configuration
_PYRAMIDAL = frozenset({"P", "S", "As", "Se", "Sb", "Te"})
# Volume of the unit vectors to the neighbours; a regular tetrahedron has 3.1
_FLAT = 0.8
# Largest distance of the unit vectors of two arrangements that are the same
_SAME = 0.5
# Difference of the cosines of two angles that rules this out
_OTHER_ANGLE = 0.7
# Steps after which the search for one exchange, and for all of them, gives up:
# the atoms stay apart
_MAX_STEPS = 20_000
_MAX_STEPS_IN_ALL = 200_000


class _TooManySteps(Exception):
    pass


class _Structure:
    """Bonds and local geometry of one molecule."""

    def __init__(self, symbols, coords, bonds):
        self.symbols = list(symbols)
        self.coords = np.asarray(coords, dtype=float).reshape(-1, 3)
        self.neighbours = [[] for _ in self.symbols]
        for a, b in bonds:
            self.neighbours[a].append(b)
            self.neighbours[b].append(a)
        bridges = self._bridges()
        self.rigid = {frozenset((a, b)) for a, b in bonds if self._is_rigid(a, b)}
        # Bonds beyond which the arrangement does not depend on this side
        self.free = {
            edge
            for edge in (frozenset(bond) for bond in bonds)
            if edge in bridges and edge not in self.rigid
        }
        self.caged = {
            c
            for c, symbol in enumerate(self.symbols)
            if symbol == "N" and self._is_caged(c, bridges)
        }
        self.kinds = [self._kind(c) for c in range(len(self.symbols))]
        # Neighbours of a "shape" centre that turn with no other one
        self.lone = {
            c: {group[0] for group in self.ligands(c) if len(group) == 1}
            for c, kind in enumerate(self.kinds)
            if kind == "shape"
        }

    def _is_rigid(self, a, b):
        ends = (a, b) if self.symbols[a] == "C" else (b, a)
        radii = [_RADII.get(self.symbols[k]) for k in ends]
        if None in radii or any(len(self.neighbours[k]) > 3 for k in ends):
            return False
        if any(self.symbols[k] == "O" and len(self.neighbours[k]) > 1 for k in ends):
            return False  # short in acids, esters and boronates, but it rotates
        amide = [self.symbols[k] for k in ends] == ["C", "N"] and any(
            self.symbols[k] in ("O", "S") and len(self.neighbours[k]) == 1
            for k in self.neighbours[ends[0]]
        )
        if amide and sum(self.symbols[k] == "N" for k in self.neighbours[ends[0]]) > 1:
            return False  # a urea rotates fast at room temperature
        length = np.linalg.norm(self.coords[a] - self.coords[b])
        return length < (_RIGID_AMIDE if amide else _RIGID) * sum(radii)

    def _bridges(self):
        """Bonds that are in no ring."""
        found, order, low = set(), {}, {}
        for start in range(len(self.symbols)):
            if start in order:
                continue
            order[start] = low[start] = len(order)
            stack = [(start, None, iter(self.neighbours[start]))]
            while stack:
                atom, parent, rest = stack[-1]
                for other in rest:
                    if other == parent:
                        continue
                    if other in order:
                        low[atom] = min(low[atom], order[other])
                        continue
                    order[other] = low[other] = len(order)
                    stack.append((other, atom, iter(self.neighbours[other])))
                    break
                else:
                    stack.pop()
                    if parent is not None:
                        low[parent] = min(low[parent], low[atom])
                        if low[atom] > order[parent]:
                            found.add(frozenset((parent, atom)))
        return found

    def _is_caged(self, atom, bridges):
        """Whether *atom* joins three bridges of a cage, so that it cannot invert."""
        around = self.neighbours[atom]
        if len(around) != 3 or any(frozenset((atom, m)) in bridges for m in around):
            return False
        for middle in around:
            first, last = (m for m in around if m != middle)
            seen, queue = {atom, middle, first}, [first]
            while queue:
                for other in self.neighbours[queue.pop()]:
                    if other not in seen:
                        seen.add(other)
                        queue.append(other)
            if last not in seen:  # atom-middle is the bond of two fused rings
                return False
        return True

    def directions(self, centre, atoms):
        """Unit vectors from *centre* to *atoms*."""
        vectors = self.coords[list(atoms)] - self.coords[centre]
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1), 1e-9)[:, None]

    def volume(self, centre, atoms):
        """Signed volume of the neighbours: its sign is the handedness."""
        v = self.directions(centre, atoms)
        if len(v) == 3:
            return float(np.linalg.det(v)) * 3
        return float(np.linalg.det(v[1:] - v[0]))

    def _kind(self, centre):
        """How the arrangement at an atom is compared: "hand", "shape" or None."""
        around = self.neighbours[centre]
        if len(around) == 3 and (
            centre in self.caged or self.symbols[centre] in _PYRAMIDAL
        ):
            return "hand" if abs(self.volume(centre, around)) > _FLAT else None
        if len(around) == 4 and self.symbols[centre] in _MAIN_GROUP:
            if abs(self.volume(centre, around)) > _FLAT:
                return "hand"
        return "shape" if len(around) >= 4 else None

    def ligands(self, centre):
        """Neighbours of a centre, those bonded to each other (Cp) as one group."""
        rest, groups = set(self.neighbours[centre]), []
        while rest:
            group, queue = set(), [min(rest)]
            while queue:
                atom = queue.pop()
                if atom in rest:
                    rest.discard(atom)
                    group.add(atom)
                    queue.extend(self.neighbours[atom])
            groups.append(sorted(group))
        return groups

    def same_side(self, x, a, b, y):
        """Whether x and y are cis at the bond a-b; None if that is undefined."""
        axis = self.coords[b] - self.coords[a]
        axis = axis / np.linalg.norm(axis)
        sides = []
        for atom, end in ((x, a), (y, b)):
            v = self.coords[atom] - self.coords[end]
            v = v / np.linalg.norm(v)
            v = v - axis * (v @ axis)
            if np.linalg.norm(v) < 0.3:  # linear
                return None
            sides.append(v / np.linalg.norm(v))
        cosine = sides[0] @ sides[1]
        return None if abs(cosine) < 0.5 else bool(cosine > 0)


class _Exchanges:
    """Search for exchanges of the atoms."""

    def __init__(self, structure):
        self.s = structure
        self.steps = self.steps_in_all = 0
        self.known = {}
        colours = structure.symbols
        count = 0
        while True:
            names = {c: n for n, c in enumerate(dict.fromkeys(colours))}
            self.colours = [names[c] for c in colours]
            if len(names) == count:
                break
            count = len(names)
            colours = [
                (self.colours[k], tuple(sorted(self.colours[m] for m in around)))
                for k, around in enumerate(structure.neighbours)
            ]

    def exist(self, a, b):
        """Whether some exchange puts atom *a* in the place of *b*."""
        if self.colours[a] != self.colours[b]:
            return False
        self.steps = 0
        try:
            return any(self._block({a: b}, a, hand) for hand in (1, -1))
        except (_TooManySteps, RecursionError):
            self.known.clear()
            return False

    def _beyond(self, near, atom, near_image, image, hand):
        """Whether the part behind the free bond near-atom fits on that of its image."""
        if hand > 0 and (near, atom) == (near_image, image):
            return True  # nothing moves
        key = (near, atom, near_image, image, hand)
        if key not in self.known:
            self.known[key] = self._block({near: near_image, atom: image}, atom, hand)
        return self.known[key]

    def _block(self, images, start, hand):
        """Place the atoms that *start* reaches without crossing a free bond."""
        return self._centres(images, [start], set(), hand)

    def _centres(self, images, queue, done, hand):
        if not queue:
            return True
        # The centre with the fewest open neighbours first
        centre = min(
            queue, key=lambda c: sum(m not in images for m in self.s.neighbours[c])
        )
        done = done | {centre}
        for full in self._around(images, centre, hand):
            if not self._fits(full, centre, done, hand):
                continue
            more = [
                m
                for m in self.s.neighbours[centre]
                if m not in done
                and m not in queue
                and frozenset((centre, m)) not in self.s.free
            ]
            rest = [c for c in queue if c != centre] + more
            if self._centres(full, rest, done, hand):
                return True
        return False

    def _around(self, images, centre, hand):
        """Every way to place the open neighbours of *centre*."""
        self.steps += 1
        self.steps_in_all += 1
        if self.steps > _MAX_STEPS or self.steps_in_all > _MAX_STEPS_IN_ALL:
            raise _TooManySteps
        image = images[centre]
        around = self.s.neighbours[centre]
        if any(
            m in images and images[m] not in self.s.neighbours[image] for m in around
        ):
            return
        atom = next((m for m in around if m not in images), None)
        if atom is None:
            yield images
            return
        free = frozenset((centre, atom)) in self.s.free
        taken = set(images.values())
        for place in self.s.neighbours[image]:
            if place in taken or self.colours[place] != self.colours[atom]:
                continue
            if free != (frozenset((image, place)) in self.s.free):
                continue
            if any(
                (m in images) and (images[m] not in self.s.neighbours[place])
                for m in self.s.neighbours[atom]
            ):
                continue
            if not self._same_angles(images, centre, atom, place):
                continue
            if free and not self._beyond(centre, atom, image, place, hand):
                continue
            yield from self._around({**images, atom: place}, centre, hand)

    def _same_angles(self, images, centre, atom, place):
        """Whether a ligand can go there, by its angles to those that are placed."""
        lone = self.s.lone.get(centre, ())
        placed = [m for m in lone if m in images]
        if atom not in lone or not placed:
            return True
        before = self.s.directions(centre, [atom] + placed)
        after = self.s.directions(images[centre], [place] + [images[m] for m in placed])
        change = before[1:] @ before[0] - after[1:] @ after[0]
        return bool(np.abs(change).max() < _OTHER_ANGLE)

    def _fits(self, images, centre, done, hand):
        """Whether the arrangement at *centre* and at its rigid bonds is kept."""
        s, image = self.s, images[centre]
        around = s.neighbours[centre]
        if s.kinds[centre] != s.kinds[image]:
            return False
        if s.kinds[centre] == "hand":
            before = s.volume(centre, around)
            after = s.volume(image, [images[m] for m in around])
            if (before * after > 0) != (hand > 0):
                return False
        elif s.kinds[centre] == "shape" and not self._same_shape(images, centre, hand):
            return False
        for other in around:
            if other not in done or frozenset((centre, other)) not in s.rigid:
                continue
            for x in around:
                for y in s.neighbours[other]:
                    if x == other or y == centre or x == y:
                        continue
                    sides = (
                        s.same_side(x, centre, other, y),
                        s.same_side(images[x], image, images[other], images[y]),
                    )
                    if None not in sides and sides[0] != sides[1]:
                        return False
        return True

    def _same_shape(self, images, centre, hand):
        """Compare two centres by the best rotation (with a mirror if hand < 0)."""
        s, image = self.s, images[centre]
        groups = s.ligands(centre)
        before = np.array([s.directions(centre, g).mean(axis=0) for g in groups])
        after = np.array(
            [s.directions(image, [images[m] for m in g]).mean(axis=0) for g in groups]
        )
        before = before * hand
        u, _, vt = np.linalg.svd(before.T @ after)
        turn = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
        return bool(
            np.linalg.norm(before @ (u @ turn @ vt) - after, axis=1).max() < _SAME
        )


def equivalent_atoms(symbols, coords, bonds, atoms):
    """Groups of two or more of the *atoms* that have the same chemical shift."""
    structure = _Structure(symbols, coords, bonds)
    exchanges = _Exchanges(structure)
    groups = []
    for atom in sorted(set(atoms)):
        if not structure.neighbours[atom]:  # an ion, a ghost atom or a NICS point
            continue
        for group in groups:
            if exchanges.exist(group[0], atom):
                group.append(atom)
                break
        else:
            groups.append([atom])
    return [group for group in groups if len(group) > 1]
