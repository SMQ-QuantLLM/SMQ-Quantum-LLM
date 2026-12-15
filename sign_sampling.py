"""Compile affine vertex transitions with quadratic phases into measurement parities.

Work backwards from the physical output signs. Each independent predecessor
introduces a binary sign. Sum these signs algebraically once, before sampling.
"""

from __future__ import annotations

from itertools import combinations
from math import sqrt

import numpy as np


def _units(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _transition(op):
    """Recover the exact affine support and fourth roots relative to one entry."""
    x = op.numpy()
    width = len(x).bit_length() - 1
    # For a given output, predecessors must be a translate of one fixed
    # binary subspace. The translate is affine in the output signs.
    first = np.flatnonzero(x[0]).tolist()
    if len(first) not in (1, 2, 4):
        return None
    start = first[0]
    lifts = len(first).bit_length() - 1
    deltas = []
    for j in range(width):
        row = np.flatnonzero(x[1 << j])
        if not len(row):
            return None
        deltas.append(int(row[0]) ^ start)
    deltas.extend(first[1 << j] ^ start for j in range(lifts))
    if np.count_nonzero(x) != len(x) * len(first):
        return None
    base = complex(x[0, start])
    roots = {base * (1j ** j): j for j in range(4)}
    angles = []
    for point in range(1 << len(deltas)):
        col = start
        for j, delta in enumerate(deltas):
            if point & (1 << j):
                col ^= delta
        angle = roots.get(complex(x[point % len(x), col]))
        if angle is None:
            return None
        angles.append(angle)
    linear = [angles[1 << j] for j in range(len(deltas))]
    pairs = [(a, b) for a, b in combinations(range(len(deltas)), 2)
             if (angles[(1 << a) | (1 << b)] - linear[a] - linear[b]) % 4 == 2]
    for point, angle in enumerate(angles):
        check = sum(k for j, k in enumerate(linear) if point & (1 << j))
        check += 2 * sum(1 for a, b in pairs if point & (1 << a) and point & (1 << b))
        if check % 4 != angle:
            return None
    return base / abs(base), start, deltas, linear, pairs


class _Quadratic:
    """Exponent of i, with linear coefficients mod 4 and cross terms mod 2.

    A parity is a bit mask. Bit zero represents the constant one.
    """

    def __init__(self):
        self.edges = {}
        self.linear = {}
        self.phase = 1 + 0j

    def add(self, mask, k):
        k %= 4
        if not k:
            return
        if mask & 1:
            self.phase *= 1j ** k
            mask ^= 1
            k = -k
        for bit in _units(mask):
            self.linear[bit] = (self.linear.get(bit, 0) + k) % 4
            if k & 1:
                # XOR as an integer mod 4 needs only single and pair terms.
                self.edges[bit] = self.edges.get(bit, 0) ^ mask ^ bit

    def pair(self, a, b):
        # 2ab = a + b - (a XOR b), including complements.
        self.add(a, 1)
        self.add(b, 1)
        self.add(a ^ b, -1)

    def pop(self, bit):
        links = self.edges.pop(bit, 0)
        for other in _units(links):
            self.edges[other] ^= bit
        return self.linear.pop(bit, 0), links

    def substitute(self, bit, value):
        k, links = self.pop(bit)
        self.add(value, k)
        self.pair(value, links)


def _constrain(rows, mask):
    """Store a parity equation with the latest wire as its pivot."""
    while mask > 1:
        pivot = 1 << (mask.bit_length() - 1)
        mask ^= pivot
        if pivot not in rows:
            rows[pivot] = mask
            return
        mask ^= rows[pivot]
    if mask:
        raise ValueError("Zero norm for learned sign field")


def compile_signs(stream, n, budget, map_type):
    rules = [_transition(op) for op in stream.operators]
    if None in rules:
        return None
    wiring = stream.wiring
    paths = sum(len(rules[k][2]) - (1 if b < 0 else 2)
                for b, k in zip(wiring[1::3], wiring[2::3]))
    if (n + paths + 1) ** 2 // 8 + stream.nbytes > budget:
        return None
    signs = [2 << i for i in range(n)]
    q = _Quadratic()
    free = 0
    for idx in range(len(wiring) - 3, -1, -3):
        a, b, key = wiring[idx:idx + 3]
        wires = (a,) if b < 0 else (b, a)
        scalar, offset, deltas, linear, pairs = rules[key]
        q.phase *= scalar
        args = [signs[i] for i in wires]
        while len(args) < len(deltas):
            bit = 1 << (n + 1 + free.bit_count())
            free |= bit
            args.append(bit)
        for value, k in zip(args, linear):
            q.add(value, k)
        for i, j in pairs:
            q.pair(args[i], args[j])
        for j, wire in enumerate(wires):
            value = (offset >> j) & 1
            for mask, delta in zip(args, deltas):
                if delta & (1 << j):
                    value ^= mask
            signs[wire] = value

    # Initial wires must all be zero. Remove constrained internal signs.
    rows = {}
    for sign in signs:
        _constrain(rows, sign)
    for pivot in sorted(rows, reverse=True):
        if free & pivot:
            free ^= pivot
            q.substitute(pivot, rows.pop(pivot))

    while free:
        bit = free & -free
        free ^= bit
        k, links = q.pop(bit)
        # Sum 1 + i^k (-1)^links. Odd k rotates a phase. Even k
        # enforces a parity, possibly removing a second internal sign.
        if k & 1:
            q.phase *= (1 + 1j ** k) / sqrt(2)
            q.add(links, -k)
        elif links & free:
            pivot = (links & free) & -(links & free)
            free ^= pivot
            q.substitute(pivot, links ^ pivot ^ (k >> 1))
        else:
            _constrain(rows, links ^ (k >> 1))

    # One source for each free output, with fixed-zero auxiliaries for
    # constrained wires. This triangular map is invertible on all n signs.
    source = np.full((n, 2), 1 / sqrt(2), dtype=complex)
    geometry = map_type(n, source)
    for pivot, value in sorted(rows.items()):
        i = pivot.bit_length() - 2
        source[i] = (1, 0)
        if value & 1:
            geometry.axes[i] ^= geometry.sign
        for term in _units(value >> 1):
            geometry.axes[i] ^= geometry.axes[term.bit_length() - 1]

    geometry.phase = q.phase / abs(q.phase)
    for i, x in enumerate(geometry.axes):
        bit = 2 << i
        geometry._weight(x, 1j ** q.linear.get(bit, 0))
        for other in _units(q.edges.get(bit, 0) & (bit - 1)):
            y = geometry.axes[other.bit_length() - 2]
            geometry._weight(x, 1j)
            geometry._weight(y, 1j)
            geometry._weight(x ^ y, -1j)
    geometry.finish()
    return geometry
