"""Selected complex amplitudes from Triple's fitted Pauli rotations.

A shot pairs a ket with its conjugate. Here just the ket reaches a fixed
output. Solve its binary endpoint first and sum only the free directions,
including the complex phase of every selected rotation and Pauli product.
"""

from itertools import chain
from math import cos, log, pi, remainder, sin, sqrt

import numpy as np
import torch

from .tetrahedron import _bits
from .triple_interference import _indices, _schedule, _TooWide, _xor
from .triple_parity import _mul, _rotate, _signed_groups, _Unsupported, stream_workspace
from .vertex_field import _min_degree


class AmplitudesUnavailable(ValueError):
    """The requested coherent calculation cannot use the bounded plan."""


class UnsupportedFit(AmplitudesUnavailable):
    """Use the original learned operators when a Pauli fit is unavailable."""


class _FramePhase:
    """Quadratic exponent of i on the active wires, bit zero is constant.

    The two bit planes hold all linear coefficients mod 4. Each row of
    the symmetric adjacency matrix records the quadratic terms mod 2.
    """

    def __init__(self, n):
        self.phase = 1.
        self.low = self.high = 0
        self.edges = [0] * (n + 1)

    def add(self, mask, k):
        if mask & 1:
            self.phase *= 1j ** (k % 4)
            mask ^= 1
            k = -k
        if k & 2:
            self.high ^= mask
        if k & 1:
            self.high ^= self.low & mask
            self.low ^= mask
            for j in _bits(mask):
                self.edges[j] ^= mask ^ (1 << j)

    def pair(self, a, b):
        if a & 1:
            self.add(b, 2)
            a ^= 1
        if b & 1:
            self.add(a, 2)
            b ^= 1
        self.high ^= a & b
        for j in _bits(a):
            self.edges[j] ^= b
        for j in _bits(b):
            self.edges[j] ^= a

    def pop(self, bit):
        k = int(bool(self.low & bit)) + 2 * bool(self.high & bit)
        self.low &= ~bit
        self.high &= ~bit
        i = bit.bit_length() - 1
        links, self.edges[i] = self.edges[i], 0
        for j in _bits(links):
            self.edges[j] ^= bit
        return k, links

    def substitute(self, bit, value):
        k, links = self.pop(bit)
        self.add(value, k)
        self.pair(value, links)


def _anchor(n, gates):
    """One complex reference for C|0>, using only n binary coordinates.

    Free output wires are coordinates. Each other wire is an affine parity
    of them, with bit zero the constant. The phase is i to a quadratic.
    A basis change before a mixer keeps the sum local to one coordinate.
    """
    signs = [0] * n
    q = _FramePhase(n)
    free = 0

    def replace(bit, value):
        q.substitute(bit, value)
        delta = bit ^ value
        for j, row in enumerate(signs):
            if row & bit:
                signs[j] ^= delta

    for gate, a, b in gates:
        mask = 2 << a
        if gate == "S":
            q.add(signs[a], b)
        elif gate == "CZ":
            q.pair(signs[a], signs[b])
        elif gate == "CX":
            target = 2 << b
            if free & target:
                if signs[a] & target:
                    # Promote the control to a coordinate first.
                    replace(target, target ^ signs[a] ^ mask)
                    free ^= target | mask
                elif signs[a]:
                    replace(target, target ^ signs[a])
                    signs[b] = target
                    continue
            signs[b] ^= signs[a]
        else:  # H
            if free & mask:
                for j, row in enumerate(signs):
                    if j != a and row & mask:
                        replace(mask, mask ^ row ^ (2 << j))
                        free ^= mask | (2 << j)
                        break
            if free & mask:
                k, links = q.pop(mask)
                if k & 1:
                    q.phase *= (1 + 1j**k) / sqrt(2)
                    q.add(links ^ mask, -k)
                else:
                    signs[a] = links ^ (k >> 1)
                    free ^= mask
            else:
                q.pair(signs[a], mask)
                signs[a] = mask
                free |= mask
    reference = sum((row & 1) << i for i, row in enumerate(signs))
    return reference, q.phase / abs(q.phase)


def _reduce(packets):
    """Resolve deterministic packets on the incoming word, retaining phase."""
    word, phase = 0, 1.
    rotations = []
    for packet in packets:
        if rotations:
            rotations.extend(packet)
            continue
        axes = {}
        for axis, _ in packet:
            axes.setdefault(axis[0], axis)
        # Fix all relative signs before applying any flips in this packet.
        for x, angle in _signed_groups(packet, word).items():
            if not x:
                phase *= np.exp(-.5j * pi * angle)
                continue
            reduced = remainder(angle, 2.)
            if round((angle - reduced) / 2) & 1:
                phase = -phase  # a full spinor turn
            if abs(reduced) == 1:
                _, z, r = axes[x]
                phase *= -1j * reduced * 1j ** ((r + 2 * (word & z).bit_count()) % 4)
                word ^= x
            elif reduced:
                rotations.append((axes[x], reduced))
    return word, phase, rotations


def _coordinates(rotations, zs):
    """Solve X_rot s XOR X_frame f for independent frame axes, then histories.

    A dependent frame axis would count the same Clifford matrix element
    twice. A dependent rotation instead creates a distinct interfering path.
    """
    m = len(rotations)
    selectors = [0] * (m + len(zs))
    pivots, frame = {}, []
    hidden = 0
    for j in chain(range(m, len(selectors)), range(m)):
        x = zs[j - m][0] if j >= m else rotations[j][0][0]
        indices = 1 << j
        while x:
            pivot = x.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = x, indices
                if j >= m:
                    frame.append(j - m)
                break
            row, other = pivots[pivot]
            x ^= row
            indices ^= other
        else:
            if j < m:
                for k in _bits(indices):
                    selectors[k] |= 1 << hidden
                hidden += 1
    return pivots, frame, selectors, hidden


def _factors(rotations, zs, word, frame, selectors):
    """Low table bit selects the Pauli, high bit gives the Z/X crossing sign."""
    m = len(rotations)
    previous = [0] * len(zs)
    # Project each wire's history onto the free signs as we go. A dense
    # crossing then needs one XOR per wire, not one per prior rotation.
    projected = [0] * len(zs)
    for j in chain(range(m), (m + i for i in frame)):
        if j < m:
            (x, z, r), angle = rotations[j]
            c = 0. if abs(angle) == 1 else cos(.5 * pi * angle)
            s = -1j * sin(.5 * pi * angle)
            output = 0
        else:
            x, z, r = zs[j - m]
            c, s = 1., 1.
            output = 1 << (j - m)
        s *= 1j ** ((r + 2 * (word & z).bit_count()) % 4)
        crossing = _xor(z, previous)
        axes = selectors[j], _xor(z, projected)
        yield axes, (1 << j, crossing, output, np.array([c, s, c, -s], complex))
        for i in _bits(x):
            previous[i] |= 1 << j
            projected[i] ^= selectors[j]


def _amplitude_schedule(weights, hidden, available):
    """Compare elimination orders on packed masks before building any tables."""
    try:
        original = _schedule(weights, hidden, [], available)
    except _TooWide:
        original = None
    if original is not None and all(width <= 1 for width, _ in original[0]):
        return original

    # A common sign can touch every factor. Summing it first couples all
    # its neighbors. Try eliminating the sparsely connected signs first.
    # Skip the graph if even a single clique exceeds its width budget.
    limit = (available >> 7).bit_length()
    if all((x | z).bit_count() <= limit for (x, z), _ in weights):
        scopes = (tuple(_bits(x | z)) for (x, z), _ in weights)
        order = _min_degree(scopes, hidden, limit)
        if order is not None:
            perm = [0] * hidden
            for new, old in enumerate(order):
                perm[old] = 1 << new
            # Only rename dummy sum variables. The physical output masks,
            # phase shifts and factor indices stay in the original frame.
            other = [((_xor(x, perm), _xor(z, perm)), f) for (x, z), f in weights]
            try:
                candidate = _schedule(other, hidden, [], available)
            except _TooWide:
                pass
            else:
                def cost(plan):
                    return sum(len(factors) << width for width, factors in plan[0])
                if original is None or cost(candidate) < cost(original):
                    return candidate
    if original is None:
        raise _TooWide
    return original


class AmplitudePlan:
    """Compile once for a batch of words. No output probability table is built."""

    def __init__(self, zs, packets, xs, gates, phase, available):
        n = len(zs)
        self.xs = xs
        self.word, scalar, rotations = _reduce(packets)
        # Charge packed pivot, selector and crossing masks before allocating.
        size = n + len(rotations)
        self.nbytes = size * (256 + 8 * ((size + 7) // 8))
        if self.nbytes > available:
            raise _TooWide
        self.pivots, frame, selectors, hidden = _coordinates(rotations, zs)
        self.logmag = -.5 * len(frame) * log(2.)
        weights, self.constants = [], []
        for axes, factor in _factors(rotations, zs, self.word, frame, selectors):
            if any(axes):
                weights.append((axes, factor))
            else:
                self.constants.append(factor)
        self.weights = [factor for _, factor in weights]
        self.code, stored, peak = _amplitude_schedule(weights, hidden, available - self.nbytes)
        # Index maps depend on the circuit alone. Cache only maps that fit
        # alongside the rolling sum, up to the size of the packed masks.
        cache_bytes = min(self.nbytes, available - self.nbytes - stored - peak)
        self.nbytes += stored
        for width, factors in self.code:
            for k, (source, labels) in enumerate(factors):
                size = np.dtype(np.intp).itemsize << (width + 1)
                if size <= cache_bytes:
                    factors[k] = source, _indices(labels, width)
                    self.nbytes += size
                    cache_bytes -= size
        self.reference, anchor = _anchor(n, gates)
        self.phase = phase * scalar * anchor

    def _one(self, output):
        # D = C† X^(output XOR reference) C. Insert products of Q_i=C† Z_i C
        # before D, compensating each with (-1)^output_i. The endpoint now
        # has to be |0> so <reference|C|0> supplies one common complex factor.
        d = (0, 0, 0)
        for i in _bits(output ^ self.reference):
            d = _mul(d, self.xs[i])
        x, z, r = d
        rhs = self.word ^ x
        solution = 0
        while rhs:
            pivot = self.pivots.get(rhs.bit_length() - 1)
            if pivot is None:
                return -np.inf, 1.
            rhs ^= pivot[0]
            solution ^= pivot[1]
        phase = self.phase * 1j ** ((r + 2 * (z & x).bit_count()) % 4)
        logmag = self.logmag

        def shift(factor):
            bit, crossing, wire, _ = factor
            sign = ((solution & crossing).bit_count() ^ bool(output & wire)) & 1
            return int(bool(solution & bit)) | (sign << 1)

        for factor in self.constants:
            value = factor[-1][shift(factor)]
            scale = abs(value)
            if not scale:
                return -np.inf, 1.
            logmag += log(scale)
            phase *= value / scale
        live = {}
        for i, (width, factors) in enumerate(self.code):
            pair = np.ones((2, 1 << width), complex)
            for k, (source, labels) in enumerate(factors):
                # A single parity can touch thousands of rotations. Rescale
                # long products before either branch underflows.
                if k and k % 64 == 0:
                    scale = np.max(abs(pair))
                    if not scale:
                        return -np.inf, 1.
                    logmag += log(scale)
                    pair /= scale
                idx = labels if isinstance(labels, np.ndarray) else _indices(labels, width)
                if source < 0:
                    factor = self.weights[~source]
                    pair *= factor[-1][idx ^ shift(factor)]
                else:
                    pair *= live.pop(source)[idx]
            result = pair[0] + pair[1]
            scale = np.max(abs(result))
            if not scale:
                return -np.inf, 1.
            logmag += log(scale)
            if width:
                live[i] = result / scale
            else:
                phase *= result[0] / scale
        return logmag, phase

    def log_amplitudes(self, bits):
        rows = np.packbits(bits.detach().cpu().numpy(), axis=1, bitorder="little")
        values = [self._one(int.from_bytes(row, "little")) for row in rows]
        logs, phases = zip(*values)
        return (torch.tensor(logs, device=bits.device, dtype=torch.float64),
                torch.tensor(phases, device=bits.device, dtype=torch.complex128))


def compile_amplitudes(n, stream, available):
    frame = {}
    wires = iter(stream.wiring)
    try:
        available -= stream_workspace(n, stream)
        if available <= 0:
            raise _TooWide
        zs, packets, error = _rotate(n, zip(wires, wires, wires, strict=True),
                                      (op.numpy() for op in stream.operators), frame=frame)
        plan = AmplitudePlan(zs, packets, available=available, **frame)
        plan.error = error
        return plan
    except _Unsupported as exc:
        raise UnsupportedFit(str(exc)) from exc
    except _TooWide as exc:
        # A wide Pauli table can have a small spatial boundary. Keep the
        # gate stream available if the user needs to inspect separate terms.
        from .triple_strips import compile_strips

        try:
            grid = compile_strips(n, stream, available)
        except AmplitudesUnavailable:
            raise AmplitudesUnavailable("Triple amplitude sum exceeds the workspace") from exc
        # A strip boundary can disappear when its two endpoints are
        # summed together. Price that operation for the requested word.
        return grid
