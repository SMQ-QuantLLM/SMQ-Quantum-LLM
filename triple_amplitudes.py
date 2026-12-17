"""Selected complex amplitudes from Triple's fitted Pauli rotations.

A shot pairs a ket with its conjugate. Here just the ket reaches a fixed
output. Solve its binary endpoint first and sum only the free directions,
including the complex phase of every selected rotation and Pauli product.
"""

from itertools import chain
from math import cos, expm1, fsum, log, pi, remainder, sin, sqrt

import numpy as np
import torch

from .tetrahedron import TetrahedralMap, _bits
from .triple_interference import _indices, _schedule, _TooWide, _xor
from .triple_parity import (
    _CZ, _H, _MAX_LOG_ERROR, _Unsupported, _commute, _decode, _diagonal, _mul,
    _pivots, _rotate, _signed_groups, stream_workspace,
)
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


def _affine_frame(n, gates):
    """Represent C|0> with affine output wires and a quadratic phase.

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
    return signs, q, free


def _anchor(n, gates):
    """One complex reference for C|0>, using only n binary coordinates."""
    signs, q, _ = _affine_frame(n, gates)
    reference = sum((row & 1) << i for i, row in enumerate(signs))
    return reference, q.phase / abs(q.phase)


def _regroup(packets, *, allow_rounding):
    """Bring cancelling rotations together across the original wire clocks."""
    layers, masks = [], []
    # Each packet commutes internally. Give equal-priority rotations a
    # reproducible order before elimination chooses independent directions.
    # Preserve all boundaries across which commutation is not established.
    for item in chain.from_iterable(map(sorted, packets)):
        (x, z, _), _ = item
        i = len(layers)
        while i:
            # A rotation may cross a layer only if it commutes with every
            # member. Disjoint masks avoid scanning large independent layers.
            a, b = masks[i - 1]
            if ((x & b) or (z & a)) and not _commute(layers[i - 1], (item,)):
                break
            i -= 1
        if i == len(layers):
            layers.append([])
            masks.append((0, 0))
        layers[i].append(item)
        a, b = masks[i]
        masks[i] = a | x, b | z

    if not allow_rounding:
        return layers, 0.

    word, error = 0, 0.
    for i, layer in enumerate(layers):
        # On a basis word, equal flips differ only by a sign. Keep the
        # first axis as the sign reference, including its Pauli phase.
        axes = {0: (0, 0, 0)}
        for axis, _ in layer:
            axes.setdefault(axis[0], axis)
        merged = []
        change, flips = 0., 0
        deterministic = True
        for x, angle in _signed_groups(layer, word).items():
            if x:
                nearest = round(angle)
                delta = abs(angle - nearest)
                if delta <= 1e-6:
                    # A change of d half turns perturbs a unit vector by
                    # at most pi*d/2. Charge the sum across all layers.
                    change += pi * delta / 2
                    angle = nearest
                    if nearest & 1:
                        flips ^= x
                else:
                    deterministic = False
            merged.append((axes[x], angle))
        if error + change > 1e-4:
            break
        layers[i] = merged
        error += change
        if not deterministic:
            break  # Later layers act on a superposition.
        word ^= flips
    return layers, error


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


def _measured_flips(rotations, zs, frame, pivots):
    """Reduce commuting X rotations modulo the X parities fixed by the output.

    In the output bra, a measured X product equals its signed eigenvalue.
    Rotations that differ by that product therefore share one angle sum.
    Only use independent residual flips, so no crossing needs projection.
    """
    if not frame or any(zs[i][1] for i in frame) or any(axis[1] for axis, _ in rotations):
        return None
    m = len(rotations)
    mask = (1 << m) - 1
    negative = sum(1 << i for i in frame if zs[i][2] == 2)
    groups = {}
    for (x, _, r), angle in rotations:
        indices = 0
        while x:
            row, combination = pivots[x.bit_length() - 1]
            x ^= row
            indices ^= combination
        flip = indices & mask
        if flip.bit_count() > 1:
            return None
        groups.setdefault(flip, []).append((indices >> m, -angle if r == 2 else angle))
    return m, negative, groups


def _factors(rotations, zs, word, frame, selectors):
    """Low table bit selects the Pauli, high bit gives the Z/X crossing sign."""
    m = len(rotations)
    previous = [0] * len(zs)
    # Project each wire's history onto the free signs as we go. A dense
    # crossing then needs one XOR per wire, not one per prior rotation.
    free_masks = [0] * len(zs)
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
        axes = selectors[j], _xor(z, free_masks)
        yield axes, (1 << j, crossing, output, np.array([c, s, c, -s], complex))
        for i in _bits(x):
            previous[i] |= 1 << j
            free_masks[i] ^= selectors[j]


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


def _flip_table(word, rotations, available):
    """Combine histories with the same XOR displacement, including crossing signs."""
    basis = _pivots(x for (x, _, _), _ in rotations)
    width = len(basis)
    if (128 << width) > available:
        raise _TooWide
    axes = list(basis.values())
    indices = {pivot: 1 << i for i, pivot in enumerate(basis)}
    labels = np.arange(1 << width, dtype=np.intp)
    weights = np.zeros(len(labels), dtype=complex)
    weights[0] = 1.
    for (x, z, r), angle in rotations:
        flip = 0
        while x:
            pivot = x.bit_length() - 1
            flip ^= indices[pivot]
            x ^= basis[pivot]
        mask = sum(((z & v).bit_count() & 1) << j for j, v in enumerate(axes))
        sign = 1 - 2 * (np.bitwise_count(labels & mask).astype(np.int8) & 1)
        s = -1j * sin(pi * angle / 2) * 1j ** ((r + 2 * (z & word).bit_count()) % 4)
        c = 0. if abs(angle) == 1 else cos(pi * angle / 2)
        weights = c * weights + s * (sign * weights)[labels ^ flip]
    # Unit X factors only carry the endpoint labels. The coefficients above
    # already include every sine, cosine, and crossing between rotations.
    return [((x, 0, 0), 0.) for x in axes], weights


class AmplitudePlan:
    """Compile once for a batch of words. No output probability table is built."""

    def __init__(self, zs, packets, xs, gates, phase, available, *, fold=False, measured_only=False):
        n = len(zs)
        self.xs = xs
        self.word, scalar, rotations = _reduce(packets)
        self.folded = None
        if fold:
            rotations, self.folded = _flip_table(self.word, rotations, available)
        # Charge packed pivot, selector and crossing masks before allocating.
        size = n + len(rotations)
        self.nbytes = size * (256 + 8 * ((size + 7) // 8))
        if self.nbytes > available:
            raise _TooWide
        self.pivots, frame, selectors, hidden = _coordinates(rotations, zs)
        self.logmag = -.5 * len(frame) * log(2.)
        self.measured = None
        if hidden and not fold:
            self.measured = _measured_flips(rotations, zs, frame, self.pivots)
            if self.measured is not None:
                self.code = []
                self.reference, anchor = _anchor(n, gates)
                self.phase = phase * scalar * anchor
                return
        if measured_only:
            raise _Unsupported("Output parities do not separate the rotations")
        if fold:
            # The only remaining ambiguity is the intersection of the
            # rotation span and the measurement frame. Solve it once.
            self.nbytes += self.folded.nbytes + (32 << hidden)
            if self.nbytes + (96 << hidden) > available:
                raise _TooWide
            self.offsets = np.zeros(1 << hidden, dtype=np.intp)
            size = len(rotations)
            for j in range(hidden):
                delta = sum(((s >> j) & 1) << k for k, s in enumerate(selectors[:size]))
                self.offsets[1 << j:2 << j] = self.offsets[:1 << j] ^ delta
            self.frame_factors = list(_factors(rotations, zs, self.word, frame, selectors))[size:]
            self.labels = np.arange(1 << hidden, dtype=np.intp)
            self.kernel = np.ones(len(self.labels), dtype=complex)
            for (x, z), factor in self.frame_factors:
                lo = np.bitwise_count(self.labels & x) & 1
                hi = np.bitwise_count(self.labels & z) & 1
                self.kernel *= factor[-1][lo + 2 * hi]
            self.reference, anchor = _anchor(n, gates)
            self.phase = phase * scalar * anchor
            return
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

        if self.measured is not None:
            m, negative, groups = self.measured
            signs = output ^ negative
            if ((solution >> m) & signs).bit_count() & 1:
                phase = -phase
            for flip, terms in groups.items():
                angle = fsum(-t if (wires & signs).bit_count() & 1 else t for wires, t in terms)
                # Reduce modulo a full spinor period. Preserve exact zeros
                # and the minus sign from a 2π rotation.
                angle = remainder(angle, 4.)
                c = 0. if abs(angle) == 1 else cos(.5 * pi * angle)
                s = 0. if abs(angle) == 2 else -1j * sin(.5 * pi * angle)
                if not flip:
                    phase *= c + s
                    continue
                value = s if solution & flip else c
                scale = abs(value)
                if not scale:
                    return -np.inf, 1.
                logmag += log(scale)
                phase *= value / scale
            return logmag, phase

        def shift(factor):
            bit, crossing, wire, _ = factor
            sign = ((solution & crossing).bit_count() ^ bool(output & wire)) & 1
            return int(bool(solution & bit)) | (sign << 1)

        if self.folded is not None:
            # Shifting a quadratic phase adds one linear Walsh character
            # and a scalar. Keep the common quadratic kernel across words.
            mask = 0
            for (x_axis, z_axis), factor in self.frame_factors:
                delta = shift(factor)
                phase *= factor[-1][delta]
                if delta & 1:
                    mask ^= z_axis
                    if factor[-1][1].imag:
                        mask ^= x_axis
                if delta & 2:
                    mask ^= x_axis
            values = self.folded[self.offsets ^ (solution & (len(self.folded) - 1))]
            values *= self.kernel
            if mask:
                values[(np.bitwise_count(self.labels & mask) & 1) != 0] *= -1
            total = values.sum()
            if not total:
                return -np.inf, 1.
            return logmag + log(abs(total)), phase * total / abs(total)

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


def _cancel_cz(n, stream, available, fit_error):
    """Close matching CZs around diagonal local products before summation.

    Each wire records its last unclosed interaction and the local operator
    leading into it. A pair can close only at the top of *both* wires.
    The residual of fitting each intervening product to a diagonal unitary
    is charged to the operator error, including for nested cancellations.
    """
    count = len(stream.wiring) // 3
    reserve = 256 * (count + n)
    if reserve >= available:
        return None
    # Reuse the same fitted unitaries as the Pauli frame, including phases.
    local = []
    for op in stream.operators:
        steps, _, phase = _decode(op.numpy(), expand=True)
        if len(op) == 4:
            if steps != [('CZ', 0)]:
                return None
            local.append(phase)
        else:
            unitary = np.eye(2)
            for gate, power in steps:
                factor = _H if gate == 'H' else _diagonal(power / 2 if gate == 'S' else power)
                unitary = factor @ unitary
            local.append(phase * unitary)

    stacks = [[] for _ in range(n)]
    pending = [np.eye(2)] * n
    edges = {}
    phase, closed = 1., 0
    wires = iter(stream.wiring)
    for idx, (a, b, k) in enumerate(zip(wires, wires, wires, strict=True)):
        if b < 0:
            pending[a] = local[k] @ pending[a]
            continue
        phase *= local[k]
        if (stacks[a] and stacks[b] and stacks[a][-1] == stacks[b][-1]
                and max(abs(pending[a][0, 1]), abs(pending[b][0, 1])) <= 1e-6):
            left, right, u, v = edges.pop(stacks[a][-1])
            for q, before in ((left, u), (right, v)):
                stacks[q].pop()
                diag = pending[q].diagonal()
                fitted = np.diag(diag / abs(diag))
                # Frobenius norm bounds the change to the full unitary.
                fit_error += float(np.linalg.norm(pending[q] - fitted))
                pending[q] = fitted @ before
            if fit_error > expm1(_MAX_LOG_ERROR):
                return None
            closed += 1
        else:
            edges[idx] = a, b, pending[a], pending[b]
            stacks[a].append(idx)
            stacks[b].append(idx)
            pending[a] = pending[b] = np.eye(2)
    if not closed:
        return None

    if not edges:
        # All remaining operators are local. Preserve both amplitudes of
        # every wire, even if neither is close to a computational basis state.
        plan = TetrahedralMap(n, np.stack([u[:, 0] for u in pending]))
        plan.phase = phase
        plan.finish()
        if plan.nbytes > available - reserve:
            return None
    else:
        # Replay surviving interactions in order, including the local maps
        # preceding each endpoint. Accept only a coherent sum of this frame.
        operators, wiring = [_CZ], []
        def emit(q, u):
            wiring.append((q, -1, len(operators)))
            operators.append(u)
        for a, b, u, v in edges.values():
            emit(a, u)
            emit(b, v)
            wiring.append((a, b, 0))
        for q, u in enumerate(pending):
            emit(q, u)
        frame = {}
        try:
            zs, packets, residual = _rotate(n, wiring, operators, frame=frame, expand=True)
            fit_error += residual
            if fit_error > expm1(_MAX_LOG_ERROR):
                return None
            frame['phase'] *= phase
            plan = AmplitudePlan(zs, packets, available=available - reserve, **frame)
        except (_Unsupported, _TooWide):
            return None
    plan.cancelled_cz_pairs = closed
    plan.error = fit_error
    return plan


def _regrouped_plan(zs, packets, available, frame, max_bond):
    """Retry both coherent sums without limiting the number of histories."""
    layers, bound = _regroup(packets, allow_rounding=max_bond is not None)
    for fold in (False, True):
        try:
            plan = AmplitudePlan(zs, layers, available=available, fold=fold, **frame)
            break
        except _TooWide:
            continue
    else:
        return None
    plan.regroup_error_bound = bound
    return plan


def _prefer_fold(code, packets):
    """Compare one endpoint sum with folding all rotations once, before allocating tables."""
    peak = max((width for width, _ in code), default=0)
    if peak <= 1:
        return False
    # Including deterministic rotations gives a conservative upper bound.
    # Each folded rotation visits every flip pattern. At the endpoint the
    # remaining sum is over a subspace of those same patterns.
    rank = len(_pivots(x for (x, _, _), _ in chain.from_iterable(packets)))
    if rank >= peak:
        return False
    fold_work = (sum(map(len, packets)) + 1) << rank
    return fold_work < sum(len(factors) << width for width, factors in code)


def compile_amplitudes(n, stream, available, *, neural=False, max_bond=None, correction=None):
    budget = available
    frame = {}

    def fit(expand):
        wires = iter(stream.wiring)
        return _rotate(n, zip(wires, wires, wires, strict=True),
                       (op.numpy() for op in stream.operators), frame=frame, expand=expand)

    try:
        available -= stream_workspace(n, stream)
        if available <= 0:
            raise _TooWide
        zs, packets, error = fit(neural)
        plan = AmplitudePlan(zs, packets, available=available, **frame)
        if neural and _prefer_fold(plan.code, packets):
            # The larger schedule fits, but would be repeated for every word.
            del plan
            plan = AmplitudePlan(zs, packets, available=available, fold=True, **frame)
        plan.error = error
        return plan
    except _Unsupported as exc:
        if not neural:
            # Controlled phases need the expanded decoder. Allow this direct
            # readout only if fixing the output eliminates the entire sum.
            try:
                zs, packets, error = fit(True)
                plan = AmplitudePlan(zs, packets, available=available, measured_only=True, **frame)
            except (_Unsupported, _TooWide):
                pass
            else:
                plan.error = error
                return plan
        raise UnsupportedFit(str(exc)) from exc
    except _TooWide as exc:
        if not neural:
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
        if frame:
            try:
                plan = AmplitudePlan(zs, packets, available=available, fold=True, **frame)
            except _TooWide:
                if max_bond is not None:
                    reduced = _cancel_cz(n, stream, available, error)
                    if reduced is not None:
                        return reduced
                plan = _regrouped_plan(zs, packets, available, frame, max_bond)
            if plan is not None:
                plan.error = error
                return plan
            del zs, packets
            frame.clear()

    # Drop the failed plan and its traceback before reusing the workspace.
    # Sign passes start from the original gates and need no Pauli masks.
    from .triple_correction import coherent_signs
    head = correction if max_bond is not None else None
    plan = coherent_signs(head, n, stream, budget)
    if plan is None:
        raise AmplitudesUnavailable(
            "Triple parity sum exceeds the workspace. No complete amplitude is available."
        )
    return plan
