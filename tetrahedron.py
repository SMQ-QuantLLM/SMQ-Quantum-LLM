"""Read the phases of learned reversible gates in tetrahedral coordinates."""

from __future__ import annotations

from array import array
from math import prod
import warnings

import numpy as np
import torch

from .vertex_field import VertexField
from .phase_geometry import reduce_phases
from .sign_sampling import compile_signs


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _axis(values, x, y, sign):
    """Every balanced Boolean function on two bits is a signed x, y or x*y."""
    origin = int(values[0])
    return ((sign if origin else 0)
            ^ (x if values[2] != origin else 0)
            ^ (y if values[1] != origin else 0))


def _symmetry(matrix):
    """Accept exactly one nonzero per row and column with a common modulus."""
    op = matrix.numpy()
    dest = np.argmax(abs(op), axis=0)
    if np.count_nonzero(op) != len(op) or len(set(dest)) != len(op):
        return None
    v = op[dest, np.arange(len(op))]
    scale = abs(v)
    if not scale[0] or not np.all(scale == scale[0]) or not np.isfinite(scale[0]):
        return None
    return dest, v / scale[0]


class GateStream:
    """Intern the actual predictions, including small entries, across scan chunks."""

    def __init__(self):
        self.wiring = array("i")
        self.operators = []
        self._indices = {}
        self._bytes = 0

    @property
    def nbytes(self):
        return self._bytes + self.wiring.itemsize * len(self.wiring)

    def append(self, a, b, op):
        key = op.numpy().tobytes()
        idx = self._indices.get(key)
        if idx is None:
            idx = len(self.operators)
            self._indices[key] = idx
            self.operators.append(op.clone())
            self._bytes += op.nbytes
        self.wiring.extend((a, b, idx))

    def gates(self, stop):
        for i in range(0, stop, 3):
            a, b, idx = self.wiring[i:i + 3]
            yield a, b, self.operators[idx]

    def compile(self, n, budget, *, direct_only=False):
        """Compose single-predecessor vertices or retain all interfering transitions."""
        self._indices.clear()
        rules = [_symmetry(op) for op in self.operators]
        source = np.zeros((n, 2), dtype=np.complex128)
        source[:, 0] = 1
        touched = set()
        prep = set()
        for i in range(0, len(self.wiring), 3):
            a, b, idx = self.wiring[i:i + 3]
            if b < 0 and a not in touched:
                x = self.operators[idx].numpy() @ source[a]
                norm = np.linalg.norm(x)
                if not np.isfinite(norm) or not norm:
                    raise ValueError("Invalid norm for learned tensor register")
                source[a] = x / norm
                prep.add(i)
            else:
                touched.update((a, b))
                if rules[idx] is None:
                    direct = compile_signs(self, n, budget, TetrahedralMap)
                    if direct is not None:
                        return direct
                    # Try symbolic Fourier cancellation before allocating an
                    # exponentially wide sign table. Small fields retain the
                    # actual floating-point entries, down to the last bit.
                    reduced = reduce_phases(self, n) if 96 * (1 << n) > budget else None
                    if reduced is not None:
                        bits, phase, leakage = reduced
                        geometry = TetrahedralMap(n, np.eye(2, dtype=complex)[bits])
                        geometry.phase = phase
                        geometry.leakage_bound = leakage
                        geometry.finish()
                        if leakage:
                            warnings.warn(
                                "Triple reduced a dual phase circuit symbolically. "
                                "Returning the ideal basis state. Estimated upper bound on "
                                f"learned off-target probability before neural readout is {leakage:.8g}.",
                                RuntimeWarning, stacklevel=3,
                            )
                        return geometry
                    if direct_only:
                        return None
                    return VertexField(n, self.gates(len(self.wiring)), budget)
        geometry = TetrahedralMap(n, source)
        for i in range(0, len(self.wiring), 3):
            if i not in prep:
                a, b, idx = self.wiring[i:i + 3]
                geometry.apply(a, b, *rules[idx])
        geometry.finish()
        if direct_only:
            return geometry
        if geometry.plan is None:
            geometry.parities = geometry._conditional_parities(budget - self.nbytes)
        stream_parities = geometry.plan is None and geometry.parities is None
        if stream_parities or not geometry.can_read_paulis():
            geometry.joint = VertexField(n, self.gates(len(self.wiring)), budget - geometry.nbytes,
                                         reversible=stream_parities)
        geometry.batch = max(1, (budget - geometry.nbytes) // (128 * n))
        return geometry


class TetrahedralMap:
    """Coordinates are signed parities of source bits, with bit n denoting a flip.

    The four vertices are (+,+,+), (+,-,-), (-,+,-), (-,-,+). Their axes
    carry the two wire signs and their product. A symmetry permutes the axes
    and flips an even number of signs. A phase field lives on the axes, so
    repeated directions coalesce even when they came from different gates.
    """

    def __init__(self, n, source):
        self.sign = 1 << n
        self.source = source
        self.joint = None
        self.parities = None
        self.axes = [1 << i for i in range(n)]
        self.phase = 1 + 0j
        self.field = {}

    def _weight(self, mask, weight):
        if mask & self.sign:
            mask ^= self.sign
            self.phase *= weight
            weight = weight.conjugate()
        value = self.field.get(mask, 1) * weight
        if value == 1:
            self.field.pop(mask, None)
        else:
            self.field[mask] = value

    def apply(self, a, b, dest, v):
        x = self.axes[a]
        self.phase *= v[0]
        if b < 0:
            self._weight(x, v[1] / v[0])
            self.axes[a] = x ^ (self.sign if dest[0] else 0)
            return
        y = self.axes[b]
        # v_ab = v_00 * u^a * w^b * t^(a XOR b). Either square root works.
        t = np.sqrt((v[1] * v[2]) / (v[0] * v[3]))
        self._weight(x, v[2] / (v[0] * t))
        self._weight(y, v[1] / (v[0] * t))
        self._weight(x ^ y, t)
        self.axes[a] = _axis(dest >> 1, x, y, self.sign)
        self.axes[b] = _axis(dest & 1, x, y, self.sign)

    def finish(self):
        # Invert the coordinate map once over GF(2), preserving affine signs.
        pivots = {}
        for i, axis in enumerate(self.axes):
            x, y = axis & (self.sign - 1), (1 << i) ^ (axis & self.sign)
            while (x & -x) in pivots:
                dx, dy = pivots[x & -x]
                x, y = x ^ dx, y ^ dy
            pivots[x & -x] = (x, y)
        back = [0] * len(self.axes)
        for i in reversed(range(len(back))):
            x, y = pivots[1 << i]
            for j in _bits(x ^ (1 << i)):
                y ^= back[j]
            back[i] = y
        self.back = back
        self.phase /= abs(self.phase)
        # A sign on two axes equals one sign on their XOR. This also
        # cancels the three apparent sign changes from a repeated CZ.
        parity = 0
        for mask in tuple(self.field):
            value = self.field[mask]
            if value == -1:
                parity ^= mask
                del self.field[mask]
            else:
                self.field[mask] = value / abs(value)
        if parity:
            self._weight(parity, -1)
        self.plan = self._measurement_plan()

    @property
    def nbytes(self):
        # Logical numeric payload, excluding Python container overhead.
        masks = (*self.axes, *self.back, *self.field)
        size = sum((x.bit_length() + 7) // 8 for x in masks)
        if self.plan is not None:
            size += sum((x.bit_length() + 7) // 8 + 8 for x, _ in self.plan)
        if self.parities is not None:
            for axes, logp in self.parities:
                size += logp.nbytes + sum((x.bit_length() + 7) // 8 for x in axes)
        return (size + 16 * (1 + len(self.field)) + self.source.nbytes
                + (0 if self.joint is None else self.joint.nbytes))

    def pullback(self, rows):
        """Return the one predecessor and its phase for each requested output."""
        data = np.packbits(rows.detach().cpu().numpy(), axis=1, bitorder="little")
        values = np.empty((len(rows), len(self.axes)), dtype=np.uint8)
        phase = np.empty(len(rows), dtype=np.complex128)
        for i, row in enumerate(data):
            out = int.from_bytes(row, "little") | self.sign
            source = 0
            for j, mask in enumerate(self.back):
                bit = (out & mask).bit_count() & 1
                values[i, j] = bit
                source |= bit << j
            phase[i] = self.phase * prod(z for mask, z in self.field.items()
                                         if (source & mask).bit_count() & 1)
        return values, phase

    def log_amplitudes(self, rows):
        values, phase = self.pullback(rows)
        x = self.source[np.arange(len(self.axes)), values]
        size = abs(x)
        with np.errstate(divide="ignore"):
            mag = np.log(size).sum(1)
        phase *= np.prod(x / np.where(size == 0, 1, size), axis=1)
        phase[np.isneginf(mag)] = 1
        return torch.from_numpy(mag).to(rows.device), torch.from_numpy(phase).to(rows.device)

    def _measurement_plan(self):
        """Eliminate recorded parities in physical measurement order."""
        fixed = ones = fair = 0
        for i, (a, b) in enumerate(self.source):
            if a == 0 or b == 0:
                fixed |= 1 << i
                if a == 0:
                    ones |= 1 << i
            elif abs(a) == abs(b):
                fair |= 1 << i
        table, plan = {}, []
        used = 0
        for i, axis in enumerate(self.axes):
            x = axis & (self.sign - 1) & ~fixed
            y = (axis & self.sign) ^ (self.sign if (axis & ones).bit_count() & 1 else 0)
            while x & used:
                pivot = (x & used) & -(x & used)
                dx, dy = table[pivot]
                x, y = x ^ dx, y ^ dy
            if not x:
                plan.append((y, 0.0))
                continue
            if x & fair:
                pivot, prob = (x & fair) & -(x & fair), 0.5
            elif x.bit_count() == 1:
                pivot, prob = x, abs(self.source[x.bit_length() - 1, 1]) ** 2
            else:
                return None  # Several unknown biased bits require a joint probability.
            table[pivot] = (x, y ^ (1 << i))
            used |= pivot
            plan.append((0 if prob == 0.5 else y, prob))
        return plan

    def readout_table(self, device):
        """Both orientations of each beam, indexed by the measured parity."""
        p = torch.tensor([prob for _, prob in self.plan], dtype=torch.float64, device=device)
        pairs = torch.stack((1 - p, p), 1).clamp_min(1e-12)
        logp = (pairs / pairs.sum(1, keepdim=True)).log().float()
        return torch.stack((logp, logp.flip(-1)))

    def _conditional_parities(self, budget):
        """Factor the inverse map into prefix probabilities, once for all shots.

        Each source probability depends on one parity of output bits. When
        eliminating bit i, pick one incident sign x. Replace the other
        incident signs y by x XOR y, which do not depend on i. Sum over x
        and retain both orientations for the forward sampling pass.
        """
        n = len(self.back)
        buckets = [[] for _ in range(n)]
        available = budget - self.nbytes
        result = [None] * n
        for mask, row in zip(self.back, self.source):
            axis = mask & (self.sign - 1)
            with np.errstate(divide="ignore"):
                logp = 2 * np.log(abs(row))
            if mask & self.sign:
                logp = logp[::-1]
            buckets[axis.bit_length() - 1].append(((axis,), logp))
        for i in reversed(range(n)):
            bit = 1 << i
            factors = buckets[i]
            axes = [axis for group, _ in factors for axis in group]
            # Independent directions stay independent after an XOR basis
            # change. A table scales with their count, not the wire count.
            if 64 * (1 << len(axes)) > available:
                return None
            pivot = next(axis for axis in axes if axis & bit)
            rest = tuple(axis ^ (pivot if axis & bit else 0)
                         for axis in axes if axis != pivot)
            lookup = {axis: j for j, axis in enumerate(x for x in axes if x != pivot)}
            idx = np.arange(1 << len(rest))
            joint = np.zeros((len(idx), 2))
            for group, values in factors:
                base = np.zeros(len(idx), dtype=np.intp)
                flip = 0
                for j, axis in enumerate(group):
                    if axis != pivot:
                        base |= ((idx >> lookup[axis]) & 1) << j
                    if axis & bit:
                        flip |= 1 << j
                joint[:, 0] += values[base]
                joint[:, 1] += values[base ^ flip]
            norm = np.logaddexp(joint[:, 0], joint[:, 1])
            with np.errstate(invalid="ignore"):
                joint -= norm[:, None]
            joint[np.isneginf(norm)] = -np.log(2.)
            np.maximum(joint, np.log(1e-12), out=joint)
            table = torch.from_numpy(joint.astype(np.float32))
            masks = (pivot ^ bit, *rest)
            result[i] = masks, table
            available -= table.nbytes + norm.nbytes + sum((x.bit_length() + 7) // 8 for x in masks)
            if rest:
                buckets[max(rest).bit_length() - 1].append((rest, norm))
            buckets[i] = []
        return result

    def dependencies(self):
        for i, (mask, _) in enumerate(self.plan):
            if mask:
                yield i, bool(mask & self.sign), tuple(_bits(mask & (self.sign - 1)))

    @property
    def readout_batch(self):
        if self.plan is None and self.parities is None:
            return self.joint.readout_batch
        return self.batch

    def conditionals(self, bits):
        if self.parities is not None:
            index = bits.new_zeros(len(bits), dtype=torch.long)
            outputs = index.new_tensor([0, 1])
            previous = ()
            for masks, table in self.parities[:bits.size(1)]:
                # Prefix bits already read never change. Update only the
                # directions that differ between adjacent parity tables.
                index &= (1 << len(masks)) - 1
                for j, mask in enumerate(masks):
                    delta = mask ^ (previous[j] if j < len(previous) else 0)
                    for wire in _bits(delta):
                        index ^= bits[:, wire].long() << j
                previous = masks
                yield table.to(bits.device)[index >> 1].gather(1, (index[:, None] & 1) ^ outputs)
            return
        if self.plan is None:
            yield from self.joint.conditionals(bits)
            return
        table = self.readout_table(bits.device)
        for i, (mask, _) in enumerate(self.plan[:bits.size(1)]):
            flip = bits.new_full((len(bits),), int(bool(mask & self.sign)), dtype=torch.long)
            for j in _bits(mask & (self.sign - 1)):
                flip ^= bits[:, j]
            yield table[flip, i]

    def can_read_paulis(self):
        return all(z * z in (1, -1) for z in self.field.values())

    def observables(self, device):
        """A flipped output reflects each incident phase axis once."""
        if self.joint is not None and not self.can_read_paulis():
            return self.joint.observables(device)
        n = len(self.axes)
        flips = [0] * n
        for i, mask in enumerate(self.back):
            for j in _bits(mask & (self.sign - 1)):
                flips[j] |= 1 << i
        a, b = self.source.T
        z = abs(a)**2 - abs(b)**2
        xy = b.conj() * a
        moments = (2 * xy.real, 2j * xy.imag)

        def moment(flip, parity):
            value = -1 if parity & self.sign else 1
            for k in _bits((flip | parity) & (self.sign - 1)):
                value *= moments[(parity >> k) & 1][k] if flip >> k & 1 else z[k]
            return value

        result = np.empty((1, n, 4), dtype=np.float32)
        for i, (flip, axis) in enumerate(zip(flips, self.axes)):
            factor, parity = 1, 0
            for mask, weight in self.field.items():
                if (mask & flip).bit_count() & 1:
                    factor *= weight.conjugate()
                    if weight * weight == -1:
                        parity ^= mask
            result[0, i] = ((factor * moment(flip, parity)).real,
                            (1j * factor * moment(flip, parity ^ axis)).real,
                            moment(0, axis), moment(0, axis ^ self.axes[(i + 1) % n]))
        return torch.from_numpy(result).to(device)
