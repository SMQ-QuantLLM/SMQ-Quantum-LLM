"""Complex Triple junctions with a shared sign and independent beam labels.

A parity is a packed mask. Bit zero denotes the constant 1. The phase
frame carries i**Q, where Q is quadratic modulo four. Remaining weights
use arbitrary parities as their indices. No tables are indexed by the
number of wires in one parity.
"""

from collections import Counter
from copy import deepcopy
from math import fsum, log

import numpy as np

from SMQLLM.tetrahedron import _bits
from SMQLLM.triple_amplitudes import AmplitudesUnavailable, _FramePhase
from SMQLLM.triple_parity import _diagonal, _H


def _coordinates(masks):
    """Express each parity in a common independent basis, including its offset."""
    pivots, labels = {}, []
    for mask in masks:
        label, m = mask & 1, mask & ~1
        while m:
            j = m.bit_length()
            if j not in pivots:
                pivots[j] = m, 2 << len(pivots)
            axis, bit = pivots[j]
            label ^= bit
            m ^= axis
        labels.append(label)
    return tuple(v[0] for v in pivots.values()), labels


def _lookup(labels, width):
    points = np.arange(1 << width) * 2 + 1
    idx = np.zeros_like(points)
    for j, label in enumerate(labels):
        idx |= (np.bitwise_count(points & label).astype(np.intp) & 1) << j
    return idx


class JunctionPlan:
    """An exact expression for one output of the fitted grid."""

    def __init__(self, size, available):
        self.available = available
        self.peak = self.live = self.peak_bytes = 0
        self._planning = False
        self.order = []
        self.initial_signs = self.sweep_width = 0
        self.q = _FramePhase(size)
        self.free = 0
        self.scales = []
        self.weights = {}
        self.incident = [set() for _ in range(size+1)]
        self.stats = Counter()
        self.error = 0.

    def _store(self, axes, values):
        if not axes:
            if not self._planning:
                self._scalar(values[0])
            return
        if self._planning:
            if axes not in self.weights:
                self._put(axes, None)
            return
        if axes in self.weights:
            values = self._pop(axes) * values
        if len(axes) == 1:
            a, b = values
            if b in (a, 1j*a, -a, -1j*a):
                self._scalar(a)
                if a:
                    self.q.add(axes[0], (a, 1j*a, -a, -1j*a).index(b))
                return
        peak = np.max(np.abs(values))
        if not peak:
            self._scalar(0.)
            return
        self.scales.append(log(peak))
        self._put(axes, values / peak)

    def _put(self, axes, values):
        self.weights[axes] = values
        self.live += 16 << len(axes)
        for mask in axes:
            for i in _bits(mask):
                self.incident[i].add(axes)

    def _scalar(self, x):
        if x:
            self.scales.append(log(abs(x)))
            self.q.phase *= x/abs(x)
        else:
            self.q.phase = 0j

    def _pop(self, axes):
        for mask in axes:
            for i in _bits(mask):
                self.incident[i].discard(axes)
        self.live -= 16 << len(axes)
        return self.weights.pop(axes)

    def _fix(self, i, value):
        bit = 1 << i
        self.free ^= bit
        self.q.substitute(bit, value)
        changes = [(axes, self._pop(axes)) for axes in sorted(self.incident[i])]
        for axes, values in changes:
            masks, indices = _coordinates(m ^ (bit ^ value) if m & bit else m for m in axes)
            self._store(masks, None if self._planning else values[_lookup(indices, len(masks))])

    def _diamond(self, left, right):
        """Eliminate the two centers of an edge in a single four-vertex field."""
        if not left or not right or (left | right) & ~self.free:
            return False
        i, j = left.bit_length()-1, right.bit_length()-1
        if not (self.q.edges[i] & right):
            return False
        if self.incident[i] - {(left,)} or self.incident[j] - {(right,)}:
            return False

        def ends(bit):
            k, neighbors = self.q.pop(bit)
            a, b = self._pop((bit,)) if (bit,) in self.weights else (1., 1.)
            return a, b * 1j**k, neighbors

        a, b, x = ends(left)
        c, d, y = ends(right)
        self.free ^= left | right
        basis, labels = _coordinates((x ^ right, y))
        # Both orientations of each neighbor parity, including their relative CZ.
        values = np.array([a*(c+d)+b*(c-d), a*(c+d)-b*(c-d),
                           a*(c-d)+b*(c+d), a*(c-d)-b*(c+d)])
        self._store(basis, values[_lookup(labels, len(basis))])
        self.stats['diamond'] += 1
        return True

    def _join(self, i, space):
        bit = 1 << i
        q = self.q
        if not self.incident[i]:
            # Sum 1 + i**k (-1)**links. An even quarter-turn imposes
            # one affine equation. An odd one rotates the neighbors.
            self.free ^= bit
            k, links = q.pop(bit)
            if k & 1:
                self.stats['quarter'] += 1
                self._scalar(1 + 1j**k)
                q.add(links, -k)
            elif links:
                self.stats['constraint'] += 1
                self._scalar(2)
                j = min(_bits(links), key=lambda j: (len(self.incident[j]), q.edges[j].bit_count()))
                self._fix(j, links ^ (1<<j) ^ (k>>1))
            else:
                self.stats['isolated'] += 1
                self._scalar(1 + 1j**k)
            return True

        # Rotate the center x to the first incident parity s = x XOR u.
        # i**(k*x) = i**(k*s) i**(k*u) (-1)**(k*s*u). This last
        # sign is essential when k is odd. Only the independent directions
        # of the other beams and the combined sign are needed at the join.
        inputs = sorted(self.incident[i])
        pivot = next(m for m in inputs[0] if m & bit)
        u = pivot ^ bit
        links = q.edges[i]
        sign = links ^ (u if bit & q.low else 0)
        axes = [sign]
        for group in inputs:
            axes.extend(m ^ pivot if m & bit else m for m in group)
        basis, indices = _coordinates(axes)
        width = len(basis)
        scratch = 128 << width
        needed = self.live + scratch
        if not self._planning and (scratch > space or needed > self.available):
            return False

        self.free ^= bit
        k, links = q.pop(bit)
        q.add(u, k)
        q.pair(u, links)
        self.peak = max(self.peak, width)
        self.peak_bytes = max(self.peak_bytes, needed)
        if self._planning:
            for group in inputs:
                self._pop(group)
            self._store(basis, None)
            return True
        z0 = np.ones(1 << width, complex)
        z1 = 1j**k * (1 - 2*_lookup(indices[:1], width))
        offset = 1
        for group in inputs:
            values = self._pop(group)
            flip = sum(1 << j for j, m in enumerate(group) if m & bit)
            idx = _lookup(indices[offset:offset+len(group)], width)
            z0 *= values[idx]
            z1 *= values[idx ^ flip]
            offset += len(group)
        self.stats[width] += 1
        self._store(basis, z0+z1)
        return True

    @property
    def remaining_signs(self):
        return self.free.bit_count()

    @property
    def complete(self):
        return not self.free or not self.q.phase

    def log_amplitude(self):
        """Return log magnitude and unit phase only for a completed sum."""
        if not self.q.phase:
            return -np.inf, 1.
        if self.free:
            raise AmplitudesUnavailable(
                f"Triple junctions retain {self.remaining_signs} internal signs. "
                "The complete amplitude is unresolved."
            )
        return fsum(self.scales), complex(self.q.phase / abs(self.q.phase))

    def _sweep(self):
        for i in self.order:
            if self.complete:
                break
            if (self.free >> i) & 1 and not self._join(i, self.available):
                return False
        return self.complete

    def _compact(self, space):
        # Keep every weight of a junction that does not fit, then try its
        # neighbors. A later parity constraint can make the same join smaller.
        while not self.complete:
            choices = []
            for i in _bits(self.free):
                cost = sum(len(group) for group in self.incident[i])
                choices.append((cost, self.q.edges[i].bit_count(), i))
            level = None
            for cost, _, i in sorted(choices):
                if level is not None and cost > level:
                    break
                if (self.free >> i) & 1 and self._join(i, space):
                    level = cost
            if level is None:
                break

    def reduce(self):
        """Price the entire sweep on masks before expanding any joined table."""
        trial = deepcopy(self)
        trial._planning = True
        fits = trial._sweep() and trial.peak_bytes <= self.available
        self.sweep_width = trial.peak
        del trial
        if fits and self._sweep():
            return self

        # Preserve the unsummed field in polynomial space. Try local joins
        # first, then allow one table point per original sign. This controls
        # materialization only. No weight is truncated if a join is deferred.
        for points in (1, 2, 4, 8, self.initial_signs):
            self._compact(128 * points)
        return self


def compile_junctions(grid, word):
    height, width, depth = grid.local.shape[:3]
    n = height * width
    if len(word) != n or set(word) - {"0", "1"}:
        raise ValueError("Expected one binary digit per qubit")
    size = int(np.count_nonzero(grid.local[..., 0, 1]))
    # Reserve packed phase rows, incident labels, schedule and a planning copy.
    available = grid.available - grid.nbytes - (size+n+1) * (1024 + 8*((size+8)//8))
    if available < 1024 + 128*size:
        raise AmplitudesUnavailable("Triple junction masks exceed the workspace")
    plan = JunctionPlan(size, available)
    order = []
    q = plan.q
    q.phase = grid.scalar
    signs = [0] * n
    count = 0
    crossings = []

    # The grid contains D_after H D_before or D from Triple's operator fit.
    # Identify exact fitted quarter turns, keeping every other complex phase.
    quarter = {_diagonal(k/2)[1, 1] * _H[0, 0]: k for k in range(-2, 3)}

    def phase(bit, value):
        if bit:
            if value in quarter:
                q.add(bit, quarter[value])
            else:
                plan._store((bit,), np.array([1., value / _H[0, 0]]))

    for t in range(depth):
        for i, matrix in enumerate(grid.local[:, :, t].reshape(n, 2, 2)):
            if matrix[0, 1] == 0:
                if signs[i]:
                    plan._store((signs[i],), matrix.diagonal())
                continue
            phase(signs[i], matrix[0, 1])
            count += 1
            row, col = divmod(i, width)
            # Visit one four-layer group on a wire together before
            # changing rows. Reverse time on alternating columns.
            direction = 1 if col % 2 else -1
            order.append((col, direction * ((t + 2) // 4), row, direction*t, count))
            new = 1 << count
            q.pair(new, signs[i])
            plan.free |= new
            signs[i] = new
            phase(new, matrix[1, 0])
        if 0 < t < depth-1:
            layer = (t-1) % 4
            for i in range(n):
                row, col = divmod(i, width)
                pos, span, step = (col, width, 1) if layer < 2 else (row, height, width)
                if pos % 2 != layer % 2 or pos+1 == span:
                    continue
                x, y = signs[i], signs[i+step]
                q.pair(x, y)
                if layer >= 2 and (row+1) % grid.strip_rows == 0:
                    crossings.append((x, y))

    plan.error = grid.error
    plan.order = [entry[-1] for entry in sorted(order)]
    plan.scales.append(-count * .5 * log(2.))
    for mask, bit in zip(signs, word):
        if mask:
            plan._fix(mask.bit_length()-1, int(bit))
        elif bit == '1':
            plan._scalar(0.)
    plan.initial_signs = plan.free.bit_count()
    for x, y in crossings:
        plan._diamond(x, y)
    return plan
