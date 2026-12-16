"""Triple readout for interfering tetrahedral vertex weights.

A wire sign takes values +1 and -1. Two signs x,y label the four vertices
(x,y,xy). A general two-wire operator supplies a complex weight between any
two vertices. Keep each distinct sign once and sum unobserved signs in a
flat elimination schedule. There are no state sites, bonds or rank splits.
"""

from __future__ import annotations

import heapq
import warnings
from itertools import product
from math import log

import numpy as np
import torch

from .tensor_register import TensorBudgetExceeded

_I = np.eye(2, dtype=complex)
_PAULI = {"I": _I, "X": _I[::-1], "Y": np.array([[0, -1j], [1j, 0]]),
          "Z": np.diag([1, -1])}


def _min_degree(scopes, count, max_width, *, fill=False, slices=None):
    """Eliminate a sign with few remaining neighbors, updating only its neighbors."""
    links = [set() for _ in range(count)]
    for scope in scopes:
        for i in scope:
            links[i].update(scope)
            links[i].discard(i)
    height = [0] * count

    def score(i):
        adj = links[i]
        if not fill:
            return len(adj), i
        # Prefer signs that introduce few new neighbors. Break ties by
        # depth to reduce repeated work when a projector changes.
        if len(adj) >= max_width:
            return max_width**2, len(adj), height[i], i
        return sum(len(adj - links[u]) for u in adj), len(adj), height[i], i

    queue = [score(i) for i in range(count)]
    heapq.heapify(queue)
    order = []
    while queue:
        key = heapq.heappop(queue)
        i = key[-1]
        adj = links[i]
        if adj is None or key != score(i):
            continue
        if len(adj) + 1 > max_width:
            if slices is None:
                return None
            # Only split at a bottleneck. Conditioning a shared sign removes
            # it from every incident weight without linking its neighbors.
            cut = max((*adj, i), key=lambda x: (len(links[x]), -x))
            slices.append(cut)
            for j in links[cut]:
                links[j].remove(cut)
                heapq.heappush(queue, score(j))
            links[cut] = None
            continue
        order.append(i)
        links[i] = None
        for j in adj:
            links[j].discard(i)
            links[j].update(adj)
            links[j].discard(j)
            height[j] = max(height[j], height[i] + 1)
        changed = adj.union(*(links[j] for j in adj)) if fill else adj
        for j in changed:
            heapq.heappush(queue, score(j))
    return order


def _schedule(scopes, order, max_width):
    """Plan broadcasts and sums using labels only, before allocating any tables."""
    loc = {axis: i for i, axis in enumerate(order)}
    buckets = [[] for _ in order]
    instructions = []
    sizes = []
    permutations = []
    for idx, scope in enumerate(scopes):
        keys = tuple(loc[x] for x in scope)
        axes = tuple(sorted(keys))
        permutations.append(tuple(keys.index(k) for k in axes))
        # Fully sliced factors are scalars. Multiply them in the first sum.
        buckets[axes[0] if axes else 0].append((idx, axes))
    for k, entries in enumerate(buckets):
        axes = sorted({x for _, labels in entries for x in labels})
        if len(axes) > max_width:
            return None
        sizes.append(1 << len(axes))
        inputs = [(idx, tuple(2 if x in labels else 1 for x in axes))
                  for idx, labels in entries]
        instructions.append(inputs)
        if len(axes) > 1:
            buckets[axes[1]].append((len(scopes) + k, axes[1:]))
    return sum(sizes), max(sizes), instructions, permutations


def _reduce(inputs, data):
    """Multiply weights on compatible signs and sum both orientations of one sign."""
    values = [data[idx].reshape(-1, *shape) for idx, shape in inputs]
    x = values[0]
    for y in values[1:]:
        x = x * y
    result = x[:, 0] + x[:, 1]
    scale = np.max(np.abs(result.reshape(len(result), -1)), axis=1)
    # A vanishing sum is retained as zero. It has no scale to divide out.
    scale[scale == 0] = 1
    result /= scale.reshape(-1, *([1] * (result.ndim - 1)))
    return result, np.log(scale)


class _TooWide(Exception):
    """The current set of free signs cannot be summed in one pass."""


class _Sweep:
    """Compile a linear sequence of sign eliminations for a set of output probes."""

    def __init__(self, count, fields, probes, temporal, available, paired_order=None, rows=1):
        scopes = [labels for labels, _ in fields] + probes
        max_width = (max(0, available) // 96).bit_length() - 1
        if max_width < 1:
            raise _TooWide
        candidates = []
        for order in (_min_degree(scopes, count, max_width), temporal, paired_order):
            if order is not None:
                result = _schedule(scopes, order, max_width)
                if result is not None:
                    candidates.append(result)
        if not candidates:
            raise _TooWide
        _, self.peak, code, permutations = min(candidates, key=lambda item: item[:2])
        self.base = len(fields)
        self.start = len(scopes)
        self.perm = permutations[self.base:]
        self.data = [None] * (len(scopes) + count)
        self.updates = [[] for _ in self.data]
        self.steps = {}
        self.ends = set(range(self.start, len(self.data)))
        self.offset = 0.0
        varying = set(range(self.base, self.start))
        live = {}
        static_bytes = row_bytes = 0
        # Resolve only terms independent of every query. Keep the remaining
        # instruction offsets, so a changed projector can reuse other sums.
        for out, inputs in enumerate(code, self.start):
            size = 8
            for axis in zip(*(shape for _, shape in inputs)):
                size *= max(axis)
            for idx, _ in inputs:
                self.ends.discard(idx)
            if any(idx in varying for idx, _ in inputs):
                varying.add(out)
                for idx, _ in inputs:
                    self.updates[idx].append(out)
                self.steps[out] = inputs
                row_bytes += size + 8
            else:
                for idx, _ in inputs:
                    live.pop(idx, None)
                live[out] = size
                static_bytes = max(static_bytes, sum(live.values()))
        scratch = 80 * self.peak
        self.row_bytes = row_bytes + scratch + 128 * len(probes)
        self.static_bytes = static_bytes
        self.batch = (available - static_bytes) // self.row_bytes
        if self.batch < rows:
            raise _TooWide
        for i, (_, x) in enumerate(fields):
            self.data[i] = x.transpose(permutations[i])[None]
        for out, inputs in enumerate(code, self.start):
            if out not in varying:
                result, scale = _reduce(inputs, self.data)
                self.data[out] = result
                self.offset += scale.item()
                for idx, _ in inputs:
                    self.data[idx] = None

    def reader(self, batch):
        return _Reader(self, batch)


class _Reader:
    """A query owns its partial sums, so sampling cannot change another query."""

    def __init__(self, sweep, batch):
        self.sweep = sweep
        self.data = sweep.data.copy()
        self.batch = batch
        self.logscale = np.full(batch, sweep.offset)
        self.scales = {}

    def update(self, changes):
        sweep = self.sweep
        dirty = set()
        for i, value in changes:
            idx = sweep.base + i
            axes = (0,) + tuple(j + 1 for j in sweep.perm[i])
            self.data[idx] = value.transpose(axes)
            dirty.update(sweep.updates[idx])
        queue = list(dirty)
        heapq.heapify(queue)
        while queue:
            k = heapq.heappop(queue)
            value, scale = _reduce(sweep.steps[k], self.data)
            self.data[k] = value
            self.logscale += scale - self.scales.get(k, 0)
            self.scales[k] = scale
            for j in sweep.updates[k]:
                if j not in dirty:
                    dirty.add(j)
                    heapq.heappush(queue, j)
        z = np.ones(self.batch, complex)
        for key in sweep.ends:
            z *= self.data[key]
        return self.logscale.copy(), z


class _SlicedSweep:
    """Hold selected signs fixed so one reusable schedule fits the workspace."""

    def __init__(self, count, fields, probes, temporal, available, rows, *,
                 basis_probes=False, progress=None):
        self.basis_probes = basis_probes
        self.progress = progress
        scopes = [scope for scope, _ in fields] + probes
        max_width = (available // (96 * rows)).bit_length() - 1
        for width in range(max_width, 0, -1):
            cuts = []
            order = _min_degree(scopes, count, width, slices=cuts)
            if not cuts:
                continue
            fixed = {axis: i for i, axis in enumerate(cuts)}
            free = {axis: i for i, axis in enumerate(order)}

            def restrict(scope):
                return tuple(free[i] for i in scope if i in free)

            # Treat a weight depending on a fixed sign as a varying input.
            # Its tensor is indexed lazily for each assignment, never copied
            # into a separate register or an array of all assignments.
            constants, varying = [], []
            for scope, x in fields:
                if fixed.keys().isdisjoint(scope):
                    constants.append((restrict(scope), x))
                else:
                    varying.append((scope, x))
            labels = probes + [scope for scope, _ in varying]
            try:
                plan = _Sweep(len(free), constants, list(map(restrict, labels)),
                              restrict(temporal), available,
                              range(len(free)), rows)
            except _TooWide:
                continue
            self.fixed = tuple(fixed)
            self.inner = plan
            self.peak, self.batch = plan.peak, plan.batch
            self.weights = [x[None] for _, x in varying]
            self.axes = [tuple(fixed.get(i) for i in scope) for scope in labels]
            self.incident = [[] for _ in cuts]
            for i, axes in enumerate(self.axes):
                for axis in axes:
                    if axis is not None:
                        self.incident[axis].append(i)
            break
        else:
            # Even the partial-sum cache is too large. A single assignment
            # needs only one complex accumulator per row.
            self.fixed = tuple(range(count))
            self.inner = None
            self.peak, self.batch = 1, rows
            self.weights = [x[None] for _, x in fields]
            self.axes = probes + [scope for scope, _ in fields]
        qualifier = "up to " if basis_probes else ""
        warnings.warn(f"Triple is streaming {qualifier}2^{len(self.fixed)} sign assignments "
                      "to fit the workspace. Readout may take exponential time.",
                      RuntimeWarning, stacklevel=3)

    def reader(self, batch):
        return _SlicedReader(self, batch)


class _SlicedReader:
    def __init__(self, sweep, batch):
        self.sweep, self.batch = sweep, batch
        self.probes = [None] * (len(sweep.axes) - len(sweep.weights))

    def update(self, changes):
        for i, value in changes:
            self.probes[i] = value
        sweep = self.sweep
        values = self.probes + sweep.weights
        total = np.zeros(self.batch, complex)
        scale = np.full(self.batch, -np.inf)
        for level, z in self._partials(values):
            # Sum complex amplitudes before taking a magnitude. Per-slice
            # logarithms can differ by more than the exponent range.
            level = np.where(z == 0, -np.inf, level)
            peak = np.maximum(scale, level)
            safe = np.where(np.isneginf(peak), 0, peak)
            total *= np.exp(scale - safe)
            total += z * np.exp(level - safe)
            scale = np.where(total == 0, -np.inf, peak)
        mag = np.where(total == 0, 1, abs(total))
        return np.where(total == 0, 0, scale + np.log(mag)), total / mag

    def _partials(self, values):
        sweep = self.sweep
        bits = [0] * len(sweep.fixed)
        free = []
        for i, sign in enumerate(sweep.fixed):
            if sweep.basis_probes:
                # A prefix sampler has one unary probe per sign. Only skip
                # assignments whose factor vanishes for the entire batch.
                probe = values[sign]
                if not probe[:, 1].any():
                    continue
                if not probe[:, 0].any():
                    bits[i] = 1
                    continue
            free.append(i)
        if sweep.inner is None:
            for step, assignment in enumerate(product((0, 1), repeat=len(free)), 1):
                if sweep.progress:
                    sweep.progress(step, len(free))
                for i, bit in zip(free, assignment):
                    bits[i] = bit
                z, level = np.ones(self.batch, complex), np.zeros(self.batch)
                for axes, value in zip(sweep.axes, values):
                    term = value[(slice(None), *(bits[i] for i in axes))]
                    mag = np.where(term == 0, 1, abs(term))
                    level += np.log(mag)
                    z *= term / mag
                yield level, z
            return

        # Consecutive Gray-code assignments differ on one sign. Carry the
        # reader forward and touch only the weights incident on that sign.
        reader = sweep.inner.reader(self.batch)

        def term(i):
            key = tuple(slice(None) if j is None else bits[j] for j in sweep.axes[i])
            return i, values[i][(slice(None), *key)]

        if sweep.progress:
            sweep.progress(1, len(free))
        yield reader.update(map(term, range(len(values))))
        for step in range(1, 1 << len(free)):
            if sweep.progress:
                sweep.progress(step + 1, len(free))
            axis = free[(step & -step).bit_length() - 1]
            bits[axis] ^= 1
            yield reader.update(map(term, sweep.incident[axis]))


class VertexField:
    """A flat field on the input and output vertices of learned operators."""

    plan = None

    def __init__(self, n, gates, budget, *, reversible=False):
        self.n, self.budget = n, budget
        self.reversible = reversible
        self.fields = []
        self.outputs = list(range(n))
        self.retired = []
        self.rotations = np.tile(_I, (n, 1, 1))
        self.nbytes = self.rotations.nbytes
        self._sweeps = {}
        self._norm = None
        ready = set()
        # Axis IDs are local to the field. A diagonal action needs no lift.
        # Otherwise the new sign is independent until its old one is summed.
        def add(labels, values):
            # Stop building a resident field as soon as replay is needed.
            self.nbytes += values.nbytes + 8 * len(labels)
            if self.nbytes > self.budget:
                self._fail()
            self.fields.append((tuple(labels), values.reshape((2,) * len(labels))))

        def apply_local(q):
            matrix = self.rotations[q]
            x = self.outputs[q]
            if q not in ready:
                add([x], matrix[:, 0].copy())
                ready.add(q)
            elif matrix[0, 1] == matrix[1, 0] == 0:
                if not np.array_equal(matrix, _I):
                    add([x], matrix.diagonal().copy())
            else:
                self.retired.append(x)
                self.outputs[q] = n + len(self.retired) - 1
                add([self.outputs[q], x], matrix.copy())
            self.rotations[q] = _I

        for a, b, op in gates:
            matrix = op.numpy()
            if b < 0:
                self.rotations[a] = matrix @ self.rotations[a]
                continue
            apply_local(a)
            apply_local(b)
            x, y = self.outputs[a], self.outputs[b]
            # Vertex numbers are 2*a+b. Share an input sign with its
            # output exactly when every nonzero transition preserves it.
            dst, src = np.nonzero(matrix)
            changes = int(np.bitwise_or.reduce(dst ^ src, initial=0))
            labels = []
            for q, bit in ((a, 2), (b, 1)):
                if changes & bit:
                    self.retired.append(self.outputs[q])
                    self.outputs[q] = n + len(self.retired) - 1
                    labels.append(self.outputs[q])
            if changes == 0:
                add([x, y], matrix.diagonal())
            elif changes == 3:
                add([*labels, x, y], matrix)
            else:
                weights = np.zeros((2, 4), complex)
                weights[(dst & changes) // changes, src] = matrix[dst, src]
                add([*labels, x, y], weights)
        for q in range(n):
            if q not in ready:
                apply_local(q)
        self.size = n + len(self.retired)

    def _fail(self):
        raise TensorBudgetExceeded(
            f"Triple operator or input storage exceeds SMQ_TENSOR_MB={self.budget >> 20}."
        )

    def _sweep(self, paired, *, probabilities=False, workspace=None):
        key = paired, probabilities, workspace
        if key in self._sweeps:
            return self._sweeps[key]
        if probabilities:
            # A reversible history is unique for each output. Its phase
            # cancels against itself, so only one copy of its signs exists.
            assert self.reversible and not paired
            fields = [(labels, abs(v)**2) for labels, v in self.fields]
        else:
            fields = list(self.fields)
        order = self.retired + self.outputs
        m = self.size
        paired_order = None
        if paired:
            # A ket and its conjugate share a measured wire. Price removing
            # the two signs together as one complete tetrahedral vertex.
            base = _min_degree([labels for labels, _ in fields], m,
                               (self.budget // 96).bit_length() // 2, fill=True)
            if base is not None:
                paired_order = [q for i in base for q in (i, i + m)]
            fields.extend((tuple(i + m for i in scope), values.conj())
                          for scope, values in self.fields)
            probes = [(q, q + m) for q in self.outputs]
            # Sum both histories before introducing the changing readout
            # fields. This keeps constant work outside the sampling loop.
            order = (self.retired + [i + m for i in self.retired] +
                     self.outputs + [i + m for i in self.outputs])
        else:
            probes = [(q,) for q in self.outputs]
        self._sweeps.clear()
        count = m * (1 + paired)
        rows = 2 if paired or probabilities else 1
        available = self.budget - self.nbytes * rows
        if workspace is not None:
            available = min(available, workspace - self.nbytes * (rows - 1))
        if available < rows * (128 * self.n + 192):
            self._fail()
        try:
            sweep = _Sweep(count, fields, probes, order, available, paired_order, rows)
        except _TooWide:
            if workspace is not None:
                # Selected Triple amplitudes must fit in one sweep. Slicing
                # can multiply the work by 2**cuts even for one output.
                raise TensorBudgetExceeded("Triple amplitude sweep exceeds the workspace") from None
            sweep = _SlicedSweep(count, fields, probes, order, available, rows)
        self._sweeps[key] = sweep
        return sweep

    def _effect(self, q, matrix):
        r = self.rotations[q]
        return (r.conj().T @ matrix @ r).T[None]

    def _reader(self, batch=1, *, workspace=None):
        sweep = self._sweep(True, workspace=workspace)
        if batch > sweep.batch:
            self._fail()
        reader = sweep.reader(batch)
        scale, value = reader.update((q, self._effect(q, _I)) for q in range(self.n))
        if value[0].real <= 0 or not np.isfinite(value[0].real):
            raise ValueError("Invalid norm for Triple vertex field")
        self._norm = scale[0] + log(value[0].real)
        return reader

    @property
    def log_norm2(self):
        if self._norm is None:
            self._reader()
        return self._norm

    def log_amplitudes(self, rows, *, workspace=None):
        if self._norm is None and workspace is not None:
            self._reader(workspace=workspace)
        norm = self.log_norm2 * 0.5
        sweep = self._sweep(False, workspace=workspace)
        mags, phases = [], []
        for group in rows.split(sweep.batch):
            bits = group.detach().cpu().numpy().astype(np.intp, copy=False)
            reader = sweep.reader(len(bits))
            scale, z = reader.update((i, r[bits[:, i]]) for i, r in enumerate(self.rotations))
            with np.errstate(divide="ignore"):
                mags.append(scale + np.log(abs(z)) - norm)
            phases.append(np.where(z == 0, 1, z))
        return tuple(torch.from_numpy(np.concatenate(x)).to(rows.device) for x in (mags, phases))

    @property
    def readout_batch(self):
        return self._sweep(not self.reversible, probabilities=self.reversible).batch // 2

    def conditionals(self, bits):
        batch = len(bits)
        if self.reversible:
            reader = self._sweep(False, probabilities=True).reader(2 * batch)
            reader.update((i, (abs(r)**2).sum(0, keepdims=True))
                          for i, r in enumerate(self.rotations))
        else:
            reader = self._reader(2 * batch)
        previous = []
        for i in range(bits.size(1)):
            r = self.rotations[i]
            projectors = abs(r)**2 if self.reversible else r[:, :, None] * r.conj()[:, None, :]
            trial = np.repeat(projectors, batch, axis=0)
            scales, z = reader.update([*previous, (i, trial)])
            with np.errstate(divide="ignore"):
                levels = (scales + np.log(np.maximum(z.real, 0))).reshape(2, batch)
            peak = levels.max(axis=0)
            weights = np.exp(levels - np.where(np.isneginf(peak), 0, peak))
            weights /= np.where(weights.sum(axis=0) == 0, 1, weights.sum(axis=0))
            weights = weights.clip(min=1e-12)
            weights /= weights.sum(axis=0)
            yield torch.from_numpy(np.log(weights.T)).to(bits.device, torch.float32)
            choice = bits[:, i].detach().cpu().numpy().astype(np.intp, copy=False)
            previous = [(i, projectors[np.tile(choice, 2)])]

    def expectations(self, strings):
        """Stream sparse Pauli products in physical wire order."""
        reader = self._reader()
        before = {}
        for labels in strings:
            changes = ((i, self._effect(i, _PAULI[labels.get(i, "I")]))
                       for i in before.keys() | labels.keys() if before.get(i) != labels.get(i))
            scale, value = reader.update(changes)
            yield float(value[0].real * np.exp(scale[0] - self._norm)) if value[0].real else 0.
            before = labels

    def observables(self, device):
        def strings():
            for i in range(self.n):
                for label in "XYZ":
                    yield {i: label}
                yield {i: "Z", (i + 1) % self.n: "Z"} if self.n > 1 else {}

        return torch.tensor(list(self.expectations(strings())), dtype=torch.float32,
                            device=device).reshape(1, self.n, 4)
