"""Batched interference readout across neighboring wires in Triple.

Inside a block the local matrices and CZ signs are applied in circuit order.
Across blocks, a CZ passes one bit from the earlier block to the later one.
Both values of every bit are summed before the answer is returned.
"""
from collections import Counter

import numpy as np
import torch


def _pairs(n, links):
    """Keep frequent interactions internal, with deterministic tie breaking."""
    free = set(range(n))
    blocks = []
    for a, b in sorted(links, key=lambda edge: (-links[edge], edge)):
        if a in free and b in free:
            blocks.append((a, b))
            free.difference_update((a, b))
    blocks.extend((q,) for q in sorted(free))
    return blocks


def _layout(n, ops, blocks, space, work):
    """Price all live boundaries and response matrices before allocating any."""
    owner = [None] * n
    for i, block in enumerate(blocks):
        for axis, q in enumerate(block):
            owner[q] = i, axis
    gates = [[] for _ in blocks]
    incoming = [[] for _ in blocks]
    outgoing = [[] for _ in blocks]
    for edge, (a, b, op) in enumerate(ops):
        i, axis = owner[a]
        if b < 0:
            gates[i].append((axis, op, None))
            continue
        j, other = owner[b]
        if i == j:
            gates[i].append((axis, None, None))
            continue
        gates[i].append((axis, None, i < j))
        gates[j].append((other, None, j < i))
        incoming[max(i, j)].append(edge)
        outgoing[min(i, j)].append(edge)

    active, steps = [], []
    total = stored = width = peak = 0
    for block, local, before, after in zip(blocks, gates, incoming, outgoing, strict=True):
        p, q = len(before), len(after)
        remaining = len(active) - p
        # Each output pattern on the block selects a 2**p by 2**q map.
        if max(len(block) + p + q, len(active) + q) > work.bit_length():
            return None
        size = 1 << (len(block) + p + q)
        total += (1 << (len(active) + q)) + len(local) * size
        stored += 16 * size
        width = max(width, len(active), p + q)
        # Two copies of the incoming labels when reordering, selected
        # kernels, the new boundary and its real normalization buffer.
        peak = max(peak, 32 * (1 << len(active)) + 24 * (1 << (remaining + q)) + 48 * size)
        if total > work or stored + peak > space:
            return None
        consumed = set(before)
        keep = [edge for edge in active if edge not in consumed]
        perm = (0,) + tuple(1 + active.index(edge) for edge in keep + before)
        steps.append((block, local, perm, p, q))
        active = keep + after
    return total, stored, peak, width, steps


def _kernel(block, gates, perm, p, q):
    """Tabulate a local response for all outputs and all incident signs."""
    m = len(block)
    state = np.zeros((2,) * m, dtype=np.complex128)
    state.flat[0] = 1.
    incoming, outgoing = [], []
    for wire, matrix, emit in gates:
        axis = wire - m
        if matrix is not None:
            state = np.moveaxis(np.moveaxis(state, axis, -1) @ matrix.T, -1, axis)
        elif emit is None:
            state[..., 1, 1] *= -1
        else:
            # A crossing CZ contributes (-1)**(x*y). At the source keep
            # both x sectors. At the destination apply Z**x to y.
            position = len(incoming) + len(outgoing)
            state = np.stack((state, state))
            local = np.moveaxis(state, axis, -1)
            if emit:
                local[0, ..., 1] = 0
                local[1, ..., 0] = 0
                outgoing.append(position)
            else:
                local[1, ..., 1] *= -1
                incoming.append(position)
    axes = tuple(range(p + q, p + q + m)) + tuple(p + q - 1 - i for i in incoming + outgoing)
    response = state.transpose(axes).reshape(1 << m, 1 << p, 1 << q)
    return block, perm, np.ascontiguousarray(response)


class _Prefixes:
    """A sorted batch represented by the first difference of each adjacent pair."""

    def __init__(self, codes):
        steps, rows = codes.shape
        self.order = np.lexsort(codes[::-1])
        ordered = codes.T[self.order]
        different = np.empty((rows - 1, steps + 1), dtype=bool)
        np.not_equal(ordered[1:], ordered[:-1], out=different[:, :-1])
        different[:, -1] = True  # identical words remain together through the last step
        self.common = different.argmax(axis=1)
        splits = np.bincount(self.common, minlength=steps + 1)
        self.sizes = np.r_[1, 1 + np.cumsum(splits[:-1])]

    def advance(self, stop):
        """Fork a partial sum only at the first block where two words differ."""
        starts = np.array([0])
        for i in range(stop):
            parents = None
            if self.sizes[i + 1] != len(starts):
                children = np.r_[0, 1 + np.flatnonzero(self.common <= i)]
                parents = np.searchsorted(starts, children, side="right") - 1
                starts = children
            yield parents, self.order[starts]

    def restore(self, stop):
        ids = np.empty(len(self.order), dtype=np.intp)
        ids[self.order] = np.r_[0, np.cumsum(self.common < stop)]
        return ids


def _apply(x, perm, kernel, index):
    if perm is not None:
        x = x.reshape((len(x),) + (2,) * (len(perm) - 1)).transpose(perm)
    return x.reshape(len(x), -1, kernel.shape[1]) @ kernel[index]


def _normalize(x, logs):
    scale = np.max(abs(x), axis=(1, 2))
    scale[scale == 0.] = 1.
    x /= scale[:, None, None]
    logs += np.log(scale)


class BlockReadout:
    """A complete one-pass sign sum with shared, output-indexed local responses."""
    term_count = 1

    def __init__(self, layout, phase, output_cz, space):
        self.work_per_term, stored, peak, self.sign_width, steps = layout
        self.workspace_bytes = stored + peak
        self.batch = min((space - stored) // peak, max(1, (4 << 20) // peak))
        self._space, self._peak = space - stored, peak
        # Input decoding, sort keys, split metadata and output scalars.
        self._query_bytes = 24 * sum(len(step[0]) for step in steps) + 256
        self.query_batch = max(1, (self._space - peak * self.batch) // self._query_bytes)
        self.kernels = [_kernel(*step) for step in steps]
        self.phase = phase
        self.output_cz = output_cz

    def _half(self, codes, paths, stop, reverse, progress):
        """Sweep to the chosen cut, keeping one row per distinct partial output."""
        x = np.ones((1, 1), dtype=np.complex128)
        logs = np.zeros(1)
        undo = None
        for j, (parents, words) in enumerate(paths.advance(stop)):
            if progress is not None:
                step = len(self.kernels) - stop + j if reverse else j
                progress(0, 0, 0, step, len(self.kernels))
            if parents is not None:
                x, logs = x[parents], logs[parents]
            i = -1 - j if reverse else j
            _, perm, kernel = self.kernels[i]
            index = codes[i, words]
            if reverse:
                # Reverse the axis shuffle after applying the transposed
                # response. The amplitude sum is bilinear, with no conjugation.
                x = _apply(x, undo, kernel.swapaxes(1, 2), index)
                undo = np.argsort(perm)
            else:
                x = _apply(x, perm, kernel, index)
            if (j + 1) % 16 == 0:
                _normalize(x, logs)
        if undo is not None:
            x = x.reshape((len(x),) + (2,) * (len(undo) - 1)).transpose(undo)
        return x.reshape(len(x), -1), logs, paths.restore(stop)

    def _shared(self, bits, progress):
        """Find a low-work meeting point using the actual requested outputs."""
        rows = len(bits)
        space = self._space - rows * self._query_bytes
        if rows < 2 or space < 4 * self._peak:
            return None
        codes = np.array([bits[:, b[0]] if len(b) == 1 else 2 * bits[:, b[0]] + bits[:, b[1]]
                          for b, _, _ in self.kernels])
        left, right = _Prefixes(codes), _Prefixes(codes[::-1])
        a, b = left.sizes, right.sizes[::-1]
        # At each cut price both sweeps, reordering their live values and
        # doing one final dot product per requested pair.
        width = np.array([1 << (len(p) - 1) for _, p, _ in self.kernels] + [1], dtype=float)
        work = width[:-1] * np.array([k.shape[2] for _, _, k in self.kernels])
        forward = np.r_[0, np.cumsum((work + width[:-1]) * a[1:])]
        backward = np.r_[np.cumsum(((work + width[1:]) * b[:-1])[::-1])[::-1], 0]
        cost = forward + backward + rows * width
        # Reserve room for both frontiers, including copies when paths split.
        fits = a + b <= space // (2 * self._peak)
        candidates = np.flatnonzero(fits & (cost < rows * work.sum()))
        if not len(candidates):
            return None
        cut = candidates[cost[candidates].argmin()]
        x, lx, i = self._half(codes, left, cut, False, progress)
        y, ly, j = self._half(codes, right, len(self.kernels) - cut, True, progress)
        if len(x) * len(y) <= rows:
            value = (x @ y.T)[i, j]
        else:
            # A sparse request need never allocate the Cartesian product.
            value = np.array([x[u] @ y[v] for u, v in zip(i, j)])
        return self._finish(bits, value, lx[i] + ly[j])

    def _read(self, bits, offset, progress):
        rows = len(bits)
        x = np.ones((rows, 1), dtype=np.complex128)
        logs = np.zeros(rows)
        for i, (block, perm, kernel) in enumerate(self.kernels, 1):
            if progress is not None:
                progress(offset, 0, 0, i - 1, len(self.kernels))
            index = bits[:, block[0]]
            if len(block) == 2:
                index = 2 * index + bits[:, block[1]]
            x = _apply(x, perm, kernel, index)
            if i % 16 == 0:
                _normalize(x, logs)
        return self._finish(bits, x.reshape(rows), logs)

    def _finish(self, bits, value, logs):
        value *= self.phase
        for a, b in self.output_cz:
            value[(bits[:, a] & bits[:, b]) != 0] *= -1
        mag = abs(value)
        with np.errstate(divide="ignore"):
            return logs + np.log(mag), value / np.where(mag, mag, 1.)

    def log_amplitudes(self, bits, *, progress=None):
        rows = bits.detach().cpu().numpy().astype(np.uint8, copy=False)
        shared = self._shared(rows, progress)
        if shared is None:
            results = (self._read(rows[i:i + self.batch], i, progress) for i in range(0, len(rows), self.batch))
            shared = tuple(np.concatenate(part) for part in zip(*results))
        return tuple(torch.as_tensor(part, device=bits.device) for part in shared)


def compile_blocks(n, ops, phase, output_cz, space, work):
    """Compare complete sweeps before building any response matrices."""
    links = Counter((min(a, b), max(a, b)) for a, b, _ in ops if b >= 0)
    if not links:
        return None
    stride = max(b - a for a, b in links)
    best = None
    for groups in (_pairs(n, links), [(q,) for q in range(n)]):
        for step in dict.fromkeys((stride, 1)):
            order = sorted(groups, key=lambda block: (block[0] % step, block[0] // step))
            candidate = _layout(n, ops, order, space, work)
            if candidate is not None and (best is None or candidate[:3] < best[:3]):
                best = candidate
                work = best[0]
    return None if best is None else BlockReadout(best, phase, output_cz, space)
