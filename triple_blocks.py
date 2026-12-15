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


class BlockReadout:
    """A complete one-pass sign sum with shared, output-indexed local responses."""
    term_count = 1

    def __init__(self, layout, phase, output_cz, space):
        self.work_per_term, stored, peak, self.sign_width, steps = layout
        self.workspace_bytes = stored + peak
        self.batch = min((space - stored) // peak, max(1, (4 << 20) // peak))
        self.kernels = [_kernel(*step) for step in steps]
        self.phase = phase
        self.output_cz = output_cz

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
            pending = x.reshape((rows,) + (2,) * (len(perm) - 1)).transpose(perm)
            x = pending.reshape(rows, -1, kernel.shape[1]) @ kernel[index]
            del pending
            if i % 16 == 0:
                scale = np.max(abs(x), axis=(1, 2))
                scale[scale == 0.] = 1.
                x /= scale[:, None, None]
                logs += np.log(scale)
        value = x.reshape(rows) * self.phase
        for a, b in self.output_cz:
            value[(bits[:, a] & bits[:, b]) != 0] *= -1
        mag = abs(value)
        with np.errstate(divide="ignore"):
            return logs + np.log(mag), value / np.where(mag, mag, 1.)

    def log_amplitudes(self, bits, *, progress=None):
        rows = bits.detach().cpu().numpy().astype(np.intp, copy=False)
        results = (self._read(rows[i:i + self.batch], i, progress) for i in range(0, len(rows), self.batch))
        return tuple(torch.as_tensor(np.concatenate(part), device=bits.device) for part in zip(*results))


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
