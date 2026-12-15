"""Batched interference readout across neighboring wires in Triple.

Inside a block the local matrices and CZ signs are applied in circuit order.
Across blocks, a CZ passes one bit from the earlier block to the later one.
Every kept crossing has its own independent sign. Optional one-pass
projection replaces selected crossings with local unitary factors.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from .triple_parity import _MAX_LOG_ERROR


# Smallest tested radius that recovered the complex reference in
# work/rcs_depth20. Only balanced mixers close to the pi/4 grid qualify.
_MIXER_RADIUS = 2 * float(np.finfo(np.float32).eps)


def _fit_mixer(matrix):
    turns = np.rint(np.angle(matrix) * (4 / np.pi))
    # The two rows of the candidate must be orthogonal.
    if (turns[0, 0] + turns[1, 1] - turns[0, 1] - turns[1, 0]) % 8 != 4:
        return matrix, 0.
    fitted = np.exp(.25j * np.pi * turns) / np.sqrt(2.)
    error = float(np.linalg.norm(matrix - fitted))
    return (fitted, error) if error <= _MIXER_RADIUS else (matrix, 0.)


def _fit_permutation(matrix):
    """Fit X**flip times a diagonal unitary, retaining both complex phases."""
    flip = int(abs(matrix[1, 0]) > abs(matrix[0, 0]))
    values = (matrix[::-1] if flip else matrix).diagonal()
    if min(abs(values)) < .5:
        return None
    fitted = np.diag(values / abs(values))
    if flip:
        fitted = fitted[::-1]
    error = float(np.linalg.norm(matrix - fitted))
    return (fitted, flip, error) if error <= 1e-6 else None


def _project_pairs(n, ops):
    """Project matched CZs jointly, before replacing individual crossings.

    Each wire carries its local product since the last open crossing.
    Only a CZ at the top of both stacks can close, in either wire order.
    """
    stacks = [[] for _ in range(n)]
    identity = np.eye(2, dtype=complex)
    local = [identity] * n
    opened = {}
    mixers = {}
    phase, pairs, bound = 1., 0, 0.
    for i, (a, b, op) in enumerate(ops):
        if b < 0:
            # Predicted operators are interned. Charge every occurrence.
            if id(op) not in mixers:
                mixers[id(op)] = _fit_mixer(op)
            matrix, error = mixers[id(op)]
            local[a] = matrix @ local[a]
            bound += error
            continue
        if stacks[a] and stacks[b] and stacks[a][-1] == stacks[b][-1]:
            left, right, u, v = opened[stacks[a][-1]]
            first, second = _fit_permutation(local[left]), _fit_permutation(local[right])
            if first is not None and second is not None:
                x, flip_x, dx = first
                y, flip_y, dy = second
                # (-1)^(ab + (a xor x)(b xor y)) = (-1)^(ay + bx + xy).
                # A flip acts on the other input's column. Two flips also
                # change the global sign, which matters for amplitudes.
                if flip_y:
                    x[:, 1] *= -1
                if flip_x:
                    y[:, 1] *= -1
                if flip_x and flip_y:
                    phase = -phase
                local[left], local[right] = x @ u, y @ v
                del opened[stacks[a].pop()]
                stacks[b].pop()
                pairs += 1
                bound += dx + dy
                continue
        opened[i] = a, b, local[a], local[b]
        stacks[a].append(i)
        stacks[b].append(i)
        local[a] = local[b] = identity

    if not pairs or bound > np.expm1(_MAX_LOG_ERROR):
        return None
    # CZ scalar phases have already been extracted by _split_output.
    remaining = []
    for a, b, u, v in opened.values():
        remaining.extend(((a, -1, u), (b, -1, v), (a, b, 1.)))
    remaining.extend((q, -1, matrix) for q, matrix in enumerate(local))
    return remaining, phase, pairs, bound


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


def _resolve_links(n, ops):
    """Resolve CZ controls that are still separable and in a basis state."""
    local = [np.array([1., 0.], complex)] * n
    z = np.diag([1., -1.])
    remaining = []
    resolved, bound = 0, 0.
    for a, b, op in ops:
        if b < 0:
            if local[a] is not None:
                local[a] = op @ local[a]
            remaining.append((a, b, op))
            continue
        for control, target in ((a, b), (b, a)):
            state = local[control]
            if state is None:
                continue
            small = min(abs(state[0]), abs(state[1]))
            if small > 8 * np.finfo(float).eps:
                continue
            # Charge the maximum difference between I and Z on the tiny
            # residual component. The global CZ phase is already factored out.
            bound += 2 * small
            resolved += 1
            if abs(state[1]) > abs(state[0]):
                remaining.append((target, -1, z))
                if local[target] is not None:
                    local[target] = z @ local[target]
            break
        else:
            local[a] = local[b] = None
            remaining.append((a, b, op))
    return remaining, resolved, float(bound)


def _project_links(n, ops, blocks, work, *, shortest_first=False):
    """Choose independent temporal signs under a one-sweep work estimate.

    Each incident sign doubles a local response. A sign between blocks a
    and b also doubles every boundary it spans. Offer one sign per wire
    pair before adding more, or fill shorter spans first on a strip.
    """
    owner = [0] * n
    for i, group in enumerate(blocks):
        for wire in group:
            owner[wire] = i
    links = {}
    local = [0] * len(blocks)
    for idx, (a, b, _) in enumerate(ops):
        local[owner[a]] += 1
        if b >= 0 and owner[a] != owner[b]:
            local[owner[b]] += 1
            links.setdefault((min(a, b), max(a, b)), []).append(idx)
    # Split the work estimate between sweeping and tabulating the responses.
    per_block = max(1, work // (2 * len(blocks)))
    capacity = per_block.bit_length() - 1
    degree = [max(0, (per_block // max(1, count)).bit_length() - 1 - len(group))
              for group, count in zip(blocks, local)]
    spans = {pair: sorted(owner[q] for q in pair) for pair in links}
    order = sorted(links, key=lambda pair: (spans[pair][1] - spans[pair][0], pair))
    load = [0] * len(blocks)
    kept = Counter()
    while order:
        again = []
        for pair in order:
            a, b = spans[pair]
            room = min(degree[a], degree[b], capacity - max(load[a:b + 1]))
            if room <= 0:
                continue
            count = min(room, len(links[pair])) if shortest_first else 1
            degree[a] -= count
            degree[b] -= count
            for j in range(a, b + 1):
                load[j] += count
            kept[pair] += count
            if not shortest_first and kept[pair] < len(links[pair]):
                again.append(pair)
        order = again

    projected = {}
    for pair, occurrences in links.items():
        # Spread the independent signs over time. Project each remaining CZ
        # onto a single unitary product, alternating the two orientations.
        k = kept[pair]
        retain = {(2 * i + 1) * len(occurrences) // (2 * k) for i in range(k)}
        orientation = 1
        for j, idx in enumerate(occurrences):
            if j not in retain:
                projected[idx] = orientation
                orientation = -orientation
    return projected


def _strip_orders(n, stride, links, work):
    """Sweep adjacent rows together, reversing direction on alternate strips."""
    rows = (n + stride - 1) // stride
    if not 1 < rows <= stride:
        return
    # Price a column of repeated links against the per-wire sign capacity.
    capacity = max(1, work // (2 * n)).bit_length() - 1
    max_height = max(2, capacity // max(links.values()))
    for height in range(2, min(rows, max_height) + 1):
        def position(q):
            y, x = divmod(q, stride)
            strip = y // height
            return strip, -x if strip % 2 else x, y

        yield [(q,) for q in sorted(range(n), key=position)]


def _frontier_orders(n, links, stride, space):
    """Look ahead across two neighboring columns before projecting any links."""
    rows = (n + stride - 1) // stride
    if not 1 < rows <= stride:
        return
    wires = sorted(range(n), key=lambda q: (q % stride, q // stride))
    position = {q: i for i, q in enumerate(wires)}
    neighbors = [{} for _ in wires]
    for (a, b), count in links.items():
        i, j = position[a], position[b]
        neighbors[i][j] = neighbors[j][i] = count
    degrees = [sum(row.values()) for row in neighbors]
    # A consumed set determines the open links. Keep its cheapest ordering
    # and compare alternatives by peak live signs, then total sweep work.
    paths = {0: (0, 0, 0, ())}
    # This search prices symbolic boundaries. A tiled section can carry
    # another boundary's worth of unchanged signs outside its working set.
    limit = 2 * (space // 16).bit_length()
    for _ in wires:
        candidates = {}
        for mask, (peak, cost, live, path) in paths.items():
            # First wire in column order that has not yet been consumed.
            start = (mask ^ (mask + 1)).bit_length() - 1
            for i in range(start, min(n, start + 2 * rows)):
                if mask >> i & 1:
                    continue
                before = sum(count for j, count in neighbors[i].items() if mask >> j & 1)
                after = degrees[i] - before
                opened = live + after - before
                if opened > limit:
                    continue
                key = mask | (1 << i)
                score = max(peak, opened), cost + (1 << (live + after)), opened
                if key not in candidates or score < candidates[key][:3]:
                    candidates[key] = (*score, path + ((wires[i], opened),))
        if not candidates:
            return
        paths = dict(sorted(candidates.items(), key=lambda item: item[1])[:rows])
    peak, _, _, path = next(iter(paths.values()))
    yield [(q,) for q, _ in path]
    # Fuse the operations on either side of a peak. Their shared signs
    # stay inside the pair and the largest intermediate need never exist.
    fused = []
    steps = iter(path)
    for q, opened in steps:
        fused.append((q, next(steps)[0]) if opened == peak and peak else (q,))
    yield fused


@dataclass(frozen=True)
class _Window:
    """A run of blocks whose unchanged signs index disjoint slices."""
    fixed: int
    enter: tuple
    leave: tuple
    steps: list


@dataclass(frozen=True)
class _LocalSum:
    """Sum sign assignments within one section that has no unchanged axis."""
    fixed: int
    source: tuple
    target: tuple
    steps: list
    extra_work: int


def _local_sum(rows, incoming, start, space, allowance):
    # Both endpoints must survive the sum. Reserve a permutation copy,
    # the next boundary and a possible copy of the sliced local response.
    endpoints = (16 << len(rows[0])) + (16 << len(rows[-1]))
    response = max(16 << len(set(a) ^ set(b)) for a, b in zip(rows, rows[1:]))
    free = space - endpoints - response
    if free < 48:
        return None
    cap = (free // 48).bit_length() - 1
    last = {edge: i for i, row in enumerate(rows) for edge in row}
    fixed = {}
    for row in rows:
        # When the live table overflows, pin the signs that will remain
        # open longest. Their values are shared by both incident kernels.
        active = [edge for edge in row if edge not in fixed]
        if len(active) > cap:
            active.sort(key=last.get, reverse=True)
            for edge in active[:len(active) - cap]:
                fixed[edge] = len(fixed)
    def indices(edges):
        # The last index of the assignment tuple holds slice(None).
        return tuple(fixed.get(edge, -1) for edge in edges)

    steps = []
    extra = peak = 0
    for i, (a, b) in enumerate(zip(rows, rows[1:]), start):
        labels = set(a) | set(b)
        extra += (1 << len(labels.union(fixed))) - (1 << len(labels))
        if extra > allowance:
            return None
        before = incoming[i]
        after = [edge for edge in b if edge not in a]
        live = [edge for edge in a if edge not in fixed]
        used = [edge for edge in before if edge not in fixed]
        keep = [edge for edge in live if edge not in used]
        perm = tuple(live.index(edge) for edge in keep + used)
        width = sum(edge not in fixed for edge in b)
        steps.append((i, perm, (2,) * width, indices(before + after), 1 << len(used)))
        peak = max(peak, (32 << len(live)) + (16 << width))
    window = _LocalSum(len(fixed), indices(rows[0]), indices(rows[-1]), steps, extra)
    return window, endpoints + peak + response


def _tile_schedule(live, incoming, space, start=0, *, extra_work=None):
    """Split only oversized regions, reserving their endpoints during recursion.

    Edge IDs are unique per encounter. An ID present at both ends cannot
    have been consumed or changed anywhere in between, even if the two
    wires interact again. Fixing it never requires resumming a prefix.
    """
    # Allow input and result plus half a permutation copy (16+16+8 bytes
    # per entry). A larger copy needs its own single-step window below.
    cap = (space // 40).bit_length() - 1
    if max(len(live[0]), len(live[-1])) > cap:
        return None
    steps = []
    peak = windows = i = 0
    while i + 1 < len(live):
        a, b = live[i:i + 2]
        scratch = max((32 << len(a)) + (16 << len(b)), 24 << len(b))
        if len(b) <= cap and scratch <= space:
            before = incoming[start + i]
            keep = tuple(j for j, edge in enumerate(a) if edge not in before)
            perm = keep + tuple(a.index(edge) for edge in before)
            steps.append((start + i, perm, (2,) * len(b)))
            peak = max(peak, scratch)
            i += 1
            continue

        j = i + 1
        while len(live[j]) > cap:
            j += 1
        b = live[j]
        # Equal widths can reuse the source buffer one slice at a time.
        endpoints = (16 << len(a)) + (0 if len(a) == len(b) else 16 << len(b))
        remaining = space - endpoints
        child_cap = (remaining // 40).bit_length() - 1
        needed = max(map(len, live[i:j + 1])) - child_cap
        common = tuple(edge for edge in a if edge in b)[:needed]
        if not common:
            if extra_work is None:
                return None
            local = _local_sum(live[i:j + 1], incoming, start + i, space, extra_work)
            if local is None:
                return None
            window, scratch = local
            steps.append(window)
            extra_work -= window.extra_work
            peak = max(peak, scratch)
            windows += 1
            i = j
            continue

        def leading(row):
            return (tuple(row.index(edge) for edge in common) +
                    tuple(k for k, edge in enumerate(row) if edge not in common))

        reduced = [tuple(edge for edge in row if edge not in common) for row in live[i:j + 1]]
        child = _tile_schedule(reduced, incoming, remaining, start + i)
        if child is None:
            return None
        substeps, scratch, nested = child
        steps.append(_Window(len(common), leading(a), tuple(np.argsort(leading(b))), substeps))
        peak = max(peak, endpoints + scratch)
        windows += 1 + nested
        i = j
    return steps, peak, windows


def _layout(n, ops, blocks, space, work, projected=None, *, tiled=False, cycles=1, on_demand=False):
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
        if projected and edge in projected:
            # CZ = sum_s exp(-isπ/4) S^s x S^s / sqrt(2). Keep one term
            # with unit magnitude so the approximate circuit stays unitary.
            sign = projected[edge]
            turn = np.diag([1., sign * 1j])
            gates[i].append((axis, turn * np.exp(-.25j * np.pi * sign), None))
            gates[j].append((other, turn, None))
            continue
        gates[i].append((axis, None, i < j))
        gates[j].append((other, None, j < i))
        incoming[max(i, j)].append(edge)
        outgoing[min(i, j)].append(edge)

    active, steps = [], []
    live = [()]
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
        scratch = 0 if tiled else (32 << len(active)) + (24 << (remaining + q))
        peak = max(peak, scratch + (64 if on_demand else 48) * size)
        if total > work or peak + (24 * n + 256 if on_demand else stored) > space:
            return None
        consumed = set(before)
        keep = [edge for edge in active if edge not in consumed]
        perm = (0,) + tuple(1 + active.index(edge) for edge in keep + before)
        steps.append((block, local, perm, p, q))
        active = keep + after
        if tiled:
            live.append(tuple(active))
    schedule, windows = None, 0
    if tiled:
        # Reserve one decoded word, slice iterators and normalization scalars.
        overhead = 24 * n + (64 << 10)
        if space <= stored + overhead:
            return None
        # Charge repeated local products as well as the ordinary sweep.
        allowance = min(work - total, (cycles - 1) * total) if cycles > 1 else None
        result = _tile_schedule(live, incoming, space - stored - overhead, extra_work=allowance)
        if result is None:
            return None
        schedule, scratch, windows = result
        total += sum(s.extra_work for s in schedule if isinstance(s, _LocalSum))
        peak = max(peak, scratch + overhead)
    return total, 0 if on_demand else stored, peak, width, schedule, windows, steps


def _kernel(block, gates, perm, p, q, *, phase_basis=False):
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
            if phase_basis:
                # Each encounter creates a NEW axis, even on the same link.
                # Thus ++, +-, -+ and -- all survive a pair of crossings.
                local[0, ..., 1] *= 1j
                local[1, ..., 1] *= -1j
                if emit:
                    local[0] *= .5 - .5j
                    local[1] *= .5 + .5j
            elif emit:
                local[0, ..., 1] = 0
                local[1, ..., 0] = 0
            else:
                local[1, ..., 1] *= -1
            (outgoing if emit else incoming).append(position)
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

    def __init__(self, layout, phase, output_cz, space, *, phase_basis=False, projected=0):
        (self.work_per_term, stored, peak, self.sign_width,
         self._schedule, self.tile_windows, steps) = layout
        self.workspace_bytes = stored + peak
        self.batch = min((space - stored) // peak, max(1, (4 << 20) // peak))
        self._space, self._peak = space - stored, peak
        # Input decoding, sort keys, split metadata and output scalars.
        self._query_bytes = 24 * sum(len(step[0]) for step in steps) + 256
        self.query_batch = max(1, (self._space - peak * self.batch) // self._query_bytes)
        self.phase_basis = phase_basis
        if phase_basis:
            self.projected_crossings = projected
            self.independent_signs = sum(step[-1] for step in steps)
            self.local_assignments = sum(1 << s.fixed for s in self._schedule or () if isinstance(s, _LocalSum))
            self.batch = 1 if self._schedule is not None else max(1, self._space // (peak + self._query_bytes))
            self.query_batch = self.batch
        # A zero table reservation leaves only the recipes for each block.
        self.on_demand = stored == 0 and bool(steps)
        self.kernels = steps if self.on_demand else [_kernel(*step, phase_basis=phase_basis) for step in steps]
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
        if self._schedule is not None:
            logs = np.zeros(1)
            x = self._sweep(np.array(1.+0j), self._schedule, bits[0], offset, progress, logs)
            return self._finish(bits, x.reshape(1), logs)
        rows = len(bits)
        x = np.ones((rows, 1), dtype=np.complex128)
        logs = np.zeros(rows)
        for i, step in enumerate(self.kernels, 1):
            if progress is not None:
                progress(offset, 0, 0, i - 1, len(self.kernels))
            block, perm, kernel = _kernel(*step, phase_basis=self.phase_basis) if self.on_demand else step
            index = bits[:, block[0]]
            if len(block) == 2:
                index = 2 * index + bits[:, block[1]]
            x = _apply(x, perm, kernel, index)
            del kernel
            if i % 16 == 0:
                _normalize(x, logs)
        return self._finish(bits, x.reshape(rows), logs)

    def _response(self, i, bits):
        block, _, kernel = self.kernels[i]
        index = bits[block[0]]
        if len(block) == 2:
            index = 2 * index + bits[block[1]]
        return kernel[index]

    def _sweep(self, x, steps, bits, offset, progress, logs=None):
        """Apply the selected responses once per sign assignment."""
        for step in steps:
            if isinstance(step, _Window):
                x = self._window(x, step, bits, offset, progress)
            elif isinstance(step, _LocalSum):
                x = self._sum_window(x, step, bits, offset, progress)
            else:
                i, perm, shape = step
                if progress is not None:
                    progress(offset, 0, 0, i, len(self.kernels))
                response = self._response(i, bits)
                x = (x.transpose(perm).reshape(-1, response.shape[0]) @ response).reshape(shape)
                if (i + 1) % 16:
                    continue
            # Scale only complete boundaries. Scaling individual slices
            # independently would change their relative weights at the join.
            if logs is not None:
                scale = np.max(abs(x))
                if scale:
                    x /= scale
                    logs[0] += np.log(scale)
        return x

    def _window(self, x, window, bits, offset, progress):
        source = x.transpose(window.enter)
        target = source if x.ndim == len(window.leave) else np.empty((2,) * len(window.leave), complex)
        for key in np.ndindex((2,) * window.fixed):
            target[key] = self._sweep(source[key], window.steps, bits, offset, progress)
            progress = None  # report each block once, in sweep order
        return target.transpose(window.leave)

    def _sum_window(self, x, window, bits, offset, progress):
        """A cut may end inside the section. Add all terms reaching each output."""
        target = np.zeros((2,) * len(window.target), dtype=np.complex128)
        for k, assignment in enumerate(np.ndindex((2,) * window.fixed)):
            values = assignment + (slice(None),)
            if progress is not None:
                step = window.steps[0][0] + (k * len(window.steps) >> window.fixed)
                progress(offset, 0, 0, step, len(self.kernels))
            part = x[tuple(values[j] for j in window.source)]
            for i, perm, shape, axes, size in window.steps:
                response = self._response(i, bits).reshape((2,) * len(axes))
                selected = response[tuple(values[j] for j in axes)].reshape(size, -1)
                part = (part.transpose(perm).reshape(-1, size) @ selected).reshape(shape)
                del selected
            target[tuple(values[j] for j in window.target)] += part
        return target

    def _finish(self, bits, value, logs):
        value *= self.phase
        for a, b in self.output_cz:
            value[(bits[:, a] & bits[:, b]) != 0] *= -1
        mag = abs(value)
        with np.errstate(divide="ignore"):
            return logs + np.log(mag), value / np.where(mag, mag, 1.)

    def log_amplitudes(self, bits, *, progress=None):
        rows = bits.detach().cpu().numpy().astype(np.uint8, copy=False)
        shared = self._shared(rows, progress) if self._schedule is None and not self.on_demand else None
        if shared is None:
            results = (self._read(rows[i:i + self.batch], i, progress) for i in range(0, len(rows), self.batch))
            shared = tuple(np.concatenate(part) for part in zip(*results))
        return tuple(torch.as_tensor(part, device=bits.device) for part in shared)


def compile_blocks(n, ops, phase, output_cz, space, work, *, phase_basis=False,
                   projection_work=None, cycles=1):
    """Try a complete sweep first. Only project if the caller permits it."""
    links = Counter((min(a, b), max(a, b)) for a, b, _ in ops if b >= 0)
    if not links and not phase_basis:
        return None
    stride = max((b - a for a, b in links), default=1)
    groups = (_pairs(n, links), [(q,) for q in range(n)])
    orders = [sorted(blocks, key=lambda block: (block[0] % step, block[0] // step))
              for blocks in groups for step in dict.fromkeys((stride, 1))]
    tried = []

    def complete_orders():
        yield from orders
        # Search when an ordinary block sweep cannot fit even one word
        # in the reader's usual 4 MiB tile.
        if phase_basis and (best is None or best[2] > 4 << 20):
            yield from _frontier_orders(n, links, stride, space)

    best = None
    for order in complete_orders():
        tried.append(order)
        candidate = _layout(n, ops, order, space, work)
        if candidate is not None and (best is None or candidate[:3] < best[:3]):
            best = candidate
            work = best[0]
    if best is None and phase_basis:
        # Try smaller live boundaries, then uncached responses, before
        # approximating an interaction.
        for mode in (dict(tiled=True, cycles=cycles), dict(on_demand=True)):
            for order in tried:
                candidate = _layout(n, ops, order, space, work, **mode)
                if candidate is not None and (best is None or candidate[:3] < best[:3]):
                    best = candidate
                    work = best[0]
            if best is not None:
                break
    if best is not None:
        return BlockReadout(best, phase, output_cz, space, phase_basis=phase_basis)
    if projection_work is None:
        return None

    # Accept the joint projection only when the remaining signs can be
    # summed in full. Disabling further projection also bounds the retry.
    paired = _project_pairs(n, ops)
    if paired is not None:
        reduced, sign, pairs, bound = paired
        plan = compile_blocks(n, reduced, phase * sign, output_cz, space, work,
                              phase_basis=True, cycles=cycles)
        if plan is not None:
            plan.projected_cz_pairs = pairs
            plan.pair_projection_bound = bound
            return plan

    # Increase the projection allowance with interaction depth. Keep
    # independent signs ahead of cached responses when space is tight.
    choice = None
    strips = _strip_orders(n, stride, links, projection_work * cycles)
    for order, compact in ([(order, False) for order in tried] + [(order, True) for order in strips]):
        scale = cycles
        while scale:
            projected = _project_links(n, ops, order, projection_work * scale, shortest_first=compact)
            candidate = _layout(n, ops, order, space, work, projected)
            if candidate is None:
                candidate = _layout(n, ops, order, space, work, projected, on_demand=True)
            if candidate is not None:
                key = (len(projected), *candidate[:3])
                if choice is None or key < choice:
                    choice, best = key, candidate
                break
            scale //= 2
    if best is None:
        return None
    return BlockReadout(best, phase, output_cz, space, phase_basis=True, projected=choice[0])
