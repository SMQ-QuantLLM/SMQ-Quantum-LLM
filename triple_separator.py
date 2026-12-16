"""Coherent readout when a small set of vertex signs separates two output groups.

Keep both orientations of every shared sign in the columns of two matrices.
A word's amplitude is the bilinear product of its two rows. Only the Born
marginal, never a sampled sign or a local moment, selects the first row.
"""

import heapq

import numpy as np
import torch

from .tetrahedron import _bits
from .triple_householder import HouseholderReadout
from .vertex_field import VertexField, _min_degree, _schedule


def _partition(field, width):
    """Look for a balanced subtree in several deterministic elimination orders."""
    n, m = field.n, field.size
    scopes = [s for s, _ in field.fields] + [(q,) for q in field.outputs]
    # Change only the tie order, independently of the shot RNG and gate values.
    best = None
    for seed in (None, 0, 1, 2, 3, 4):
        perm = range(m) if seed is None else np.random.default_rng(seed).permutation(m).tolist()
        labels = [tuple(perm[i] for i in s) for s in scopes]
        for fill in (True, False):
            order = _min_degree(labels, m, width, fill=fill)
            if not order:
                continue
            steps = _schedule(labels, order, width)[2]
            # A reduced factor feeds at most one parent. Move its leaves to
            # that parent, counting output probes separately from gate factors.
            live = {i: (set(s), {i}, int(i >= len(field.fields))) for i, s in enumerate(labels)}
            for k, inputs in enumerate(steps):
                axes, members, p = set(), set(), 0
                for j, _ in inputs:
                    child, group, count = live.pop(j)
                    axes.update(child)
                    p += count
                    if len(group) > len(members):
                        members, group = group, members
                    members.update(group)
                axes.remove(order[k])
                live[len(scopes) + k] = axes, members, p
                if 0 < p < n:
                    cost = max(p, n - p) + len(axes), len(axes), p, k
                    if cost[0] <= width and (best is None or cost < best[0]):
                        best = cost, members.copy()
    return None if best is None else best[1]


def _plan(terms, keep, space):
    """Price all intermediate products before allocating either output table."""
    active = {i: set(g) for i, (g, _) in enumerate(terms)}
    internal = set().union(*active.values()).difference(keep)
    incident = {a: set() for a in internal}
    for i, g in active.items():
        for a in g & internal:
            incident[a].add(i)
    def neighbors(a):
        return set().union(*(active[j] for j in incident[a]))

    def score(a):
        axes = neighbors(a)
        return len(axes), len(axes & internal), a

    queue = list(map(score, internal))
    heapq.heapify(queue)
    steps = []
    live = 0
    while queue:
        key = heapq.heappop(queue)
        width, _, axis = key
        if axis not in internal or key != score(axis):
            continue
        axes = neighbors(axis)
        # Two broadcast products plus the reduced result and scratch space.
        if live + (48 << width) > space:
            return None
        internal.remove(axis)
        axes.remove(axis)
        sources = sorted(incident.pop(axis))
        for j in sources:
            old = active.pop(j)
            if j >= len(terms):
                live -= 16 << len(old)
            for a in old & internal:
                incident[a].remove(j)
        idx = len(terms) + len(steps)
        active[idx] = axes
        live += 16 << len(axes)
        for a in axes & internal:
            incident[a].add(idx)
            heapq.heappush(queue, score(a))
        steps.append((sources, sorted(axes) + [axis]))
    return steps if live + (32 << len(keep)) <= space else None


def _table(terms, outputs, shared, steps):
    active = dict(enumerate(terms))

    def product(indices, axes):
        value = 1.
        for j in indices:
            labels, weight = active.pop(j)
            order = [labels.index(a) for a in axes if a in labels]
            shape = tuple(2 if a in labels else 1 for a in axes)
            value = value * weight.transpose(order).reshape(shape)
        return value

    for k, (indices, axes) in enumerate(steps):
        x = product(indices, axes)
        reduced = x[..., 0] + x[..., 1]
        del x
        # Positive rescaling preserves phase. Normalize the joint norm once.
        scale = np.max(abs(reduced))
        if scale:
            reduced /= scale
        active[len(terms) + k] = axes[:-1], reduced
    values = product(list(active), outputs + shared)
    return np.ascontiguousarray(values.reshape(1 << len(outputs), 1 << len(shared)))


def _reorder_checks(constraints, order):
    """Permute the affine checks and pivot each on its latest new wire."""
    n = len(order)
    rows = {}
    for q, mask in constraints.items():
        row = mask & (1 << n)
        for i in _bits((mask ^ (1 << q)) & ((1 << n) - 1)):
            row |= 1 << order.index(i)
        while row & ((1 << n) - 1):
            pivot = (row & ((1 << n) - 1)).bit_length() - 1
            row ^= 1 << pivot
            if pivot not in rows:
                rows[pivot] = row
                break
            row ^= rows[pivot]
    return rows


class SharedSignReadout:
    """Use the two-block Born sampler, restoring the original wire order."""

    def __init__(self, left, right, order, constraints, available):
        self.reader = HouseholderReadout(left, right, _reorder_checks(constraints, order), available)
        self.order = order
        self.nbytes = self.reader.nbytes
        self.draw_batch = self.reader.draw_batch
        self.shared_signs = left.shape[1].bit_length() - 1
        left /= np.sqrt(self.reader.levels[0].sum())
        self.query_batch = min(512, max(1, (available - self.nbytes) // (64 * left.shape[1])))

    def draw_batches(self, shots, batch, rng, device):
        restore = torch.as_tensor(np.argsort(self.order), device=device)
        for rows in self.reader.draw_batches(shots, batch, rng, device):
            yield rows.index_select(1, restore)

    def log_amplitudes(self, bits):
        words = bits.detach().cpu().numpy()[:, self.order].astype(np.intp, copy=False)
        def labels(part):
            return part @ (1 << np.arange(part.shape[1] - 1, -1, -1))

        cut = self.reader.cut
        i, j = labels(words[:, :cut]), labels(words[:, cut:])
        values = np.empty(len(words), dtype=complex)
        for start in range(0, len(words), self.query_batch):
            rows = slice(start, start + self.query_batch)
            values[rows] = np.einsum("ij,ij->i", self.reader.left[i[rows]], self.reader.right[j[rows]])
        magnitude = abs(values)
        with np.errstate(divide="ignore"):
            logmag = np.log(magnitude)
        phase = values / np.where(magnitude, magnitude, 1.)
        return tuple(torch.from_numpy(x).to(bits.device) for x in (logmag, phase))


def shared_sign_readout(field, constraints, available):
    """Decline wide cuts without constructing a partial or projected table."""
    if not isinstance(field, VertexField) or field.reversible:
        return None
    space = available - 2048 * (field.size + len(field.fields))
    width = (space // 64).bit_length() - 1
    if space <= 0 or (field.n + 1) // 2 > width:
        return None
    selected = _partition(field, width)
    if selected is None:
        return None
    terms = field.fields + [((a, field.size + q), r.T)
                            for q, (a, r) in enumerate(zip(field.outputs, field.rotations))]
    groups = [[term for j, term in enumerate(terms) if (j in selected) == side]
              for side in (True, False)]
    axes = [{i for g, _ in group for i in g} for group in groups]
    shared = sorted(axes[0] & axes[1])
    outputs = [sorted(i for i in side if i >= field.size) for side in axes]
    rows = sum(1 << len(block) for block in outputs)
    rank = 1 << len(shared)
    # Include the factors, Gram matrix, conjugate and product temporaries,
    # marginal levels and the right distribution for at least one draw.
    tables = 16 * rows * rank
    if 3 * tables + 16 * rank**2 + 256 * rows > space:
        return None
    plans = [_plan(group, block + shared, space - tables) for group, block in zip(groups, outputs)]
    if None in plans:
        return None
    left, right = [_table(group, block, shared, plan)
                   for group, block, plan in zip(groups, outputs, plans)]
    order = [i - field.size for block in outputs for i in block]
    return SharedSignReadout(left, right, order, constraints, space)
