"""Exact one-ket readout with measured signs removed before elimination.

For local rotations and diagonal interactions the vertex field is a graph.
A mixer releases its old sign. Only its connected component can affect the
conditional draw. Absolute amplitudes use the product over all components.
"""

from collections import Counter
from itertools import product
import math
import warnings

import numpy as np

from .vertex_field import _min_degree


def _components(nodes, links):
    unseen = set(nodes)
    while unseen:
        group = [unseen.pop()]
        for v in group:
            for w in links[v]:
                if w in unseen:
                    unseen.remove(w)
                    group.append(w)
        yield group


def _layout(order, links, capacity, *, pressure=None):
    """Price the live reduced factors and the next product before allocation."""
    pos = {v: i for i, v in enumerate(order)}
    buckets = [[] for _ in order]
    size = work = peak = 0
    code = []
    for i, v in enumerate(order):
        edges = [(pos[w], m) for w, m in links[v].items() if pos.get(w, -1) > i]
        children = buckets[i]
        axes = {w for w, _ in edges}
        for _, scope in children:
            axes.update(scope[1:])
        width = len(axes) + 1
        volume = 1 << width
        live = size + 2 * volume
        peak = max(peak, live)
        work += volume * (len(edges) + len(children) + 1)
        scope = (i, *sorted(axes))
        if live > capacity:
            if pressure is None or live > capacity * len(order):
                return None
            for j in scope:
                pressure[order[j]] += volume
        elif pressure is None:
            def shape(labels):
                return (-1,) + tuple(2 if x in labels else 1 for x in scope)

            code.append((v, width, tuple((j, shape(s)) for j, s in children),
                         tuple(m.reshape(shape((i, w))) for w, m in edges)))
        for _, s in children:
            size -= 1 << len(s)
        if axes:
            size += volume // 2
            buckets[scope[1]].append((i, scope[1:]))
    return work, peak, code


def _orders(wires, links, nodes):
    """Try time order, low degree and traversals along common wire strides."""
    yield sorted(nodes)
    pos = {v: i for i, v in enumerate(nodes)}
    edges = [(i, pos[w]) for v, i in pos.items() for w in links[v] if pos.get(w, -1) > i]
    order = _min_degree(edges, len(nodes), 64)
    if order:
        yield [nodes[i] for i in order]
    strides = Counter(abs(wires[nodes[i]] - wires[nodes[j]]) for i, j in edges)
    strides.pop(0, None)
    yield sorted(nodes, key=lambda v: (wires[v], v))
    for stride, _ in strides.most_common(3):
        if stride == 1:
            continue
        for block in (1, 2):
            yield sorted(nodes, key=lambda v: ((wires[v] % stride) // block, wires[v], v))


def _separator(order, links, capacity):
    """Find a small vertex separator near the middle of a wire traversal."""
    right = set(order)
    boundary = set()
    best = None
    for i, v in enumerate(order):
        right.remove(v)
        boundary.discard(v)
        boundary.update(w for w in links[v] if w in right)
        if len(order) <= 3 * (i + 1) <= 2 * len(order):
            key = len(boundary), abs(2 * (i + 1) - len(order))
            if best is None or key < best[0]:
                best = key, tuple(sorted(boundary))
    # A small overrun may need only a few shared labels. Try removing
    # the sign common to the most expensive oversized products first.
    cut = []
    while len(cut) < min(len(best[1]), len(order).bit_length()):
        pressure = Counter()
        if _layout(order, links, capacity, pressure=pressure) is None:
            break
        if not pressure:
            return tuple(cut)
        v = max(pressure, key=pressure.get)
        cut.append(v)
        order = [w for w in order if w != v]
    return best[1]


def _phase_classes(order, links):
    """Group signs with identical controlled phases to every other vertex.

    Two interchangeable signs have three possible Hamming weights. Three
    such pairs therefore need 27 joint weights. No gate angles are rounded.
    """
    if len(order) < 2:
        return None
    nodes = set(order)
    groups = []
    open_groups, closed_groups = {}, {}
    volume = 1
    for v in order:
        adj = frozenset(w for w in links[v] if w in nodes)
        if any(m[0, 0] != 1 or m[0, 1] != 1 or m[1, 0] != 1
               for w, m in links[v].items() if w in nodes):
            return None
        # Twins are either nonadjacent with equal open neighborhoods, or
        # adjacent with equal closed neighborhoods. Compare edge phases too.
        closed = adj | {v}
        for group in open_groups.get(adj, []) + closed_groups.get(closed, []):
            u = group[0]
            if any(links[v][w][1, 1] != links[u][w][1, 1] for w in adj if w != u):
                continue
            break
        else:
            group = []
            groups.append(group)
            open_groups.setdefault(adj, []).append(group)
            closed_groups.setdefault(closed, []).append(group)
        volume = volume // (len(group) + 1) * (len(group) + 2)
        group.append(v)
    return (groups, volume) if len(groups) < len(order) else None


def _class_sum(groups, links, outer, unary, rows, progress, assignment, depth):
    """Coefficient k sums local amplitudes of all assignments with k ones."""
    scale = np.zeros(rows)
    weights = []
    for group in groups:
        coefficients = np.ones((rows, 1), complex)
        for v in group:
            expanded = np.zeros((rows, coefficients.shape[1] + 1), complex)
            expanded[:, :-1] = coefficients * unary[v][:, :1]
            expanded[:, 1:] += coefficients * unary[v][:, 1:]
            norm = np.max(abs(expanded), axis=1)
            norm[norm == 0] = 1.
            scale += np.log(norm)
            coefficients = expanded / norm[:, None]
        if len(group) > 1 and group[1] in links[group[0]]:
            k = np.arange(len(group) + 1)
            coefficients *= links[group[0]][group[1]][1, 1] ** (k * (k - 1) // 2)
        weights.append(coefficients)

    # Keep the smaller count axes in memory. Stream the others and add
    # their complex contributions before computing any probability.
    total = np.zeros(rows, complex)
    sizes = [len(g) + 1 for g in groups]
    ranges = [range(n) for n in sizes[:outer]]
    shift = (math.prod(sizes[:outer]) - 1).bit_length()
    axes = []
    for i in range(outer, len(groups)):
        shape = (1,) * (i - outer) + (sizes[i],) + (1,) * (len(groups) - i - 1)
        axes.append(np.arange(sizes[i]).reshape(shape))
    for step, fixed in enumerate(product(*ranges)):
        if progress:
            progress((assignment << shift) + step + 1, depth + shift)
        value = np.ones((rows,) + (1,) * len(axes), complex)
        counts = [np.asarray(k).reshape((1,) * len(axes)) for k in fixed] + axes
        for i, k in enumerate(counts):
            value = value * weights[i][:, k]
            neighbors = links[groups[i][0]]
            for j in range(i):
                u = groups[j][0]
                if u in neighbors:
                    value *= neighbors[u][1, 1] ** (k * counts[j])
        total += value.reshape(rows, -1).sum(axis=1)
    return scale, total


class _Region:
    """Work on each side of a separator is additive for a fixed assignment."""

    def __init__(self, order, links, capacity, wires, *, target=None):
        # Keeping the active sign until last gives both amplitudes at once.
        # If that costs an extra axis we cannot afford, use two scalar sums.
        best = None
        if target is not None:
            trial = [v for v in order if v != target] + [target]
            best = _layout(trial, links, capacity)
            if best is not None:
                order = trial
            else:
                best = _layout(order, links, capacity)
        if best is None:
            # A separator changes the geometry. Let the two sides choose
            # independent traversals instead of inheriting the outer order.
            candidates = list(_orders(wires, links, order))
            for trial in candidates:
                layout = _layout(trial, links, capacity)
                if layout is not None and (best is None or layout[0] < best[0]):
                    best, order = layout, trial
        self.classes = None
        classes = _phase_classes(order, links)
        if classes is not None:
            groups, volume = classes
            groups.sort(key=len, reverse=True)
            work = volume * len(groups) + sum(len(g)**2 for g in groups)
            outer = 0
            passes = 1
            while 4 * volume > capacity:
                size = len(groups[outer]) + 1
                volume //= size
                passes *= size
                outer += 1
            if best is None or (passes == 1 and work < best[0]):
                self.order = order
                self.classes = groups, links, outer
                self.code = None
                self.passes, self.work, self.peak = passes, work, 4 * volume
                if passes == 1:
                    return
        if best is not None:
            self.order = order
            self.work, self.peak, self.code = best
            self.passes = 1
            return
        self.code = None
        cut, order = min(((_separator(trial, links, capacity), trial)
                          for trial in candidates), key=lambda x: len(x[0]))
        self.order = order
        self.cut = cut
        rank = {v: i for i, v in enumerate(order)}
        self.children = []
        self.edges = []
        fixed = {v: i for i, v in enumerate(cut)}
        for v in cut:
            self.edges.append([(fixed[w], op) for w, op in links[v].items()
                               if w in fixed and v < w])
        for group in _components(set(order) - fixed.keys(), links):
            child = _Region(sorted(group, key=rank.get), links, capacity, wires)
            boundary = [(v, fixed[w], op) for v in group for w, op in links[v].items()
                        if w in fixed]
            self.children.append((child, boundary))
        split_work = sum(c.work for c, _ in self.children) << len(cut)
        if self.classes is not None and self.work < split_work:
            self.children.clear()
            return
        self.work = split_work
        self.classes = None
        self.passes = sum(c.passes for c, _ in self.children) << len(cut)
        self.peak = max(c.peak for c, _ in self.children)

    def evaluate(self, unary, rows, progress, assignment=0, depth=0, *, keep_last=False):
        if self.classes is not None:
            return _class_sum(*self.classes, unary, rows, progress, assignment, depth)
        if self.code is not None:
            if progress:
                progress(assignment + 1, depth)
            live = {}
            scale = np.zeros(rows)
            for i, (v, width, children, edges) in enumerate(self.code):
                shape = (1,) * (width - 1)
                x = unary[v].reshape((-1, 2) + shape)
                for m in edges:
                    x = x * m
                for j, axes in children:
                    x = x * live.pop(j).reshape(axes)
                if keep_last and i + 1 == len(self.code):
                    return scale, x
                result = x[:, 0] + x[:, 1]
                del x
                # A row-wide positive rescaling preserves complex phase.
                norm = np.max(abs(result.reshape(len(result), -1)), axis=1)
                norm[norm == 0] = 1.
                scale += np.log(norm)
                result /= norm.reshape((-1,) + shape)
                live[i] = result
            return scale, result

        total = np.zeros(rows, complex)
        scale = np.full(rows, -np.inf)
        for value in range(1 << len(self.cut)):
            bits = [(value >> i) & 1 for i in range(len(self.cut))]
            z = np.ones(rows, complex)
            level = np.zeros(rows)
            for i, v in enumerate(self.cut):
                z *= unary[v][:, bits[i]]
                for j, m in self.edges[i]:
                    z *= m[bits[i], bits[j]]
            for child, boundary in self.children:
                saved = {}
                for v, j, op in boundary:
                    saved.setdefault(v, unary[v])
                    unary[v] = unary[v] * op[:, bits[j]]
                s, partial = child.evaluate(unary, rows, progress,
                                            (assignment << len(self.cut)) | value,
                                            depth + len(self.cut))
                for v, old in saved.items():
                    unary[v] = old
                level += s
                z *= partial
            level[z == 0] = -np.inf
            peak = np.maximum(scale, level)
            safe = np.where(np.isneginf(peak), 0., peak)
            total *= np.exp(scale - safe)
            total += z * np.exp(level - safe)
            scale = np.where(total == 0, -np.inf, peak)
        return scale, total


class FrontierReadout:
    """Compute exact prefix conditionals and selected output amplitudes."""

    def __init__(self, field, wires, weights, links, moves, space, progress):
        self.n = field.n
        self.owner = wires
        self.weights = weights
        self.links = links
        self.moves = moves
        self.rotations = field.rotations
        self.outputs = field.outputs
        self.progress = progress
        self.mixed = [i for i, m in enumerate(self.rotations) if np.count_nonzero(m) != 2]
        self.flips = [i for i, m in enumerate(self.rotations) if np.count_nonzero(m) == 2 and m[0, 0] == 0]
        self.fixed = {v for i, v in enumerate(field.outputs) if i not in self.mixed}
        self.components = []
        self.rank = {}
        self.passes = 0
        self.work = 0
        self.row = 6 * field.size + 32
        self.capacity = space // 16
        peak = 1
        for group in _components(set(range(field.size)) - self.fixed, links):
            region = _Region(group, links, self.capacity - self.row, wires)
            order = region.order
            base = len(self.rank)
            self.rank.update({v: base + i for i, v in enumerate(order)})
            self.components.append(region)
            self.passes += region.passes
            self.work += region.work
            peak = max(peak, region.peak)
        self.draw_batch = max(1, self.capacity // (peak + self.row))

    def amplitudes(self, bits):
        words = bits.copy()
        words[:, self.flips] ^= 1
        unary = list(self.weights)
        phase = np.ones(len(bits), complex)
        scale = np.zeros(len(bits))
        for q, v in enumerate(self.outputs):
            row = self.rotations[q, bits[:, q]]
            if v not in self.fixed:
                unary[v] = unary[v] * row
                continue
            x = words[:, q]
            phase *= self.weights[v][0, x] * row[np.arange(len(bits)), x]
            for w, op in self.links[v].items():
                if w not in self.fixed:
                    unary[w] = unary[w] * op[x]
                elif v < w:
                    phase *= op[x, words[:, self.owner[w]]]
        for region in self.components:
            s, z = region.evaluate(unary, len(bits), self.progress)
            scale += s
            phase *= z
        return phase * np.exp(scale)

    def draw(self, count, rng):
        if count > self.draw_batch:
            return np.concatenate([self.draw(min(self.draw_batch, count - i), rng)
                                   for i in range(0, count, self.draw_batch)])
        initial = np.concatenate(self.weights[:self.n], axis=0)
        p = abs(initial)**2
        bits = (rng.random((count, self.n)) >= p[:, 0] / p.sum(1)).astype(np.uint8)
        released = set()
        measured = {}
        moves = list(self.moves)
        moves.extend((self.outputs[q], None, self.rotations[q]) for q in self.mixed)
        for v, new, gate in moves:
            released.add(v)
            q = self.owner[v]
            if np.count_nonzero(gate) == 2:
                bits[:, q] ^= int(gate[0, 0] == 0)
                continue
            # All other components cancel in the ratio of the two weights.
            group = [v]
            seen = {v}
            unary = {}
            for i in group:
                x = measured.get(i, self.weights[i])
                for j, op in self.links[i].items():
                    if j in released:
                        if j not in seen:
                            group.append(j)
                            seen.add(j)
                    elif j != new:
                        x = x * op.T[bits[:, self.owner[j]]]
                unary[i] = x
            order = sorted(group, key=self.rank.get)
            region = _Region(order, self.links, self.capacity // count - self.row,
                             self.owner, target=v)
            if region.code is not None and region.order[-1] == v:
                _, pair = region.evaluate(unary, count, self.progress, keep_last=True)
                with np.errstate(divide="ignore"):
                    logs = np.log(abs(pair @ gate.T)).T
            else:
                base = unary[v]
                logs = []
                for row in gate:
                    unary[v] = base * row
                    level, z = region.evaluate(unary, count, self.progress)
                    with np.errstate(divide="ignore"):
                        logs.append(level + np.log(abs(z)))
            peak = np.maximum(*logs)
            if not np.isfinite(peak).all():
                raise FloatingPointError("Invalid Triple conditional amplitude")
            a, b = (np.exp(2 * (x - peak)) for x in logs)
            bits[:, q] = rng.random(count) >= a / (a + b)
            if new is None:
                measured[v] = self.weights[v] * gate[bits[:, q]]
        bits[:, self.flips] ^= 1
        return bits


def frontier_readout(field, available, progress):
    """Prepare the graph only for fields with pairwise sign weights."""
    space = available - 512 * (field.size + len(field.fields))
    if space < 4096 + 96 * field.size or any(len(labels) > 2 for labels, _ in field.fields):
        return None
    wires = list(range(field.n))
    weights = np.ones((field.size, 1, 2), complex)
    links = [{} for _ in range(field.size)]
    moves = []
    for labels, op in field.fields:
        if len(labels) == 1:
            weights[labels[0]] *= op
            continue
        a, b = labels
        if a == len(wires):
            wires.append(wires[b])
            moves.append((b, a, op))
        if b in links[a]:
            op = links[a][b] * op
        links[a][b] = op
        links[b][a] = op.T
    plan = FrontierReadout(field, wires, weights, links, moves, space, progress)
    if plan.passes > len(plan.components):
        # Compare against the global schedule at its most generous width.
        # Its incremental reader can reuse work between Gray-code slices.
        cuts = []
        width = (available // 96).bit_length() - 1
        _min_degree((s for s, _ in field.fields), field.size, width, slices=cuts)
        if plan.passes >= 1 << len(set(cuts) - plan.fixed):
            return None
        warnings.warn("Triple is streaming independent sign regions to fit the workspace. "
                      "Readout may take exponential time.", RuntimeWarning, stacklevel=3)
    return plan
