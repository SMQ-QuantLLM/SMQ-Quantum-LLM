"""Opt-in sampling of a Triple vertex field.

Stream a shared sign through reversible echoes when possible. The local
approximation keeps X, Y, Z directions on overlapping neighborhoods and
factorizes moments outside them.
"""

from __future__ import annotations

import warnings
from collections import Counter
from itertools import combinations, product, zip_longest
from math import comb, fsum, log

import numpy as np
import torch

from .tensor_register import TensorBudgetExceeded
from .triple_parity import constraint_bytes
from .vertex_field import _PAULI, VertexField

_BASIS = np.array([_PAULI[c] for c in "IXYZ"])
_PAIR_BASIS = np.array([np.kron(a, b) for a in _BASIS for b in _BASIS])
_CZ = np.diag([1, 1, 1, -1])


def _pair_matrix(field, labels, value):
    """Invert VertexField's packing of output signs followed by input signs."""
    if len(labels) == 2:
        return np.diag(value.ravel())
    if len(labels) == 4:
        return value.reshape(4, 4)
    # One output sign was lifted. The untouched bit must equal its input.
    new, x, _ = labels
    old = field.retired[new - field.n]
    bit = 2 if old == x else 1
    src = np.arange(4)
    dst = (src & (3 ^ bit)) + bit * np.arange(2)[:, None]
    matrix = np.zeros((4, 4), dtype=value.dtype)
    matrix[dst, src] = value.reshape(2, 4)
    return matrix


def _transfer(matrix):
    """Pauli coordinates of U P U† for each input direction P."""
    basis = _BASIS if len(matrix) == 2 else _PAIR_BASIS
    return np.einsum("aij,bji->ab", basis, matrix @ basis @ matrix.conj().T).real / len(matrix)


def _rotations(field, *, keep_phase=False):
    """Follow the lifted signs back to their physical wires in circuit order."""
    wires = list(range(field.n))
    inputs = {}
    links = [set() for _ in wires]
    gates = []
    for labels, value in field.fields:
        if len(labels) == 1:
            i = wires[labels[0]]
            if i in inputs:
                gates.append((i, None, np.diag(value)))
            else:
                inputs[i] = value if keep_phase else value / np.linalg.norm(value)
        elif len(labels) == 2 and labels[0] == len(wires):
            i = wires[labels[1]]
            wires.append(i)
            gates.append((i, None, value))
        else:
            i, j = (wires[x] for x in labels[-2:])
            for new in labels[:-2]:
                wires.append(wires[field.retired[new - field.n]])
            links[i].add(j)
            links[j].add(i)
            matrix = _pair_matrix(field, labels, value)
            # A sequence on the same pair needs only one approximation at
            # its boundary. Compose it before closing any missing moments.
            if gates and gates[-1][:2] in ((i, j), (j, i)):
                first, _, previous = gates.pop()
                if previous is None:
                    previous = _CZ
                if first != i:
                    previous = previous.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
                matrix = matrix @ previous
            cz = matrix[0, 0] and np.array_equal(matrix, matrix[0, 0] * _CZ)
            gates.append((i, j, None if cz and not keep_phase else matrix))
    if len(inputs) != field.n or [wires[x] for x in field.outputs] != list(range(field.n)):
        raise ValueError("Incomplete Triple sign map")
    gates.extend((i, None, matrix) for i, matrix in enumerate(field.rotations))
    return inputs, links, gates


def _layer_moments(inputs, gates, order, available):
    """Carry complete Pauli tensors while the active groups fit the chosen order.

    Reorder only operations on disjoint wires. Two correlated groups can
    interact several times within one layer before separating again. Check
    the full joint tensor before releasing any of those correlations.
    """
    n = len(inputs)
    depth = [0] * n
    layers = [[]]
    for gate in gates:
        a, b, _ = gate
        if b is not None:
            depth[a] = depth[b] = 1 + max(depth[a], depth[b])
            if depth[a] == len(layers):
                layers.append([])
        layers[depth[a]].append(gate)

    owner = [(i,) for i in range(n)]
    blocks = {(i,): np.einsum("i,aij,j->a", psi.conj(), _BASIS, psi).real
              for i, psi in inputs.items()}
    transfers = {}
    live = 32 * n + 8 * len(gates)
    peak, worst = 1, 0.
    for layer in layers:
        joins = []
        for a, b, matrix in layer:
            group = owner[a]
            if b is not None and group != owner[b]:
                other = owner[b]
                width = len(group) + len(other)
                if width > order or live + 40 * 4**width > available:
                    return None
                joins.append((group, other))
                left, right = blocks.pop(group), blocks.pop(other)
                group = group + other
                blocks[group] = np.multiply.outer(left, right)
                live += blocks[group].nbytes - left.nbytes - right.nbytes
                peak = max(peak, width)
                for i in group:
                    owner[i] = group

            op = _CZ if matrix is None else matrix
            key = op.tobytes()
            if key not in transfers:
                transfers[key] = _transfer(op)
                live += transfers[key].nbytes + len(key)
            if live + 4 * blocks[group].nbytes > available:
                return None
            front = (group.index(a),) if b is None else (group.index(a), group.index(b))
            axes = range(len(front))
            data = np.moveaxis(blocks[group], front, axes)
            update = (transfers[key] @ data.reshape(4**len(front), -1)).reshape(data.shape)
            if not np.isfinite(update.flat[0]) or update.flat[0] <= 0:
                return None
            update /= update.flat[0]
            blocks[group] = np.moveaxis(update, axes, front)

        for left, right in reversed(joins):
            group = left + right
            if group not in blocks:
                continue
            joint = blocks[group].reshape(4**len(left), -1)
            # Project each side against the other's marginal. The identity
            # entry normalizes each factor. In the Pauli basis, division by
            # sqrt(2**width) converts the residual to Hilbert-Schmidt units.
            u, v = joint @ joint[0], joint.T @ joint[:, 0]
            u /= u[0]
            v /= v[0]
            residual = np.linalg.norm(joint - np.outer(u, v)) / np.sqrt(2**len(group))
            if not np.isfinite(residual) or residual > 1e-6:
                continue
            worst = max(worst, residual)
            del blocks[group]
            live += u.nbytes + v.nbytes - joint.nbytes
            for part, vec in ((left, u), (right, v)):
                blocks[part] = vec.reshape((4,) * len(part))
                for i in part:
                    owner[i] = part

    moments = {}
    for group, data in blocks.items():
        for axes in product((0, 3), repeat=len(group)):
            support = tuple(sorted(i for i, axis in zip(group, axes) if axis))
            if support:
                moments[support] = float(data[axes])
    return moments, peak, worst


def _interaction_weights(links, gates):
    """Rank repeated interactions by their distance from a product operator."""
    weights = [dict.fromkeys(row, 0.) for row in links]
    strengths = {}
    for a, b, matrix in gates:
        if b is None:
            continue
        strength = .5  # CZ
        if matrix is not None:
            key = matrix.tobytes()
            if key not in strengths:
                split = matrix.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
                power = np.linalg.svd(split, compute_uv=False) ** 2
                strengths[key] = float(power[1:].sum() / power.sum())
            strength = strengths[key]
        weights[a][b] += strength
        weights[b][a] += strength
    return weights


def _supports(links, order, available, gates=(), *, with_cache=False):
    """Reserve whole groups with their faces before growing the next frontier."""
    # Each k-wire group owns 3**k float64 values. Each incident wire has
    # one column of four int32 indices (I,X,Y,Z) per orientation of the
    # other k-1 wires. Also allow for the group key, offsets and wire lists.
    columns = [0] + [3**k for k in range(order)]
    cost = [0] + [(24 + 16*k) * columns[k] + 384 + 24*k for k in range(1, order + 1)]
    # Only the active gate uses temporary pair slots, aligned faces, gather
    # buffers and transfer products. Reserve for two endpoints at peak width
    # (32 float64-equivalent entries per endpoint and suffix column).
    scratch = 2 * 32 * 8
    singles = {(i,) for i in range(len(links))}
    free = available - len(singles) * cost[1] - scratch
    if free < 0:
        raise TensorBudgetExceeded("Triple single-wire moments exceed the remaining register workspace.")
    seen = singles | {()}
    remaining = free
    widths = [1] * len(links)
    peak = 1

    def reserve(group):
        nonlocal remaining, peak
        if group in seen:
            return True
        if cost[len(group)] > remaining:
            return False
        new = [face for k in range(2, len(group) + 1)
               for face in combinations(group, k) if face not in seen]
        growth = dict.fromkeys(group, 0)
        amount = 0
        for face in new:
            amount += cost[len(face)]
            for i in face:
                growth[i] += columns[len(face)]
        next_peak = max(peak, max(widths[i] + extra for i, extra in growth.items()))
        amount += scratch * (next_peak - peak)
        if amount > remaining:
            return False
        for i, extra in growth.items():
            widths[i] += extra
        peak = next_peak
        seen.update(new)
        remaining -= amount
        return True

    def complete():
        # Count stars before enumerating. Each connected k-set can have
        # at most k centers, so even this lower bound can rule out a fit.
        for k in range(2, order + 1):
            if sum(comb(len(row), k - 1) for row in links) * cost[k] > k * free:
                return False
        active = singles
        for _ in range(2, order + 1):
            following = set()
            for group in active:
                for i in group:
                    for j in links[i]:
                        if j not in group:
                            larger = tuple(sorted((*group, j)))
                            if not reserve(larger):
                                return False
                            following.add(larger)
            active = following
        return True

    limited = not complete()
    if limited:
        # Cover direct edges in rounds, then grow overlapping neighborhoods
        # around each wire. Never construct the dense set of candidate tuples.
        seen = singles | {()}
        remaining = free
        widths = [1] * len(links)
        peak = 1
        weights = _interaction_weights(links, gates)
        neighbors = [sorted(row, key=lambda j: (-row[j], abs(i - j), j))
                     for i, row in enumerate(weights)]
        for layer in zip_longest(*neighbors):
            for i, j in enumerate(layer):
                if j is not None:
                    reserve(tuple(sorted((i, j))))
            if remaining < cost[2]:
                break
        for root in range(len(links)):
            region = {root}
            scores = weights[root].copy()
            while scores and len(region) < order and remaining >= cost[len(region) + 1]:
                j = max(scores, key=lambda q: (scores[q], -abs(root - q), -q))
                region.add(j)
                del scores[j]
                if not reserve(tuple(sorted(region))):
                    break
                for q, weight in weights[j].items():
                    if q not in region:
                        scores[q] = scores.get(q, 0.) + weight
    groups = sorted(seen, key=lambda x: (len(x), x))
    if with_cache:
        return groups, limited, remaining
    return groups, limited


class _Axes:
    """Address one shared tensor of 3**k Pauli coordinates per k-wire support."""

    def __init__(self, links, groups):
        self.offset = {}
        self.by_wire = [[] for _ in links]
        size = 0
        for group in groups:
            self.offset[group] = size
            size += 3 ** len(group)
            for i in group:
                self.by_wire[i].append(group)
        self.values = np.ones(size, dtype=np.float64)
        self.grids = [np.arange(3**k, dtype=np.int32).reshape((3,) * k)
                      for k in range(len(groups[-1]) + 1)]
        self.local = []
        self.crossings = {}
        self.pairs = {}
        for i, supports in enumerate(self.by_wire):
            rest = [tuple(q for q in group if q != i) for group in supports]
            self.local.append(np.vstack((self._indices(rest), self._indices(rest, i))))

    def _indices(self, rest, *front):
        """Align every orientation of the front wires with the same remaining axes."""
        parts = []
        for suffix in rest:
            axes = front + suffix
            group = tuple(sorted(axes))
            perm = tuple(group.index(i) for i in axes)
            grid = self.grids[len(group)].transpose(perm)
            parts.append((grid + self.offset[group]).reshape(3**len(front), -1))
        return np.hstack(parts)

    def pair_bytes(self, a, b):
        """Bytes retained between gates for this ordered pair."""
        slots, faces = self.pairs.get((a, b), (None, ()))
        arrays = faces + self.crossings.get((a, b), ())
        return sum(x.nbytes for x in arrays) + (0 if slots is None else slots.nbytes)

    def _crossing(self, a, b):
        rest = [tuple(i for i in group if i != a and i != b)
                for group in self.by_wire[a] if b in group]
        both = self._indices(rest, a, b)
        left = self._indices(rest, a)[:2]
        right = self._indices(rest, b)[:2]
        # CZ swaps XX with YY, XY with -YX, and X/Y with XZ/YZ across
        # the edge. ZZ and the two single Z directions are unchanged.
        source = np.vstack([both[[0, 1, 3, 4]], left, right, both[[2, 5, 6, 7]]])
        target = np.vstack([both[[4, 3, 1, 0]], both[[2, 5, 6, 7]], left, right])
        return source, target

    def cz(self, a, b):
        m = self.values
        retained = tuple(sorted((a, b))) in self.offset
        if retained:
            if (a, b) not in self.crossings:
                self.crossings[a, b] = self._crossing(a, b)
            source, target = self.crossings[a, b]
            joint = m[source]
            joint[1:3] *= -1
        # For an unavailable lift <P Z_b>, use <P><Z_b>. Restore all
        # available joint coordinates from the pre-gate tensor below.
        m[self.local[a][1:3]] *= m[self.offset[(b,)] + 2]
        m[self.local[b][1:3]] *= m[self.offset[(a,)] + 2]
        if retained:
            m[target] = joint

    def _pair_slots(self, a, b):
        # Match equal suffix coordinates directly, even when aS and bS
        # are stored but abS is missing. A SWAP exchanges those faces.
        left, right = self.local[a], self.local[b]
        rest_ids, ia, ib = np.intersect1d(left[0], right[0], assume_unique=True, return_indices=True)
        faces = (rest_ids, left[1:, ia], right[1:, ib])
        # Align II, IX, ..., ZZ for every suffix with a full joint tensor.
        rest = [tuple(i for i in group if i != a and i != b)
                for group in self.by_wire[a] if b in group]
        if not rest:
            return None, faces
        both = self._indices(rest, a, b)
        slots = np.empty((4, 4, both.shape[1]), dtype=both.dtype)
        slots[0, 0] = self._indices(rest)
        slots[1:, 0] = self._indices(rest, a)
        slots[0, 1:] = self._indices(rest, b)
        slots[1:, 1:] = both.reshape(3, 3, -1)
        return slots.reshape(16, -1), faces

    def pair(self, a, b, transfer):
        if (a, b) not in self.pairs:
            self.pairs[a, b] = self._pair_slots(a, b)
        slots, (rest, sa, sb) = self.pairs[a, b]
        m = self.values
        left, right = self.local[a], self.local[b]
        va, vb = m[left[:, 0]], m[right[:, 0]]
        if slots is None:
            scale = transfer[0] @ np.outer(va, vb).ravel()
        else:
            joint = transfer @ m[slots]
            scale = joint[0, 0]
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid two-wire norm in Triple moment sampling")

        # Contract a missing partner against its pre-gate Bloch vector.
        # Compute both sides before writing, then restore all available
        # correlations using the pre-gate tensors above.
        t = transfer.reshape(4, 4, 4, 4)
        ta, tb = t[1:, 0], t[0, 1:].transpose(0, 2, 1)
        out_a = (ta @ vb) @ m[left]
        out_b = (tb @ va) @ m[right]
        extra_a = ta[:, 0, 1:] @ (m[sb] - vb[1:, None] * m[rest])
        extra_b = tb[:, 0, 1:] @ (m[sa] - va[1:, None] * m[rest])
        m[left[1:]] = out_a / scale
        m[right[1:]] = out_b / scale
        m[sa] += extra_a / scale
        m[sb] += extra_b / scale
        if slots is not None:
            m[slots] = joint / scale

    def rotate(self, i, transfer):
        slots = self.local[i]
        m = self.values
        # Include the identity component and the local normalization for
        # learned matrices that are slightly nonunitary.
        updated = transfer @ m[slots]
        scale = updated[0, 0]
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid norm in Triple moment sampling")
        m[slots] = updated / scale


def _local_tables(moments, n):
    """Build one normalized conditional per wire from a retained neighborhood.

    Select earlier wires by the total squared covariance of their parity
    products with this output. A complete prefix wins whenever available.
    """
    best = [(-1., 0, ()) for _ in range(n)]
    for group in moments:
        parents, i = group[:-1], group[-1]
        score = fsum(
            (moments[face + (i,)] - moments[face] * moments[i,]) ** 2
            for size in range(1, len(group)) for face in combinations(parents, size)
        )
        best[i] = max(best[i], (score, len(group), group))

    tables = []
    projected = 0
    for _, width, group in best:
        # Invert the local Walsh transform. The measured wire is the low bit.
        p = np.ones(1 << width)
        for mask in range(1, len(p)):
            face = tuple(wire for j, wire in enumerate(group) if mask & (1 << (width - 1 - j)))
            p[mask] = moments[face]
        for j in range(width):
            pair = p.reshape(-1, 2, 1 << j)
            lo = pair[:, 0].copy()
            pair[:, 0] += pair[:, 1]
            pair[:, 1] = lo - pair[:, 1]
        p /= len(p)
        if p.min() < -1e-12:
            # Truncated moments can describe an unphysical marginal. Find
            # the nearest normalized nonnegative joint in Euclidean distance.
            ordered = np.sort(p)[::-1]
            threshold = (ordered.cumsum() - 1) / np.arange(1, len(p) + 1)
            p -= threshold[ordered > threshold][-1]
            projected += 1
        joint = np.maximum(p, 0).reshape(-1, 2)
        mass = joint.sum(axis=1, keepdims=True)
        # An unseen parent configuration can be reached after neural readout.
        probs = np.broadcast_to(joint.sum(axis=0), joint.shape).copy()
        np.divide(joint, mass, out=probs, where=mass > 1e-12)
        np.maximum(probs, 1e-12, out=probs)
        probs /= probs.sum(axis=1, keepdims=True)
        tables.append((group[:-1], torch.from_numpy(np.log(probs).astype(np.float32))))
    return tables, projected


class TripleMoments:
    """Approximate Z readout from retained local Pauli products."""

    def __init__(self, field: VertexField, order: int, *, constraints=None):
        if order < 2:
            raise ValueError("The Triple moment order must be at least two")
        self.order = order
        self.n = field.n
        self.constraints = constraints or {}
        available = field.budget - field.nbytes - constraint_bytes(self.constraints)
        inputs, links, gates = _rotations(field)
        self.layer_residual = None
        layered = _layer_moments(inputs, gates, order, available) if order < self.n else None
        if layered is not None:
            self.moments, self.max_order, self.layer_residual = layered
            self.limited = False
            self.l1 = fsum(map(abs, self.moments.values()))
            # Each final factor includes every subset, so its full measured
            # prefix is available even when the global Walsh sum is sparse.
            self.tables, self.projected = _local_tables(self.moments, self.n)
            self.readout_batch = max(1, available // (128 * self.n))
            warnings.warn(
                f"Triple retained complete local tensors up to {self.max_order} wires. "
                f"Maximum local separation residual {self.layer_residual:.3g}. "
                f"Projected {self.projected} inconsistent neighborhoods.",
                RuntimeWarning, stacklevel=3,
            )
            return
        groups, self.limited, cache_free = _supports(
            links, min(order, self.n), available, gates, with_cache=True)
        self.max_order = len(groups[-1])
        if self.limited:
            warnings.warn(
                f"Triple selected {len(groups) - 1:,} local groups up to order {self.max_order} "
                f"to fit the workspace (requested order {order}). Other correlations are factorized.",
                RuntimeWarning, stacklevel=3,
            )
        axes = _Axes(links, groups)
        for i, psi in inputs.items():
            bloch = np.einsum("i,aij,j->a", psi.conj(), _BASIS[1:], psi).real
            axes.values[axes.local[i][1:]] *= bloch[:, None]
        transfers = {}
        uses = Counter((a, b) for a, b, _ in gates if b is not None)
        cached = {}
        for a, b, matrix in gates:
            if matrix is None:
                axes.cz(a, b)
            else:
                key = matrix.tobytes()
                if key not in transfers:
                    transfers[key] = _transfer(matrix)
                if b is None:
                    axes.rotate(a, transfers[key])
                else:
                    axes.pair(a, b, transfers[key])
            if b is not None:
                uses[a, b] -= 1
                # A repeated edge may keep its indexing arrays only in the
                # space left after all groups and the next gate's scratch.
                cache_free += cached.pop((a, b), 0)
                if uses[a, b] and not self.limited:
                    size = axes.pair_bytes(a, b)
                    if size <= cache_free:
                        cached[a, b] = size
                        cache_free -= size
                        continue
                axes.pairs.pop((a, b), None)
                axes.crossings.pop((a, b), None)

        # The last entry in each coordinate tensor is the all-Z direction.
        self.moments = {group: float(axes.values[pos + 3**len(group) - 1])
                        for group, pos in axes.offset.items() if group}
        del axes, groups
        self.l1 = fsum(map(abs, self.moments.values()))
        if not np.isfinite(self.l1):
            raise ValueError("Nonfinite Triple moments")
        self.tables = None
        self.projected = 0
        # The global Walsh expansion is guaranteed positive only at low
        # total weight. Strong correlations use a product of conditionals.
        if self.l1 >= 1 - 1e-12:
            self.tables, self.projected = _local_tables(self.moments, self.n)
            self.readout_batch = max(1, available // (128 * self.n))
            warnings.warn(
                "Triple is using approximate local conditional probabilities. "
                f"Projected {self.projected} inconsistent neighborhoods onto the probability simplex.",
                RuntimeWarning, stacklevel=3,
            )
            return
        buckets = [[] for _ in range(self.n)]
        for group, value in self.moments.items():
            buckets[group[-1]].append((group[:-1], value))
        self.terms = []
        for terms in buckets:
            # The extra sign at n is always +1 and pads shorter products.
            width = max(len(group) for group, _ in terms)
            indices = np.full((width, len(terms)), self.n, dtype=np.intp)
            for j, (group, _) in enumerate(terms):
                indices[:len(group), j] = group
            self.terms.append((indices, np.array([v for _, v in terms])))
        self.readout_batch = max(1, available // (64 * (self.n + max(map(len, buckets)))))

    def conditionals(self, bits):
        """Read the free bits locally and solve parity pivots in prefix order."""
        if not self.constraints:
            yield from self._local_conditionals(bits)
            return
        for i, logp in enumerate(self._local_conditionals(bits)):
            if i in self.constraints:
                mask = self.constraints[i]
                value = bits.new_full((len(bits),), mask >> self.n, dtype=torch.long)
                mask &= (1 << self.n) - 1
                while mask:
                    bit = mask & -mask
                    value ^= bits[:, bit.bit_length() - 1]
                    mask ^= bit
                # Keep decoder inputs finite. The sampler enforces the pivot
                # exactly before requesting the next local conditional.
                logp = logp.new_full(logp.shape, log(1e-12))
                logp.scatter_(1, value[:, None], 0.)
            yield logp

    def _local_conditionals(self, bits):
        """Advance the prefix mass by the signed terms ending on this wire."""
        if self.tables is not None:
            for parents, logp in self.tables[:bits.size(1)]:
                index = bits.new_zeros(len(bits), dtype=torch.long)
                for parent in parents:
                    index = 2 * index + bits[:, parent]
                yield logp.to(bits.device)[index]
            return
        signs = np.ones((len(bits), self.n + 1))
        mass = np.ones(len(bits))
        for i, (indices, coefficients) in enumerate(self.terms[:bits.size(1)]):
            products = np.ones((len(bits), len(coefficients)))
            for row in indices:
                products *= signs[:, row]
            correction = np.einsum("bi,i->b", products, coefficients)
            bias = correction / mass
            logp = np.log1p(np.stack((bias, -bias), axis=1)) - log(2)
            yield torch.from_numpy(logp).to(bits.device, torch.float32)
            signs[:, i] = 1 - 2 * bits[:, i].detach().cpu().numpy()
            mass += signs[:, i] * correction


class EchoReadout:
    """Stream two orientations of one shared sign through local mixers.

    Before the last reversible layer, a word y has amplitude
    sum_s initial[s] * prod_i local[i, y_i, s]. Trace each unseen wire
    by multiplying overlaps. The final mixer only interferes y with
    the word obtained by pulling one output flip back through that layer.
    """

    shared_signs = 1

    def __init__(self, initial, local, suffix, wire, mixer, flips, available, *, outputs=None):
        self.n = len(local)
        self.initial = initial
        self.local = local
        self.wire = wire
        self.mixer = mixer
        self.flips = flips

        # Every permutation of two bits is affine. The difference between
        # the two predecessors is independent of the sampled word.
        delta = np.zeros(self.n, np.uint8)
        delta[wire] = 1
        moves = []
        for a, b, dest, phase in reversed(suffix):
            inverse = dest.argsort()
            diff = inverse[0] ^ inverse[2 * delta[a] + delta[b]]
            delta[a], delta[b] = divmod(diff, 2)
            relative = phase[np.arange(4) ^ diff] / phase
            moves.append((a, b, dest, None if np.all(relative == 1) else relative))
        self.moves = moves[::-1]
        self.delta = delta

        # G_i[s,t] is the overlap on sites strictly after i. This also
        # handles learned local operators whose columns are not orthogonal.
        gram = local.conj().transpose(0, 2, 1) @ local
        self.overlap = np.ones_like(gram)
        self.overlap[:-1] = np.cumprod(gram[:0:-1], axis=0)[::-1]
        self.nbytes = (initial.nbytes + local.nbytes + flips.nbytes + delta.nbytes
                       + self.overlap.nbytes + 128 * len(moves))
        # Sampling only needs a ratio of phases. Exact amplitude queries
        # also need the phase on each predecessor and each output wire.
        self.outputs = outputs
        if outputs is not None:
            self.suffix = suffix
            self.nbytes += 128 * len(suffix)
        self.draw_batch = (available - self.nbytes) // (16 * self.n + 1024)

    def amplitudes(self, bits):
        """Undo the reversible suffix for both inputs to the final mixer."""
        if self.outputs is None:
            raise ValueError("Echo amplitude queries require keep_phase=True")
        before = bits ^ self.flips
        phase = np.ones(len(bits), complex)
        for q, op in enumerate(self.outputs):
            if q != self.wire:
                phase *= op[bits[:, q], before[:, q]]
        result = np.zeros(len(bits), complex)
        for k in (0, 1):
            mid = before.copy()
            mid[:, self.wire] = k
            coeff = self.mixer[bits[:, self.wire], k]
            for a, b, dest, weights in reversed(self.suffix):
                x = dest.argsort()[2 * mid[:, a] + mid[:, b]]
                coeff *= weights[x]
                mid[:, a], mid[:, b] = x >> 1, x & 1
            pair = np.tile(self.initial, (len(bits), 1))
            for q, op in enumerate(self.local):
                pair *= op[mid[:, q]]
            result += coeff * pair.sum(axis=1)
        return phase * result

    @staticmethod
    def _p0(mass):
        norm = mass.sum(axis=1)
        if np.any(~np.isfinite(norm) | (norm <= 0)):
            raise FloatingPointError("Invalid Triple echo probability")
        return np.clip(mass[:, 0] / norm, 0., 1.)

    def _probabilities(self, bits):
        chosen = np.broadcast_to(self.initial, (len(bits), 2))
        partner = chosen
        for i, (op, overlap) in enumerate(zip(self.local, self.overlap)):
            trial = chosen[:, None, :] * op
            mass = np.einsum("bxi,ij,bxj->bx", trial.conj(), overlap, trial).real
            yield i, self._p0(mass)
            chosen = chosen * op[bits[:, i]]
            partner = partner * op[bits[:, i] ^ self.delta[i]]
            if i % 32 == 31:
                # Keep the relative phase and magnitude of the two words.
                scale = np.maximum(abs(chosen).max(1), abs(partner).max(1))
                if np.any(~np.isfinite(scale) | (scale <= 0)):
                    raise FloatingPointError("Invalid Triple echo scale")
                chosen /= scale[:, None]
                partner /= scale[:, None]

        # Sampling y selects the pair with mass |A(y)|² + |A(y xor delta)|².
        # Discard the internal choice and draw the last bit coherently.
        left, right = chosen.sum(1), partner.sum(1)
        for a, b, dest, phase in self.moves:
            x = 2 * bits[:, a] + bits[:, b]
            if phase is not None:
                right *= phase[x]
            y = dest[x]
            bits[:, a], bits[:, b] = y >> 1, y & 1
        k = bits[:, self.wire]
        result = left[:, None] * self.mixer[:, k].T + right[:, None] * self.mixer[:, k ^ 1].T
        yield self.wire, self._p0(abs(result)**2)
        bits ^= self.flips

    def draw_batches(self, shots, batch, rng, device):
        if not 0 < batch <= self.draw_batch:
            raise ValueError("Batch exceeds the Triple echo workspace")
        limit = self.draw_batch // batch * batch
        for start in range(0, shots, limit):
            bits = np.empty((min(limit, shots - start), self.n), np.uint8)
            for wire, p0 in self._probabilities(bits):
                bits[:, wire] = rng.random(len(bits)) >= p0
            for i in range(0, len(bits), batch):
                yield torch.as_tensor(bits[i:i + batch], device=device, dtype=torch.long)


def _echo_phase_field(field, stream, available):
    """Remove magnitude drift from learned phase gates before local fusion."""
    # The saved field already contains products such as H T H. Correct
    # each distinct primitive once without modifying the shared predictions.
    replacements = {}
    for index, op in enumerate(stream.operators):
        if op.shape != (2, 2) or op[0, 1] != 0 or op[1, 0] != 0:
            continue
        diagonal = op.diagonal()
        magnitude = diagonal.abs()
        if 0 < (magnitude - 1).abs().max().item() < 1e-6:
            replacements[index] = torch.diag(diagonal / magnitude)
    if not replacements:
        return field

    def gates():
        wires = iter(stream.wiring)
        for a, b, index in zip(wires, wires, wires, strict=True):
            yield a, b, replacements.get(index, stream.operators[index])

    return VertexField(field.n, gates(), available)


def echo_readout(field, available, *, stream=None, keep_phase=False):
    """Find a single input sign and a single output mixer in the learned field."""
    from .tetrahedron import _symmetry

    n = field.n
    # Price unpacked gate matrices, wire labels and per-wire products
    # before building the temporary view of the learned field.
    if 512 * (field.size + len(field.fields) + n) > available:
        return None
    if stream is not None:
        # Reject multiple final mixers before replaying any phase gates.
        r = field.rotations
        if np.count_nonzero((r[:, 0, 0] != 0) & (r[:, 0, 1] != 0)) > 1:
            return None
        corrected = _echo_phase_field(field, stream, available)
        if corrected is not field:
            field = corrected
            available -= field.nbytes
    flips = np.zeros(n, np.uint8)
    wire = None
    for i, r in enumerate(field.rotations):
        rule = _symmetry(torch.from_numpy(r))
        if rule is not None:
            flips[i] = rule[0][0]
            continue
        if wire is not None:
            return None
        # The mixer must preserve pair mass up to a common scalar.
        gram = r.conj().T @ r
        scale = gram[0, 0].real
        if scale <= 0 or not np.allclose(gram, scale * np.eye(2), atol=1e-14 * scale, rtol=0):
            return None
        wire = i
    if wire is None:
        return None

    inputs, _, gates = _rotations(field, keep_phase=keep_phase)
    shared = [q for q, x in inputs.items() if np.count_nonzero(x) == 2]
    if len(shared) != 1:
        return None
    sign, = shared
    initial = inputs[sign].copy()
    labels = np.array([[np.argmax(abs(inputs[i]))] * 2 for i in range(n)])
    if keep_phase:
        for q, state in inputs.items():
            if q != sign:
                initial *= state[labels[q, 0]]
    labels[sign] = [0, 1]
    local = np.tile(np.eye(2, dtype=complex), (n, 1, 1))
    # Track each wire independently so disjoint gates can be interleaved.
    # 0 = reversible preparation, 1 = local operator, 2 = reversible readout.
    stage = [0] * n
    suffix = []
    for a, b, matrix in gates[:-n]:
        if b is None:
            if stage[a] == 2:
                return None
            stage[a] = 1
            local[a] = matrix @ local[a]
            continue
        rule = _symmetry(torch.from_numpy(_CZ if matrix is None else matrix))
        if rule is None:
            return None
        dest, phase = rule
        if keep_phase:
            phase = matrix[dest, np.arange(4)]
        if stage[a] or stage[b]:
            stage[a] = stage[b] = 2
            suffix.append((a, b, dest, phase))
        else:
            x = 2 * labels[a] + labels[b]
            initial *= phase[x]
            y = dest[x]
            labels[a], labels[b] = y >> 1, y & 1
    if not suffix:
        return None
    local = np.take_along_axis(local, labels[:, None, :], axis=2)
    plan = EchoReadout(initial, local, suffix, wire, field.rotations[wire], flips, available,
                       outputs=field.rotations if keep_phase else None)
    return plan if plan.draw_batch > 0 else None
