"""Tensor register selection and adaptive matrix product state evolution."""

from __future__ import annotations

import os
from collections import deque
from itertools import accumulate

import torch


_SVD_RTOL = 1e-12


class TensorBudgetExceeded(RuntimeError):
    """The next factorization would exceed the configured working memory."""


def _wire_order(n, pairs):
    """Prefer an order with few interactions crossing each tensor bond."""
    neighbors = [dict() for _ in range(n)]
    for a, b in pairs:
        neighbors[a][b] = neighbors[b][a] = None

    def walk(start, *, reverse=False, by_degree=False):
        order, seen = [], set()
        for root in [start, *range(n)]:
            if root in seen:
                continue
            stack = [root]
            while stack:
                q = stack.pop()
                if q not in seen:
                    seen.add(q)
                    order.append(q)
                    candidates = list(neighbors[q])
                    if reverse:
                        candidates.reverse()
                    if by_degree:
                        candidates.sort(key=lambda wire: len(neighbors[wire]))
                    stack.extend(reversed(candidates))
        return order

    def score(order):
        pos = {q: i for i, q in enumerate(order)}
        changes = [0] * n
        for a, b in pairs:
            i, j = sorted((pos[a], pos[b]))
            changes[i] += 1
            changes[j] -= 1
        active = peak = total = 0
        for change in changes:
            active += change
            peak = max(peak, active)
            total += active
        return peak, total

    endpoint = min(range(n), key=lambda q: len(neighbors[q]))
    # Gate order can introduce the backbone of a graph either before or
    # after its side chains. Consider both traversals before choosing a layout.
    candidates = [list(range(n))]
    for root in dict.fromkeys((0, endpoint)):
        candidates.extend((walk(root), walk(root, reverse=True), walk(root, by_degree=True)))
    return min(candidates, key=score)


def _opening_order(order, pairs):
    """Keep the first two layers local when the full graph obscures them."""
    n = len(order)
    pos = {q: i for i, q in enumerate(order)}
    depth = [0] * n
    edges = [[] for _ in order]
    changes = [0] * n
    for a, b in pairs:
        depth[a] = depth[b] = max(depth[a], depth[b]) + 1
        if depth[a] <= 2:
            edges[a].append(b)
            edges[b].append(a)
            i, j = sorted((pos[a], pos[b]))
            changes[i] += 1
            changes[j] -= 1

    # Two layers of disjoint pairs form paths and even cycles. A breadth-first
    # traversal from a path endpoint (or both ways around a cycle) guarantees
    # at most two edges per cut. Preserve a good whole-circuit order on ties.
    if max(accumulate(changes)) <= 2:
        return None

    seen = set()
    result = []
    for root in sorted(range(n), key=lambda q: len(edges[q])):
        if root in seen:
            continue
        queue = deque([root])
        seen.add(root)
        while queue:
            q = queue.popleft()
            result.append(q)
            for other in edges[q]:
                if other not in seen:
                    queue.append(other)
                    seen.add(other)
    return result


def _congested(order, pairs):
    """Count disjoint paths that can cross a cut in a later matching."""
    pos = {q: i for i, q in enumerate(order)}
    depth = [0] * len(order)
    changes = {}
    for a, b in pairs:
        layer = max(depth[a], depth[b]) + 1
        depth[a] = depth[b] = layer
        if layer > 2:
            i, j = sorted((pos[a], pos[b]))
            diff = changes.setdefault(layer, {})
            diff[i] = diff.get(i, 0) + 1
            diff[j] = diff.get(j, 0) - 1
    # At least a triple of triples interacting across one chain bond.
    return any(max(accumulate(diff[i] for i in sorted(diff))) >= 9
               for diff in changes.values())


class TensorRegister:
    """Sites have shape (left bond, physical bit, right bond).

    Only the predicted complex matrices enter evolution. The internal wire
    permutation is invisible to amplitude queries and causal measurement.
    """

    @classmethod
    def for_circuit(cls, n, qubits, branches):
        """Every circuit register uses Triple, including empty and single-wire inputs."""
        from .triple_register import TripleRegister
        return TripleRegister(range(n), qubits.device)

    def __init__(self, order, device, *, adaptive=False, max_bond=None):
        if max_bond is not None and max_bond < 1:
            raise ValueError("max_bond must be positive or None")
        self.order = order
        self.pos = {q: i for i, q in enumerate(order)}
        self.device = device
        self.budget = int(os.environ.get("SMQ_TENSOR_MB", "5120")) << 20
        self.routed = None
        zero = torch.tensor([1, 0], dtype=torch.complex128).reshape(1, 2, 1)
        self.sites = [zero] * len(order)
        self.storage = len(order) * zero.nbytes
        self._linked = [False] * (len(order) - 1) if adaptive else None
        # Only the neural amplitude estimator requests bounded Schmidt ranks.
        # Keep its chosen wire order and measure weights in a canonical basis.
        self.max_bond = max_bond
        self.truncations = 0
        self._pending_diagonals = {}
        self._canonical = adaptive or max_bond is not None
        # Sites outside this interval already have orthonormal environments.
        self._lo, self._hi = 0, len(order) - 1

    def _check_workspace(self, extra):
        if self.storage + extra > self.budget:
            raise TensorBudgetExceeded(f"tensor workspace exceeds SMQ_TENSOR_MB={self.budget >> 20}")

    def _replace(self, i, left, right):
        a, b = self.sites[i:i + 2]
        self.storage += left.nbytes + right.nbytes - a.nbytes - b.nbytes
        self.sites[i:i + 2] = left, right

    def _shift_left(self, i):
        a, b = self.sites[i:i + 2]
        self._check_workspace(4 * b.nbytes + a.nbytes)
        q, r = torch.linalg.qr(b.flatten(1).mH, mode="reduced")
        self._replace(i, a @ r.mH, q.mH.reshape(-1, b.size(1), b.size(-1)))

    def _center(self, i, end=None):
        """Make both environments isometric so the split measures Schmidt values."""
        if end is None:
            end = i + 1
        while self._lo < i:
            j = self._lo
            a, b = self.sites[j:j + 2]
            self._check_workspace(4 * a.nbytes + b.nbytes)
            q, r = torch.linalg.qr(a.flatten(0, 1), mode="reduced")
            self._replace(j, q.reshape(a.size(0), a.size(1), -1),
                          (r @ b.flatten(1)).reshape(-1, b.size(1), b.size(-1)))
            self._lo += 1
        while self._hi > end:
            self._shift_left(self._hi - 1)
            self._hi -= 1

    def _schmidt(self, matrix):
        try:
            u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        except torch.linalg.LinAlgError:
            # Retry only this cut. If A† / scale = V S U†, then A = U (scale S) V†.
            scale = matrix.abs().amax()
            if not 0 < scale.item() < float("inf"):
                raise FloatingPointError("Invalid Schmidt matrix")
            v, s, uh = torch.linalg.svd(matrix.mH / scale, full_matrices=False)
            u, s, vh = uh.mH, s * scale, v.mH
        rank = int((s > s[0] * _SVD_RTOL).sum())
        if rank == 0:
            raise FloatingPointError("Zero or non-finite Schmidt spectrum")
        if self.max_bond is not None and rank > self.max_bond:
            rank = self.max_bond
            self.truncations += 1
            # Renormalize after each projection so deep circuits stay in range.
            s = s[:rank] / s[:rank].norm()
        return u[:, :rank], s[:rank], vh[:rank]

    def _pair(self, i, op=None):
        if self._canonical:
            self._center(i)
        a, b = self.sites[i:i + 2]
        rows, cols = 2 * a.shape[0], 2 * b.shape[-1]
        # Include the joined sites, singular vectors and SVD workspace.
        self._check_workspace(8 * rows * cols * a.element_size())
        pair = (a.reshape(rows, -1) @ b.reshape(-1, cols)).reshape(a.size(0), 2, 2, b.size(-1))
        if op is None:
            pair = pair.transpose(1, 2)
        else:
            pair = torch.einsum("ijab,xaby->xijy", op, pair)
        u, s, vh = self._schmidt(pair.reshape(rows, cols))
        rank = len(s)
        if not self._canonical:
            scale = s.sqrt()
            left = u * scale
            right = scale[:, None] * vh
        else:
            if self._linked is not None:
                self._linked[i] = rank > 1 and bool(s[1].square() > _SVD_RTOL * s[0].square())
            left = u.clone()
            right = s[:, None] * vh
            self._lo = self._hi = i + 1
        self._replace(i, left.reshape(a.size(0), 2, rank), right.reshape(rank, 2, b.size(-1)))

    def _move(self, wire, dest):
        """Permute tensor axes without inserting physical gates."""
        while self.pos[wire] != dest:
            i = self.pos[wire] if self.pos[wire] < dest else self.pos[wire] - 1
            self._pair(i)
            a, b = self.order[i:i + 2]
            self.order[i:i + 2] = b, a
            self.pos[a], self.pos[b] = i + 1, i

    def _restore(self):
        if self.routed is not None:
            self._move(*self.routed)
            self.routed = None

    def _join_blocks(self, i, j):
        """Move the shorter correlated block to its partner, preserving internal order."""
        def block(p):
            lo = hi = p
            while lo and self._linked[lo - 1]:
                lo -= 1
            while hi < len(self._linked) and self._linked[hi]:
                hi += 1
            return lo, hi

        first, last = block(i)
        if last >= j - 1:
            return
        start, end = block(j)
        gap = start - last - 1
        if last - first <= end - start:
            for p in range(last, first - 1, -1):
                self._move(self.order[p], p + gap)
        else:
            for p in range(start, end + 1):
                self._move(self.order[p], p - gap)

    def _flush_diagonals(self):
        for a, b, diag in self._pending_diagonals.values():
            yield a, b, diag.diag()
        self._pending_diagonals.clear()

    def _commuting_gates(self, wires, one, two, last):
        gates = ((a, b, one[k] if b < 0 or a == b else two[k])
                 for k, (a, b) in enumerate(wires) if a >= 0)
        return self._merge_diagonals(gates, last)

    def _merge_diagonals(self, gates, last):
        """Combine diagonal predictions before routing can truncate their product.

        Keep the run across synthesis chunks. A non-diagonal matrix ends it,
        even if the off-diagonal entries are very small.
        """
        pending = self._pending_diagonals
        for a, b, op in gates:
            single = b < 0 or a == b
            diag = op.diagonal()
            if not torch.equal(op, diag.diag()):
                yield from self._flush_diagonals()
                yield a, b, op
                continue

            key = (a,) if single else (min(a, b), max(a, b))
            if key in pending:
                # Express both diagonals in the first gate's operand order.
                first, second, prev = pending[key]
                if a != first:
                    diag = diag.reshape(2, 2).T.flatten()
                diag = prev * diag
                a, b = first, second
            else:
                # A view would keep the entire synthesis chunk alive.
                diag = diag.clone()
            if torch.all(diag == 1):
                pending.pop(key, None)
            else:
                pending[key] = (a, b, diag)
        if last:
            yield from self._flush_diagonals()

    def _predicted_gates(self, qubits, u1, u2, last):
        # Small, variably sized complex factorizations are done on the CPU.
        def operators(pred, size):
            re, im = pred[0].detach().to("cpu", torch.float64).chunk(2, dim=-1)
            return torch.complex(re, im).reshape(-1, *size)

        one = operators(u1, (2, 2))
        two = operators(u2, (4, 4))
        wires = qubits[0].detach().cpu().tolist()
        return self._commuting_gates(wires, one, two, last)

    def apply(self, qubits, u1, u2, *, last):
        for a, b, op in self._predicted_gates(qubits, u1, u2, last):
            if b < 0 or a == b:
                i = self.pos[a]
                self.sites[i] = torch.einsum("ij,ajb->aib", op, self.sites[i])
                # Predicted one-site matrices need not be exactly unitary.
                if self._canonical:
                    self._lo, self._hi = min(self._lo, i), max(self._hi, i)
                continue
            # Reuse routing across consecutive gates with a common operand.
            # A fan-out then sweeps the chain once, even across gate chunks.
            if self.routed is not None and self.routed[0] not in (a, b):
                self._restore()
            if self._linked is not None and self.routed is None:
                i, j = sorted((self.pos[a], self.pos[b]))
                if j > i + 1:
                    self._join_blocks(i, j)
            if abs(self.pos[a] - self.pos[b]) > 1:
                if self.routed is None:
                    self.routed = (a, self.pos[a])
                wire = self.routed[0]
                target = self.pos[b if wire == a else a]
                self._move(wire, target + (1 if self.pos[wire] > target else -1))
            i, j = self.pos[a], self.pos[b]
            op = op.reshape(2, 2, 2, 2)
            self._pair(min(i, j), op if i < j else op.permute(1, 0, 3, 2))
        if last:
            self._restore()

    def finish(self):
        # Right canonical form makes every unmeasured suffix an identity.
        for i in range(len(self.sites) - 2, -1, -1):
            self._shift_left(i)
        norm = self.sites[0].norm()
        if not torch.isfinite(norm) or norm == 0:
            raise ValueError("Invalid norm for learned tensor register")
        self.sites[0] = self.sites[0] / norm
        self.sites = [a.to(self.device) for a in self.sites]
        self.ordered = self.order == list(range(len(self.order)))
        # Reordered queries cache left/right density matrices per sampled row.
        # In natural order only one row vector has to be carried forward.
        ranks = [a.shape[-1] for a in self.sites]
        elements = max(ranks) if self.ordered else sum(r*r for r in ranks)
        self.readout_batch = max(1, self.budget // (6 * elements * self.sites[0].element_size()))

    def log_amplitudes(self, bits):
        left = self.sites[0].new_ones((len(bits), 1))
        logmag = left.real.new_zeros(len(bits))
        for q, site in zip(self.order, self.sites):
            a, b = site.unbind(1)
            left = torch.where(bits[:, q, None] > 0, left @ b, left @ a)
            scale = left.abs().amax(dim=1)
            logmag += scale.log()
            left = left / scale.clamp_min(1e-300)[:, None]
        return logmag, torch.where(logmag.isneginf(), 1, left[:, 0])

    def log_probs(self, bits):
        return torch.cat([torch.stack(list(self.conditionals(batch)), dim=1)
                          for batch in bits.split(self.readout_batch)])

    def conditionals(self, bits):
        """Yield log p(bit[q] | bits[:q]) before the sampler writes bit[q].

        Only the interval between consecutive measured sites needs updating.
        Unmeasured sites on that interval must be summed over both outcomes.
        """
        if self.ordered:
            env = self.sites[0].new_ones((len(bits), 1))
            for q in range(bits.size(1)):
                a, b = self.sites[q].unbind(1)
                v0, v1 = env @ a, env @ b
                weights = torch.stack([v0.abs().square().sum(1), v1.abs().square().sum(1)], 1)
                weights = weights.clamp_min(1e-12)
                yield (weights / weights.sum(1, keepdim=True)).log().float()
                env = torch.where(bits[:, q, None] > 0, v1, v0)
                env = env / env.abs().amax(dim=1, keepdim=True).clamp_min(1e-300)
            return

        n = len(self.sites)
        left, right = [None] * (n + 1), [None] * (n + 1)
        left[0] = self.sites[0].new_ones((1, 1, 1))

        def propagate(i, env, forward):
            a, b = self.sites[i].unbind(1)
            if not forward:
                a, b = a.mH, b.mH
            if env is None:
                v0, v1 = a.mH @ a, b.mH @ b
            else:
                v0, v1 = a.mH @ env @ a, b.mH @ env @ b
            wire = self.order[i]
            if wire < q:
                val = torch.where(bits[:, wire, None, None] > 0, v1, v0)
            else:
                val = v0 + v1
            return val / val.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-300)

        prev = 0
        for q in range(bits.size(1)):
            p = self.pos[q]
            for i in range(prev, p):
                left[i + 1] = propagate(i, left[i], True)
            for i in range(prev, p, -1):
                right[i] = propagate(i, right[i + 1], False)
            a, b = self.sites[p].unbind(1)
            suffix = right[p + 1]

            def weight(mat):
                x = mat.mH @ left[p] @ mat
                if suffix is None:
                    return x.diagonal(dim1=-2, dim2=-1).sum(-1).real
                return (x * suffix.transpose(-2, -1)).sum((-1, -2)).real

            prob = torch.stack([weight(a), weight(b)], -1).clamp_min(1e-12)
            yield (prob / prob.sum(-1, keepdim=True)).log().float().expand(len(bits), -1)
            prev = p

    def observables(self):
        """X, Y, Z and cyclic nearest-neighbor ZZ in original wire order."""
        n = len(self.sites)
        out = self.sites[0].real.new_empty((n, 4))
        env = self.sites[0].new_ones((1, 1))
        for i, q in enumerate(self.order):
            a, b = self.sites[i].unbind(1)
            v0, v1 = a.mH @ env @ a, b.mH @ env @ b
            cross = (a.mH @ env @ b).trace()
            out[q, 0], out[q, 1] = 2 * cross.real, 2 * cross.imag
            out[q, 2] = (v0 - v1).trace().real
            prev = (q - 1) % n
            for other, slot in (((q + 1) % n, q), (prev, prev)):
                j = self.pos[other]
                if j <= i:
                    continue
                z = v0 - v1
                for k in range(i + 1, j):
                    x, y = self.sites[k].unbind(1)
                    z = x.mH @ z @ x + y.mH @ z @ y
                x, y = self.sites[j].unbind(1)
                out[slot, 3] = (x.mH @ z @ x - y.mH @ z @ y).trace().real
            env = v0 + v1
        if n == 1:
            out[0, 3] = 1
        return out.float().unsqueeze(0)


class NeuralAmplitudeRegister(TensorRegister):
    """Matrix-product readout with fixed wire order and one or two bits per site."""

    def __init__(self, order, *, max_bond, pair_wires=True):
        super().__init__(order, "cpu", max_bond=max_bond)
        # The outer log2(D) wires on either side cannot exceed rank D.
        # Inside, two D x 2 x D sites fit in one D x 4 x D site without
        # having to project the cut between their physical bits.
        edge = int(max_bond).bit_length() - 1 if pair_wires and max_bond else len(order)
        self.groups = []
        for i, wire in enumerate(order):
            if edge < i < len(order) - edge and len(self.groups[-1]) == 1:
                self.groups[-1] += (wire,)
            else:
                self.groups.append((wire,))
        self.slots = {q: (i, k) for i, group in enumerate(self.groups) for k, q in enumerate(group)}
        vacuum = self.sites[0]
        pair = vacuum.new_zeros(1, 4, 1)
        pair[0, 0, 0] = 1
        self.sites = [vacuum if len(g) == 1 else pair for g in self.groups]
        self._hi = len(self.sites) - 1

    def _local(self, wire, op):
        """Lift one wire's operator (possibly batched) to its site's basis."""
        i, bit = self.slots[wire]
        if len(self.groups[i]) == 1:
            return op
        eye = torch.eye(2, dtype=op.dtype)
        return torch.kron(eye, op.contiguous()) if bit else torch.kron(op.contiguous(), eye)

    def apply(self, qubits, u1, u2, *, last):
        self._apply_operators(self._predicted_gates(qubits, u1, u2, last))

    def apply_stream(self, stream):
        """Reuse the same learned matrices when a direct map was unavailable."""
        self._apply_operators(self._merge_diagonals(stream.gates(len(stream.wiring)), True))

    def _apply_operators(self, gates):
        for a, b, op in gates:
            i, bit = self.slots[a]
            if b < 0 or a == b:
                op = self._local(a, op)
            else:
                j, other = self.slots[b]
                if (i, bit) > (j, other):
                    a, b, i, j = b, a, j, i
                    op = op.reshape(2, 2, 2, 2).permute(1, 0, 3, 2).reshape(4, 4)
                if i != j:
                    self._span(i, j, a, b, op)
                    continue
            self.sites[i] = op @ self.sites[i]
            self._lo, self._hi = min(self._lo, i), max(self._hi, i)

    def _span(self, i, j, a, b, op):
        """Apply a distant gate before projecting any bond in its support."""
        self._center(i, j)
        # U = sum_xy |x><y| (on a) times U[x,:,y,:] (on b). Carry the
        # shared index across the segment. Only exact zero blocks can go.
        blocks = op.reshape(2, 2, 2, 2).transpose(1, 2).reshape(4, 2, 2)
        live = blocks.ne(0).any(dim=(1, 2))
        if not live.any():
            raise ValueError("Zero two-wire operator in neural amplitude readout")
        left = self._local(a, torch.eye(4, dtype=op.dtype)[live].reshape(-1, 2, 2))
        right = self._local(b, blocks[live])
        count = len(left)
        self._check_workspace(2 * count * self.sites[j].nbytes)
        tail = torch.einsum("pva,lab->plvb", right, self.sites[j]).flatten(0, 1)

        # A right-to-left QR sweep transports every term without swapping
        # qubits or materializing an identity operator on intervening sites.
        for k in range(j, i, -1):
            prev = self.sites[k - 1]
            # The propagated virtual index can expand both sides of a site.
            width = min(tail.size(0), tail.size(1) * tail.size(2))
            joined_bytes = count * prev.size(0) * prev.size(1) * width * prev.element_size()
            self._check_workspace(5 * tail.nbytes + 2 * joined_bytes)
            q, r = torch.linalg.qr(tail.flatten(1).mH, mode="reduced")
            current = q.mH.reshape(-1, tail.size(1), tail.size(2))
            carry = r.mH.reshape(count, prev.size(2), -1)
            joined = (prev.flatten(0, 1) @ carry).reshape(count, prev.size(0), prev.size(1), -1)
            tail = (torch.einsum("pua,plar->lur", left, joined)
                    if k == i + 1 else joined.flatten(0, 1))
            self._replace(k - 1, tail, current)

        # The environment on both sides is now isometric. Each remaining
        # cut is tested once, on the state after the complete gate.
        for k in range(i, j):
            x, y = self.sites[k:k + 2]
            self._check_workspace(8 * x.nbytes + y.nbytes)
            u, s, vh = self._schmidt(x.flatten(0, 1))
            new_left = u.clone().reshape(x.size(0), x.size(1), -1)
            new_right = ((s[:, None] * vh) @ y.flatten(1)).reshape(len(s), y.size(1), -1)
            self._replace(k, new_left, new_right)
        self._lo = self._hi = j

    def log_amplitudes(self, bits):
        left = self.sites[0].new_ones((len(bits), 1))
        logmag = left.real.new_zeros(len(bits))
        rows = torch.arange(len(bits))
        for group, site in zip(self.groups, self.sites):
            index = bits[:, group[0]].long()
            if len(group) == 2:
                index = 2 * index + bits[:, group[1]]
            values = (left @ site.flatten(1)).reshape(len(bits), site.size(1), -1)
            left = values[rows, index]
            scale = left.abs().amax(dim=1)
            logmag += scale.log()
            left = left / scale.clamp_min(1e-300)[:, None]
        return logmag, torch.where(logmag.isneginf(), 1, left[:, 0])
