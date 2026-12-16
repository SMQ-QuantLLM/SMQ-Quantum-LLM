"""Two-block coherent shot readout for Triple's fitted phase gates.

The joint amplitude for words a, b is L[a] @ R[b].T. A crossing CZ adds
two phase terms. Householder QR on one side absorbs the entire triangular
factor into its partner. No sign is sampled or singular value discarded.
"""

from math import expm1, log1p

import numpy as np
import torch

from .tetrahedron import _bits
from .triple_correction import _sign_ops
from .triple_parity import _MAX_LOG_ERROR


def _layout(n, ops, available, group_rank):
    """Price contiguous cuts before allocating either block."""
    crossings = [0] * (n + 1)
    for a, b, _ in ops:
        if b >= 0:
            lo, hi = sorted((a, b))
            crossings[lo] += 1
            crossings[hi] -= 1

    best = None
    count = 0
    for cut in range(1, n):
        count += crossings[cut - 1]
        if not count:
            continue
        # Each crossing can double the column count up to the smaller side.
        small, large = sorted((cut, n - cut))
        width = min(count, small)
        if large + width > group_rank:
            continue  # Folding in logical coordinates is cheaper.
        d, e, rank = 1 << small, 1 << large, 1 << width
        # Live factors, doubled phase columns, QR work copies, Q and R,
        # partner update, labels, and one readout row. Use complex128.
        peak = 16 * rank * (12 * d + 4 * e + 2 * rank) + 128 * (d + e + n)
        if peak > available:
            continue
        # Prefer a smaller factor first, then balance the query dimensions.
        key = (large + width, large, count, cut)
        if best is None or key < best[0]:
            best = key, cut, count, peak, e * rank**2
    if best is None:
        return None
    _, cut, count, peak, update_work = best
    # A single large triangular update can cost more than folding all
    # gates. Keep the logical plan in that case if its table fits.
    if (128 << group_rank) <= available and update_work > (len(ops) << group_rank):
        return None
    return cut, count, peak


def _local(block, stride, matrix):
    pairs = block.reshape(-1, 2, stride * block.shape[1])
    zero = pairs[:, 0].copy()
    one = pairs[:, 1]
    pairs[:, 0] = matrix[0, 0] * zero + matrix[0, 1] * one
    pairs[:, 1] = matrix[1, 0] * zero + matrix[1, 1] * one


def _phase_qr(block, bit, *, check=False):
    """Keep the coefficient maps for both S and its conjugate."""
    phase = np.where(np.arange(len(block)) & bit, 1j, 1.)[:, None]
    x = np.concatenate((phase * block, phase.conj() * block), axis=1)
    q, triangular = np.linalg.qr(x, mode="reduced")
    residual = float(np.max(np.abs(x - q @ triangular))) if check else 0.
    return np.ascontiguousarray(q), triangular, residual


def _cross(left, right, a, b):
    # CZ = ((1-i) S x S + (1+i) S* x S*) / 2, with S = diag(1,i).
    # Place the smaller block on the QR side, even for reversed operands.
    if len(left) > len(right):
        right, left = _cross(right, left, b, a)
        return left, right
    q, triangular, _ = _phase_qr(left, a)
    phase = np.where(np.arange(len(right)) & b, 1j, 1.)[:, None]
    phase *= .5 - .5j
    columns = right.shape[1]
    y = np.empty((len(right), 2 * columns), dtype=complex)
    np.multiply(phase, right, out=y[:, :columns])
    np.multiply(phase.conj(), right, out=y[:, columns:])
    # This is a bilinear amplitude. Conjugation only enters the Born rule.
    return q, np.ascontiguousarray(y @ triangular.T)


def _evolve(n, cut, ops):
    sizes = (cut, n - cut)
    blocks = [np.eye(1 << size, 1, dtype=np.complex128) for size in sizes]
    wires = [(side, 1 << i) for side, size in enumerate(sizes) for i in reversed(range(size))]
    phase = 1.
    for a, b, op in ops:
        h, i = wires[a]
        if b < 0:
            _local(blocks[h], i, op)
            continue
        phase *= op
        g, j = wires[b]
        if h == g:
            mask = i | j
            blocks[h][(np.arange(len(blocks[h])) & mask) == mask] *= -1
        else:
            blocks[h], blocks[g] = _cross(blocks[h], blocks[g], i, j)
    blocks[0] *= phase
    return blocks


def _levels(mass):
    """Sum siblings once, then expose the two next-bit masses in prefix order."""
    levels = []
    while mass.shape[-1] > 1:
        pair = mass.reshape(*mass.shape[:-1], -1, 2)
        levels.append(pair)
        mass = pair.sum(axis=-1)
    levels.reverse()
    return levels


class HouseholderReadout:
    """Marginalize the right block, then open only requested left prefixes."""
    exact_zeros = True

    def __init__(self, left, right, constraints, available):
        self.left, self.right = left, right
        self.constraints = constraints
        self.cut = len(left).bit_length() - 1
        self.n = self.cut + len(right).bit_length() - 1
        gram = right.T @ right.conj()
        mass = np.einsum("ij,ij->i", left @ gram, left.conj()).real.clip(min=0.)
        if not np.isfinite(mass).all() or mass.sum() <= 0:
            raise FloatingPointError("Invalid Householder readout mass")
        self.levels = _levels(mass)
        self.nbytes = left.nbytes + right.nbytes + sum(x.nbytes for x in self.levels)
        self.readout_batch = (available - self.nbytes) // (128 * (self.n + len(right)))
        # At unit temperature we only need two indices per shot and a
        # single right-block distribution, even for repeated prefixes.
        self.draw_batch = max(1, (available - self.nbytes - 64 * (len(left) + len(right))) // 128)

    def _support(self, mass, start, stop, previous=0):
        """Restrict a block distribution to the proven affine checks."""
        for wire, mask in self.constraints.items():
            if start <= wire < stop:
                fixed = mask >> self.n
                parity = 1 << (stop - 1 - wire)
                for i in _bits(mask & ((1 << self.n) - 1)):
                    if i < start:
                        fixed ^= (previous >> (start - 1 - i)) & 1
                    else:
                        parity ^= 1 << (stop - 1 - i)
                allowed = (np.bitwise_count(np.arange(len(mass)) & parity) & 1) == fixed
                mass = np.where(allowed, mass, 0.)
        total = mass.sum()
        if not np.isfinite(total) or total <= 0:
            raise FloatingPointError("No probability mass on the allowed Householder outcomes")
        return mass / total

    def draw_batches(self, shots, batch, rng, device):
        """Draw whole blocks from the Born rule before splitting for delivery."""
        marginal = self._support(self.levels[-1].ravel(), 0, self.cut)
        limit = max(1, self.draw_batch // batch) * batch
        for offset in range(0, shots, limit):
            first = rng.choice(len(self.left), size=min(limit, shots - offset), p=marginal)
            second = np.empty_like(first)
            # Match the experiment's sorted prefixes and stable draw order.
            order = np.argsort(first, kind="stable")
            labels, counts = np.unique(first[order], return_counts=True)
            start = 0
            for label, count in zip(labels, counts):
                rows = order[start:start + count]
                mass = np.abs(self.right @ self.left[label])**2
                prob = self._support(mass, self.cut, self.n, int(label))
                second[rows] = rng.choice(len(self.right), size=count, p=prob)
                start += count
            for i in range(0, len(first), batch):
                words = (first[i:i + batch] << (self.n - self.cut)) | second[i:i + batch]
                bits = (words[:, None] >> np.arange(self.n - 1, -1, -1)) & 1
                yield torch.as_tensor(bits, dtype=torch.long, device=device)

    def _conditional(self, pair, bits, wire):
        if wire not in self.constraints:
            total = pair.sum(axis=1, keepdims=True)
            prob = np.divide(pair, total, out=np.full_like(pair, .5), where=total > 0)
            with np.errstate(divide="ignore"):
                return torch.from_numpy(np.log(prob)).to(device=bits.device, dtype=torch.float32)
        # Enforce the proven affine relation even on an impossible prefix.
        mask = self.constraints[wire]
        fixed = bits.new_full((len(bits),), mask >> self.n, dtype=torch.long)
        for i in _bits(mask & ((1 << self.n) - 1)):
            fixed ^= bits[:, i].long()
        logp = torch.full((len(bits), 2), -torch.inf, dtype=torch.float32, device=bits.device)
        return logp.scatter_(1, fixed[:, None], 0.)

    def conditionals(self, bits):
        # The decoder writes each bit after the yield. Read it before advancing.
        prefix = np.zeros(len(bits), dtype=np.intp)
        for i, table in enumerate(self.levels[:bits.shape[1]]):
            yield self._conditional(table[prefix], bits, i)
            prefix = 2 * prefix + bits[:, i].detach().cpu().numpy()
        if bits.shape[1] <= self.cut:
            return
        labels, inverse = np.unique(prefix, return_inverse=True)
        mass = np.abs(self.left[labels] @ self.right.T)**2
        prefix.fill(0)
        for i, table in enumerate(_levels(mass)[:bits.shape[1] - self.cut], self.cut):
            yield self._conditional(table[inverse, prefix], bits, i)
            prefix = 2 * prefix + bits[:, i].detach().cpu().numpy()


def householder_readout(n, stream, available, info, constraints, correction):
    """Use only a complete, in-budget recombination of the learned gates."""
    rank = info["peak_amplitude_rank"]
    if n < 2 or (n + 1) // 2 >= rank or (16 << ((n + 1) // 2)) > available:
        return None
    fitted = _sign_ops(correction, n, stream, available)
    if fitted is None:
        return None
    ops, error, learned, reserve = fitted
    space = available - reserve
    plan = _layout(n, ops, space, rank)
    if plan is None:
        return None
    if learned:
        # _sign_ops prices the uncorrected fit. Also charge the change
        # from using the checkpoint's phase correction on each mixer.
        errors = {}
        bound = log1p(error)
        for (_, b, op), k in zip(ops, stream.wiring[2::3], strict=True):
            if b < 0:
                if k not in errors:
                    raw = stream.operators[k].numpy()
                    scale = np.vdot(op, raw) / 2
                    if not scale:
                        return None
                    errors[k] = log1p(float(np.linalg.norm(raw / scale - op)))
                bound += errors[k]
        if not np.isfinite(bound) or bound > _MAX_LOG_ERROR:
            return None
        error = expm1(bound)
    cut, count, peak = plan
    try:
        left, right = _evolve(n, cut, ops)
    except np.linalg.LinAlgError:
        return None
    view = HouseholderReadout(left, right, constraints, space)
    if view.readout_batch < 1:
        return None
    info.update(householder_cut=cut, householder_crossings=count, householder_columns=left.shape[1],
                householder_workspace=peak + reserve, householder_learned=learned,
                relative_operator_error_bound=error)
    return view
