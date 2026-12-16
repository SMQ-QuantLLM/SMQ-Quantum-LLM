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


def _fused_local(n, ops):
    """Combine a wire's local factors up to the next CZ that touches it."""
    pending = [None] * n
    for a, b, op in ops:
        if b < 0:
            pending[a] = op if pending[a] is None else op @ pending[a]
            continue
        for q in (a, b):
            if pending[q] is not None:
                yield q, -1, pending[q]
                pending[q] = None
        yield a, b, op
    for q, matrix in enumerate(pending):
        if matrix is not None:
            yield q, -1, matrix


def _matrix_cross(left, right, a, b, op):
    """Expand a raw pair as sum_ij |i><j| times its four partner matrices."""
    def apply(block, bit, actions):
        pairs = block.reshape(-1, 2, bit * block.shape[1])
        return np.einsum("sij,ajc->aics", actions, pairs).reshape(len(block), -1)

    partner = op.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 2, 2)
    x = apply(left, a, np.eye(4).reshape(4, 2, 2))
    y = apply(right, b, partner)
    if len(left) <= len(right):
        q, r = np.linalg.qr(x, mode="reduced")
        return np.ascontiguousarray(q), y @ r.T
    q, r = np.linalg.qr(y, mode="reduced")
    return x @ r.T, np.ascontiguousarray(q)


def _matrix_pair(coefficients, a, b, op):
    lo, hi = sorted((a, b))
    pairs = coefficients.reshape(-1, 2, hi // (2 * lo), 2, lo)
    rows = np.moveaxis(pairs, (1, 3) if a > b else (3, 1), (0, 1))
    np.einsum("abij,ij...->ab...", op.reshape(2, 2, 2, 2), rows, out=rows)


def _full_update(coefficients, strides, a, b, op):
    """A complete basis lets CZ act directly on the shared column labels."""
    if b >= 0:
        if np.ndim(op):
            _matrix_pair(coefficients, strides[a], strides[b], op)
            return
        lo, hi = sorted((strides[a], strides[b]))
        coefficients.reshape(-1, 2, hi // (2 * lo), 2, lo)[:, 1, :, 1, :] *= -1
        return
    pairs = coefficients.reshape(-1, 2, strides[a])
    if op[0, 1] == op[1, 0] == 0:
        pairs[:, 0] *= op[0, 0]
        pairs[:, 1] *= op[1, 1]
    else:
        np.einsum("ij,ajb->aib", op, pairs, out=pairs)


def _evolve(n, cut, ops):
    sizes = (cut, n - cut)
    blocks = [np.eye(1 << size, 1, dtype=np.complex128) for size in sizes]
    wires = [(side, 1 << i) for side, size in enumerate(sizes) for i in reversed(range(size))]
    small = int(cut > n - cut)
    width = len(blocks[small])
    strides = [i if side == small else i * width for side, i in wires]
    coefficients = None
    phase = 1.
    for a, b, op in _fused_local(n, ops):
        h, i = wires[a]
        if b >= 0:
            if not np.ndim(op):
                phase *= op
            g, j = wires[b]
            terms = 4 if np.ndim(op) else 2
            if coefficients is None and h != g and terms * blocks[small].shape[1] >= width:
                # The next QR would return a square basis. Choose the identity
                # instead and transfer the old basis to the partner once. All
                # subsequent crossings are diagonal in these coordinates.
                coefficients = blocks[1 - small] @ blocks[small].T
                blocks[small] = np.eye(width, dtype=complex)
                blocks[1 - small] = coefficients
        if coefficients is not None:
            _full_update(coefficients, strides, a, b, op)
        elif b < 0:
            _local(blocks[h], i, op)
        elif np.ndim(op):
            if h == g:
                rank = blocks[h].shape[1]
                _matrix_pair(blocks[h], i * rank, j * rank, op)
            else:
                blocks[h], blocks[g] = _matrix_cross(blocks[h], blocks[g], i, j, op)
        elif h == g:
            mask = i | j
            blocks[h][(np.arange(len(blocks[h])) & mask) == mask] *= -1
        else:
            blocks[h], blocks[g] = _cross(blocks[h], blocks[g], i, j)
    blocks[1 - small] *= phase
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

    def __init__(self, left, right, constraints, available, *, complete=False):
        self.left, self.right = left, right
        self.constraints = constraints
        self.cut = len(left).bit_length() - 1
        self.n = self.cut + len(right).bit_length() - 1
        self.columns = None
        if complete:
            self.columns = right.T if len(left) <= len(right) else left
            mass = np.einsum("ij,ij->i", self.columns.real, self.columns.real)
            mass += np.einsum("ij,ij->i", self.columns.imag, self.columns.imag)
        else:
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

    def log_amplitudes(self, bits):
        """Index the completed complex response before any measurement."""
        words = bits.detach().cpu().numpy().astype(np.intp, copy=False)
        def labels(part):
            return part @ (1 << np.arange(part.shape[1] - 1, -1, -1))

        row, column = labels(words[:, :self.cut]), labels(words[:, self.cut:])
        values = self.columns[row, column]
        magnitude = abs(values)
        with np.errstate(divide="ignore"):
            logmag = np.log(magnitude)
        phase = values / np.where(magnitude, magnitude, 1.)
        return tuple(torch.from_numpy(x).to(bits.device) for x in (logmag, phase))

    def observables(self, device):
        """Standard Studio readout from the same normalized shared columns."""
        values = self.columns.reshape((2,) * self.n)
        prob = abs(values)**2
        obs = []
        for q in range(self.n):
            zero, one = np.moveaxis(values, q, 0)
            coherence = 2 * np.sum(zero.conj() * one)
            a, b = np.moveaxis(prob, (q, (q + 1) % self.n), (0, 1))
            obs.append([coherence.real, coherence.imag, a.sum() - b.sum(),
                        a[0].sum() - a[1].sum() - b[0].sum() + b[1].sum()])
        return torch.tensor([obs], dtype=torch.float32, device=device)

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
                amplitudes = self.columns[label] if self.columns is not None else self.right @ self.left[label]
                mass = np.abs(amplitudes)**2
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
        amplitudes = self.columns[labels] if self.columns is not None else self.left[labels] @ self.right.T
        mass = np.abs(amplitudes)**2
        prefix.fill(0)
        for i, table in enumerate(_levels(mass)[:bits.shape[1] - self.cut], self.cut):
            yield self._conditional(table[inverse, prefix], bits, i)
            prefix = 2 * prefix + bits[:, i].detach().cpu().numpy()


def raw_columns(field, stream, available):
    """Avoid a wider paired sign sweep when the exact two-block basis fits.

    Preserve every predicted matrix entry. Only exact CX and CZ can use
    the two-term decomposition. Other interactions need four terms.
    """
    from .triple_parity import _CX, _CZ, _H
    from .vertex_field import VertexField, _min_degree

    if not isinstance(field, VertexField) or field.reversible or stream is None:
        return None
    n = field.n
    if n < 2 or (128 << n) > available:
        return None
    cut = n // 2
    width, height = 1 << cut, 1 << (n - cut)
    space = available - 512 * (len(stream.wiring) + n)
    if 16 * width * (14 * width + 4 * height) + 128 * (width + height + n) > space:
        return None
    scopes = [labels for labels, _ in field.fields]
    if _min_degree(scopes, field.size, (available // 96).bit_length() // 2, fill=True) is not None:
        return None
    ops = []
    crossings = 0
    for a, b, matrix in stream.gates(len(stream.wiring)):
        op = matrix.numpy()
        if b < 0:
            ops.append((a, b, op))
            continue
        crossings += (a < cut) != (b < cut)
        if np.array_equal(op, _CZ):
            ops.append((a, b, 1.))
        elif np.array_equal(op, _CX):
            ops.extend(((b, -1, _H), (a, b, 1.), (b, -1, _H)))
        else:
            ops.append((a, b, op))
    if crossings < cut:
        return None
    left, right = _evolve(n, cut, ops)
    norm = np.sqrt(np.sum(abs(right)**2))
    if not np.isfinite(norm) or not norm:
        raise ValueError("Invalid norm for the predicted blocks")
    right /= norm
    view = HouseholderReadout(left, right, {}, space, complete=True)
    view.raw_crossings = crossings
    view.error = 0.
    return view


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
    view = HouseholderReadout(left, right, constraints, space, complete=count >= min(cut, n - cut))
    view.error = error
    if view.readout_batch < 1:
        return None
    info.update(householder_cut=cut, householder_crossings=count, householder_columns=left.shape[1],
                householder_workspace=peak + reserve, householder_learned=learned,
                relative_operator_error_bound=error)
    return view
