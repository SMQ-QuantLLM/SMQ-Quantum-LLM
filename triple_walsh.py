"""Match Walsh characters of the two strip responses at each crossing CZ.

Place the complex expansion weights on one endpoint of each cut. For a
single Walsh bit k the unweighted transform is i**k P_k and the weighted
one is (-i)**k Z**k / 2. Their phases cancel. The inverse transform's
factor of two leaves P_k on one endpoint and Z**k on the other, with no
complex conjugation. Products implement arbitrary-order masks directly.
"""

from operator import index as integer

import numpy as np

from SMQLLM.triple_parity import _CX, _CZ, _H, _equations, _rotate


def _partial(term, count, start, stop):
    """Compensated addition with constant storage."""
    if not 0 <= start <= stop <= count:
        raise ValueError("Invalid strip term range")
    value = residual = 0j
    for index in range(start, stop):
        addend = term(index) - residual
        updated = value + addend
        residual = (updated - value) - addend
        value = updated
    return value


def _support(plan, reverse):
    """Find necessary signed parity equations on data outputs and Walsh bits.

    Give each projector a copy of the data bit at its own time. The other
    endpoint has a fresh |+> control on a CZ, selecting I or Z. Both labels
    are observed in Z. Matching their outcomes implements the Walsh sum.
    """
    height, width, depth = plan.local.shape[:3]
    n = height * width
    m = plan.cut_bits
    size = n + 2*m
    # If the symbolic frame cannot fit, keep every mask. No term is estimated.
    gates = 2*n*depth + 2*m
    reserve = (2*gates + 12*size) * (64 + 2*((size + 7)//8))
    if reserve > plan.available - plan.nbytes:
        return {}, ()

    ops = [_H, _CX, _CZ]
    ids = {}
    wiring = []
    for t in range(depth):
        for q, op in enumerate(plan.local[:, :, t].reshape(n, 2, 2)):
            index = ids.setdefault(op.tobytes(), len(ops))
            if index == len(ops):
                ops.append(op)
            wiring.append((q, -1, index))
        if t == 0 or t == depth - 1:
            continue
        layer = t - 1
        for q in range(n):
            row, col = divmod(q, width)
            pos, span, step = (col, width, 1) if layer % 4 < 2 else (row, height, width)
            if pos % 2 != layer % 2 or pos + 1 >= span:
                continue
            if step == 1 or (row + 1) % plan.strip_rows:
                wiring.append((q, q + step, 2))
                continue
            seam = (row + 1) // plan.strip_rows - 1
            j = (seam * width + col) * ((depth - 2) // 4) + layer // 4
            a, b = (q + step, q) if reverse else (q, q + step)
            wiring.extend(((a, n + j, 1), (n + m + j, -1, 0), (b, n + m + j, 2)))

    zs, packets, _ = _rotate(size, wiring, ops)
    # Keep all non-Clifford flip choices unresolved. Extra cancellations
    # can make individual surviving coefficients zero.
    flips = (x for packet in packets for (x, _, _), angle in packet if angle)
    checks = _equations(zs, 0, flips)

    # Equate the two labels for each cut. Keep output-dependent right hand
    # sides symbolic so the same elimination works for every requested word.
    pivots, data_only = {}, []
    for i, parents in checks.items():
        equation = parents ^ (1 << i)
        lhs = ((equation >> n) ^ (equation >> (n + m))) & ((1 << m) - 1)
        rhs = (equation & ((1 << n) - 1)) | ((equation >> size) << n)
        while lhs:
            p = lhs.bit_length() - 1
            if p not in pivots:
                pivots[p] = lhs, rhs
                break
            row, other = pivots[p]
            lhs ^= row
            rhs ^= other
        else:
            if rhs:
                data_only.append(rhs)
    return pivots, tuple(data_only)


class WalshSum:
    """Indexed sum over the masks surviving the signed parity checks."""

    def __init__(self, plan, word, reverse, support):
        pivots, data_only = support
        self.plan, self.word, self.reverse = plan, word, reverse
        bits = (1 << len(word)) | int(word[::-1], 2)
        self.checks = tuple((row, (rhs & bits).bit_count() & 1)
                            for _, (row, rhs) in sorted(pivots.items()))
        self._free = tuple(i for i in range(plan.cut_bits) if i not in pivots)
        self.rank = len(self._free)
        impossible = any((mask & bits).bit_count() & 1 for mask in data_only)
        self.term_count = 0 if impossible else 1 << self.rank

    def mask(self, index):
        """Expand a compact index to the original seam, column, cycle order."""
        index = integer(index)
        if not 0 <= index < self.term_count:
            raise IndexError("Walsh term index out of range")
        mask = sum(((index >> j) & 1) << i for j, i in enumerate(self._free))
        for row, sign in self.checks:
            if ((row & mask).bit_count() & 1) != sign:
                mask |= 1 << (row.bit_length() - 1)
        return mask

    def term(self, index):
        """Evaluate the matched character, including its inverse transform weight."""
        mask = self.mask(index)
        plan = self.plan
        _, width, depth = plan.local.shape[:3]
        shape = (plan.seams, width, (depth - 2) // 4)
        k = np.fromiter(((mask >> i) & 1 for i in range(plan.cut_bits)), np.int8).reshape(shape)
        project = np.array([[1, 0], [0, 1]], complex)[k]
        phase = np.array([[1, 1], [1, -1]], complex)[k]
        if self.reverse:
            project, phase = phase, project
        return plan._contract(self.word, project, phase, plan.scalar)

    def partial(self, start, stop):
        """Sum a half-open range in compact coordinates."""
        return _partial(self.term, self.term_count, start, stop)
