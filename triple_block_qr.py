"""Householder reconstruction of local responses to shared crossing signs."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .tensor_register import TensorBudgetExceeded
from .triple_householder import _local, _phase_qr


@dataclass
class BlockResponses:
    """Each row uses the same crossing assignment on every block.

    A history contributes its phase times the product of its block states,
    scaled by 2**(-crossings/2). The full ket requires summing the histories.
    The spectra measure local span, not the global measurement distribution.
    """

    blocks: tuple
    signs: np.ndarray
    states: tuple
    phases: np.ndarray
    spectra: tuple
    max_qr_residual: float
    coefficient_bytes: int

    @property
    def crossings(self):
        return self.signs.shape[1]


def block_responses(n, ops, available, row_width, block_shape, probes, seed, signs):
    """Propagate both sign channels and reconstruct requested histories on a grid."""
    width = index(row_width)
    height, span = map(index, block_shape)
    if min(width, height, span) < 1:
        raise ValueError("Grid and block dimensions must be positive")
    tiles = {}
    for wire in range(n):
        row, col = divmod(wire, width)
        tiles.setdefault((row // height, col // span), []).append(wire)
    blocks = tuple(tuple(wires) for wires in tiles.values())
    location = {q: (h, 1 << (len(wires) - 1 - i))
                for h, wires in enumerate(blocks) for i, q in enumerate(wires)}
    crossings = sum(b >= 0 and location[a][0] != location[b][0] for a, b, _ in ops)
    if signs is not None:
        signs = np.asarray(signs)
        if signs.ndim != 2 or signs.shape[1] != crossings:
            raise ValueError(f"Expected a matrix with {crossings} crossing signs per history")
        probes = len(signs)
    probes = index(probes)
    if probes < 1:
        raise ValueError("At least one history is required")
    # Only the current triangular map is live. Include simultaneous QR
    # buffers, density matrices, probes, and the output reconstruction.
    sizes = [1 << len(wires) for wires in blocks]
    peak = 16 * (sum(2*d*d + 4*d*probes for d in sizes)
                 + 16*max(sizes)**2 + probes*(crossings + 1))
    if peak > available:
        raise TensorBudgetExceeded("Householder block reconstruction exceeds the remaining workspace")
    if signs is None:
        signs = 2 * np.random.default_rng(seed).integers(2, size=(probes, crossings)) - 1
    elif not ((signs == 1) | (signs == -1)).all():
        raise ValueError("Each crossing sign must be +1 or -1")

    bases = [np.eye(d, 1, dtype=complex) for d in sizes]
    coeff = [np.ones((1, probes), complex) for _ in blocks]
    gram = [np.ones((1, 1), complex) for _ in blocks]
    phases = np.ones(probes, complex)
    residual = 0.
    offset = stored = 0
    for a, b, op in ops:
        h, i = location[a]
        if b < 0:
            _local(bases[h], i, op)
            continue
        phases *= op
        g, j = location[b]
        if h == g:
            mask = i | j
            bases[h][(np.arange(sizes[h]) & mask) == mask] *= -1
            continue

        sign = signs[:, offset]
        offset += 1
        phases *= np.exp(-.25j * np.pi * sign)
        for block, bit in ((h, i), (g, j)):
            basis = bases[block]
            q, triangular, error = _phase_qr(basis, bit, check=True)
            bases[block] = q
            residual = max(residual, error)
            stored += triangular.nbytes
            plus, minus = np.split(triangular, 2, axis=1)
            # Both channels enter the span check. A probe uses one shared
            # choice at both endpoints, never independent random signs.
            density = gram[block]
            gram[block] = (plus @ density @ plus.conj().T + minus @ density @ minus.conj().T) / 2
            v = coeff[block]
            coeff[block] = np.where(sign[None] == 1, plus @ v, minus @ v)

    return BlockResponses(blocks, signs, tuple((q @ c).T for q, c in zip(bases, coeff)),
                          phases, tuple(np.linalg.eigvalsh(m) for m in gram), residual, stored)
