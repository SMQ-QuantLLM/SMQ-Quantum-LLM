"""Sample Triple's block responses without enumerating output words.

For a prefix row L and suffix response R, the amplitude is L R. Tracing
over every remaining output gives L G L† with G = sum_R R R†. Keep G as
independent factors when possible. A wider boundary can instead be probed
with a fixed suffix, giving a full conditional for a Gibbs update.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

from .triple_amplitudes import AmplitudesUnavailable
from .triple_correction import CoherentSigns, block_plan


def _split(axes, gram):
    """Separate a product only if all entries agree to floating-point precision."""
    n = len(axes)
    if n < 2:
        if n:
            yield axes, gram
        return
    # Try individual signs and contiguous cuts. A failed split just keeps
    # the entire matrix. The largest diagonal entry is a stable PSD pivot.
    tensor = gram.reshape((2,) * (2 * n))
    cuts = [(i,) for i in range(n)] + [tuple(range(i)) for i in range(2, n - 1)]
    for left in cuts:
        right = tuple(i for i in range(n) if i not in left)
        order = left + right
        a, b = 1 << len(left), 1 << len(right)
        table = tensor.transpose(order + tuple(i + n for i in order)).reshape(a, b, a, b)
        ix, iy = divmod(int(np.einsum("ijij->ij", table).real.argmax()), b)
        x = table[:, iy, :, iy].copy()
        y = table[ix, :, ix, :] / x[ix, ix].real
        if np.max(abs(table - x[:, None, :, None] * y[None, :, None, :])) <= 64 * np.finfo(float).eps:
            yield from _split(tuple(axes[i] for i in left), x)
            yield from _split(tuple(axes[i] for i in right), y)
            return
    yield axes, gram


def _update(touched, axes, new, kernel):
    """Sum K_x G K_x† over a block's outcomes, acting only on incident factors."""
    _, p, q = kernel.shape
    gram = np.ones((1, 1), complex)
    for _, matrix in touched:
        gram = np.kron(gram, matrix)
    n = len(axes)
    order = tuple(axes.index(j) for j in sorted(axes))
    gram = gram.reshape((2,) * (2 * n)).transpose(order + tuple(j + n for j in order))
    size = (1 << n) // q
    gram = gram.reshape(size, q, size, q).transpose(0, 2, 1, 3).reshape(-1, q, q)
    # Each carried sign has a bra and a ket index. Only the outgoing
    # sign indices participate in these small matrix products.
    result = sum((k @ gram) @ k.conj().T for k in kernel)
    result = result.reshape(size, size, p, p).transpose(0, 2, 1, 3).reshape(size * p, -1)
    scale = result.diagonal().real.max()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Triple found no finite suffix probability.")
    # Keep roundoff on the diagonal from compounding across product splits.
    result = (result + result.conj().T) * .5
    result /= scale
    return list(_split(new, result))


def _boundaries(kernels, available):
    """Cache the suffix after each block. Reuse every untouched factor."""
    groups = []
    suffixes = []
    stored = 0
    for _, perm, k in reversed(kernels[1:]):
        suffixes.append(groups)
        carry = len(perm) - k.shape[1].bit_length()
        touched = [(g, m) for g, m in groups if max(g) >= carry]
        axes = tuple(j for g, _ in touched for j in g)
        free = tuple(sorted(j for j in axes if j < carry))
        new = free + tuple(range(carry, len(perm) - 1))
        # Bound Kronecker products, mixed-size products and the split test.
        scratch = 128 << (2 * max(len(axes), len(new)))
        if stored + scratch > available:
            return None, 0
        parts = _update(touched, axes, new, k)
        stored += sum(m.nbytes for _, m in parts)
        parts.extend((g, m) for g, m in groups if max(g) < carry)
        groups = [(tuple(perm[i + 1] - 1 for i in g), m) for g, m in parts]
    suffixes.append(groups)
    return suffixes[::-1], stored


def _mass(values, groups):
    """Apply each suffix factor to its own axes, keeping all other signs live."""
    rows, outcomes, size = values.shape
    width = size.bit_length() - 1
    order = list(range(width))
    shape = (rows * outcomes,) + (2,) * width
    applied = values
    for axes, matrix in groups:
        new = [j for j in order if j not in axes] + list(axes)
        perm = (0,) + tuple(1 + order.index(j) for j in new)
        applied = applied.reshape(shape).transpose(perm).reshape(-1, len(matrix)) @ matrix
        order = new
    aligned = values.reshape(shape).transpose((0,) + tuple(1 + j for j in order))
    return np.einsum("bij,bij->bi", aligned.reshape(values.shape).conj(), applied.reshape(values.shape)).real


def _choose(weights, rng, temperature):
    scale = weights.max(axis=-1, keepdims=True)
    if np.any(~np.isfinite(scale) | (scale <= 0)):
        raise ValueError("Triple found no finite conditional probability.")
    scaled = np.maximum(weights / scale, 0.)
    if temperature != 1.:
        scaled **= 1. / temperature
    cdf = np.cumsum(scaled, axis=-1)
    cdf /= cdf[..., -1:]
    return (rng.random(scale.shape) >= cdf).sum(axis=-1)


def _write(bits, block, code):
    bits[..., block[-1]] = code & 1
    if len(block) == 2:
        bits[..., block[0]] = code >> 1


def _conditional(left, k, right):
    # The amplitude is bilinear. Conjugating the suffix here would reverse
    # its phases. Multiply on the cheaper side before summing shared signs.
    if k.shape[1] > k.shape[2]:
        return np.einsum("xcb,cb->x", left @ k, right)
    return np.einsum("xca,ca->x", right @ k.transpose(0, 2, 1), left)


def _unit(message):
    scale = np.max(abs(message))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Triple encountered an empty sign boundary.")
    message /= scale
    return message


class SignReadout:
    """Draw directly from suffix probabilities or run independent short chains."""

    def __init__(self, plan, sweeps, temperature):
        self.kernels = plan.kernels
        self.n = sum(len(block) for block, _, _ in self.kernels)
        self.temperature = temperature
        # Leave room for candidate outputs, an axis permutation, a weighted
        # copy, and the selected prefix. Only one batch is live at a time.
        widths = [1 << (len(perm) - 1) for _, perm, k in self.kernels] + [1]
        peak = max(len(k) * widths[i + 1] for i, (_, _, k) in enumerate(self.kernels))
        row_bytes = 128 * peak + 32 * self.n + 512
        self.boundaries, self.factor_bytes = _boundaries(self.kernels, plan._space - row_bytes)
        if self.boundaries is not None:
            self.draw_batch = min(max(1, (4 << 20) // row_bytes),
                                  (plan._space - self.factor_bytes) // row_bytes)
            self.sweeps = 0
        else:
            # Each step consumes one saved message and replaces it with a
            # message for the return sweep. Work on one word at a time.
            need = 16 * sum(widths) + row_bytes + 64 * max(widths) + plan._peak
            self.draw_batch = int(need <= plan._space)
            self.sweeps = sweeps
            self.axes = []
            for _, perm, k in self.kernels:
                order = tuple(i - 1 for i in perm[1:])
                self.axes.append((order, tuple(np.argsort(order)), (2,) * len(order)))

    def _draw(self, rows, rng):
        bits = np.empty((rows, self.n), dtype=np.uint8)
        left = np.ones((rows, 1), complex)
        for (block, perm, k), groups in zip(self.kernels, self.boundaries, strict=True):
            x = left.reshape((rows,) + (2,) * (len(perm) - 1)).transpose(perm)
            values = (x.reshape(rows, 1, -1, k.shape[1]) @ k).reshape(rows, len(k), -1)
            code = _choose(_mass(values, groups), rng, self.temperature)
            _write(bits, block, code)
            left = values[np.arange(rows), code]
            left /= abs(left).max(axis=1, keepdims=True)
        return bits

    def _chain(self, rng):
        bits = np.empty(self.n, dtype=np.uint8)
        saved = [None] * len(self.kernels)
        # A random phase probe gives every output sector initial support,
        # even if most computational-basis strings have zero probability.
        right = np.ones(1, complex)
        for i in reversed(range(len(saved))):
            _, _, k = self.kernels[i]
            saved[i] = right.reshape(-1, k.shape[2])
            if i:
                _, inverse, shape = self.axes[i]
                probe = np.exp(2j * np.pi * rng.random(len(k)))
                local = np.einsum("x,xij->ij", probe, k)
                right = _unit((saved[i] @ local.T).reshape(shape).transpose(inverse))

        # The first sweep draws a supported word. Subsequent sweeps use
        # the full conditional of each block given all other output bits.
        for sweep in range(self.sweeps):
            reverse = sweep % 2
            current = np.ones(1, complex)
            indices = range(len(saved))
            for i in reversed(indices) if reverse else indices:
                block, _, k = self.kernels[i]
                order, inverse, shape = self.axes[i]
                if reverse:
                    left, right = saved[i], current.reshape(-1, k.shape[2])
                    saved[i] = right
                else:
                    left = current.reshape(shape).transpose(order).reshape(-1, k.shape[1])
                    right = saved[i]
                    saved[i] = left
                mass = abs(_conditional(left, k, right)) ** 2
                code = _choose(mass, rng, self.temperature)
                _write(bits, block, code)
                if reverse:
                    current = _unit((right @ k[code].T).reshape(shape).transpose(inverse))
                else:
                    current = _unit(left @ k[code])
        return bits

    def draw_batches(self, shots, batch, rng, device):
        for start in range(0, shots, batch):
            rows = min(batch, shots - start)
            bits = self._draw(rows, rng) if self.boundaries is not None else np.stack(
                [self._chain(rng) for _ in range(rows)])
            yield torch.as_tensor(bits, device=device, dtype=torch.long)


def sign_readout(model, reg, sweeps, temperature):
    """Try a one-pass block plan, leaving existing hard parity checks intact."""
    if reg._constraints or reg.predicted_stream is None:
        return None
    try:
        alt = reg.neural_amplitude_plan(32, correction=getattr(model, "triple_correction", None))
    except AmplitudesUnavailable:
        return None
    # Match the neural reader's plan when it reaches shared signs. When a
    # compact amplitude table exists, allow only a complete block plan.
    if isinstance(alt, CoherentSigns):
        plan = block_plan(model, reg, alternative=alt, one_shot=True)
    else:
        del alt
        plan = block_plan(model, reg)
    if plan is None or plan.on_demand or plan._schedule is not None:
        return None
    view = SignReadout(plan, sweeps, temperature)
    if not view.draw_batch:
        return None
    view.crossings = getattr(plan, "projected_crossings", 0)
    view.pairs = getattr(plan, "projected_cz_pairs", 0)
    method = (f"{view.sweeps} finite sweeps per shot" if view.sweeps else "factored suffix probabilities")
    warnings.warn(
        f"Triple sign sampling with {method}. Projected crossings: {view.crossings}, "
        f"jointly fitted CZ pairs: {view.pairs}. Fidelity to the original circuit is unknown.",
        RuntimeWarning, stacklevel=3,
    )
    return view
