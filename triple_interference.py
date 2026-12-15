"""Sum paired Pauli histories in binary coordinates for Triple shots.

For an output parity g, let d mark rotations where the ket and bra histories
differ. Only pairs with X_rot d XOR X_out g = 0 can close on the input ket.
Directions with g=0 may be summed first or carried through the prefix.
The rest enter in measurement order. Their Fourier signs become known
one at a time, so each update sums one coordinate and passes on the rest.
"""

from math import cos, pi, sin

import numpy as np
import torch

from .tetrahedron import _bits


class _TooWide(Exception):
    """The residual parity tables would exceed the numeric workspace."""


def _kernel(rotations, zs, constraints):
    """Return each history/output selector as a parity of free directions.

    Processing rotations first gives the right nullspace of their X masks.
    Each subsequent dependence has a unique latest measured wire. Known
    affine pivots are reconstructed from their prefix outside this sum.
    """
    m = len(rotations)
    selectors = [0] * (m + len(zs))
    pivots, outputs = {}, []
    size = 0
    for j in range(len(selectors)):
        if j < m:
            x = rotations[j][0][0]
        elif j - m in constraints:
            continue
        else:
            x = zs[j - m][0]
        combination = 1 << j
        while x:
            pivot = x.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = x, combination
                break
            row, other = pivots[pivot]
            x ^= row
            combination ^= other
        else:
            for k in _bits(combination):
                selectors[k] |= 1 << size
            if j >= m:
                outputs.append((j - m, (combination ^ (1 << j)) >> m))
            size += 1
    return selectors, size - len(outputs), outputs


def _xor(mask, values):
    result = 0
    for i in _bits(mask):
        result ^= values[i]
    return result


def _weights(rotations, zs, selectors, word):
    """Sum the two choices of the common history bit analytically.

    For a rotation about P and suffix Pauli Q, commuting terms leave Q
    intact. Anticommuting terms give cos(theta) Q + i sin(theta) P Q.
    The commutator and the sign from moving Z(P) past X(Q) are both
    *linear* in the remaining coordinates, even for noncommuting layers.
    """
    m = len(rotations)
    xs, zs_acc = [0] * len(zs), [0] * len(zs)
    for j in reversed(range(len(selectors))):
        selected = selectors[j]
        if j < m:
            (x, z, phase), angle = rotations[j]
        else:
            if not selected:
                continue
            x, z, phase = zs[j - m]
        crossing = _xor(z, xs)
        scalar = 1j ** ((phase + 2 * (word & z).bit_count()) % 4)
        if j < m:
            anti = crossing ^ _xor(x, zs_acc)
            if selected or anti:
                c = 0. if abs(angle) == .5 else cos(pi * angle)
                s = 0. if abs(angle) == 1 else 1j * scalar * sin(pi * angle)
                # Low bit selects P, next bit is anticommutation, then sign.
                if not selected:
                    yield (anti,), (1, c)
                elif not anti:
                    yield (selected,), (1, 0)
                else:
                    yield (selected, anti, crossing), (1, 0, c, s, 1, 0, c, -s)
        else:
            yield (selected, crossing), (1, scalar, 1, -scalar)
        if selected:
            for i in _bits(x):
                xs[i] ^= selected
            for i in _bits(z):
                zs_acc[i] ^= selected


def _coordinates(inputs, bit, hidden, available, carry):
    """Rotate incident parities to one sum bit and an independent basis.

    An unobserved sum may use any incident parity as pivot. For an output
    direction the measured sign multiplies that specific bit, so keep it.
    """
    pivot = bit
    if hidden:
        pivot = next(mask for _, axes in inputs for mask in axes if mask & bit)
    # When summing a shared direction early would couple too many outputs,
    # keep it as a low coordinate until its contribution to the prefix is read.
    basis = [1 << i for i in range(carry)]
    pivots, factors = {}, []
    low = (1 << carry) - 1
    for source, axes in inputs:
        labels = []
        for mask in axes:
            label = int(bool(mask & bit))
            if label:
                mask ^= pivot
            label |= (mask & low) << 1
            mask &= ~low
            while mask:
                i = mask.bit_length() - 1
                if i not in pivots:
                    basis.append(mask)
                    if (128 << len(basis)) > available:
                        raise _TooWide
                    pivots[i] = mask, 1 << len(basis)
                row, index = pivots[i]
                mask ^= row
                label ^= index
            labels.append(label)
        factors.append((source, labels))
    return basis, factors


def _schedule(weights, hidden, outputs, available, carry=0):
    """Price every elimination before allocating any exponential-size array."""
    if (128 << carry) > available:
        raise _TooWide
    buckets = [[] for _ in range(hidden + len(outputs))]

    def insert(source, axes):
        if carry and source >= hidden:
            # Keep the signed prefix sum intact until the next observation.
            i = source + 1
        else:
            directions = (a >> carry for a in axes)
            i = carry + min(((a & -a).bit_length() - 1 for a in directions if a), default=0)
        if axes and i < len(buckets):
            buckets[i].append((source, axes))

    for i, (axes, _) in enumerate(weights):
        insert(~i, axes)
    code = []
    stored = live = peak = 0
    sizes = {}
    for i in range(carry, len(buckets)):
        inputs = buckets[i]
        basis, factors = _coordinates(inputs, 1 << i, i < hidden, available - stored, carry)
        buckets[i] = None
        width = len(basis)
        size = 1 << width
        dynamic = [src for src, _ in factors if src >= hidden]
        # Complex weights, index maps, a batch row and compilation temporaries.
        stored += size * (16 if i < hidden else 32 + 16 * len(dynamic))
        if carry:
            stored += 16 << carry
        peak = max(peak, live + 128 * size)
        if stored + peak > available:
            raise _TooWide
        for src in dynamic:
            live -= sizes.pop(src)
        if i >= hidden and basis:
            sizes[i] = 16 * size
            live += sizes[i]
        code.append((width, factors))
        insert(i, basis)
    return code, stored, peak


def _indices(labels, width):
    # Table axes are parity masks. Column zero has all future signs unset.
    bits = np.arange(1 << (width + 1), dtype=np.intp)
    index = np.zeros_like(bits)
    for j, mask in enumerate(labels):
        for k in _bits(mask):
            index ^= ((bits >> k) & 1) << j
    return index.reshape(-1, 2).T


def _compile(weights, code, hidden, outputs, carry):
    static = {~i: np.asarray(values, dtype=complex) for i, (_, values) in enumerate(weights)}
    steps = {}
    for i, (width, factors) in enumerate(code, carry):
        base = np.ones((2, 1 << width), dtype=complex)
        dynamic = []
        for source, labels in factors:
            idx = _indices(labels, width)
            if source < hidden:
                base *= static.pop(source)[idx]
            else:
                dynamic.append((source, idx))
        if i < hidden:
            # Only the zero difference contributes to the identity moment.
            static[i] = base[0] + base[1]
        else:
            wire, parents = outputs[i - hidden]
            steps[wire] = i, parents, base, dynamic, None
    if carry:
        # Future output parities are zero when reading a prefix. Retain their
        # weights for each shared interference direction, without division
        # by a suffix that might vanish by destructive interference.
        suffix = np.ones(1 << carry, dtype=complex)
        for wire in reversed(steps):
            key, parents, base, dynamic, _ = steps[wire]
            steps[wire] = key, parents, base, dynamic, suffix
            suffix = suffix * base[0, :len(suffix)]
    return steps


class InterferenceReadout:
    """Conditional probabilities for the fitted unitaries, with per-batch messages."""

    exact_zeros = True

    def __init__(self, n, constraints, steps, batch):
        self.n = n
        self.constraints = constraints
        self.steps = steps
        self.readout_batch = batch
        self.nbytes = sum(base.nbytes + sum(index.nbytes for _, index in inputs)
                          + (parents.bit_length() + 7) // 8
                          + (suffix.nbytes if suffix is not None else 0)
                          for _, parents, base, inputs, suffix in steps.values())

    def conditionals(self, bits):
        # Each batch owns its messages. Read the prefix after each yield so
        # subsequent conditionals use the bits chosen by the neural decoder.
        words = bits.detach().cpu().numpy()
        messages = {}
        for i in range(bits.size(1)):
            if i in self.constraints:
                mask = self.constraints[i]
                fixed = np.full(len(bits), mask >> self.n, dtype=np.int64)
                for k in _bits(mask & ((1 << self.n) - 1)):
                    fixed ^= words[:, k]
                bias = 1. - 2 * fixed
            elif i not in self.steps:
                bias = np.zeros(len(bits))
            else:
                key, parents, base, inputs, suffix = self.steps[i]
                joint = base[None]
                for src, idx in inputs:
                    joint = joint * messages.pop(src)[:, idx]
                orientation = np.ones(len(bits))
                for k in _bits(parents):
                    orientation *= 1. - 2. * words[:, k]
                # Unmeasured Fourier coordinates vanish on marginalization.
                # Incoming factors have already been normalized at zero.
                moment = joint[:, 1, 0] if suffix is None else np.einsum(
                    "bi,i->b", joint[:, 1, :len(suffix)], suffix)
                bias = orientation * moment.real
            p = .5 * np.stack((1 + bias, 1 - bias), axis=1)
            np.clip(p, 0., 1., out=p)
            with np.errstate(divide="ignore"):
                yield torch.from_numpy(np.log(p)).to(device=bits.device, dtype=torch.float32)
            if bits.device.type != "cpu":
                words[:, i] = bits[:, i].detach().cpu().numpy()
            if i in self.steps and joint.shape[-1] > 1:
                sign = orientation * (1. - 2. * words[:, i])
                value = joint[:, 0] + sign[:, None] * joint[:, 1]
                # A supplied impossible prefix has no conditional distribution.
                # Keep that row finite without disturbing any reachable row.
                norm = value[:, :1].copy() if suffix is None else np.einsum(
                    "bi,i->b", value[:, :len(suffix)], suffix)[:, None]
                value[norm[:, 0] == 0] = 0
                norm[norm == 0] = 1
                messages[key] = value / norm


def interference_readout(zs, packets, word, constraints, available, info, *, recombine=None):
    """Compile a complete paired sum or decline before allocating large tables."""
    n = len(zs)
    rotations = [(axis, angle) for packet in packets for axis, angle in packet if angle]
    size = n + len(rotations)
    # Packed selector, phase and basis masks plus fixed-width factor weights.
    reserve = size * (256 + 10 * ((size + 7) // 8))
    if reserve + 128 * n > available:
        return None
    selectors, hidden, outputs = _kernel(rotations, zs, constraints)
    weights = list(_weights(rotations, zs, selectors, word))
    # Compare both elimination orders using masks alone. A single hidden
    # sign can otherwise create a dense table across every output.
    limit = available - reserve - 128 * n
    best = None
    for carry in ((0, hidden) if hidden else (0,)):
        try:
            code, stored, peak = _schedule(weights, hidden, outputs, limit, carry)
        except _TooWide:
            continue
        best = code, stored, peak, carry
        limit = stored + peak - 1
    if best is None:
        from .triple_born import folded_readout
        return folded_readout(zs, rotations, word, constraints, available - reserve,
                              info, hidden, recombine=recombine)
    code, stored, peak, carry = best
    steps = _compile(weights, code, hidden, outputs, carry)
    info.update(interference_directions=hidden, carried_directions=carry, output_directions=len(outputs),
                peak_parity_rank=max((width for width, _ in code), default=0))
    batch = (available - reserve - stored) // (peak + 128 * n)
    return InterferenceReadout(n, constraints, steps, batch)
