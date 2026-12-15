"""Read Born probabilities from coherent Triple amplitudes in wire order."""

import numpy as np
import torch

from .tetrahedron import _bits
from .triple_amplitudes import _flip_table
from .triple_interference import _kernel, _TooWide
from .triple_parity import _mul, _pivots


def _pack(mask, positions):
    return sum(((mask >> bit) & 1) << i for i, bit in enumerate(positions))


def _signs(z, basis):
    return sum(((z & x).bit_count() & 1) << i for i, x in enumerate(basis))


def _measurements(basis, zs, word, constraints):
    """Express each output as a logical Pauli and a parity of earlier outputs.

    A new X direction outside the flip span gives a fair coin. Later outputs
    can cancel that direction, so keep the measured sign in their parent masks.
    Resolve commuting observables in wire order before grouping directions.
    """
    axes = [((x, 0, 0), 0.) for x in basis]
    selectors, _, outputs = _kernel(axes, zs, constraints)
    n = len(zs)
    rows = []
    for j, (wire, parents) in enumerate(outputs):
        op = zs[wire]
        for i in _bits(parents):
            op = _mul(op, zs[i])
        _, z, phase = op
        flip = sum(((selectors[i] >> j) & 1) << i for i in range(len(basis)))
        phase = (phase + 2 * (z & word).bit_count()) % 4
        rows.append([wire, parents, (flip, _signs(z, basis), phase)])

    for j, (wire, parents, axis) in enumerate(rows):
        x, z, phase = axis
        pivot = (x or z) & -(x or z)
        if not pivot:
            yield wire, parents ^ ((phase >> 1) << n), None
            continue
        yield wire, parents, (pivot, x, z, phase)
        for row in rows[j + 1:]:
            a, b, p = row[2]
            if x and a & pivot:
                # Multiply by the measured commuting Pauli to clear this flip.
                a, b, p = _mul((a, b, p), axis)
                row[1] ^= parents ^ (1 << wire)
            elif not x and b & pivot:
                # Substitute the known Z parity in subsequent diagonal signs.
                b ^= z
                row[1] ^= parents ^ (1 << wire) ^ ((phase >> 1) << n)
            row[2] = a & ~pivot, b & ~pivot, p


def _groups(pivots, rotations, measurements):
    """Only directions coupled by a phase, a flip or a joint probe need to meet."""
    basis = list(pivots.values())
    index = {key: 1 << i for i, key in enumerate(pivots)}
    groups = [1 << i for i in range(len(basis))]

    def join(mask):
        merged = mask
        for i in _bits(mask):
            merged |= groups[i]
        for i in _bits(merged):
            groups[i] = merged

    sources = []
    for (x, z, _), _ in rotations:
        mask = _signs(z, basis)
        while x:
            key = x.bit_length() - 1
            mask |= index[key]
            x ^= pivots[key]
        sources.append(mask)
        join(mask)
    for _, _, axis in measurements:
        if axis is not None:
            join(axis[1] | axis[2])
    packets = {group: [] for group in dict.fromkeys(groups)}
    for mask, rotation in zip(sources, rotations):
        if mask:  # A scalar phase cancels in every probability.
            packets[groups[mask.bit_length() - 1]].append(rotation)
    return groups, packets


def _split(axis, positions):
    pivot, x, z, phase = axis
    pivot, x, z = (_pack(m, positions) for m in (pivot, x, z))
    labels = np.arange(1 << (len(positions) - 1), dtype=np.intp)
    low = (labels & (pivot - 1)) | ((labels & -pivot) << 1)
    parity = np.bitwise_count(low & z).astype(np.int8) & 1
    if not x:
        low |= (parity.astype(np.intp) ^ (phase >> 1)) * pivot
        return low, low ^ pivot, None
    # Pair t with t XOR x. Project onto eigenvectors of i^p X^x Z^z.
    return low, low ^ x, (-1j)**phase * (1 - 2 * parity)


def _branches(weights, split):
    low, high, phase = split
    a, b = weights[:, low], weights[:, high]
    if phase is not None:
        b *= phase
        a, b = a + b, a - b
        a *= 2**-.5
        b *= 2**-.5
    return np.stack((a, b), axis=1)


def _probabilities(branches):
    p = np.einsum("ijk,ijk->ij", branches.real, branches.real)
    p += np.einsum("ijk,ijk->ij", branches.imag, branches.imag)
    total = p.sum(axis=1, keepdims=True)
    return np.divide(p, total, out=np.full_like(p, .5), where=total > 0)


class BornReadout:
    """Share early prefix masses and project only sampled suffixes on demand."""
    exact_zeros = True

    def __init__(self, n, constraints, measurements, groups, packets, word, available):
        self.n = n
        self.constraints = constraints
        self.steps = {}
        self.weights = {}
        self.nbytes = 0
        probes = {group: [] for group in packets}
        for wire, parents, axis in measurements:
            if axis is None:
                self.steps[wire] = parents, None, None, None
            else:
                probes[groups[axis[0].bit_length() - 1]].append((wire, parents, axis))
            self.nbytes += 32 + (parents.bit_length() + 7) // 8

        # Price the largest table first. A component's pivot order is the
        # original order restricted to the rotations that touch it.
        scratch = n
        for group in sorted(packets, key=int.bit_count, reverse=True):
            _, weights = _flip_table(word, packets[group], available - self.nbytes)
            weights = weights[None]
            positions = list(_bits(group))
            for wire, parents, axis in probes[group]:
                split = _split(axis, positions)
                table = None
                if len(positions) > group.bit_count() // 2:
                    branches = _branches(weights, split)
                    table = _probabilities(branches)
                    self.nbytes += table.nbytes
                    weights = branches.reshape(-1, branches.shape[-1])
                    split = None
                    del branches
                else:
                    self.nbytes += sum(a.nbytes for a in split if a is not None)
                self.steps[wire] = parents, group, table, split
                positions.remove(axis[0].bit_length() - 1)
            self.weights[group] = weights
            self.nbytes += weights.nbytes
            scratch += weights.shape[1]
        self.readout_batch = (available - self.nbytes) // (128 * scratch)
        if self.readout_batch < 1:
            raise _TooWide

    def conditionals(self, bits):
        rows = np.arange(len(bits))
        prefix = {group: np.zeros(len(bits), dtype=np.intp) for group in self.weights}
        words = bits.detach().cpu().numpy()
        live = {}
        for wire in range(bits.shape[1]):
            mask, group, table, split = self.steps.get(wire, (self.constraints.get(wire), None, None, None))
            if mask is None:
                yield torch.full((len(bits), 2), -np.log(2.), dtype=torch.float32, device=bits.device)
            else:
                flip = np.full(len(bits), mask >> self.n, dtype=np.intp)
                for i in _bits(mask & ((1 << self.n) - 1)):
                    flip ^= words[:, i]
                if table is not None:
                    probs = table[prefix[group]]
                elif split is not None:
                    if group not in live:
                        live[group] = self.weights[group][prefix[group]]
                    branches = _branches(live[group], split)
                    probs = _probabilities(branches)
                else:
                    probs = np.broadcast_to([1., 0.], (len(bits), 2))
                p = probs[rows[:, None], flip[:, None] ^ np.arange(2)]
                with np.errstate(divide="ignore"):
                    yield torch.from_numpy(np.log(p)).to(device=bits.device, dtype=torch.float32)
            if bits.device.type != "cpu":
                words[:, wire] = bits[:, wire].detach().cpu().numpy()
            if table is not None:
                prefix[group] = 2 * prefix[group] + (words[:, wire] ^ flip)
            elif split is not None:
                live[group] = branches[rows, words[:, wire] ^ flip]
                del branches


def folded_readout(zs, rotations, word, constraints, available, info, hidden, *, recombine=None):
    """Fold amplitudes before squaring if pairs exceeded the workspace."""
    pivots = _pivots(x for (x, _, _), _ in rotations)
    measurements = list(_measurements(list(pivots.values()), zs, word, constraints))
    groups, packets = _groups(pivots, rotations, measurements)
    peak = max(map(int.bit_count, packets), default=0)
    info.update(amplitude_rank=len(pivots), amplitude_groups=len(packets), peak_amplitude_rank=peak)
    if recombine is not None:
        view = recombine(available, info, constraints)
        if view is not None:
            return view
    try:
        view = BornReadout(len(zs), constraints, measurements, groups, packets, word, available)
    except _TooWide:
        return None
    info.update(interference_directions=hidden, peak_parity_rank=peak, amplitude_workspace=view.nbytes)
    return view
