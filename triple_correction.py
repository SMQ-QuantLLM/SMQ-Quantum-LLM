"""Optional learned interference corrections at Triple's binary sign junctions."""

from math import pi

import numpy as np
import torch
from torch import nn

from .triple_interference import _indices, _schedule, _TooWide
from .triple_parity import _decode, _H, _Unsupported
from .vertex_field import _min_degree


class SignCorrection(nn.Module):
    """Shared bilinear update on the two histories entering a junction.

    Each incoming complex contribution is multiplied by a residual learned
    from *both* phase offsets. Factor out this linear dependence on incoming
    amplitudes so the network runs once per distinct operator, not per word.
    """
    def __init__(self):
        super().__init__()
        self.mix = nn.Linear(4, 4, bias=False, dtype=torch.float64)
        nn.init.zeros_(self.mix.weight)

    def forward(self, projected, offsets):
        x = torch.cat((offsets.sin(), offsets.cos() - 1), -1)
        delta = self.mix(x)
        top = 1 + torch.complex(delta[..., :2], delta[..., 2:])
        # A diagonal phase on either side of a mixer changes opposite
        # corners by conjugate phases. Preserve its norm and global phase.
        top = torch.where(top.abs() > 1e-15, top, 1.)
        top = top / top.abs()
        return projected * torch.stack((top, top.flip(-1).conj()), -2)


def junction_inputs(matrix):
    """Rounded mixer and the two phase offsets on its upper incoming paths."""
    steps, _, scalar = _decode(matrix)
    if len(steps) != 3 or steps[1][0] != "H":
        return None
    projected = scalar * _H
    errors = []
    for k, (gate, angle) in enumerate(steps[::2]):
        turns = angle / 2 if gate == "S" else round(angle)
        error = 0. if gate == "S" else pi * (angle - turns) / 2
        errors.append(error)
        projected *= np.exp(1j * error)
        if k == 0:
            projected[:, 1] *= np.exp(1j * pi * turns)
        else:
            projected[1, :] *= np.exp(1j * pi * turns)
    before, after = errors
    return projected, (-before - after, before - after)


def _operators(head, stream):
    """Recover local responses from the unrounded neural stream, before Pauli projection."""
    local, inputs = [], []
    for op in stream.operators:
        matrix = op.numpy()
        if len(matrix) == 4:
            steps, _, phase = _decode(matrix)
            if steps != [('CZ', 0)]:
                raise _Unsupported('Expected a CZ sign junction')
            local.append(phase)
        else:
            entry = junction_inputs(matrix)
            if entry is None:
                raise _Unsupported('Expected a balanced mixer')
            inputs.append(entry)
            local.append(None)
    if not inputs:
        raise _Unsupported('No mixer')
    device = head.mix.weight.device
    projected, offsets = (torch.as_tensor(np.stack(xs), device=device) for xs in zip(*inputs))
    responses = iter(head(projected, offsets).detach().cpu().numpy())
    return [next(responses) if x is None else x for x in local]


def _field(n, stream, local):
    # A CZ shares the wire signs immediately before and after it. Between
    # junctions all histories on a wire can be merged into a 2x2 response.
    # Final CZs have known signs once the word is given.
    wires = iter(stream.wiring)
    ops = list(zip(wires, wires, wires, strict=True))
    mixing, output_cz, internal = set(), [], []
    phase = 1.
    for a, b, k in reversed(ops):
        if b < 0:
            mixing.add(a)
        else:
            phase *= local[k]
            if a not in mixing and b not in mixing:
                output_cz.append((a, b))
                continue
        internal.append((a, b, k))

    nodes, fields, endpoints = [], [], []
    wire = [None] * n
    response = [np.eye(2, dtype=complex)] * n
    cz = np.array([1., 1., 1., -1.])
    stride = 1
    for a, b, k in reversed(internal):
        if b < 0:
            response[a] = local[k] @ response[a]
            continue
        stride = max(stride, abs(b - a))
        for q in (a, b):
            new = len(nodes)
            nodes.append(q)
            if wire[q] is None:
                fields.append(((new,), response[q][:, 0]))
            else:
                fields.append(((wire[q], new), response[q].ravel()))
            wire[q] = new
            response[q] = np.eye(2, dtype=complex)
        fields.append(((wire[a], wire[b]), cz))
    for q, last in enumerate(wire):
        if last is None:
            endpoints.append((q, response[q][:, 0]))
        else:
            # Output-dependent factors have an extra leading axis.
            fields.append(((last,), (q, response[q])))
    return nodes, stride, fields, endpoints, output_cz, phase


def _order(nodes, stride, fields, space):
    """Reuse Triple's parity planner. Never slice or enumerate a wide boundary."""
    count = len(nodes)
    if not count:
        raise _TooWide
    scopes = [scope for scope, _ in fields]
    # Keep the total index cache linear in the number of junctions and
    # reject wide plans before allocating any arrays indexed by signs.
    budget = min(space, count * (128 << 10))
    limit = (budget // 128).bit_length()
    # Follow adjacent wires across a regular layout, reversing the local
    # order on alternating columns. Compare with a layout-free order.
    def by_wire(i):
        row, col = divmod(nodes[i], stride)
        return col, row, i if col % 2 else -i

    orders = [sorted(range(count), key=by_wire), _min_degree(scopes, count, limit)]
    if stride > 1:
        # Close horizontal interactions within a column pair before moving
        # to the next row. Only signs crossing that cut need to stay live.
        def by_pair(i):
            row, col = divmod(nodes[i], stride)
            return col // 2, row, col, -i if col % 2 else i

        orders.append(sorted(range(count), key=by_pair))
    if count < 512:
        orders.append(_min_degree(scopes, count, limit, fill=True))
    best, cost = None, float('inf')
    for order in orders:
        if order is None:
            continue
        bit = {node: 1 << i for i, node in enumerate(order)}
        weights = [(tuple(bit[j] for j in axes), None) for axes in scopes]
        try:
            code, _, _ = _schedule(weights, count, [], budget)
        except _TooWide:
            continue
        # Constant factors are multiplied once, dynamic ones once per word.
        size = sum((1 + sum(src >= 0 for src, _ in fs)) << w for w, fs in code)
        storage = sum((1 + len(fs)) << w for w, fs in code)
        if size < cost and 48 * storage <= space:
            best, cost = code, size
    if best is None:
        raise _TooWide
    return best


class CorrectedSigns:
    """Batched Triple parity sums with a learned complex response per sign."""
    def __init__(self, field, space):
        nodes, stride, fields, self.endpoints, self.cz, self.phase = field
        code = _order(nodes, stride, fields, space)
        self.peak = max(width for width, _ in code)
        self.steps = []
        self.nbytes = 0
        live = peak = 0
        sizes = {}
        unscaled = {}
        for i, (width, factors) in enumerate(code):
            base = np.ones(2 << width, dtype=complex)
            dynamic = []
            for source, labels in factors:
                index = _indices(labels, width).T.ravel()
                if source >= 0:
                    dynamic.append((source, index))
                else:
                    value = fields[~source][1]
                    if isinstance(value, tuple):
                        q, matrix = value
                        dynamic.append((~q, matrix[:, index]))
                    else:
                        base *= value[index]
            # Limit the number of unscaled products along *each* dependency
            # chain, including at a join of two otherwise short chains.
            depth = 1 + sum(unscaled.pop(src) for src, _ in dynamic if src >= 0)
            rescale = not width or depth >= 16
            self.steps.append((base, dynamic, rescale))
            self.nbytes += base.nbytes + sum(x.nbytes for _, x in dynamic)
            peak = max(peak, live + (128 << width))
            for src, _ in dynamic:
                if src >= 0:
                    live -= sizes.pop(src)
            if width:
                unscaled[i] = 0 if rescale else depth
                sizes[i] = 16 << width
                live += sizes[i]
        # Keep the batch of live sign histories cache-sized for wide layers.
        self.batch = min(max(1, (16 << 20) // peak),
                         (space - self.nbytes) // (peak + 128 * len(nodes)))
        if self.batch < 1:
            raise _TooWide

    def _read(self, bits):
        rows = len(bits)
        phase = np.full(rows, self.phase, dtype=complex)
        logmag = np.zeros(rows)
        for a, b in self.cz:
            phase[bits[:, a] & bits[:, b]] *= -1
        for q, values in self.endpoints:
            phase *= values[bits[:, q].astype(np.intp)]
        live = {}
        for i, (base, dynamic, rescale) in enumerate(self.steps):
            pair = base[:, None]
            for src, index in dynamic:
                if src < 0:
                    pair = pair * index.T[:, bits[:, ~src].astype(np.intp)]
                else:
                    pair = pair * live.pop(src)[index]
            out = pair[::2] + pair[1::2]
            if rescale:
                scale = np.max(abs(out), axis=0)
                scale[scale == 0] = 1.
                logmag += np.log(scale)
                out /= scale
            if len(out) == 1:
                phase *= out[0]
            else:
                live[i] = out
        mag = abs(phase)
        with np.errstate(divide='ignore'):
            return logmag + np.log(mag), phase / np.where(mag, mag, 1.)

    def log_amplitudes(self, bits):
        rows = bits.detach().cpu().numpy().astype(bool)
        logs, phases = zip(*(self._read(rows[i:i+self.batch]) for i in range(0, len(rows), self.batch)))
        return tuple(torch.as_tensor(np.concatenate(x), device=bits.device) for x in (logs, phases))


@torch.no_grad()
def corrected_signs(head, reg, projected):
    """Decline unsupported operators and expensive sign schedules before execution."""
    stream = reg.predicted_stream
    if stream is None:
        return None
    space = reg.budget - reg.storage - projected.nbytes
    count = len(stream.wiring) // 3
    # Account for the input and packed parity masks during planning.
    signs = 2 * sum(b >= 0 for b in stream.wiring[1::3])
    reserve = 512 * (count + reg.n) + 4 * signs * ((signs + 7) // 8)
    if space <= reserve:
        return None
    try:
        local = _operators(head, stream)
        return CorrectedSigns(_field(reg.n, stream, local), space - reserve)
    except (_Unsupported, _TooWide):
        return None
