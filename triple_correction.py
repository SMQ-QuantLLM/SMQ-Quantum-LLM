"""Stream Triple interference sums with optional learned sign corrections."""

from itertools import chain
from math import expm1, log1p, pi, prod
from operator import index as integer

import numpy as np
import torch
from torch import nn

from .triple_interference import _TooWide
from .triple_parity import _decode, _diagonal, _H, _MAX_LOG_ERROR, _Unsupported
from .vertex_field import _min_degree, _schedule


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

    def forward(self, reference, offsets):
        x = torch.cat((offsets.sin(), offsets.cos() - 1), -1)
        delta = self.mix(x)
        top = 1 + torch.complex(delta[..., :2], delta[..., 2:])
        # A diagonal phase on either side of a mixer changes opposite
        # corners by conjugate phases. Preserve its norm and global phase.
        top = torch.where(top.abs() > 1e-15, top, 1.)
        top = top / top.abs()
        return reference * torch.stack((top, top.flip(-1).conj()), -2)


def junction_inputs(matrix):
    """Encode a mixer as a reference and both phase offsets for the trained head."""
    steps, _, scalar = _decode(matrix)
    if len(steps) != 3 or steps[1][0] != "H":
        return None
    reference = scalar * _H
    errors = []
    for k, (gate, angle) in enumerate(steps[::2]):
        turns = angle / 2 if gate == "S" else round(angle)
        error = 0. if gate == "S" else pi * (angle - turns) / 2
        errors.append(error)
        reference *= np.exp(1j * error)
        if k == 0:
            reference[:, 1] *= np.exp(1j * pi * turns)
        else:
            reference[1, :] *= np.exp(1j * pi * turns)
    before, after = errors
    return reference, (-before - after, before - after)


def _operators(head, stream):
    """Keep both offsets of every learned mixer when computing its response."""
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
    reference, offsets = (torch.as_tensor(np.stack(xs), device=device) for xs in zip(*inputs))
    responses = iter(head(reference, offsets).detach().cpu().numpy())
    return [next(responses) if x is None else x for x in local]


def _fitted_ops(wiring, rules):
    """Express fitted interactions in the sign basis, including reversed CX."""
    for a, b, k in wiring:
        steps, _, phase = rules[k]
        for gate, power in steps:
            if gate == 'CZ':
                yield a, b, phase
            elif gate in ('CX', 'CX_REVERSE'):
                control, target = (a, b) if gate == 'CX' else (b, a)
                yield target, -1, _H
                yield control, target, phase
                yield target, -1, _H
            else:
                local = _H if gate == 'H' else _diagonal(power / 2 if gate == 'S' else power)
                yield b if gate == 'D_SECOND' else a, -1, phase * local
            phase = 1.


def _split_output(ops):
    # A CZ shares the wire signs immediately before and after it. Between
    # junctions all histories on a wire can be merged into a 2x2 response.
    # Final CZs have known signs once the word is given.
    mixing, output_cz, internal = set(), [], []
    phase = 1.
    for a, b, op in reversed(ops):
        if b < 0:
            mixing.add(a)
        else:
            phase *= op
            if a not in mixing and b not in mixing:
                output_cz.append((a, b))
                continue
        internal.append((a, b, op))

    internal.reverse()
    return internal, phase, output_cz


def _projection_cycles(n, ops):
    """Count dependent interaction layers, capping only the work multiplier."""
    depth = [0] * n
    for a, b, _ in ops:
        if b >= 0:
            layer = 1 + max(depth[a], depth[b])
            if layer >= 20:
                return 20
            depth[a] = depth[b] = layer
    return max(1, max(depth, default=0))


def _field(n, ops):
    internal, phase, output_cz = _split_output(ops)
    nodes, fields, endpoints = [], [], []
    wire = [None] * n
    response = [np.eye(2, dtype=complex)] * n
    cz = np.array([1., 1., 1., -1.])
    stride = 1
    for a, b, op in internal:
        if b < 0:
            response[a] = op @ response[a]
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
    """Find a low-work schedule. Fix shared signs only if a full pass won't fit."""
    count = len(nodes)
    limit = (max(space, 0) // 8).bit_length() - 1
    if limit < 1:
        raise _TooWide
    if not count:
        return [], [], [], 0, 0, (), 0
    scopes = [scope for scope, _ in fields]

    def by_wire(i):
        row, col = divmod(nodes[i], stride)
        return col, row, i if col % 2 else -i

    def by_pair(i):
        row, col = divmod(nodes[i], stride)
        return col // 2, row, col, -i if col % 2 else i

    # Use the links between adjacent column pairs as boundaries along
    # each wire. Within a column, finish one group across the rows before
    # advancing to the next. Neighboring columns meet in reverse order.
    rounds = {}
    labels = []
    for a, b in zip(nodes[::2], nodes[1::2], strict=True):
        left = min(a, b) % stride
        boundary = abs(a - b) == 1 and left % 2 and left + 1 < stride
        for q in (a, b):
            rounds[q] = rounds.get(q, 0) + int(boundary)
            labels.append(rounds[q])

    def by_link(i):
        row, col = divmod(nodes[i], stride)
        direction = 1 if col % 2 else -1
        return col, direction * labels[i], -row, direction * i

    best, cost = None, None

    def consider(order, cuts=()):
        nonlocal best, cost
        if not order or (cost is not None and len(order) << len(cuts) >= cost):
            return
        fixed = set(cuts)
        free = [tuple(x for x in s if x not in fixed) for s in scopes] if fixed else scopes
        result = _schedule(free, order, limit)
        if result is None:
            return
        work, width_size, code, permutations = result
        if cost is not None and work << len(cuts) >= cost:
            return
        live = peak = 0
        sizes, depths, rescale = {}, {}, []
        for i, inputs in enumerate(code, len(fields)):
            # Sum the last (usually largest) factor directly into the
            # outgoing table. Only earlier products need temporary arrays.
            size = prod(map(max, zip(*(shape for _, shape in inputs))))
            extra = 0
            previous = 0
            shape = inputs[0][1]
            for _, other in inputs[1:-1]:
                shape = tuple(map(max, shape, other))
                product = 16 * prod(shape)
                extra = max(extra, previous + product)
                previous = product
            # The outgoing table has half the entries. _read releases
            # all incoming messages before computing its real norm.
            peak = max(peak, live + max(extra, previous + 8 * size))
            depth = 1
            for src, _ in inputs:
                live -= sizes.pop(src, 0)
                depth += depths.pop(src, 0)
            rescale.append(size == 2 or depth >= 16)
            if rescale[-1]:
                peak = max(peak, live + 12 * size)
            if peak > space:
                return
            if size > 2:
                depths[i] = 0 if rescale[-1] else depth
                sizes[i] = size * 8  # complex128, after summing one binary axis
                live += sizes[i]
        best = code, permutations, rescale, width_size.bit_length() - 2, peak, tuple(cuts), work
        cost = work << len(cuts)

    keys = (by_wire, by_pair, by_link) if stride > 1 else (by_wire,)
    for key in keys:
        consider(sorted(range(count), key=key))
    cuts = []
    order = _min_degree(scopes, count, limit, slices=cuts)
    if not cuts:
        consider(order)
    if count < 512:
        consider(_min_degree(scopes, count, limit, fill=True))
    if best is not None:
        return best

    # A sign fixed at a bottleneck has the same value in every incident
    # factor. Lower the width if simultaneous live messages still don't fit.
    for width in range(limit, 0, -1):
        if width != limit:
            cuts = []
            order = _min_degree(scopes, count, width, slices=cuts)
        consider(order, cuts)
        if best is not None:
            break

    # On a grid, conditioning just one end of every link across a row
    # boundary often uses far fewer bits than independent local cuts.
    rows = [wire // stride for wire in nodes]
    height = max(rows) + 1
    if 1 < height <= stride:
        for size in range(height - 1, 0, -1):
            group = [r // size for r in rows]
            fixed = {s[0] for s in scopes if len(s) == 2 and group[s[0]] != group[s[1]]}
            if not fixed:
                continue
            free = [i for i in range(count) if i not in fixed]
            for key in keys:
                consider(sorted(free, key=lambda i: (group[i], *key(i))), sorted(fixed))
    if best is None:
        raise _TooWide
    return best


class CoherentSigns:
    """Stream one shared-sign assignment at a time in the original phase convention."""

    def __init__(self, field, space, learned):
        nodes, stride, fields, self.endpoints, self.cz, self.phase = field
        self.n = len(self.endpoints) + sum(isinstance(v, tuple) for _, v in fields)
        self.learned = learned
        row_bytes = 64 * (self.n + 1)
        (self.code, perms, self.rescale, self.sign_width, peak, cuts,
         self.work_per_term) = _order(nodes, stride, fields, space - row_bytes)
        self.cut_bits = len(cuts)
        self.term_count = 1 << self.cut_bits
        self.workspace_bytes = peak + row_bytes
        self.batch = min(max(1, (16 << 20) // self.workspace_bytes), space // self.workspace_bytes)
        self.data, self.inputs, self.sliced = [], [], []
        scalars = set()
        positions = {x: k for k, x in enumerate(cuts)}
        for i, ((scope, value), perm) in enumerate(zip(fields, perms, strict=True)):
            if isinstance(value, tuple):
                self.inputs.append((i, *value))
                self.data.append(None)
            else:
                # The first sign addresses the low bit in the stored weights.
                self.data.append(value.reshape((2,) * len(scope), order='F'))
            if any(x in positions for x in scope):
                self.sliced.append((i, tuple(positions.get(x) for x in scope)))
                if all(x in positions for x in scope):
                    scalars.add(i)
            elif len(scope) > 1:
                self.data[i] = self.data[i].transpose(perm)

        # _schedule puts fixed scalars in the first bucket. Read them
        # separately so a long sequence cannot underflow in that product.
        self.scalars = sorted(scalars)
        if scalars:
            self.code[0] = [(i, shape) for i, shape in self.code[0] if i not in scalars]

    def _read(self, bits, index, progress=None):
        phase = np.full(len(bits), self.phase, dtype=complex)
        logmag = np.zeros(len(bits))
        for a, b in self.cz:
            phase[bits[:, a] & bits[:, b]] *= -1
        data = self.data.copy()
        for i, q, matrix in self.inputs:
            data[i] = matrix[bits[:, q].astype(np.intp)]
        for i, positions in self.sliced:
            # The remaining scope of a sliced binary factor is scalar or unary.
            key = tuple(slice(None) if k is None else (index >> k) & 1 for k in positions)
            data[i] = data[i][(Ellipsis,) + key]
        factors = (values[bits[:, q].astype(np.intp)] for q, values in self.endpoints)
        for k, value in enumerate(chain(factors, (data[i] for i in self.scalars)), 1):
            phase *= value
            if k % 32 == 0:
                scale = abs(phase)
                scale[scale == 0] = 1.
                logmag += np.log(scale)
                phase /= scale
        for step, (inputs, rescale) in enumerate(zip(self.code, self.rescale, strict=True)):
            if progress is not None:
                progress(index, self.cut_bits, step, len(self.code))
            values = [data[i].reshape(-1, *shape) for i, shape in inputs]
            for i, _ in inputs:
                data[i] = None
            if len(values) == 1:
                out = values[0].sum(axis=1)
            else:
                # Fuse multiplication by the last message with the binary sum.
                x = values[0]
                for j in range(1, len(values) - 1):
                    x = x * values[j]
                out = np.einsum('bi...,bi...->b...', x, values[-1])
                del x
            del values
            if rescale:
                scale = np.max(abs(out), axis=tuple(range(1, out.ndim)))
                scale[scale == 0] = 1.
                logmag += np.log(scale)
                out /= scale.reshape((-1,) + (1,) * (out.ndim - 1))
            if out.ndim == 1:
                phase *= out
                data.append(None)
            else:
                data.append(out)
            del out
        mag = abs(phase)
        with np.errstate(divide='ignore'):
            return logmag + np.log(mag), phase / np.where(mag, mag, 1.)

    def _sum(self, bits, start, stop, progress=None):
        if stop == start + 1:
            return self._read(bits, start, progress)
        # Add complex contributions at a common running log scale. Preserve
        # a compensation per query, including when a larger term arrives.
        scale = np.full(len(bits), -np.inf)
        total = np.zeros(len(bits), complex)
        residual = np.zeros_like(total)
        for index in range(start, stop):
            logmag, phase = self._read(bits, index, progress)
            peak = np.maximum(scale, logmag)
            base = np.where(np.isneginf(peak), 0., peak)
            factor = np.exp(scale - base)
            total *= factor
            addend = phase * np.exp(logmag - base) - residual * factor
            updated = total + addend
            residual = (updated - total) - addend
            total, scale = updated, peak
        mag = abs(total)
        with np.errstate(divide='ignore'):
            return scale + np.log(mag), total / np.where(mag, mag, 1.)

    def partial(self, word, start, stop):
        """Sum [start, stop) on demand. Only the complete range gives an amplitude."""
        start, stop = integer(start), integer(stop)
        if not 0 <= start <= stop <= self.term_count:
            raise ValueError("Invalid sign term range")
        if len(word) != self.n or set(word) - {"0", "1"}:
            raise ValueError("Expected one binary digit per qubit")
        bits = np.frombuffer(word.encode("ascii"), np.uint8)[None] == ord("1")
        logs, phases = self._sum(bits, start, stop)
        return complex(np.exp(logs[0]) * phases[0])

    def term(self, word, index):
        """Recompute one weighted contribution without evaluating any earlier term."""
        index = integer(index)
        if not 0 <= index < self.term_count:
            raise IndexError("Sign term index out of range")
        return self.partial(word, index, index + 1)

    def iter_terms(self, word, start=0, stop=None):
        """Yield contributions lazily in index order, starting at any offset."""
        start = integer(start)
        stop = self.term_count if stop is None else integer(stop)
        if not 0 <= start <= stop <= self.term_count:
            raise ValueError("Invalid sign term range")
        for index in range(start, stop):
            yield self.term(word, index)

    def log_amplitudes(self, bits, *, progress=None):
        rows = bits.detach().cpu().numpy().astype(bool)
        def read_batch(i):
            report = None if progress is None else lambda *args: progress(i, *args)
            return self._sum(rows[i:i+self.batch], 0, self.term_count, report)
        logs, phases = zip(*(read_batch(i) for i in range(0, len(rows), self.batch)))
        return tuple(torch.as_tensor(np.concatenate(x), device=bits.device) for x in (logs, phases))


def _sign_ops(head, n, stream, available):
    """Fit the same elementary mixers and CZ signs for shots and amplitudes."""
    # Charge the gate records and the small local factors separately
    # from the large, short-lived sign messages.
    if available <= 512 * (len(stream.wiring) // 3 + n):
        return None
    try:
        rules = [_decode(op.numpy(), expand=True) for op in stream.operators]
        error = sum(log1p(rules[k][1]) for k in stream.wiring[2::3])
        if error > _MAX_LOG_ERROR:
            return None
        local = None
        if head is not None:
            try:
                local = _operators(head, stream)
            except _Unsupported:
                pass
        wires = iter(stream.wiring)
        wiring = zip(wires, wires, wires, strict=True)
        if local is None:
            ops = list(_fitted_ops(wiring, rules))
        else:
            ops = [(a, b, local[k]) for a, b, k in wiring]
        reserve = 512 * (len(ops) + n)
        if available <= reserve:
            return None
        return ops, expm1(error), local is not None, reserve
    except _Unsupported:
        return None


@torch.no_grad()
def coherent_signs(head, n, stream, available, *, block_work=None, phase_basis=False, projection_work=None):
    """Build a sign sum from the local matrices, optionally allowing link projection."""
    fitted = _sign_ops(head, n, stream, available)
    if fitted is None:
        return None
    ops, error, learned, reserve = fitted
    try:
        if block_work is None:
            plan = CoherentSigns(_field(n, ops), available - reserve, learned)
        else:
            from .triple_blocks import _resolve_links, compile_blocks

            cycles = _projection_cycles(n, ops) if phase_basis else 1
            internal, phase, output_cz = _split_output(ops)
            if phase_basis:
                internal, count, bound = _resolve_links(n, internal)
            plan = compile_blocks(n, internal, phase, output_cz, available - reserve, block_work,
                                  phase_basis=phase_basis, projection_work=projection_work, cycles=cycles)
            if plan is None:
                return None
            if phase_basis:
                plan.resolved_crossings, plan.resolution_bound = count, bound
                plan.projection_cycles = cycles
            plan.learned = learned
        plan.workspace_bytes += reserve
        plan.error = error
        return plan
    except (_Unsupported, _TooWide):
        return None


def block_plan(model, reg, *, learned=True, alternative=None, one_shot=False):
    """Price a grouped readout against the sampler or a complete sign plan."""
    stream = reg.predicted_stream
    if stream is None:
        return None
    # Use the decoder's Q/K/V and output projections as a cost estimate.
    # More expensive sums still run, with a provisional preview and progress.
    decoder_work = 4 * len(model.readout_blocks) * reg.n * model.cfg.d_model ** 2
    work = decoder_work if alternative is None else alternative.work_per_term * alternative.term_count
    head = getattr(model, "triple_correction", None) if learned else None
    project = one_shot and learned and alternative is not None
    plan = coherent_signs(head, reg.n, stream, reg.budget - reg.storage,
                          block_work=work, phase_basis=project,
                          projection_work=decoder_work if project and alternative.term_count > 1 else None)
    if plan is not None:
        plan.skip_preview = plan.work_per_term <= decoder_work
    return plan
