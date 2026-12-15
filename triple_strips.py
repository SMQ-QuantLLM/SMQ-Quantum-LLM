"""Rotated Triple amplitude sums for repeated horizontal/vertical CZ grids.

Fixing all CZ choices at the seams separates horizontal strips. Inside one
strip, a column has two groups of horizontal signs A and B per four layers.
At even columns B enters and A leaves, with the roles reversed at odd columns.
The vertical layers connect B[t] to A[t+1]. Sweeping t in alternating order
lets that connection be applied as soon as both signs are available.
"""

from math import expm1, log1p
from operator import index as integer

import numpy as np
import torch

from .triple_amplitudes import AmplitudesUnavailable
from .triple_parity import _decode, _diagonal, _H, _MAX_LOG_ERROR, _Unsupported
from .triple_walsh import WalshSum, _partial, _support


def _product(matrices):
    result = matrices[0]
    for m in matrices[1:]:
        result = np.kron(result, m)
    return result


def _grid(n, stream):
    """Recover the spacetime grid from the learned matrices and their wiring."""
    local = [[] for _ in range(n)]
    edges = set()
    scalar, error = 1., 0.
    rules = []
    for operator in stream.operators:
        steps, residual, scale = _decode(operator.numpy())
        matrix = np.eye(2)
        for name, power in steps:
            if name == "CZ":
                matrix = None
            elif name == "CX":
                raise AmplitudesUnavailable("The strip sum requires CZ interactions")
            elif name == "H":
                matrix = _H @ matrix
            else:
                matrix = _diagonal(power / 2 if name == "S" else power) @ matrix
        rules.append((matrix, scale, log1p(residual)))

    wires = iter(stream.wiring)
    for a, b, k in zip(wires, wires, wires, strict=True):
        matrix, scale, residual = rules[k]
        scalar *= scale
        error += residual
        if matrix is not None:
            local[a].append(matrix)
            continue
        edge = (len(local[a]) - 2, min(a, b), max(a, b))
        if len(local[a]) != len(local[b]) or edge in edges:
            raise AmplitudesUnavailable("The strip sum requires synchronized CZ layers")
        edges.add(edge)
    if error > _MAX_LOG_ERROR:
        raise AmplitudesUnavailable("Cumulative operator error bound exceeds 0.01")
    layers = len(local[0]) - 2
    width = max((b - a for _, a, b in edges), default=0)
    if (layers < 4 or layers % 4 or width < 2 or n % width
            or any(len(gates) != layers + 2 for gates in local)):
        raise AmplitudesUnavailable("Expected a rectangular grid with complete four-layer cycles")
    for t in range(layers):
        for q in range(n):
            row, col = divmod(q, width)
            pos, span, step = (col, width, 1) if t % 4 < 2 else (row, n // width, width)
            if pos % 2 == t % 2 and pos + 1 < span:
                if (t, q, q + step) not in edges:
                    raise AmplitudesUnavailable("Missing interaction in the four-layer CZ grid")
                edges.remove((t, q, q + step))
    if edges:
        raise AmplitudesUnavailable("Unexpected interactions outside the four-layer CZ grid")
    return np.asarray(local).reshape(n // width, width, layers + 2, 2, 2), scalar / abs(scalar), expm1(error)


def _signs(height):
    """Basis signs in top-to-bottom wire order and their horizontal CZ kernel."""
    values = np.arange(1 << height)
    bits = (values[:, None] >> np.arange(height - 1, -1, -1)) & 1
    return bits, (1 - 2 * ((bits @ bits.T) & 1)).astype(complex)


def _column(local, offset, bits, incoming, outgoing, output):
    """The column weight is first[A0] last[Bend] times all factors
    M[t][B_t, A_t] and V[t][A_(t+1), B_t]. The transpose in the reverse
    sweep swaps indices without conjugating complex amplitudes.
    """
    h, depth = local.shape[:2]
    repeats = (depth - 2) // 4
    initial = _product(local[:, 1] @ local[:, 0])[:, 0]
    internal, vertical = [], []
    for t in range(repeats):
        k = 4 * t
        internal.append(_product(local[:, k + 2]))
        # The two vertical CZ layers act on alternating pairs. A seam contributes
        # S or S-dagger to its endpoint at exactly its original layer.
        kernel = _product(local[:, k + 3])
        for parity in range(2):
            start = (offset + parity) & 1
            left = bits[:, start:h-1:2]
            right = bits[:, start+1:h:2]
            diag = (1 - 2 * ((left * right).sum(1) & 1)).astype(complex)
            if incoming is not None and (offset - 1) % 2 == parity:
                diag *= incoming[t, bits[:, 0]]
            if outgoing is not None and (offset + h - 1) % 2 == parity:
                diag *= outgoing[t, bits[:, -1]]
            kernel = _product(local[:, k + 4 + parity]) @ (diag[:, None] * kernel)
        vertical.append(kernel)
    final = vertical.pop()[output]
    return initial, internal, vertical, final


def _kernels(column, cross, col, *, reverse=False, open_output=False):
    first, mixers, links, last = column
    if col % 2 == 0:
        first, last = last, first
        mixers = [m.T for m in reversed(mixers)]
        links = [v.T for v in reversed(links)]
    # M[out,in] D[previous,in] CZ[in,old]. A missing left edge leaves
    # an all-ones input. Move the previous axis behind the unvisited ones.
    order = range(len(mixers))
    for i in reversed(order) if reverse else order:
        mixer = mixers[i]
        # In a batch the output diagonal is applied separately for each
        # requested column. At the input end it sits *after* the CZ signs.
        if open_output and not i and col % 2 == 0:
            yield mixer if len(mixers) > 1 else last[:, None] * mixer
            continue
        kernel = mixer * first if not i else mixer[None] * links[i-1].T[:, None, :]
        if col:
            kernel = kernel @ cross
        if i == len(mixers) - 1 and not (open_output and col % 2):
            kernel = last[:, None] * kernel
        yield kernel


def _strip(gates, offset, incoming, outgoing, outputs):
    """Contract from left to right with only one index per row and repeat."""
    h, width, depth = gates.shape[:3]
    repeats = (depth - 2) // 4
    bits, cross = _signs(h)
    d = 1 << h
    state = np.ones(d ** repeats, complex)
    work = np.empty_like(state)
    for col in range(width):
        column = _column(
            gates[:, col], offset, bits, None if incoming is None else incoming[col],
            None if outgoing is None else outgoing[col], outputs[col],
        )
        for i, kernel in enumerate(_kernels(column, cross, col)):
            if not i:
                np.matmul(kernel, state.reshape(d, -1), out=work.reshape(d, -1))
                state, work = work, state
            else:
                np.matmul(kernel, state.reshape(d, d, -1), out=work.reshape(d, d, -1))
                # [prev,new,unvisited,done] -> [new,unvisited,prev,done]
                tail = d ** (i - 1)
                state.reshape(d, -1, d, tail)[:] = work.reshape(d, d, -1, tail).transpose(1, 2, 0, 3)
    return complex(state.sum())


def _half(gates, rows, columns, bits, cross, reverse):
    """One boundary vector per distinct output prefix (or suffix)."""
    h, _, depth = gates.shape[:3]
    d, repeats = 1 << h, (depth - 2) // 4
    powers = 1 << np.arange(h - 1, -1, -1)
    state = np.ones((d ** repeats, 1), complex)
    ids = np.zeros(len(rows), dtype=np.intp)
    for col in columns:
        # Equal paths through the requested outputs share all work so far.
        keys, ids = np.unique(ids * d + rows[:, :, col] @ powers, return_inverse=True)
        state = np.take(state, keys // d, axis=1)
        work = np.empty_like(state)
        column = _column(gates[:, col], 0, bits, None, None, slice(None))
        diagonal = column[-1][keys % d].T[:, None, :]
        batch = len(keys)

        def multiply(matrix):
            nonlocal state, work
            np.matmul(matrix, state.reshape(d, -1), out=work.reshape(d, -1))
            state, work = work, state

        # Odd columns end at the output, even columns start there.
        # The right sweep transposes the left sweep without conjugation.
        output_first = (col % 2 == 0) != reverse
        if output_first:
            if not reverse and col:
                multiply(cross)
            state.reshape(d, -1, batch)[:] *= diagonal
        kernels = _kernels(column, cross, col, reverse=reverse, open_output=True)
        for step, kernel in enumerate(kernels):
            i = repeats - 1 - step if reverse else step
            if not i:
                multiply(kernel.T if reverse else kernel)
                continue
            tail = batch * d ** (i - 1)
            if reverse:
                work.reshape(d, d, -1, tail)[:] = state.reshape(d, -1, d, tail).transpose(2, 0, 1, 3)
                np.matmul(kernel.swapaxes(1, 2), work.reshape(d, d, -1), out=state.reshape(d, d, -1))
            else:
                np.matmul(kernel, state.reshape(d, d, -1), out=work.reshape(d, d, -1))
                state.reshape(d, -1, d, tail)[:] = work.reshape(d, d, -1, tail).transpose(1, 2, 0, 3)
        if not output_first:
            state.reshape(d, -1, batch)[:] *= diagonal
            if reverse and col:
                multiply(cross.T)
    return state, ids


def _strip_batch(gates, rows):
    """Meet at one cut. Join only the prefix/suffix pairs that were requested."""
    height, width = gates.shape[:2]
    bits, cross = _signs(height)
    mid = width // 2
    rows = rows.reshape(len(rows), height, width)
    left, a = _half(gates, rows, range(mid), bits, cross, False)
    right, b = _half(gates, rows, range(width - 1, mid - 1, -1), bits, cross, True)
    return np.array([left[:, i] @ right[:, j] for i, j in zip(a, b)])


class StripPlan:
    """Stream contributions to one fitted amplitude without a full boundary table.

    A term index supplies one binary choice per crossing CZ in order of
    strip boundary, column, then cycle, starting at the least significant bit.
    Only the sum of *all* term_count contributions is a complex amplitude.
    """

    def __init__(self, local, scalar, error, available, strip_rows=None):
        height, width, depth = local.shape[:3]
        cycles = (depth - 2) // 4
        if strip_rows is not None and not 1 <= integer(strip_rows) <= height:
            raise ValueError("strip_rows must lie within the grid height")

        def workspace(h):
            # Two rolling buffers, the column kernels and their products.
            d = 1 << h
            return local.nbytes + 16 * (2 * d**cycles + 4 * d**3 + (2 * cycles + 16) * d**2)

        rows = height if strip_rows is None else integer(strip_rows)
        while rows > 1 and strip_rows is None and workspace(rows) > available:
            rows -= 1
        if workspace(rows) > available:
            raise AmplitudesUnavailable("The requested strip width exceeds the workspace")
        self.strip_rows = rows
        self.available = available
        self._supports = {}
        self.workspace_bytes = workspace(rows)
        self.nbytes = local.nbytes
        self.local, self.scalar, self.error = local, scalar, error
        self.boundary_bits = rows * cycles
        self.seams = (height - 1) // rows
        self.cut_bits = self.seams * width * cycles
        self.term_count = 1 << self.cut_bits

    def term(self, word, index):
        """Return a single weighted contribution, with qubit zero on the left."""
        index = integer(index)
        if not 0 <= index < self.term_count:
            raise IndexError("Strip term index out of range")
        height, width, depth = self.local.shape[:3]
        if len(word) != height * width or set(word) - {"0", "1"}:
            raise ValueError("Expected one binary digit per qubit")
        cycles = (depth - 2) // 4
        # CZ = (1-i)/2 S x S + (1+i)/2 S-dagger x S-dagger.
        signs = np.array([(-1j if index >> i & 1 else 1j) for i in range(self.cut_bits)])
        factors = np.stack((np.ones_like(signs), signs), axis=-1).reshape(self.seams, width, cycles, 2)
        ones = index.bit_count()
        value = self.scalar * (.5+.5j)**ones * (.5-.5j)**(self.cut_bits-ones)
        return self._contract(word, factors, factors, value)

    def _contract(self, word, upper, lower, value):
        height, width = self.local.shape[:2]
        for j, start in enumerate(range(0, height, self.strip_rows)):
            stop = min(height, start + self.strip_rows)
            outputs = [int(word[start*width+c:stop*width:width], 2) for c in range(width)]
            value *= _strip(self.local[start:stop], start, lower[j-1] if j else None,
                            upper[j] if j < self.seams else None, outputs)
        return complex(value)

    def partial(self, word, start, stop):
        """Sum a half-open range with compensated addition and constant storage."""
        return _partial(lambda i: self.term(word, i), self.term_count, start, stop)

    def _walsh_support(self, reverse):
        if reverse not in self._supports:
            self._supports[reverse] = _support(self, reverse) if self.cut_bits else ({}, ())
        return self._supports[reverse]

    def walsh(self, word, *, reverse=None):
        """Match the strip responses in the Walsh basis for a fixed output.

        By default try each projector orientation and use the smaller sum.
        The original term indices are unchanged. Use result.mask(i) to see
        which seam parity is represented by a Walsh term.
        """
        height, width = self.local.shape[:2]
        if len(word) != height * width or set(word) - {"0", "1"}:
            raise ValueError("Expected one binary digit per qubit")
        if reverse is None:
            return min((self.walsh(word, reverse=r) for r in (False, True)),
                       key=lambda result: result.term_count)
        return WalshSum(self, word, reverse, self._walsh_support(reverse))

    def require_complete(self):
        """Never use a partial contribution as an amplitude."""
        if not self.cut_bits:
            return
        # The coefficient matrix is output-independent. A particular word
        # can also be ruled out by a data-only check.
        rank = self.cut_bits - max(len(self._walsh_support(r)[0]) for r in (False, True))
        if rank:
            raise AmplitudesUnavailable(
                f"2^{self.cut_bits} strip terms, up to 2^{rank} after Walsh parity checks. "
                "Use sim.triple_strip_plan(circuit).walsh(word) to inspect contributions."
            )

    def junctions(self, word):
        """Join crossing CZ endpoints before summing the remaining parity fields."""
        from .triple_junctions import compile_junctions

        return compile_junctions(self, word).reduce()

    def log_amplitudes(self, bits):
        """Return only complete sums, preserving their fitted global phase."""
        # Reserve both boundaries, old and new paths, diagonal and scratch.
        # A single row still fits wherever the original rolling sweep did.
        if not self.cut_bits and len(bits) > 1:
            batch = (self.available - self.workspace_bytes) // (96 << self.boundary_bits)
            if batch >= 2:
                rows = bits.detach().cpu().numpy()
                if rows.shape != (len(bits), self.local.shape[0] * self.local.shape[1]) or (
                    rows.min() < 0 or rows.max() > 1 or rows.dtype.kind not in "biu"
                ):
                    raise ValueError("Expected one binary digit per qubit")
                z = np.concatenate([_strip_batch(self.local, rows[i:i+batch])
                                    for i in range(0, len(rows), batch)]) * self.scalar
                mag = np.abs(z)
                with np.errstate(divide="ignore"):
                    logs = np.log(mag)
                phase = np.divide(z, mag, out=np.ones_like(z), where=mag != 0)
                return torch.from_numpy(logs).to(bits.device), torch.from_numpy(phase).to(bits.device)
        values = []
        for row in bits.tolist():
            word = "".join(map(str, row))
            if self.cut_bits:
                joined = self.junctions(word)
                if joined.complete:
                    values.append(joined.log_amplitude())
                    continue
                # A data-only parity check can still certify a zero.
                view = self.walsh(word)
                if view.term_count > 1:
                    raise AmplitudesUnavailable(
                        f"Triple joined {joined.stats['diamond']} crossing pairs and retains "
                        f"{joined.remaining_signs} internal signs. The separate strip sum has "
                        f"2^{self.cut_bits} terms, up to 2^{view.rank} after Walsh checks."
                    )
                z = view.term(0) if view.term_count else 0j
            else:
                z = self.term(word, 0)
            values.append((np.log(abs(z)), z / abs(z)) if z else (-np.inf, 1.))
        return (torch.tensor([x for x, _ in values], device=bits.device, dtype=torch.float64),
                torch.tensor([y for _, y in values], device=bits.device, dtype=torch.complex128))


def compile_strips(n, stream, available, strip_rows=None):
    """Compile the grid using the same operator fit as the Pauli amplitude plan."""
    if 96 * (len(stream.wiring) // 3 + n) > available:
        raise AmplitudesUnavailable("Grid operator storage exceeds the workspace")
    try:
        return StripPlan(*_grid(n, stream), available, strip_rows)
    except _Unsupported as exc:
        raise AmplitudesUnavailable(str(exc)) from exc
