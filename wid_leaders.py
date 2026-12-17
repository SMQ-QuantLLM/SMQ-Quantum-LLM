"""Exact Wid leaders computed from a stream of source operations."""

from functools import lru_cache
from itertools import chain

import numpy as np

from .triple_amplitudes import _affine_frame
from .wid_jump import _local_unitary, _matrix, _mix_rows, _positions, _scatter
from .wid_precision import SCALE_BITS, uniform_scale, wide


def macro_reader(registry):
    """Compose each small parameterized gate once, including nested calls."""
    from .qasm import _qasm_eval, _qasm_gate

    @lru_cache(maxsize=256)
    def resolve(name, params):
        definition = registry[name]
        env = dict(zip(definition.params, params))
        n = len(definition.qubits)
        size = 1 << n
        # Each batch item is one input column of the local operator.
        table = np.eye(size, dtype=complex).reshape((size,) + (2,)*n)
        for op in definition.body:
            wires = tuple(definition.qubit_pos[q] for q in op.operands)
            args = tuple(_qasm_eval(expr, env) for expr in op.params)
            if len(set(wires)) != len(wires) or not all(np.isfinite(args)):
                raise ValueError(f"Invalid operation in gate {name}")
            if op.name in registry:
                gate, args = resolve(op.name, args)
            else:
                gate, args = _qasm_gate(op.name, args)
            if len(definition.body) == 1 and wires == tuple(range(n)):
                return gate, tuple(args)
            _mix_rows(table, [(gate, wires, tuple(args))], n)
        matrix = table.reshape(size, size).T
        # Repeated squaring can amplify roundoff in the column norms.
        matrix = matrix @ (1.5*np.eye(size) - .5*(matrix.conj().T @ matrix))
        return "_UNITARY", tuple(matrix.ravel())

    return resolve


def streamed_paths(n, operations, progress, *, fallback=False):
    """Plan path estimates for a connected, deeply mixed source.

    Keep short cones, sparse preparations, chains and inverse pairs on
    their specialized readouts. Only wire summaries survive the first scan.
    """
    from .wid_jump import _PathPopulation, _WORKING_TERMS, _path_transition

    if not fallback and n <= 16:
        return None
    cones = [1 << q for q in range(n)]
    neighbours = [0] * n
    first = np.tile(np.eye(2, dtype=complex), (n, 1, 1))
    local = first.copy()
    for i, (name, wires, params) in enumerate(operations()):
        if progress and i % 256 == 0:
            progress("gates", i, 0, i, 0)
        if len(wires) == 1:
            q, = wires
            local[q] = _local_unitary(name, params, 2) @ local[q]
            continue
        inputs = 0
        mask = sum(1 << q for q in wires)
        for q in wires:
            inputs |= cones[q]
        for q in wires:
            if not neighbours[q]:
                first[q] = local[q]
            cones[q] = inputs
            neighbours[q] |= mask ^ (1 << q)
            local[q] = np.eye(2)
    if not fallback and (any(c.bit_count() <= 16 for c in cones) or
            all(adj.bit_count() <= 2 for adj in neighbours)):
        return None
    reached = pending = 1
    while pending:
        bit = pending & -pending
        pending ^= bit
        new = neighbours[bit.bit_length()-1] & ~reached
        pending |= new
        reached |= new
    if not fallback and reached.bit_count() != n:
        return None
    mixed = (np.abs(first[:, 0, 0] * first[:, 1, 0]) > 1e-12)
    if not fallback and (mixed.sum() < _WORKING_TERMS.bit_length() or
            np.any(np.abs(local[:, 0, 0] * local[:, 1, 0]) < 1e-12) or
            np.allclose(local @ first, np.eye(2))):
        return None

    population = _PathPopulation(n, {0: (1, 0)}, (), ())

    def transitions():
        # Local gates on separate wires commute. Flush each 2x2 product
        # only at its next interaction. Remaining products are the readout.
        pending = {}
        for i, (name, wires, params) in enumerate(operations()):
            if progress and i % 256 == 0:
                progress("gates", i, 0, i, 0)
            if len(wires) == 1:
                q, = wires
                u = _local_unitary(name, params, 2)
                pending[q] = u @ pending[q] if q in pending else u
                continue
            for q in wires:
                if q in pending:
                    args = tuple(pending.pop(q).ravel())
                    yield (q,), *_path_transition("_UNITARY", args, 1)
            yield wires, *_path_transition(name, params, len(wires))

    population.tail = local
    population.ops = transitions()
    return population


def _finish(bits, values, tail):
    """A monomial suffix maps every input to a different word of equal weight."""
    for name, wires, params in tail:
        columns, a, b = _matrix(name, params, len(wires))
        if any(len(col) != 1 for col in columns):
            return None  # Another mixer could change the ranking.
        codes = bits[:, wires[0]].copy()
        for wire in wires[1:]:
            codes = 2 * codes + bits[:, wire]
        targets = np.empty(len(columns), np.uint8)
        phases = np.empty(len(columns), complex)
        for i, ((dest, x, y),) in enumerate(columns):
            targets[i] = dest
            phases[i] = complex(x*a/b, y*a/b)
        values *= phases[codes]
        dest = targets[codes]
        for j, wire in enumerate(reversed(wires)):
            bits[:, wire] = (dest >> j) & 1
    order = np.argsort(-np.abs(values), kind="stable")
    return bits[order], values[order]


def _frame_leaders(n, operations, limit):
    """All assignments of the free Clifford coordinates have the same mass."""
    tail = []

    def updates():
        for name, wires, params in operations:
            a = wires[0]
            if name == "H":
                yield "H", a, 0
            elif name in ("CX", "CZ"):
                yield name, a, wires[1]
            elif name in ("S", "SDG", "Z"):
                yield "S", a, {"S": 1, "SDG": -1, "Z": 2}[name]
            elif name == "X":
                yield "H", a, 0
                yield "S", a, 2
                yield "H", a, 0
            elif name not in ("ID", "I"):
                tail.append((name, wires, params))
                return

    signs, phase, free = _affine_frame(n, updates())
    rank = free.bit_count()
    count = min(limit, 1 << rank)
    bits = np.empty((count, n), np.uint8)
    extended = rank >= 2 * SCALE_BITS
    values = np.empty(count, object if extended else complex)
    scale = uniform_scale(rank) if extended else 2. ** (-rank / 2)
    base = phase.phase / abs(phase.phase)
    if extended:
        base = wide.mpc(base)
    # Use complementary pairs to spread a tie across the free coordinates.
    positions = tuple(_positions(free))[:(count - 1).bit_length()]
    for i in range(count):
        x = _scatter(i >> 1, positions) ^ (free if i & 1 else 0)
        bits[i] = [((row & (x | 1)).bit_count() & 1) for row in signs]
        power = (phase.low & x).bit_count() + 2 * (phase.high & x).bit_count()
        # Each occupied edge is visited twice, contributing two modulo four.
        power += sum((phase.edges[j] & x).bit_count() for j in _positions(x))
        values[i] = base * (1j ** (power % 4)) * scale
    return _finish(bits, values, chain(tail, operations)), (1 << rank) > limit


def _product_leaders(n, operations, limit):
    """Find the strongest independent products before transforming their labels."""
    from .wid_jump import _OracleGroup
    from .wid_register import _sparse_products

    states = {}
    for op in operations:
        name, wires, params = op
        if len(wires) != 1:
            tail = chain((op,), operations)
            break
        q, = wires
        states[q] = _local_unitary(name, params, 2) @ states.get(q, (1., 0.))
    else:
        tail = ()
    factors = [((q,), _OracleGroup.from_state(state)) for q, state in states.items()]
    bits, values = _sparse_products(factors, n, limit)
    return _finish(bits, values, tail)


def source_leaders(n, operations, limit, window, progress, *, allow_ties):
    """Read a restartable source without creating an invocation or transition list."""
    def calls():
        for i, op in enumerate(operations()):
            if progress and i % 256 == 0:
                progress("gates", i, 0, i, 0)
            yield op

    # Account for the bit rows, phase adjacency and returned words before
    # constructing a frame. A product state only needs linear storage.
    if n * (512 + (n + 2) // 3) <= window:
        result, tied = _frame_leaders(n, calls(), limit)
        if result is not None:
            # Keep the seeded tie-break for regular OpenQASM 2 archives.
            # Direct jumps and indexed sources can take any members of a tie.
            if tied and not allow_ties:
                return None
            return result
    if n * 1024 <= window:
        result = _product_leaders(n, calls(), limit)
        if result is not None:
            return result
        from .wid_frame import frame_leaders
        return frame_leaders(n, calls, limit, window)
    return None
