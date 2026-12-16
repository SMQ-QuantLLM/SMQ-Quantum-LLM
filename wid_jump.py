"""Interference by a circuit-dependent backward jump in the Wid field.

Each section contributes signed transitions to P. The starting integer
D = 1 - P is 1 modulo 8 and hence a power of 3 modulo 2**width. Inverting
D jumps back by that power's exponent from position 1. No discrete log is
needed. D^-1 = 1 + P + ... + P**sections at the selected width.

Each independent group reads its own terminal digits of that inverse.
A connected group can still require exponentially many bits.
"""

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from heapq import merge, nsmallest
from itertools import islice
from math import factorial, gcd, prod

import numpy as np

from .gates import gate_1q, gate_2q
from .qasm import _expand_invocation, _primitive_leaf_cost, _qasm_gate

try:
    from gmpy2 import invert, mpz
except ImportError:
    mpz = int

    def invert(base, modulus):
        return pow(base, -1, modulus)


def _check(need, budget):
    if need > budget:
        estimate = (f"{(need + 1048575) >> 20:,} MiB" if need < 1 << 50
                    else f"at least 2^{need.bit_length() - 1} bytes")
        raise ValueError(f"Wid Step workspace estimate is {estimate}. "
                         f"The current budget is {budget >> 20:,} MiB.")


def _gates(circuit):
    instructions = circuit.instructions
    for op in instructions._invocations:
        if op.name not in instructions._registry:
            name, params = _qasm_gate(op.name, op.params)
            if name in ("CCX", "CSWAP"):
                yield name, op.qubits, tuple(params), _primitive_leaf_cost(op.name, len(params))
                continue
        for ins in _expand_invocation(op, instructions._registry):
            yield ins.name, ins.qubits, tuple(ins.params), 1


@lru_cache(maxsize=128)
def _matrix(name, params, arity):
    """Integer Gaussian entries and a shared scale, lossless for binary64."""
    if name in ("CCX", "CSWAP"):
        perm = (0, 1, 2, 3, 4, 5, 7, 6) if name == "CCX" else (0, 1, 2, 3, 4, 6, 5, 7)
        return [[(q, 1, 0)] for q in perm], 1, 1
    size = 1 << arity
    u = (gate_1q if arity == 1 else gate_2q)(name, params).reshape(size, size).numpy()
    entries = []
    scale = 1
    for dest, src in zip(*np.nonzero(u)):
        value = complex(u[dest, src])
        a, b = value.real.as_integer_ratio()
        c, d = value.imag.as_integer_ratio()
        scale = max(scale, b, d)
        entries.append((int(src), int(dest), a, b, c, d))
    raw = [(x, y, a * (scale // b), c * (scale // d)) for x, y, a, b, c, d in entries]
    common = gcd(*(v for _, _, r, i in raw for v in (r, i)))
    columns = [[] for _ in range(size)]
    for x, y, r, i in raw:
        columns[x].append((y, r // common, i // common))
    return columns, common, scale


def _positions(mask):
    """Physical bit numbers, least significant first."""
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _gather(word, positions):
    return sum(((word >> q) & 1) << i for i, q in enumerate(positions))


def _scatter(code, positions):
    return sum(((code >> i) & 1) << q for i, q in enumerate(positions))


@dataclass
class _Section:
    inputs: tuple
    start: int
    gates: list
    boundary: tuple = ()
    finished: int = 0
    bound: int = 1


def _sections(ops, n, budget):
    """Plan indices from gate-local support, without expanding input histories.

    'unknown' includes wires that vary between section inputs. 'varying'
    only includes wires that may vary for a *single* section input.
    """
    last = {q: i for i, (_, qs, _) in enumerate(ops) for q in qs}
    live = sum(1 << (n - q - 1) for q in last)
    section = _Section((), 0, [])
    sections = [section]
    fixed = unknown = varying = retired = 0
    num = den = 1
    imaginary = False
    for step, (name, qs, params) in enumerate(ops):
        columns, a, b = _matrix(name, params, len(qs))
        # Gate matrices use the first operand as the most significant bit.
        positions = tuple(n - q - 1 for q in reversed(qs))
        mask = sum(1 << q for q in positions)
        known = _gather(fixed, positions)
        free = _gather(unknown, positions)
        choices = [(src, col) for src, col in enumerate(columns) if (src & ~free) == known]
        different = _gather(varying, positions)
        # If two columns can reach the same output for one input, they
        # belong in separate sections. Never sum them while encoding.
        seen = set()
        collision = False
        for src, col in choices:
            for dest, _, _ in col:
                key = (src & ~different, dest)
                if key in seen:
                    collision = True
                seen.add(key)
        if collision:
            section.boundary = tuple(_positions(unknown & live))
            section.finished = unknown & ~live & ~retired
            retired |= section.finished
            section = _Section(section.boundary, fixed, [], bound=1 << len(section.boundary))
            sections.append(section)
            if budget is not None:
                _check(1 << len(sections), budget)
            varying = different = 0

        # Propagate possible values using just the local gate columns.
        first = {}
        any_one = changes = 0
        every_one = len(columns) - 1
        for src, col in choices:
            for dest, _, imag in col:
                any_one |= dest
                every_one &= dest
                changes |= dest ^ first.setdefault(src & ~different, dest)
                imaginary |= bool(imag)
        varying = (varying & ~mask) | _scatter(changes, positions)
        unknown = (unknown & ~mask) | _scatter(any_one ^ every_one, positions)
        fixed = (fixed & ~mask) | _scatter(every_one, positions)
        section.bound *= max(sum(abs(r) + abs(i) for _, r, i in col) for _, col in choices)
        if budget is None:
            # A digit query only needs predecessors compatible with this input.
            rows = {}
            for src, col in choices:
                for dst, r, i in col:
                    rows.setdefault(_scatter(dst, positions), []).append(
                        (_scatter(src, positions), r, i))
            section.gates.append((mask, rows))
        else:
            section.gates.append((positions, mask, columns))
        num *= a
        den *= b
        for q in qs:
            if last[q] == step:
                live ^= 1 << (n - q - 1)
    section.finished = unknown & ~live & ~retired
    return sections, num, den, fixed, tuple(_positions(unknown)), imaginary


def _transitions(section):
    """Emit one transition at a time. Save only pending alternatives along a path."""
    for source in range(1 << len(section.inputs)):
        start = section.start | _scatter(source, section.inputs)
        pending = [(0, start, 1, 0)]
        while pending:
            step, word, a, b = pending.pop()
            while step < len(section.gates):
                positions, mask, columns = section.gates[step]
                column = columns[_gather(word, positions)]
                step += 1
                base = word & ~mask
                for dest, c, d in column[1:]:
                    pending.append((step, base | _scatter(dest, positions),
                                    a*c - b*d, a*d + b*c))
                dest, c, d = column[0]
                word = base | _scatter(dest, positions)
                a, b = a*c - b*d, a*d + b*c
            yield source, word, a, b


def _cancelled_cz(circuit):
    """Pair identical CZs only while neither endpoint can change basis value."""
    version, pending, skip = {}, {}, set()
    for i, (name, qs, _, _) in enumerate(_gates(circuit)):
        if name == "CZ" and qs[0] != qs[1]:
            a, b = sorted(qs)
            key = a, b, version.get(a), version.get(b)
            earlier = pending.pop(key, None)
            if earlier is None:
                pending[key] = i
            else:
                skip.update((earlier, i))
        elif name not in ("I", "ID", "Z", "S", "SDG", "T", "TDG", "RZ", "P", "U1", "CP", "RZZ"):
            # Controls are unchanged. Unknown operations conservatively block pairing.
            for q in (qs[-1:] if name in ("CX", "CCX") else qs):
                version[q] = i
    return skip


def _groups(circuit, progress_cb, gate_cb, *, ranked=False):
    """Connected wire groups after the reversible readout has been removed."""
    parent = {}
    skip = _cancelled_cz(circuit) if ranked else set()

    def find(q):
        parent.setdefault(q, q)
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    steps = 0
    for i, (name, qs, params, size) in enumerate(_gates(circuit)):
        if len(set(qs)) != len(qs) or not np.isfinite(params).all():
            raise ValueError(f"Invalid gate {name} on wires {qs}")
        if i not in skip:
            root = find(qs[0])
            for q in qs[1:]:
                parent[find(q)] = root
        steps += size
        if gate_cb:
            gate_cb(steps, circuit.primitive_count, name, qs, params)
        if progress_cb and (steps == circuit.primitive_count or steps % 256 == 0):
            progress_cb(steps, circuit.primitive_count)
    indices = {}
    for q in sorted(parent):
        group = indices.setdefault(find(q), {})
        group[q] = len(group)
    if not indices:
        return [((), ())]
    programs = {key: [] for key in indices}
    for i, (name, qs, params, _) in enumerate(_gates(circuit)):
        if i in skip:
            continue
        key = find(qs[0])
        local = indices[key]
        programs[key].append((name, tuple(local[q] for q in qs), params))
    return [(tuple(indices[key]), programs[key]) for key in indices]


@dataclass
class _Layout:
    sections: list
    num: int
    den: int
    low: int
    unit: int
    phases: int
    outputs: tuple
    fixed: int
    bound: int


def _layout(ops, n, budget):
    sections, num, den, fixed, outputs, imaginary = _sections(ops, n, budget)
    m = len(sections)
    low = m + sum(len(s.boundary) for s in sections)
    unit = 1 << (low + len(outputs))
    return _Layout(sections, num, den * factorial(m), low, unit,
                   m + 1 if imaginary else 1, outputs, fixed, sum(s.bound for s in sections))


def _terms(layout):
    link = len(layout.sections)
    for j, section in enumerate(layout.sections):
        incoming = len(section.inputs)
        for src, word, a, b in _transitions(section):
            tag = (1 << j) | (((1 << incoming) - 1 - src) << (link - incoming))
            tag |= _gather(word, section.boundary) << link
            tag |= _gather(word & section.finished, layout.outputs) << layout.low
            if a:
                yield tag, a
            if b:
                yield tag + layout.unit, b
        link += len(section.boundary)


def _group_tag(i, radix):
    """Write a binary group index using only digits 0 and 1 in this radix."""
    tag = 0
    for bit in format(i, "b"):
        tag = tag * radix + int(bit)
    return tag


def _pack(layouts, budget, *, clock_bits=0):
    """Pack every independent component into the same power-of-three operand."""
    m = max(len(layout.sections) for layout in layouts)
    # For a readout of degree r, the group digits must each sum to 0 or r.
    # Thus all r transitions have the same group index. Radix m+1 prevents
    # carries. A lower degree cannot supply r ones, and group zero still
    # requires r distinct section tags. Higher degrees start in a later band.
    stride = (m + 1) ** (len(layouts) - 1).bit_length()
    band = stride * max(layout.unit * layout.phases for layout in layouts)
    bound = sum(layout.bound for layout in layouts)
    digit = (m * bound.bit_length() + 9) // 8
    # Leave the low clock bits free of transitions, even for tiny programs.
    band = max(band, (clock_bits + 8 * digit - 1) // (8 * digit))
    width = 8 * digit * (m + 1) * band
    # Guard the actual register width, without budgeting dense packing
    # buffers or decoded outcome tables. Integer arithmetic has its own scratch.
    _check(width // 8, budget)
    register = mpz(1)
    for i, layout in enumerate(layouts):
        group = _group_tag(i, m + 1)
        for tag, value in _terms(layout):
            shift = 8 * digit * (band + tag * stride + group)
            register -= mpz(value) << shift
    return register, width, 8 * digit, stride, band, m + 1


def _coupled_inverse(denominator, width, source, clock_bits):
    """One inverse supplies both the preceding clock digit and the path sum.

    D = 1 - P, with P zero modulo 2**clock_bits. For J = (3D)**-1,
    source * J is the preceding address in the low clock bits, while
    3J = 1 + P + P**2 + ... modulo 2**width. The series terminates
    because every transition shifts a coefficient into a higher band.
    """
    mask = (mpz(1) << clock_bits) - 1
    if width <= clock_bits or denominator & mask != 1:
        raise ValueError("Wid transition overlaps the clock")
    modulus = mpz(1) << width
    jump = invert(3 * denominator, modulus)
    address = int((mpz(source) * (jump & mask)) & mask)
    return address, (3 * jump) & (modulus - 1)


class _Readout:
    """A view of terminal digits in the shared integer, with no amplitude cache."""

    def __init__(self, register, layout, offset, bits, stride):
        self.register = register
        self.layout = layout
        self.offset = offset + stride * ((1 << layout.low) - 1)
        self.bits = bits
        self.stride = stride
        self.sign = 1 << (bits - 1)
        self.mask = 2 * self.sign - 1
        self.total = None

    def _parts(self, code):
        layout = self.layout
        real = imag = 0
        for k in range(layout.phases):
            digit = self.offset + self.stride * ((code << layout.low) + k * layout.unit)
            # Include the previous digit's sign bit to undo a possible borrow.
            start = self.bits * digit - 1
            if isinstance(self.register, int):
                raw = (self.register >> start) & (2 * self.mask + 1)
            else:
                raw = int(self.register[start:start + self.bits + 1])
            val = (((raw >> 1) ^ self.sign) - self.sign) + (raw & 1)
            if k & 2:
                val = -val
            if k & 1:
                imag += val
            else:
                real += val
        return real, imag

    def _amplitude(self, code):
        real, imag = self._parts(code)
        return complex(real * self.layout.num / self.layout.den,
                       imag * self.layout.num / self.layout.den)

    def strongest(self, limit):
        """Keep only the strongest local coefficients, ordered before float conversion."""
        ceiling = getattr(self, "ceiling", None)

        def candidates():
            at_ceiling = 0
            for code in range(1 << len(self.layout.outputs)):
                real, imag = self._parts(code)
                if real or imag:
                    mass = real * real + imag * imag
                    yield -mass, code, real, imag
                    if mass == ceiling:
                        at_ceiling += 1
                        if at_ceiling == limit:
                            return

        for mass, code, real, imag in nsmallest(limit, candidates()):
            yield mass, self.layout.fixed | _scatter(code, self.layout.outputs), real, imag

    def __getitem__(self, word):
        code = _gather(word, self.layout.outputs)
        if (self.layout.fixed | _scatter(code, self.layout.outputs)) != word:
            return 0j
        return self._amplitude(code)

    def items(self):
        for code in range(1 << len(self.layout.outputs)):
            amp = self._amplitude(code)
            if amp:
                yield self.layout.fixed | _scatter(code, self.layout.outputs), amp


class _DigitReadout(_Readout):
    """Extract a terminal coefficient of the formal inverse without packing P.

    A terminal tag selects each section once, with adjacent boundary words
    equal. All m! permutations of those terms have the same weight. Reading
    them in circuit order cancels that factorial in the denominator. For a
    requested word, follow only matrix entries ending at that word, adding
    the signed Gaussian integers before comparing squared magnitudes.
    """

    def __init__(self, ops, n, budget, progress):
        sections, num, den, fixed, outputs, _ = _sections(ops, n, None)
        self.layout = _Layout([], num, den, 0, 0, 0, outputs, fixed, 0)
        self.steps = [gate for section in sections for gate in section.gates]
        # With no collision each output has at most one contributing path.
        # Once K outputs attain the product bound no unseen word can beat them.
        self.ceiling = (prod(max(r*r + i*i for terms in rows.values() for _, r, i in terms)
                             for _, rows in self.steps) if len(sections) == 1 else None)
        self.total = None
        self.progress = progress
        self.budget = budget
        self.memo = OrderedDict()
        self.used = 0
        self.visits = 0

    def _parts(self, code):
        word = self.layout.fixed | _scatter(code, self.layout.outputs)
        # Explicit postorder traversal avoids the Python recursion limit.
        # A frame holds the next predecessor and the partial complex sum.
        stack = []
        t = len(self.steps)
        while True:
            self.visits += 1
            if self.progress and (self.visits == 1 or self.visits % 2048 == 0):
                self.progress(code, len(self.layout.outputs), self.visits)
            key = t, word
            saved = self.memo.get(key)
            if saved is not None:
                self.memo.move_to_end(key)
                x, y, _ = saved
            elif not t:
                x, y = int(word == 0), 0
            else:
                mask, rows = self.steps[t - 1]
                terms = rows.get(word & mask)
                if terms:
                    base = word & ~mask
                    stack.append((key, base, terms, 0, 0, 0))
                    t, word = t - 1, base | terms[0][0]
                    continue
                x = y = 0
            while stack:
                key, base, terms, j, a, b = stack.pop()
                _, r, i = terms[j]
                x, y = a + r*x - i*y, b + i*x + r*y
                j += 1
                if j < len(terms):
                    stack.append((key, base, terms, j, x, y))
                    t, word = key[0] - 1, base | terms[j][0]
                    break
                # Memoize only intermediate sums. Eviction causes recomputation,
                # never a change in amplitudes or a loss of interference.
                if stack and len(terms) > 1:
                    cost = 384 + (key[1].bit_length() + x.bit_length() + y.bit_length()) // 7
                    while self.memo and self.used + cost > self.budget:
                        self.used -= self.memo.popitem(last=False)[1][2]
                    if cost <= self.budget:
                        self.memo[key] = x, y, cost
                        self.used += cost
            else:
                return x, y

    def strongest(self, limit):
        # Size the reusable working set by the query, never the virtual width.
        self.budget = min(self.budget, max(1, len(self.steps)) * limit * 512)
        try:
            yield from super().strongest(limit)
        finally:
            self.memo.clear()
            self.used = 0


def _digit_factors(circuit, budget, progress):
    groups = _groups(circuit, None, None, ranked=True)
    return [(wires, _DigitReadout(ops, len(wires), budget, progress)) for wires, ops in groups]


def _ranked_inverse(circuit, budget, source, clock_bits, progress):
    """Read only the clock residue now. Higher digits remain lazy queries.

    Since P vanishes modulo 2**clock_bits, J = 1/(3*(1-P)) reduces to
    1/3 there. The terminal coefficients of 3J are extracted on demand.
    """
    modulus = mpz(1) << clock_bits
    address = int((mpz(source) * invert(3, modulus)) & (modulus - 1))
    return address, _digit_factors(circuit, budget, progress)


WID_LEADERS = 16
# A fixed sparse workspace, independent of both qubit count and display limit.
# On overflow draw through all transitions, without keeping just the largest ones.
_WORKING_TERMS = 4096


def _select_leaders(candidates, limit):
    """Rank by negative probability. Spread only a tie across the cutoff.

    Keeping the smallest integers in a flat band fixes all high bits to zero.
    Break that tie by distance to the nearest already retained word.
    A strictly stronger candidate always wins.
    """
    rows = sorted(candidates)
    if len(rows) <= limit:
        return rows
    cutoff = rows[limit - 1][0]
    if rows[limit][0] > cutoff:
        return rows[:limit]
    best = [row for row in rows[:limit] if row[0] < cutoff]
    tied = {row[1]: row for row in rows[len(best):] if row[0] == cutoff}
    distance = {w: min(((w ^ row[1]).bit_count() for row in best), default=None)
                for w in tied}
    while len(best) < limit:
        word = max(distance, key=distance.get) if best else next(iter(tied))
        best.append(tied.pop(word))
        del distance[word]
        for other, old in distance.items():
            d = (other ^ word).bit_count()
            if old is None or d < old:
                distance[other] = d
    return sorted(best)


def strongest_products(factors, n, limit):
    """Merge sorted probability products. Every discarded prefix already
    has at least limit better prefixes with the same possible continuations.
    Retain integer coefficients until final conversion to complex128.
    """
    def products(prefix, local):
        weight, word, real, imag = prefix
        for mass, bits, a, b in local:
            yield -weight * mass, word | bits, real*a - imag*b, real*b + imag*a

    best = [(-1, 0, 1, 0)]
    num = den = 1
    for wires, readout in factors:
        positions = tuple(n - q - 1 for q in reversed(wires))
        local = [(mass, _scatter(word, positions), a, b)
                 for mass, word, a, b in readout.strongest(limit)]
        # Both weights are negative for ascending heap order. For ties the
        # original wire order gives a reproducible choice of basis words.
        streams = (products(prefix, local) for prefix in best)
        best = list(islice(merge(*streams), limit))
        num *= readout.layout.num
        den *= readout.layout.den
    return [(word, complex(a * num / den, b * num / den)) for _, word, a, b in best]


def _factor_program(circuit, budget, progress_cb, gate_cb, clock_bits, ranked):
    """Compile the transition polynomial, without inverting or reading it."""
    groups = _groups(circuit, progress_cb, gate_cb, ranked=ranked)
    keys = {}
    layouts = []
    refs = []
    for wires, ops in groups:
        key = tuple(ops)
        if key not in keys:
            keys[key] = len(layouts)
            layouts.append(_layout(ops, len(wires), budget))
        refs.append((wires, keys[key]))
    del groups, keys
    register, width, bits, stride, band, radix = _pack(layouts, budget, clock_bits=clock_bits)
    depths = [len(layout.sections) for layout in layouts]
    for layout in layouts:
        layout.sections.clear()

    def read(value):
        local = [_Readout(value, layout, depths[i] * (band + _group_tag(i, radix)), bits, stride)
                 for i, layout in enumerate(layouts)]
        return [(wires, local[i]) for wires, i in refs]

    return register, width, read


def jump_factors(circuit, budget, progress_cb=None, gate_cb=None, *, ranked=False):
    """One inverse for the circuit. Equivalent local programs share digits."""
    denominator, width, read = _factor_program(circuit, budget, progress_cb, gate_cb, 0, ranked)
    return read(invert(denominator, mpz(1) << width))


def coupled_factors(circuit, budget, source, clock_bits, *, ranked=False, progress=None):
    """Jump the submitted request and its interference polynomial together."""
    if ranked:
        return _ranked_inverse(circuit, budget, source, clock_bits, progress)
    denominator, width, read = _factor_program(circuit, budget, None, None, clock_bits, ranked)
    address, value = _coupled_inverse(denominator, width, source, clock_bits)
    return address, read(value)


def jump_amplitudes(circuit, n, budget, progress_cb=None, gate_cb=None):
    """Explicit full dictionary for callers that request all populated words."""
    values = {0: 1.+0j}
    for wires, amplitudes in jump_factors(circuit, budget, progress_cb, gate_cb):
        expanded = {sum(((word >> i) & 1) << (n - q - 1) for i, q in enumerate(reversed(wires))): amp
                    for word, amp in amplitudes.items()}
        _check(len(values) * len(expanded) * (128 + (n + 7) // 8), budget)
        values = {a | b: v * z for a, v in values.items() for b, z in expanded.items()}
    return values


def _final_rotations(ops, n):
    """Move only local gates past operations on disjoint wires."""
    last = [-1] * n
    for i, (_, qs, _) in enumerate(ops):
        if len(qs) > 1:
            for q in qs:
                last[q] = i
    prefix, tail = [], []
    for i, op in enumerate(ops):
        qs = op[1]
        (tail if len(qs) == 1 and i > last[qs[0]] else prefix).append(op)
    return prefix, tail


def _local_basis(n, tail):
    matrices = np.tile(np.eye(2, dtype=complex), (n, 1, 1))
    for name, (q,), params in tail:
        matrices[q] = gate_1q(name, params).numpy().reshape(2, 2) @ matrices[q]
    return matrices


def _bits_for_words(words, n):
    if not n:
        return np.empty((len(words), 0), np.uint8)
    stride = (n + 7) // 8
    raw = b"".join(w.to_bytes(stride, "big") for w in words)
    return np.unpackbits(np.frombuffer(raw, np.uint8).reshape(len(words), stride), axis=1)[:, -n:]


class _FinalBasis:
    """Conditional draws from an exact sparse input followed by local rotations.

    Columns with equal unmeasured suffixes interfere before each draw.
    The number of columns never increases, even for full output support.
    """

    def __init__(self, n, tail, state, num, den):
        self.initial = np.array([complex(x*num/den, y*num/den) for x, y in state.values()])
        keys = list(state)
        self.steps = []
        for q, u in enumerate(_local_basis(n, tail)):
            mask = 1 << (n - 1 - q)
            old = {key: i for i, key in enumerate(keys)}
            keys = sorted({key & (mask - 1) for key in keys})
            zero = np.array([old.get(key, len(old)) for key in keys])
            one = np.array([old.get(key | mask, len(old)) for key in keys])
            self.steps.append((zero, one, u))

    def draw(self, rng, first):
        bits = np.empty((len(first), len(self.steps)), np.uint8)
        values = np.broadcast_to(self.initial, (len(first), len(self.initial)))
        scale = np.ones(len(first))
        for q, (iz, io, u) in enumerate(self.steps):
            source = np.empty((len(values), values.shape[1] + 1), complex)
            source[:, :-1] = values
            source[:, -1] = 0
            a, b = source[:, iz], source[:, io]
            zero = u[0, 0]*a + u[0, 1]*b
            one = u[1, 0]*a + u[1, 1]*b
            p0 = (np.abs(zero)**2).sum(axis=1)
            p1 = (np.abs(one)**2).sum(axis=1)
            uniform = first if q == 0 else rng.random(len(first))
            selected = uniform >= p0 / (p0 + p1)
            bits[:, q] = selected
            values = np.where(selected[:, None], one, zero)
            norm = np.sqrt(np.where(selected, p1, p0))
            values /= norm[:, None]
            scale *= norm
        return bits, values[:, 0] * scale


@lru_cache(maxsize=256)
def _path_transition(name, params, arity):
    """Column-wise importance proposal with support on every nonzero transition."""
    columns, a, b = _matrix(name, params, arity)
    table = np.zeros((len(columns), len(columns)), complex)
    for src, column in enumerate(columns):
        for dst, x, y in column:
            table[src, dst] = complex(x*a/b, y*a/b)
    mass = np.abs(table)
    total = mass.sum(axis=1)
    phase = np.divide(table, mass, out=np.zeros_like(table), where=mass != 0)
    if all(len(column) == 1 for column in columns):
        return mass.argmax(axis=1), phase, None
    return (mass / total[:, None]).cumsum(axis=1)[:, :-1], phase, np.log(total)


class _PathPopulation:
    """Importance-sampled paths for a group too wide for exact sparse evolution.

    Draw through the entire transition support. At each step U[y,x]/p(y|x)
    gives a complex path weight. Sum paths sharing an endpoint before taking
    magnitudes. Normalizing this finite sample is approximate.
    """

    def __init__(self, n, state, remaining, tail):
        self.n = n
        self.words = _bits_for_words(state, n)
        width = max(abs(t).bit_length() for z in state.values() for t in z)
        amplitudes = np.array([complex(x / (1 << width), y / (1 << width))
                               for x, y in state.values()])
        absolute = np.abs(amplitudes)
        self.cdf = np.cumsum(absolute / absolute.sum())
        self.phase = np.divide(amplitudes, absolute, out=np.zeros_like(amplitudes),
                               where=absolute > 0)
        self.ops = [(qs, *_path_transition(g, params, len(qs))) for g, qs, params in remaining]
        self.tail = _local_basis(n, tail)

    def _paths(self, rng, first):
        count = len(first)
        index = np.searchsorted(self.cdf, first * self.cdf[-1], side="right")
        bits = self.words[index].T.copy()
        phase = self.phase[index]
        logs = np.zeros(count)
        for qs, table, phases, scale in self.ops:
            code = bits[qs[0]].copy()
            for q in qs[1:]:
                code = (code << 1) | bits[q]
            if scale is None:
                dst = table[code]
            else:
                u = rng.random(count)
                dst = (u >= table[code, 0]).astype(np.uint8)
                for j in range(1, table.shape[1]):
                    dst += u >= table[code, j]
                logs += scale[code]
            phase *= phases[code, dst]
            for shift, q in enumerate(reversed(qs)):
                bits[q] = (dst >> shift) & 1
        packed = np.packbits(bits.T, axis=1)
        unique, inv = np.unique(packed, axis=0, return_inverse=True)
        coeff = np.zeros(len(unique), complex)
        np.add.at(coeff, inv.reshape(-1), phase * np.exp(logs - logs.max()))
        norm = np.linalg.norm(coeff)
        if not norm:
            raise FloatingPointError("The sampled Wid paths canceled. Increase the number of draws.")
        return np.unpackbits(unique, axis=1, count=self.n), coeff / norm

    def draw(self, rng, first):
        paths, coeff = self._paths(rng, first)
        # The mixture proposes outputs across the entire local product basis.
        # Correct for interference using all sampled paths for each proposal.
        weights = np.abs(coeff)**2
        cdf = weights.cumsum()
        chosen = np.searchsorted(cdf, rng.random(len(first)) * cdf[-1], side="right")
        p0 = np.abs(self.tail[:, 0, :])**2
        bits = (rng.random((len(first), self.n)) >=
                p0[np.arange(self.n), paths[chosen]]).astype(np.uint8)
        amplitudes, ratios = _score_paths(paths, coeff, self.tail, bits)
        total = ratios.sum()
        if not np.isfinite(total) or total <= 0:
            raise FloatingPointError("The sampled Wid outputs have zero mass. Increase the number of draws.")
        # Systematic resampling retains every row when the weights are equal.
        positions = (rng.random() + np.arange(len(first))) * (total / len(first))
        keep = np.searchsorted(np.cumsum(ratios), positions, side="right")
        rng.shuffle(keep)
        return bits[keep], amplitudes[keep]


def _score_paths(paths, coeff, matrices, outputs):
    """Compute the sampled coherent sum and its proposal ratio in small tiles.

    For binary x,y, log(U[y,x]) has constant, x, y and xy coefficients.
    Evaluate those terms for entire batches. An exact zero is a forbidden
    transition and is masked explicitly.
    """
    a = paths.astype(float)
    amps = np.empty(len(outputs), complex)
    ratios = np.empty(len(outputs))
    zero = matrices == 0
    entries = np.log(np.where(zero, 1., matrices))

    def terms(matrix):
        fixed = matrix[:, 0, 0]
        x = matrix[:, 0, 1] - fixed
        y = matrix[:, 1, 0] - fixed
        xy = matrix[:, 1, 1] - fixed - x - y
        return fixed.sum() + a @ x, y, (a * xy).T.copy()

    base, linear, pair = terms(entries)
    real, imag = pair.real.copy(), pair.imag.copy()
    forbidden = terms(zero.astype(float)) if zero.any() else None
    for start in range(0, len(outputs), 128):
        sl = slice(start, start + 128)
        bits = outputs[sl].astype(float)
        log = base[None, :] + (bits @ linear)[:, None]
        log.real += bits @ real
        log.imag += bits @ imag
        if forbidden is not None:
            c, b, cross = forbidden
            log[c[None, :] + (bits @ b)[:, None] + bits @ cross > 0] = -np.inf
        peak = log.real.max(axis=1)
        contributions = np.exp(log - peak[:, None]) * coeff
        value = contributions.sum(axis=1)
        amps[sl] = np.exp(peak) * value
        ratios[sl] = np.abs(value)**2 / (np.abs(contributions)**2).sum(axis=1)
    return amps, ratios


def _reduce_operations(ops):
    """Remove inverse pairs before sampling any intermediate circuit paths."""
    from .gates import extract_gate_ops_ccx, simplify_gate_ops

    # The gate simplifier recognizes Toffoli kickback in primitive form.
    # Keep rotations out of its modulo-2π rules, which can change global phase.
    if all(not p for _, _, p in ops):
        expanded = [ins for op in ops for ins in
                    (extract_gate_ops_ccx(*op[1]) if op[0] == "CCX" else (op,))]
        reduced = simplify_gate_ops(expanded)
        if len(reduced) < len(ops):
            ops = reduced

    # A QASM inverse can use a different U3 parameterization. Check the
    # complex product itself, including the common phase, before removing it.
    if not any(g == "U" for g, _, _ in ops):
        return ops
    stack = []
    inv = {"CX", "CZ", "SWAP", "CCX", "CSWAP", "H", "X", "Y", "Z"}
    for op in ops:
        name, qs, params = op
        if stack and stack[-1][:2] == op[:2]:
            if name in inv:
                stack.pop()
                continue
            if name == "U":
                left = gate_1q(name, stack[-1][2]).numpy().reshape(2, 2)
                right = gate_1q(name, params).numpy().reshape(2, 2)
                if np.max(np.abs(right @ left - np.eye(2))) < 32 * np.finfo(float).eps:
                    stack.pop()
                    continue
        stack.append(op)
    return stack


class _OracleGroup:
    """A group sampler. Leading outputs are chosen only after the joint draw."""

    def __init__(self, ops):
        state = {0: (1, 0)}
        self.projected = False
        num = den = 1
        n = 1 + max((q for _, qs, _ in ops for q in qs), default=-1)
        self.basis = None
        ops = _reduce_operations(ops)
        prefix, tail = _final_rotations(ops, n)
        for idx, (name, qs, params) in enumerate((*prefix, *tail)):
            if idx == len(prefix):
                mixing = sum(len(_matrix(g, p, 1)[0][0]) > 1 for g, _, p in tail)
                capacity = _WORKING_TERMS
                if (n >= capacity.bit_length() and
                        (mixing >= capacity.bit_length() or len(state) << mixing > capacity)):
                    break
                tail = ()
            columns, a, b = _matrix(name, params, len(qs))
            positions = tuple(n - 1 - q for q in reversed(qs))
            mask = sum(1 << p for p in positions)
            routes = [[(_scatter(target, positions), x, y) for target, x, y in col]
                      for col in columns]
            # Sum all paths reaching the same word before discarding anything.
            # At most four destinations per retained input, including for
            # native CCX and CSWAP, which are permutations.
            merged = {}
            for word, (r, i) in state.items():
                code = ((word >> positions[0]) & 1 if len(positions) == 1
                        else _gather(word, positions))
                other = word & ~mask
                for target, x, y in routes[code]:
                    dest = other | target
                    u, v = merged.get(dest, (0, 0))
                    merged[dest] = u + r*x - i*y, v + r*y + i*x
            state = {word: z for word, z in merged.items() if z != (0, 0)}
            if len(state) > _WORKING_TERMS:
                self.projected = True
                self.basis = _PathPopulation(n, state, prefix[idx+1:], tail)
                return
            num *= a
            den *= b
        if tail:
            self.basis = _FinalBasis(n, tail, state, num, den)
            return
        keys = sorted(state)
        self.words = _bits_for_words(keys, n)
        self.amplitudes = np.array([complex(state[w][0]*num/den, state[w][1]*num/den)
                                    for w in keys])
        self.cdf = np.cumsum(np.abs(self.amplitudes)**2)

    def draw(self, rng, first):
        if self.basis is not None:
            return self.basis.draw(rng, first)
        indices = np.searchsorted(self.cdf, first * self.cdf[-1], side="right")
        return self.words[indices], self.amplitudes[indices]


def leader_factors(circuit):
    """Use the same CZ cancellation and wire groups for both readout modes."""
    groups = _groups(circuit, None, None, ranked=True)
    leaders = {}
    factors = []
    for wires, ops in groups:
        key = tuple(ops)
        if key not in leaders:
            leaders[key] = _OracleGroup(ops)
        factors.append((wires, leaders[key]))
    return factors
