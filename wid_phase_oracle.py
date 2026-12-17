"""Exact Wid oracle for clean, repeated Boolean phase and reflection circuits."""

from math import sqrt

import numpy as np


class _TooLarge(Exception):
    pass


class _BooleanFunctions:
    """Reduced ordered binary decision diagram with shared AND and XOR results."""

    def __init__(self, width, budget):
        self.nodes = [(width, 0, 0), (width, 1, 1)]
        self.unique = {}
        self.memo = {}
        self.budget = budget

    def node(self, wire, low, high):
        if low == high:
            return low
        key = wire, low, high
        index = self.unique.setdefault(key, len(self.nodes))
        if index == len(self.nodes):
            self.nodes.append(key)
        return index

    def apply(self, xor, a, b):
        if a > b:
            a, b = b, a
        if not a:
            return b if xor else 0
        if a == b:
            return 0 if xor else a
        if not xor and a == 1:
            return b
        key = xor, a, b
        if key in self.memo:
            return self.memo[key]
        if 256 * (len(self.nodes) + len(self.memo)) > self.budget:
            raise _TooLarge
        i, al, ah = self.nodes[a]
        j, bl, bh = self.nodes[b]
        if i > j:
            al = ah = a
        if j > i:
            bl = bh = b
        low = self.apply(xor, al, bl)
        high = self.apply(xor, ah, bh)
        result = self.node(min(i, j), low, high)
        self.memo[key] = result
        return result

    def phase(self, block, initial, phase):
        # A target in |-> records XOR as a sign. A controlled use of this
        # wire is excluded by the caller. All other bits must be restored.
        bits = initial.copy()
        for _, qs, _ in block:
            control = 1
            for q in qs[:-1]:
                control = self.apply(False, control, bits[q])
            bits[qs[-1]] = self.apply(True, bits[qs[-1]], control)
        sign, bits[phase] = bits[phase], 0
        return sign if bits == initial else None


class _PhaseReadout:
    """Keep the full Born distribution using counts on decision branches."""

    def __init__(self, nodes, root, wires, phase, n, rounds, limit):
        self.root, self.wires, self.phase, self.n = root, wires, phase, n
        width = len(wires)
        self.nodes = {0: (width, 0, 0, 0), 1: (width, 1, 1, 1)}

        def visit(key, depth):
            if key not in self.nodes:
                pos, low, high = nodes[key]
                count = visit(low, pos+1) + visit(high, pos+1)
                self.nodes[key] = pos, low, high, count
            pos, _, _, count = self.nodes[key]
            return count << (pos - depth)

        marked = visit(root, 0)
        size = 1 << width
        # The two amplitudes are signed integers with a common scale. The
        # actual H-X-MCX-X-H gates implement I - 2|s><s|, including its sign.
        a = b = 1
        for _ in range(rounds):
            total = (size - marked)*b - marked*a
            a, b = -(a << (width-1)) - total, (b << (width-1)) - total
        self.shift = width + 2*rounds*(width-1)
        self.weights = b*b, a*a
        scale = 1 << (self.shift // 2)
        factor = sqrt(.5) if self.shift % 2 else 1.
        self.values = (b/scale * factor, a/scale * factor)

        # Equal-amplitude classes need only representatives for top-k.
        # Shots below use every member, independently of this display list.
        rows = []
        for outcome, count in enumerate((size - marked, marked)):
            if not self.weights[outcome]:
                continue
            k = min(limit, count)
            for i in range(k):
                rank = i * count // k
                rows.append(self._select(rank, (1-outcome, outcome)))
        self.words, self.amplitudes = self._arrays(rows)

    def _select(self, rank, weights):
        """Read a lexicographic interval without listing its basis words."""
        key, word = self.root, 0
        for pos in range(len(self.wires)):
            q, low, high, _ = self.nodes[key]
            if q > pos:
                low = high = key
            j, _, _, count = self.nodes[low]
            remaining = len(self.wires) - pos - 1
            marked = count << (j - pos - 1)
            left = marked * weights[1] + ((1 << remaining) - marked) * weights[0]
            one = rank >= left
            if one:
                rank -= left
            key = high if one else low
            word = (word << 1) | one
        return word, self.values[key]

    def _arrays(self, rows):
        from .wid_jump import _bits_for_words
        words, values = zip(*rows)
        bits = np.zeros((len(rows), self.n), np.uint8)
        bits[:, self.wires] = _bits_for_words(words, len(self.wires))
        bits[:, self.phase] = 1  # H|-> before the reversible suffix
        return bits, np.array(values, complex)

    def draw(self, rng, first):
        rows = []
        for u in first:
            # Start with the normal seeded 53-bit uniform. Supply additional
            # random low bits for intervals finer than a binary64 draw.
            rank = int(u * (1 << 53))
            extra = self.shift - 53
            if extra > 0:
                tail = int.from_bytes(rng.bytes((extra+7)//8), "big") >> (-extra % 8)
                rank = (rank << extra) | tail
            else:
                rank >>= -extra
            rows.append(self._select(rank, self.weights))
        return self._arrays(rows)


def phase_readout(ops, n, budget, limit, progress):
    """Prove a repeated sign block and a zero-word reflection from the gates."""
    if not ops or ops[-1][0] != "H" or ops[0][0] != "H":
        return None
    phase = ops[-1][1][0]
    width = next((i for i, op in enumerate(ops) if op[0] != "H"), len(ops))
    wires = sorted(op[1][0] for op in ops[:width])
    if (not width or len(set(wires)) != width or phase in wires or width+3 >= len(ops)
            or ops[width][:2] != ("X", (phase,)) or ops[width+1][:2] != ("H", (phase,))):
        return None
    start = width + 2
    sections = []
    i = start
    for _ in range(2):
        j = i
        while j < len(ops)-1 and ops[j][0] != "H":
            name, qs, _ = ops[j]
            if name not in ("X", "CX", "CCX") or phase in qs[:-1]:
                return None
            j += 1
        layer = ops[j:j+width]
        if any(g != "H" for g, _, _ in layer) or sorted(q[0] for _, q, _ in layer) != wires:
            return None
        sections.append(ops[i:j])
        i = j + width
    period = i - start
    rounds, remainder = divmod(len(ops)-1-start, period)
    if remainder or not rounds:
        return None
    block = ops[start:i]
    if any(ops[k:k+period] != block for k in range(i, len(ops)-1, period)):
        return None
    if progress:
        progress("gates", 0, len(ops), 0, 0)
    functions = _BooleanFunctions(width, budget)
    initial = [0]*n
    try:
        zero = 1
        for pos in reversed(range(width)):
            initial[wires[pos]] = functions.node(pos, 0, 1)
            zero = functions.node(pos, zero, 0)
        if functions.phase(sections[1], initial, phase) != zero:
            return None
        root = functions.phase(sections[0], initial, phase)
        if root is None:
            return None
        return _PhaseReadout(functions.nodes, root, wires, phase, n, rounds, limit)
    except (_TooLarge, RecursionError):
        # Never approximate a Boolean function by dropping a branch.
        return None
