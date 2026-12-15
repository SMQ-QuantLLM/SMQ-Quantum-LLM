"""Symbolic interference between two Boolean phase maps in Triple."""

from __future__ import annotations

from collections import Counter
from itertools import product
from math import expm1, log1p
import os

import numpy as np

from .gates import _phase_blocks


_Z = np.diag([1, -1])
_T = np.diag([1, (1 + 1j) / np.sqrt(2)])
_VERTICES = {
    2: {"H": np.array([[1, 1], [1, -1]]) / np.sqrt(2),
        "Z": _Z, "X": np.eye(2)[::-1], "T": _T, "TDG": _T.conj()},
    4: {"CX": np.eye(4)[[0, 1, 3, 2]], "CZ": np.diag([1, 1, 1, -1])},
}


def _blocks(ops):
    """Recover cubic phases from predicted primitives, independent of QASM names."""
    out = []
    for name, wires, body in _phase_blocks((name, qs, ()) for name, qs in ops):
        if name == "_PHASE_BLOCK":
            name = "CCZ" if len(body) == 17 else "CCX"
        out.append((name, wires))
    return out


def reduce_phases(stream, n):
    """Prove the ideal result and bound the effect of all matrix residuals.

    For L_i = alpha_i (U_i + E_i), the distance from the ideal output
    after removing the common scalar is at most prod(1+||E_i||)-1.
    Its square bounds the probability off the ideal ray after normalization.
    """
    wiring = stream.wiring
    if n % 2 or len(wiring) < 9 * n or any(b >= 0 for b in wiring[1:3*n:3]):
        return None
    limit = float(os.environ.get("SMQ_PHASE_MAX_LEAKAGE", "1e-4"))
    if not 0 <= limit < 0.5:
        raise ValueError("SMQ_PHASE_MAX_LEAKAGE must be in [0, 0.5)")
    if limit == 0:
        return None
    max_error = log1p(np.sqrt(limit))
    names = {}
    phase, log_error = 1 + 0j, 0.
    for idx, count in Counter(wiring[2::3]).items():
        x = stream.operators[idx].numpy()
        basis = _VERTICES[len(x)]
        name = max(basis, key=lambda key: abs(np.vdot(basis[key], x)))
        u = basis[name]
        alpha = np.vdot(u, x) / len(u)
        if not np.isfinite(alpha) or alpha == 0:
            return None
        error = np.linalg.norm(x / alpha - u, 2)
        log_error += count * log1p(error)
        # Only accept a certified dominant ray. The generic field remains
        # available for arbitrary matrices and unrecognized circuits.
        if log_error > max_error:
            return None
        names[idx] = name
        phase *= (alpha / abs(alpha))**count
    ops = ((names[k], (a,) if b < 0 else (a, b))
           for a, b, k in zip(wiring[::3], wiring[1::3], wiring[2::3]))
    stages = _layers(n, _blocks(ops))
    if stages is None:
        return None
    try:
        answer = _solve(n, stages)
    except ValueError:
        return None
    if answer is None:
        return None
    bits, sign = answer
    return bits, sign * phase, expm1(log_error)**2


def _layers(n, ops):
    """Separate complete Walsh transforms from reversible phase oracles."""
    stages = []
    start = 0
    for _ in range(3):
        layer = ops[start:start + n]
        if len(layer) != n or {qs[0] for name, qs in layer if name == "H"} != set(range(n)):
            return None
        start += n
        end = start
        while end < len(ops) and ops[end][0] != "H":
            end += 1
        stages.append(ops[start:end])
        start = end
    if start != len(ops) or stages[-1]:
        return None
    return stages[:2]


class _Signs:
    """A sign is an XOR of atoms. Bit zero holds the constant term."""

    one = 1

    def __init__(self, width):
        self.first = width + 1
        self.products = {}

    def multiply(self, a, b):
        # Normalize complements before interning the nonlinear part.
        x, y = a & ~1, b & ~1
        value = (b if a & 1 else 0) ^ (x if b & 1 else 0)
        if x == 0 or y == 0:
            return value
        if x == y:
            return value ^ x
        key = (min(x, y), max(x, y))
        index = self.products.setdefault(key, self.first + len(self.products))
        return value ^ (1 << index)


class _Phase:
    """XOR polynomial of degree at most three in possibly nonlinear signs."""

    def __init__(self):
        self.linear = 0
        self.terms = set()

    def add(self, words):
        # Only distribute constants. Equal products of whole expressions
        # cancel even when expanding the individual expressions would grow.
        choices = [(x & ~1, 1) if x & 1 else (x,) for x in words]
        for factors in product(*choices):
            if 0 in factors:
                continue
            key = frozenset(factors) - {1}
            if len(key) <= 1:
                self.linear ^= next(iter(key), 1)
            else:
                self.terms.symmetric_difference_update((key,))


class _Basis:
    """Evaluate the zero input and each unit vector in separate bits."""

    def __init__(self, width):
        self.one = (1 << (width + 1)) - 1
        self.phases = 0

    @staticmethod
    def multiply(a, b):
        return a & b

    def add(self, words):
        value = self.one
        for x in words:
            value &= x
        self.phases ^= value


class _Oracle:
    """Represent (-1)^(linear . A(data) + C(data)) with restored data wires."""

    def __init__(self, ops, data, linear):
        self.data = data
        self.linear = linear
        data_set, linear_set = set(data), set(linear)
        self.ops = []
        for name, wires in ops:
            if name in ("CX", "CCX", "X") and set(wires) <= data_set:
                self.ops.append((name, wires))
            elif name in ("Z", "CZ", "CCZ") and len(set(wires) & linear_set) <= 1:
                self.ops.append((name, wires))
            else:
                raise ValueError("phase is not affine on this side")

    def run(self, signs, values, phase):
        w = dict(zip(self.data, values))
        coeff = dict.fromkeys(self.linear, 0)
        for name, qs in self.ops:
            if name == "CX":
                w[qs[1]] ^= w[qs[0]]
            elif name == "X":
                w[qs[0]] ^= signs.one
            elif name == "CCX":
                w[qs[2]] ^= signs.multiply(w[qs[0]], w[qs[1]])
            else:
                controls = [w[i] for i in qs if i in w]
                axis = next((i for i in qs if i in coeff), None)
                if axis is None:
                    phase.add(controls)
                else:
                    value = signs.one
                    for x in controls:
                        value = signs.multiply(value, x)
                    coeff[axis] ^= value
        if [w[i] for i in self.data] != values:
            raise ValueError("oracle does not restore its data")
        return list(coeff.values())


def _solve(n, stages):
    """Reduce the Fourier sum by proving the two permutations are dual."""
    first, second = stages
    right = sorted({q for name, qs in first if name in ("CX", "CCX", "CCZ", "X") for q in qs})
    left = sorted(set(range(n)) - set(right))
    if len(left) != len(right):
        return None
    k = len(left)
    f, g = _Oracle(first, right, left), _Oracle(second, left, right)
    signs = _Signs(k)
    # If B(A(y)) = y XOR b, then b is its value at zero. Determine
    # the remaining linear phase on a basis, then prove it for all y.
    b = g.run(signs, f.run(signs, [0] * k, _Phase()), _Phase())

    variables = [1 << (i + 1) for i in range(k)]
    basis = _Basis(k)
    t = g.run(basis, variables, basis)
    f.run(basis, [v ^ (basis.one if bias else 0) for v, bias in zip(t, b)], basis)
    constant = basis.phases & 1
    a = [constant ^ int(bool(basis.phases & x)) for x in variables]

    # The basis determines a candidate only. Check the full symbolic identity.
    phase = _Phase()
    u = f.run(signs, [x ^ bias for x, bias in zip(variables, b)], phase)
    if g.run(signs, u, phase) != variables:
        return None
    for select, value in zip(a, u):
        if select:
            phase.linear ^= value
    if phase.terms or phase.linear != constant:
        return None
    bits = np.empty(n, dtype=np.uint8)
    bits[left], bits[right] = a, b
    return bits, (-1)**constant
