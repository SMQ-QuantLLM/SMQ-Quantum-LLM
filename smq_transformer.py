#!/usr/bin/env python3
"""SMQ Quantum Transformer: exact causal linear attention as a quantum computer.

A single ``Transformer`` state backend represents an n-qubit register as a
matrix-product state -- exactly a causal linear-attention layer with the softmax
removed. Qubits are tokens; the running key/value state is the MPS bond; gates
are local MPO contractions on neighbouring tokens; a bitstring amplitude is the
sequential attention read-out ``h <- h @ K[bit]``.

The module is self-contained: ``QuantumCircuit``, ``QuantumSimulator``,
``ExecutionResult`` and the single ``Transformer`` backend. There is no separate
MPS, Clifford, gate-token or learned-NQS class.

Supported Operations & APIs:
  * 1-Qubit Gates: I, X, Y, Z, H, S, SDG, T, TDG, SX, SXDG, RX, RY, RZ, P/U1, U2, U3
  * 2-Qubit Gates: CNOT (CX), CY, CZ, CH, SWAP, ISWAP, CP, CRX, CRY, CRZ, RXX, RYY, RZZ
  * 3-Qubit Gates: CCX (Toffoli), CSWAP (Fredkin), CCZ (exact algebraic decomposition)
  * Non-Unitary & Mid-Circuit Operations:
      - Projective mid-circuit ``measure(q, cbit)`` with true wavefunction collapse
      - Mid-circuit ``reset(q)`` to |0>
      - Classical feed-forward conditional gates ``.c_if(cbit, val)`` (e.g. teleportation)
      - ``barrier()``
  * Observables & State Analysis (O(n * chi^3)):
      - ``expectation_pauli_string`` / ``expectation_hamiltonian``
      - ``inner_product`` / ``fidelity``
      - ``entanglement_entropy`` / ``reduced_density_matrix_1q``
      - ``attention_state`` (running KV state), ``amplitudes`` (batched read-out)
      - OpenQASM 2.0 and static 3.0 import (``QuantumCircuit.from_qasm``) & export (``to_qasm``)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


# ---------------------------------------------------------------------------
# 1. Exact Unitary Gate Library in C^{2x2} and C^{4x4}
# ---------------------------------------------------------------------------

def cmath_exp(phi: float) -> complex:
    return complex(math.cos(phi), math.sin(phi))


def _c64(arr: Any, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(arr, dtype=torch.complex128, device=device)


def gate_1q(
    name: str,
    params: tuple[float, ...] | float = (),
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Return the exact 2x2 complex128 unitary matrix for any 1-qubit gate."""
    if isinstance(params, (int, float)):
        p = (float(params),)
    else:
        p = tuple(float(x) for x in params)
    theta = p[0] if len(p) >= 1 else 0.0
    phi = p[1] if len(p) >= 2 else 0.0
    lam = p[2] if len(p) >= 3 else 0.0

    op = name.strip().upper()
    inv_s2 = 1.0 / math.sqrt(2.0)
    if op in ("I", "ID"):
        return _c64([[1.0, 0.0], [0.0, 1.0]], device)
    if op == "H":
        return _c64([[inv_s2, inv_s2], [inv_s2, -inv_s2]], device)
    if op == "X":
        return _c64([[0.0, 1.0], [1.0, 0.0]], device)
    if op == "Y":
        return _c64([[0.0, -1.0j], [1.0j, 0.0]], device)
    if op == "Z":
        return _c64([[1.0, 0.0], [0.0, -1.0]], device)
    if op == "S":
        return _c64([[1.0, 0.0], [0.0, 1.0j]], device)
    if op == "SDG":
        return _c64([[1.0, 0.0], [0.0, -1.0j]], device)
    if op == "T":
        return _c64([[1.0, 0.0], [0.0, cmath_exp(math.pi / 4.0)]], device)
    if op == "TDG":
        return _c64([[1.0, 0.0], [0.0, cmath_exp(-math.pi / 4.0)]], device)
    if op == "SX":
        return _c64([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]], device)
    if op == "SXDG":
        return _c64([[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]], device)
    if op == "RX":
        c = math.cos(0.5 * theta)
        s = -1.0j * math.sin(0.5 * theta)
        return _c64([[c, s], [s, c]], device)
    if op == "RY":
        c = math.cos(0.5 * theta)
        s = math.sin(0.5 * theta)
        return _c64([[c, -s], [s, c]], device)
    if op == "RZ":
        return _c64([[cmath_exp(-0.5 * theta), 0.0], [0.0, cmath_exp(0.5 * theta)]], device)
    if op in ("P", "PHASE", "U1"):
        return _c64([[1.0, 0.0], [0.0, cmath_exp(theta)]], device)
    if op == "U2":
        # U2(phi, lam) = U3(pi/2, phi, lam)
        phi_u2, lam_u2 = theta, phi
        return _c64(
            [
                [inv_s2, -inv_s2 * cmath_exp(lam_u2)],
                [inv_s2 * cmath_exp(phi_u2), inv_s2 * cmath_exp(phi_u2 + lam_u2)],
            ],
            device,
        )
    if op in ("U", "U3"):
        c = math.cos(0.5 * theta)
        s = math.sin(0.5 * theta)
        return _c64(
            [
                [c, -cmath_exp(lam) * s],
                [cmath_exp(phi) * s, cmath_exp(phi + lam) * c],
            ],
            device,
        )
    raise ValueError(f"Unknown 1-qubit gate {name!r}")


def gate_2q(
    name: str,
    params: tuple[float, ...] | float = (),
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Return the exact (2, 2, 2, 2) complex128 unitary tensor U[i', j', i, j]."""
    if isinstance(params, (int, float)):
        theta = float(params)
    else:
        theta = float(params[0]) if len(params) >= 1 else 0.0
    op = name.strip().upper()

    if op in ("CNOT", "CX"):
        mat = _c64(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            device,
        )
    elif op == "CY":
        mat = _c64(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1j], [0, 0, 1j, 0]],
            device,
        )
    elif op == "CZ":
        mat = _c64(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]],
            device,
        )
    elif op == "CH":
        s = 1.0 / math.sqrt(2.0)
        mat = _c64(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, s, s], [0, 0, s, -s]],
            device,
        )
    elif op == "SWAP":
        mat = _c64(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            device,
        )
    elif op == "ISWAP":
        mat = _c64(
            [[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]],
            device,
        )
    elif op in ("CP", "CU1", "CRZ_PHASE"):
        mat = _c64(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, cmath_exp(theta)]],
            device,
        )
    elif op == "CRX":
        c = math.cos(0.5 * theta)
        s = -1.0j * math.sin(0.5 * theta)
        mat = _c64(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, c, s], [0, 0, s, c]],
            device,
        )
    elif op == "CRY":
        c = math.cos(0.5 * theta)
        s = math.sin(0.5 * theta)
        mat = _c64(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, c, -s], [0, 0, s, c]],
            device,
        )
    elif op == "CRZ":
        em = cmath_exp(-0.5 * theta)
        ep = cmath_exp(0.5 * theta)
        mat = _c64(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, em, 0], [0, 0, 0, ep]],
            device,
        )
    elif op == "RZZ":
        ep = cmath_exp(0.5 * theta)
        em = cmath_exp(-0.5 * theta)
        mat = _c64(
            [[em, 0, 0, 0], [0, ep, 0, 0], [0, 0, ep, 0], [0, 0, 0, em]],
            device,
        )
    elif op == "RXX":
        c = math.cos(0.5 * theta)
        s = -1.0j * math.sin(0.5 * theta)
        mat = _c64(
            [[c, 0, 0, s], [0, c, s, 0], [0, s, c, 0], [s, 0, 0, c]],
            device,
        )
    elif op == "RYY":
        c = math.cos(0.5 * theta)
        s = -1.0j * math.sin(0.5 * theta)
        mat = _c64(
            [[c, 0, 0, -s], [0, c, s, 0], [0, s, c, 0], [-s, 0, 0, c]],
            device,
        )
    else:
        raise ValueError(f"Unknown 2-qubit gate {name!r}")
    return mat.reshape(2, 2, 2, 2)


# ---------------------------------------------------------------------------
# 2. Circuit Instruction & Fluent QuantumCircuit Builder / OpenQASM API
# ---------------------------------------------------------------------------

@dataclass
class Instruction:
    kind: str  # "gate_1q", "gate_2q", "measure", "reset", "barrier"
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()
    cbit: int | None = None
    condition: tuple[int, int] | None = None  # (cbit_index, expected_val in {0, 1})

    def c_if(self, cbit: int, val: int) -> Instruction:
        """Attach a classical feed-forward condition `if (creg[cbit] == val)` to this instruction."""
        self.condition = (int(cbit), int(val))
        return self


class QuantumCircuit:
    """Fluent Quantum Circuit API with OpenQASM 2.0/3.0 & JSON serialization."""

    def __init__(self, n_qubits: int, n_cbits: int | None = None, name: str = "circuit") -> None:
        if n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        self.n_qubits = int(n_qubits)
        self.n_cbits = int(n_qubits if n_cbits is None else n_cbits)
        self.name = str(name)
        self.instructions: list[Instruction] = []
        self._group_start: int | None = None  # index where the latest logical operation begins
        self.gate_definitions: dict[str, Any] = {}  # lazily executed OpenQASM gate macros

    def _add(self, inst: Instruction) -> QuantumCircuit:
        for q in inst.qubits if isinstance(inst.qubits, int) else inst.qubits:
            if not (0 <= q < self.n_qubits):
                raise IndexError(f"Qubit {q} out of range [0, {self.n_qubits})")
        if inst.cbit is not None and not (0 <= inst.cbit < self.n_cbits):
            raise IndexError(f"Classical bit {inst.cbit} out of range [0, {self.n_cbits})")
        self._group_start = len(self.instructions)
        self.instructions.append(inst)
        return self

    def c_if(self, cbit: int, val: int) -> QuantumCircuit:
        """Apply `creg[cbit] == val` to the most recent operation (all gates of a decomposed ccx/ccz/cswap)."""
        if self._group_start is None:
            raise RuntimeError("No preceding instruction to attach c_if condition to")
        if not (0 <= cbit < self.n_cbits):
            raise IndexError(f"Classical bit {cbit} out of range [0, {self.n_cbits})")
        for ins in self.instructions[self._group_start:]:
            ins.c_if(cbit, val)
        return self

    def p_if(self, theta: float, q: int, cbit: int) -> QuantumCircuit:
        """Apply P(theta) to qubit *q* conditioned on classical bit *cbit* == 1."""
        return self.p(theta, q).c_if(cbit, 1)

    # --- 1-Qubit Fluent Gate Methods ---
    def id(self, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "I", (q,)))

    def h(self, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "H", (q,)))

    def x(self, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "X", (q,)))

    def y(self, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "Y", (q,)))

    def z(self, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "Z", (q,)))

    def s(self, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "S", (q,)))

    def sdg(self, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "SDG", (q,)))

    def t(self, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "T", (q,)))

    def tdg(self, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "TDG", (q,)))

    def sx(self, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "SX", (q,)))

    def sxdg(self, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "SXDG", (q,)))

    def rx(self, theta: float, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "RX", (q,), (float(theta),)))

    def ry(self, theta: float, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "RY", (q,), (float(theta),)))

    def rz(self, theta: float, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "RZ", (q,), (float(theta),)))

    def p(self, phi: float, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "P", (q,), (float(phi),)))

    def u2(self, phi: float, lam: float, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "U2", (q,), (float(phi), float(lam))))

    def u3(self, theta: float, phi: float, lam: float, q: int) -> QuantumCircuit:
        return self._add(Instruction("gate_1q", "U3", (q,), (float(theta), float(phi), float(lam))))

    # --- 2-Qubit Fluent Gate Methods ---
    def cx(self, ctrl: int, targ: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "CNOT", (ctrl, targ)))

    def cnot(self, ctrl: int, targ: int) -> QuantumCircuit:
        return self.cx(ctrl, targ)

    def cy(self, ctrl: int, targ: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "CY", (ctrl, targ)))

    def cz(self, ctrl: int, targ: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "CZ", (ctrl, targ)))

    def ch(self, ctrl: int, targ: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "CH", (ctrl, targ)))

    def swap(self, q1: int, q2: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "SWAP", (q1, q2)))

    def iswap(self, q1: int, q2: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "ISWAP", (q1, q2)))

    def cp(self, theta: float, ctrl: int, targ: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "CP", (ctrl, targ), (float(theta),)))

    def crx(self, theta: float, ctrl: int, targ: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "CRX", (ctrl, targ), (float(theta),)))

    def cry(self, theta: float, ctrl: int, targ: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "CRY", (ctrl, targ), (float(theta),)))

    def crz(self, theta: float, ctrl: int, targ: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "CRZ", (ctrl, targ), (float(theta),)))

    def rxx(self, theta: float, q1: int, q2: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "RXX", (q1, q2), (float(theta),)))

    def ryy(self, theta: float, q1: int, q2: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "RYY", (q1, q2), (float(theta),)))

    def rzz(self, theta: float, q1: int, q2: int) -> QuantumCircuit:
        return self._add(Instruction("gate_2q", "RZZ", (q1, q2), (float(theta),)))

    # --- 3-Qubit Exact Algebraic Gate Decompositions ---
    def ccx(self, c1: int, c2: int, targ: int) -> QuantumCircuit:
        """Exact 6-CNOT Barenco-Sleator-Weinfurter decomposition of Toffoli (CCX)."""
        if len({c1, c2, targ}) != 3:
            raise ValueError("CCX requires 3 distinct qubits")
        start = len(self.instructions)
        self.h(targ)
        self.cx(c2, targ).tdg(targ)
        self.cx(c1, targ).t(targ)
        self.cx(c2, targ).tdg(targ)
        self.cx(c1, targ).t(c2).t(targ).h(targ)
        self.cx(c1, c2).t(c1).tdg(c2).cx(c1, c2)
        self._group_start = start
        return self

    def toffoli(self, c1: int, c2: int, targ: int) -> QuantumCircuit:
        return self.ccx(c1, c2, targ)

    def ccz(self, c1: int, c2: int, targ: int) -> QuantumCircuit:
        """Controlled-Controlled-Z gate."""
        start = len(self.instructions)
        self.h(targ).ccx(c1, c2, targ).h(targ)
        self._group_start = start
        return self

    def cswap(self, ctrl: int, q1: int, q2: int) -> QuantumCircuit:
        """Fredkin (Controlled-SWAP) gate decomposed into CX + Toffoli + CX."""
        start = len(self.instructions)
        self.cx(q2, q1).ccx(ctrl, q1, q2).cx(q2, q1)
        self._group_start = start
        return self

    def cmodmul(self, control: int, work: Sequence[int], c: int, N: int) -> QuantumCircuit:
        """Controlled modular multiplication: ``|control>\\|work> \\rightarrow |control>\\|c * int(work) mod N>``.

        *control* is a single qubit; *work* is the big-endian register of qubits
        holding the multiplicand (e.g. ``tuple(range(n_count, n_count + n))``).
        *c* is the multiplier (reduced mod *N* internally) and *N* the modulus.

        This is a native, non-elementary gate for the MPS backend: it is stored
        as a single ``gate_cmodmul`` instruction and applied by
        :meth:`Transformer.apply_cmodmul`, which expands it into ``O(n^3)``
        one- and two-qubit gates (Beauregard's Fourier-basis modular multiplier)
        using ``n + 3`` scratch qubits that exist only inside the call.  *c* must
        satisfy ``gcd(c, N) == 1``, ``N <= 2**len(work)``, and the work register
        must be supported on ``x < N``.
        """
        if not (0 <= control < self.n_qubits):
            raise IndexError(f"Control qubit {control} out of range [0, {self.n_qubits})")
        if N < 2:
            raise ValueError("Modulus N must be >= 2")
        work_tuple = tuple(int(q) for q in work)
        for q in work_tuple:
            if not (0 <= q < self.n_qubits):
                raise IndexError(f"Work qubit {q} out of range [0, {self.n_qubits})")
        if control in work_tuple:
            raise ValueError("Control qubit must not overlap the work register")
        return self._add(Instruction("gate_cmodmul", "CMODMUL", (control,),
                                     (int(c), int(N), work_tuple), None, None))

    # --- Measurement, Reset, and Barrier Commands ---
    def measure(self, q: int, cbit: int | None = None) -> QuantumCircuit:
        """Projectively measure qubit *q* into classical register bit *cbit* (defaults to *q*);
        wraps *cbit* modulo ``n_cbits`` so measurement works even when fewer classical
        bits than qubits were declared (extra bits reuse c[0], matching common circuit text)."""
        cb = q if cbit is None else cbit
        n = max(1, self.n_cbits)
        cb %= n
        return self._add(Instruction("measure", "MEASURE", (q,), cbit=cb))

    def measure_all(self) -> QuantumCircuit:
        """Projectively measure qubits i in [0, min(n_qubits, n_cbits)) into classical bits i."""
        for q in range(min(self.n_qubits, self.n_cbits)):
            self.measure(q, q)
        return self

    def reset(self, q: int) -> QuantumCircuit:
        """Deterministically reset qubit *q* to |0> mid-circuit."""
        return self._add(Instruction("reset", "RESET", (q,)))

    def barrier(self, *qubits: int) -> QuantumCircuit:
        qs = qubits if qubits else tuple(range(self.n_qubits))
        return self._add(Instruction("barrier", "BARRIER", qs))

    # --- OpenQASM 2.0 Import / Export & Dict Serialization ---
    def to_qasm(self) -> str:
        lines = [
            "OPENQASM 2.0;",
            'include "qelib1.inc";',
            f"qreg q[{self.n_qubits}];",
            f"creg c[{self.n_cbits}];",
        ]
        for ins in self.instructions:
            prefix = f"if(c[{ins.condition[0]}]=={ins.condition[1]}) " if ins.condition else ""
            if ins.kind == "measure":
                lines.append(f"{prefix}measure q[{ins.qubits[0]}] -> c[{ins.cbit}];")
            elif ins.kind == "reset":
                lines.append(f"{prefix}reset q[{ins.qubits[0]}];")
            elif ins.kind == "barrier":
                qlist = ",".join(f"q[{q}]" for q in ins.qubits)
                lines.append(f"barrier {qlist};")
            elif ins.kind == "gate_cmodmul":
                raise NotImplementedError("CMODMUL has no OpenQASM 2.0 representation")
            else:
                gname = ins.name.lower()
                if gname == "cnot":
                    gname = "cx"
                p_str = f"({','.join(f'{p:.12g}' for p in ins.params)})" if ins.params else ""
                q_str = ",".join(f"q[{q}]" for q in ins.qubits)
                lines.append(f"{prefix}{gname}{p_str} {q_str};")
        return "\n".join(lines) + "\n"

    @classmethod
    def from_qasm(cls, qasm_src: str) -> QuantumCircuit:
        """Import OpenQASM 2.0 and static 3.0, including nested user-defined gate macros.

        Gate macros are stored as compact templates and expanded lazily during
        simulation. This avoids allocating millions of Python Instruction
        objects for arithmetic circuits built from repeated gate definitions.
        Multiple qreg/creg declarations are flattened with stable offsets.
        """
        if re.search(r"\bOPENQASM\s+3\b", qasm_src):
            # Reuse the engine compiler, including for direct script launches.
            if __package__:
                from . import qasm
            else:
                from importlib import import_module
                from _smq_bootstrap import local_package
                qasm = import_module(local_package(__file__) + ".qasm")
            if qasm._is_qasm3(qasm_src):
                parsed, n = qasm.circuit_from_qasm(qasm_src)
                circuit = cls(n, parsed.qasm_n_cbits or n)
                circuit.instructions = parsed.instructions
                for wire, bit in parsed.qasm_measurements:
                    circuit.measure(wire, bit)
                return circuit

        source = re.sub(r"//[^\n]*", "", qasm_src)
        gate_defs: dict[str, tuple[tuple[str, ...], tuple[tuple[str, tuple[float, ...], tuple[str, ...]], ...]]] = {}

        # Extract gate definitions with balanced-brace scanning.
        gate_header = re.compile(r"(?m)^\s*gate\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^{}]+)\{")
        kept: list[str] = []
        cursor = 0
        while True:
            match = gate_header.search(source, cursor)
            if match is None:
                kept.append(source[cursor:])
                break
            kept.append(source[cursor:match.start()])
            gate_name = match.group(1).lower()
            formals = tuple(x.strip() for x in match.group(2).strip().rstrip(",").split(",") if x.strip())
            body_start = match.end()
            depth = 1
            i = body_start
            while i < len(source) and depth:
                if source[i] == "{":
                    depth += 1
                elif source[i] == "}":
                    depth -= 1
                i += 1
            if depth:
                raise SyntaxError(f"Unclosed OpenQASM gate definition {gate_name!r}")

            body_text = source[body_start:i - 1]
            body_ops = []
            for statement in body_text.split(";"):
                statement = statement.strip()
                if not statement:
                    continue
                gm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?\s+(.+)$", statement, re.S)
                if gm is None:
                    raise SyntaxError(f"Cannot parse statement in gate {gate_name}: {statement!r}")
                op_name = gm.group(1).lower()
                p_raw = gm.group(2)
                operands = tuple(x.strip() for x in gm.group(3).split(",") if x.strip())
                op_params = tuple(
                    float(eval(x, {"pi": math.pi, "__builtins__": {}}))
                    for x in p_raw.split(",") if x.strip()
                ) if p_raw else ()
                body_ops.append((op_name, op_params, operands))
            if gate_name in gate_defs:
                raise SyntaxError(f"Duplicate OpenQASM gate definition {gate_name!r}")
            gate_defs[gate_name] = (formals, tuple(body_ops))
            cursor = i

        source = "".join(kept)
        statements = [s.strip() for s in source.split(";") if s.strip()]

        # Flatten declared quantum and classical registers.
        q_offsets: dict[str, int] = {}
        c_offsets: dict[str, int] = {}
        n_q = 0
        n_c = 0
        for statement in statements:
            mq = re.fullmatch(r"qreg\s+([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]", statement)
            if mq:
                reg_name, width = mq.group(1), int(mq.group(2))
                if reg_name in q_offsets:
                    raise SyntaxError(f"Duplicate qreg declaration {reg_name!r}")
                q_offsets[reg_name] = n_q
                n_q += width
                continue
            mc = re.fullmatch(r"creg\s+([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]", statement)
            if mc:
                reg_name, width = mc.group(1), int(mc.group(2))
                if reg_name in c_offsets:
                    raise SyntaxError(f"Duplicate creg declaration {reg_name!r}")
                c_offsets[reg_name] = n_c
                n_c += width

        if n_q < 1:
            raise SyntaxError("OpenQASM source contains no qreg declaration")
        qc = cls(n_q, n_c, name="qasm_import")
        qc.gate_definitions = gate_defs

        def parse_params(raw: str | None) -> tuple[float, ...]:
            if not raw:
                return ()
            return tuple(
                float(eval(x, {"pi": math.pi, "__builtins__": {}}))
                for x in raw.split(",") if x.strip()
            )

        def resolve_qubit(token: str, env: dict[str, int] | None = None) -> int:
            token = token.strip()
            if env is not None and token in env:
                return env[token]
            m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]", token)
            if m is None or m.group(1) not in q_offsets:
                raise SyntaxError(f"Unknown qubit operand {token!r}")
            idx = int(m.group(2))
            # Register widths are checked by QuantumCircuit._add after flattening.
            return q_offsets[m.group(1)] + idx

        def resolve_cbit(reg_name: str, index: int) -> int:
            if reg_name not in c_offsets:
                raise SyntaxError(f"Unknown classical register {reg_name!r}")
            return c_offsets[reg_name] + index

        for statement in statements:
            if statement.startswith(("OPENQASM", "include", "qreg", "creg")):
                continue

            condition: tuple[int, int] | None = None
            cond_match = re.match(
                r"^if\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]\s*==\s*(\d+)\s*\)\s*(.+)$",
                statement, re.S,
            )
            if cond_match:
                creg_name, cidx, expected, statement = cond_match.groups()
                condition = (resolve_cbit(creg_name, int(cidx)), int(expected))
                statement = statement.strip()

            measure_match = re.fullmatch(
                r"measure\s+([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]\s*->\s*([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]",
                statement,
            )
            if measure_match:
                qreg, qidx, creg, cidx = measure_match.groups()
                q = resolve_qubit(f"{qreg}[{qidx}]")
                cb = resolve_cbit(creg, int(cidx))
                qc.measure(q, cb)
                if condition:
                    qc.c_if(*condition)
                continue

            reset_match = re.fullmatch(r"reset\s+([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]", statement)
            if reset_match:
                q = resolve_qubit(f"{reset_match.group(1)}[{reset_match.group(2)}]")
                qc.reset(q)
                if condition:
                    qc.c_if(*condition)
                continue

            if statement.startswith("barrier"):
                operands = [x.strip() for x in statement[len("barrier"):].strip().split(",") if x.strip()]
                qs = [resolve_qubit(x) for x in operands] if operands else list(range(n_q))
                qc.barrier(*qs)
                continue

            gm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?\s+(.+)$", statement, re.S)
            if gm is None:
                raise SyntaxError(f"Cannot parse QASM statement: {statement!r}")
            gate_name = gm.group(1).lower()
            params = parse_params(gm.group(2))
            operands = [x.strip() for x in gm.group(3).split(",") if x.strip()]
            qubits = tuple(resolve_qubit(x) for x in operands)

            if gate_name in gate_defs:
                formals, _body = gate_defs[gate_name]
                if params:
                    raise SyntaxError(f"Parameterized invocation of custom gate {gate_name!r} is unsupported")
                if len(qubits) != len(formals):
                    raise SyntaxError(
                        f"Gate {gate_name!r} expects {len(formals)} qubits, got {len(qubits)}"
                    )
                qc._add(Instruction("gate_macro", gate_name, qubits, condition=condition))
            elif gate_name in ("ccx", "cswap", "ccz"):
                getattr(qc, gate_name)(*qubits)
                if condition:
                    qc.c_if(*condition)
            elif len(qubits) == 1:
                qc._add(Instruction("gate_1q", gate_name.upper(), qubits, params, condition=condition))
            elif len(qubits) == 2:
                qc._add(Instruction("gate_2q", gate_name.upper(), qubits, params, condition=condition))
            else:
                raise ValueError(f"Unsupported gate {gate_name} on {len(qubits)} qubits")
        return qc


class Transformer:
    """Exact causal linear-attention Transformer over qubit tokens.

    Each qubit is a token. With the softmax removed, a causal linear-attention
    layer is a matrix-product state: the running key/value state of width
    ``d_model`` is the MPS bond ``chi``, and a bitstring amplitude is the
    sequential read-out ``h <- h @ K[bit]``. Gates are local MPO contractions on
    neighbouring tokens. The tensor train is split with an exact SVD (default
    cutoff 1e-12, no rank cap), so dynamics are numerically identical to the
    exact statevector while scaling as O(n chi^3).

    This is the only state backend: there is no separate MPS, Clifford, gate-token
    or learned-NQS class. ``d_model`` grows with the entanglement the circuit
    actually creates; ``attention_state`` exposes the running KV state and
    ``amplitudes`` is the batched attention read-out.
    """

    def __init__(
        self,
        n_qubits: int,
        n_cbits: int | None = None,
        max_bond_dim: int = 10_000,
        svd_cutoff: float = 1.0e-12,
        device: str | torch.device = "cpu",
    ) -> None:
        if n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        self.n_qubits = int(n_qubits)
        self.n_cbits = int(n_qubits if n_cbits is None else n_cbits)
        self.max_bond_dim = max(1, int(max_bond_dim))
        self.svd_cutoff = float(svd_cutoff)
        self.device = torch.device(device)
        self.tensors: list[torch.Tensor] = []
        self.creg: list[int] = [0] * self.n_cbits
        self.bond_entropies: list[float] = [0.0] * max(self.n_qubits - 1, 0)
        self.truncation_error_accum: float = 0.0
        self.gate_count_1q: int = 0
        self.gate_count_2q: int = 0
        self.measurement_count: int = 0
        self.reset()

    def reset(self) -> None:
        """Reset all qubits to |00...0> and classical register bits to 0."""
        self.tensors = []
        for _ in range(self.n_qubits):
            t = torch.zeros((1, 2, 1), dtype=torch.complex128, device=self.device)
            t[0, 0, 0] = 1.0 + 0.0j
            self.tensors.append(t)
        self.creg = [0] * self.n_cbits
        self.bond_entropies = [0.0] * max(self.n_qubits - 1, 0)
        self.truncation_error_accum = 0.0
        self.gate_count_1q = 0
        self.gate_count_2q = 0
        self.measurement_count = 0

    def clone(self) -> Transformer:
        out = Transformer(
            n_qubits=self.n_qubits,
            n_cbits=self.n_cbits,
            max_bond_dim=self.max_bond_dim,
            svd_cutoff=self.svd_cutoff,
            device=self.device,
        )
        out.tensors = [t.clone() for t in self.tensors]
        out.creg = list(self.creg)
        out.bond_entropies = list(self.bond_entropies)
        out.truncation_error_accum = self.truncation_error_accum
        out.gate_count_1q = self.gate_count_1q
        out.gate_count_2q = self.gate_count_2q
        out.measurement_count = self.measurement_count
        return out

    @property
    def bond_dims(self) -> list[int]:
        return [int(t.shape[2]) for t in self.tensors[:-1]]

    @property
    def max_current_bond(self) -> int:
        return max(self.bond_dims, default=1)

    @property
    def memory_bytes(self) -> int:
        return sum(int(t.numel() * t.element_size()) for t in self.tensors)

    @torch.no_grad()
    def apply_1q(self, gate_name: str, q: int, params: tuple[float, ...] | float = ()) -> None:
        if not (0 <= q < self.n_qubits):
            raise IndexError(f"Qubit index {q} out of range [0, {self.n_qubits})")
        U = gate_1q(gate_name, params, self.device)
        self.tensors[q] = torch.einsum("ij,ajb->aib", U, self.tensors[q]).contiguous()
        self.gate_count_1q += 1

    @torch.no_grad()
    def _apply_adjacent_2q(self, U4: torch.Tensor, q: int) -> None:
        A_left = self.tensors[q]
        A_right = self.tensors[q + 1]
        chi_l = int(A_left.shape[0])
        chi_r = int(A_right.shape[2])

        theta = torch.einsum("aim,mjb->aijb", A_left, A_right)
        theta = torch.einsum("pqij,aijb->apqb", U4, theta).reshape(chi_l * 2, 2 * chi_r)

        U_svd, S_svd, Vh_svd = torch.linalg.svd(theta, full_matrices=False)

        keep_mask = S_svd > self.svd_cutoff
        k_keep = max(1, min(int(keep_mask.sum().item()), self.max_bond_dim))
        disc_sq = float(S_svd[k_keep:].pow(2).sum().item()) if k_keep < S_svd.numel() else 0.0
        self.truncation_error_accum += disc_sq

        U_k = U_svd[:, :k_keep]
        S_k = S_svd[:k_keep]
        Vh_k = Vh_svd[:k_keep, :]

        probs = S_k.pow(2)
        probs = probs / probs.sum().clamp_min(1.0e-30)
        self.bond_entropies[q] = float(-(probs * probs.log()).sum().item())

        sqrt_S = S_k.sqrt().to(torch.complex128)
        self.tensors[q] = (U_k * sqrt_S[None, :]).reshape(chi_l, 2, k_keep).contiguous()
        self.tensors[q + 1] = (sqrt_S[:, None] * Vh_k).reshape(k_keep, 2, chi_r).contiguous()

    @torch.no_grad()
    def apply_2q(self, gate_name: str, q_ctrl: int, q_targ: int, params: tuple[float, ...] | float = ()) -> None:
        # Same-qubit controlled gate: fold the 2-qubit operation into a sequence of 1-qubit gates.
        if q_ctrl == q_targ:
            q = q_ctrl
            if not (0 <= q < self.n_qubits):
                raise IndexError(f"Qubit {q} out of range [0, {self.n_qubits})")
            for gname, gparams in self._same_qubit_gate_sequence(gate_name, params):
                self.apply_1q(gname, q, gparams)
            self.gate_count_2q += 1
            return

        if not (0 <= q_ctrl < self.n_qubits and 0 <= q_targ < self.n_qubits):
            raise IndexError(f"Qubits ({q_ctrl}, {q_targ}) out of range [0, {self.n_qubits})")

        U4 = gate_2q(gate_name, params, self.device)
        U_swap = gate_2q("SWAP", (), self.device)

        if q_ctrl < q_targ:
            for pos in range(q_ctrl, q_targ - 1):
                self._apply_adjacent_2q(U_swap, pos)
            self._apply_adjacent_2q(U4, q_targ - 1)
            for pos in range(q_targ - 2, q_ctrl - 1, -1):
                self._apply_adjacent_2q(U_swap, pos)
        else:
            for pos in range(q_targ, q_ctrl - 1):
                self._apply_adjacent_2q(U_swap, pos)
            U4_rev = U4.permute(1, 0, 3, 2).contiguous()
            self._apply_adjacent_2q(U4_rev, q_ctrl - 1)
            for pos in range(q_ctrl - 2, q_targ - 1, -1):
                self._apply_adjacent_2q(U_swap, pos)

        self.gate_count_2q += 1

    def _same_qubit_gate_sequence(
        self,
        gate_name: str,
        params: tuple[float, ...] | float = (),
    ) -> list[tuple[str, tuple[float, ...]]]:
        """Return 1-qubit gate sequence for a controlled gate where control == target.

        When the control and target qubits are the same, the controlled gate is
        interpreted as the target operation applied directly to that qubit.  This
        helper produces the equivalent sequence of primitive 1-qubit gates so that
        :meth:`apply_1q` can be invoked instead of the adjacent-2q machinery.

        Decompositions:
          CNOT/CX   -> X
          CCX        -> H, X, H          (Toffoli via Hadamard-conjugated X = Z = CZ)
          CZ         -> Z
          CH         -> H                  (H|1> = -|1>, equivalent to Z on the target)
          CY         -> Z, X              (Y = X * Z; Z applied first in MPS order)
          CP(theta)  -> P(theta)
          CRX(theta) -> RX(theta)
          CRY(theta) -> RY(theta)
          CRZ(theta) -> RZ(theta)
          SWAP/ISWAP -> []                 (identity on a single qubit)
          RXX/RYY/RZZ -> []                (global phase only, no effect on state)
        """
        op = gate_name.strip().upper()
        p = tuple(float(x) for x in params) if params else ()

        if op in ("SWAP", "ISWAP"):
            return []
        if op in ("RXX", "RYY", "RZZ"):
            return []
        if op in ("CNOT", "CX"):
            return [("X", ())]
        if op == "CCX":
            return [("H",()), ("X",()), ("H",())]
        if op == "CZ":
            return [("Z", ())]
        if op == "CH":
            return [("H", ())]
        if op == "CY":
            return [("Z",()), ("X",())]
        if op in ("CP", "CU1", "CRZ_PHASE"):
            theta = p[0] if len(p) >= 1 else 0.0
            return [("P", (theta,))]
        if op == "CRX":
            theta = p[0] if len(p) >= 1 else 0.0
            return [("RX", (theta,))]
        if op == "CRY":
            theta = p[0] if len(p) >= 1 else 0.0
            return [("RY", (theta,))]
        if op == "CRZ":
            theta = p[0] if len(p) >= 1 else 0.0
            return [("RZ", (theta,))]
        raise ValueError(f"No decomposition for same-qubit controlled gate {gate_name}")

    def _cnot(self, control: int, target: int) -> None:
        """Apply a controlled-X gate, dispatching through the adjacent-2q machinery."""
        self.apply_2q("CNOT", control, target)

    def _ccx(self, c1: int, c2: int, target: int) -> None:
        """Apply a controlled-controlled-X (Toffoli) gate via the exact decomposition.

        The backend only exposes 1- and 2-qubit primitives, so the Toffoli is
        expanded with the standard six-gate Barenco-Sleator-Weinfurter network.
        """
        self.apply_1q("H", target)
        self.apply_2q("CNOT", c2, target)
        self.apply_1q("TDG", target)
        self.apply_2q("CNOT", c1, target)
        self.apply_1q("T", target)
        self.apply_2q("CNOT", c2, target)
        self.apply_1q("TDG", target)
        self.apply_2q("CNOT", c1, target)
        self.apply_1q("T", c2)
        self.apply_1q("T", target)
        self.apply_1q("H", target)
        self.apply_2q("CNOT", c1, c2)
        self.apply_1q("T", c1)
        self.apply_1q("TDG", c2)
        self.apply_2q("CNOT", c1, c2)

    @torch.no_grad()
    def _swap_adjacent(self, pos: int) -> None:
        self._apply_adjacent_2q(gate_2q("SWAP", (), self.device), pos)

    @torch.no_grad()
    def _insert_zero_sites(self, at: int, count: int) -> None:
        """Insert *count* fresh ``|0>`` qubits so they occupy sites ``at .. at+count-1``.

        A |0> site is the tensor ``A[:, 0, :] = identity`` on the bond it is inserted
        into, so the state is unchanged.
        """
        for _ in range(count):
            chi = 1 if at == 0 else int(self.tensors[at - 1].shape[2])
            A = torch.zeros((chi, 2, chi), dtype=torch.complex128, device=self.device)
            A[:, 0, :] = torch.eye(chi, dtype=torch.complex128, device=self.device)
            self.tensors.insert(at, A)
            self.bond_entropies.insert(at, 0.0)
        self.n_qubits += count

    @torch.no_grad()
    def _remove_zero_sites(self, at: int, count: int, tol: float = 1.0e-8) -> None:
        """Remove sites ``at .. at+count-1``, which must be (numerically) in ``|0>`` and unentangled."""
        for step in range(count):
            k = at + count - 1 - step  # remove from the right
            A = self.tensors[k]
            leak = float(A[:, 1, :].abs().max().item()) if A.shape[1] > 1 else 0.0
            scale = max(float(A.abs().max().item()), 1.0e-30)
            if leak > tol * scale:
                raise RuntimeError(
                    f"cmodmul ancilla was not returned to |0> (residual {leak:.3e}); "
                    "the work register probably has amplitude on x >= N"
                )
            M = A[:, 0, :]
            left = self.tensors[k - 1]
            self.tensors[k - 1] = torch.einsum("aim,mb->aib", left, M).contiguous()
            del self.tensors[k]
            del self.bond_entropies[k - 1]
        self.n_qubits -= count

    @torch.no_grad()
    def _run_ops(self, ops: list[tuple], inverse: bool = False) -> None:
        """Execute a list of ``(name, ..., sites)`` primitives; ``inverse`` runs the adjoint circuit."""
        seq = reversed(ops) if inverse else ops
        sgn = -1.0 if inverse else 1.0
        for op in seq:
            kind = op[0]
            if kind == "H":
                self.apply_1q("H", op[1])
            elif kind == "X":
                self.apply_1q("X", op[1])
            elif kind == "P":
                self.apply_1q("P", op[2], (sgn * op[1],))
            elif kind == "CNOT":
                self.apply_2q("CNOT", op[1], op[2])
            elif kind == "CP":
                self.apply_2q("CP", op[2], op[3], (sgn * op[1],))
            elif kind == "CCX":
                self._ccx(op[1], op[2], op[3])
            else:  # pragma: no cover
                raise ValueError(f"unknown primitive {kind}")

    @staticmethod
    def _cmult_ops(ctrl: int, xq: list[int], g: int, f: int, B: list[int], a: int, N: int) -> list[tuple]:
        """Beauregard's ``|ctrl>|x>|b> -> |ctrl>|x>|(b + a*x) mod N>`` (``b < N``), as primitives.

        *xq[i]* is the weight-``2^i`` bit of x, *B[j]* the weight-``2^j`` bit of the
        ``n+1``-qubit accumulator, *g* an AND-ancilla and *f* the overflow-flag ancilla.
        The accumulator stays in the Fourier basis (Draper adders: only phase
        gates) except around the two flag read-outs of each modular addition.
        """
        nB = len(B)
        msb = B[nB - 1]
        two_pi = 2.0 * math.pi

        def qft() -> list[tuple]:
            o: list[tuple] = []
            for j in range(nB - 1, -1, -1):
                o.append(("H", B[j]))
                for k in range(j):
                    o.append(("CP", math.pi / (1 << (j - k)), B[k], B[j]))
            return o

        def iqft() -> list[tuple]:
            o: list[tuple] = []
            for op in reversed(qft()):
                o.append(op if op[0] == "H" else ("CP", -op[1], op[2], op[3]))
            return o

        def add(const: int, control: int | None) -> list[tuple]:
            o: list[tuple] = []
            for j in range(nB):
                ang = two_pi * (const % (1 << (j + 1))) / (1 << (j + 1))
                o.append(("P", ang, B[j]) if control is None else ("CP", ang, control, B[j]))
            return o

        def neg(ops: list[tuple]) -> list[tuple]:
            return [(op[0], -op[1]) + op[2:] if op[0] in ("P", "CP") else op for op in ops]

        def modadd(aa: int) -> list[tuple]:
            o = add(aa, g) + neg(add(N, None))
            o += iqft() + [("CNOT", msb, f)] + qft()
            o += add(N, f)
            o += neg(add(aa, g))
            o += iqft() + [("X", msb), ("CNOT", msb, f), ("X", msb)] + qft()
            o += add(aa, g)
            return o

        ops = qft()
        for i, xi in enumerate(xq):
            aa = (a << i) % N
            if aa == 0:
                continue
            ops += [("CCX", ctrl, xi, g)] + modadd(aa) + [("CCX", ctrl, xi, g)]
        ops += iqft()
        return ops

    @torch.no_grad()
    def _apply_cmodmul_sparse_mps(
        self,
        control: int,
        work: list[int],
        c: int,
        N: int,
    ) -> None:
        """Sparse/MPS-native controlled modular multiplication for n > 20 (zero 2**n allocation).

        Extracts the active computational basis terms (up to ``max_bond_dim`` dominant
        Schmidt/orbit components) on the ``control=1`` branch, maps each basis integer
        ``x -> (c * x) mod N`` in arbitrary-precision Python ints, and reconstructs the
        updated MPS via exact canonical SVD compression without ever forming a ``2**n`` tensor.
        """
        n = len(work)
        max_terms = max(64, self.max_bond_dim * 4)

        # Quick fast-path when the work register is a single computational basis state (chi=1)
        # and the control qubit is unentangled with it (e.g. first round or collapsed trajectory).
        work_is_product = all(
            self.tensors[q].shape[0] == 1 and self.tensors[q].shape[2] == 1
            for q in work
        )
        ctrl_is_product = (
            self.tensors[control].shape[0] == 1 and self.tensors[control].shape[2] == 1
        )
        if work_is_product and ctrl_is_product:
            bits = []
            amp = 1.0 + 0.0j
            pure_basis = True
            for q in work:
                t = self.tensors[q][0, :, 0]
                a0, a1 = complex(t[0].item()), complex(t[1].item())
                if abs(a0) > 1e-14 and abs(a1) > 1e-14:
                    pure_basis = False
                    break
                if abs(a1) >= abs(a0):
                    bits.append(1)
                    amp *= a1
                else:
                    bits.append(0)
                    amp *= a0
            if pure_basis:
                x_val = 0
                for b in bits:
                    x_val = (x_val << 1) | b
                y_val = (c * x_val) % N if x_val < N else x_val
                if y_val == x_val:
                    return
                y_bits = [(y_val >> (n - 1 - i)) & 1 for i in range(n)]
                # Apply controlled-X on every bit where x_val and y_val differ
                for idx, q in enumerate(work):
                    if bits[idx] != y_bits[idx]:
                        self.apply_2q("CNOT", control, q)
                        self.gate_count_2q -= 1
                return

        # General sparse MPS branch update:
        # 1. Route [control, *work] onto consecutive sites start .. start + n.
        n_qubits = self.n_qubits
        swaps: list[int] = []
        if work == list(range(work[0], work[0] + n)) and control < work[0]:
            p = control
            target = work[0] - 1
            while p < target:
                self._swap_adjacent(p)
                swaps.append(p)
                p += 1
            start = target
        else:
            qubits = [control] + work
            site_of = list(range(n_qubits))
            qubit_at = list(range(n_qubits))
            start = min(qubits)
            for i, q in enumerate(qubits):
                target = start + i
                p = site_of[q]
                while p > target:
                    self._swap_adjacent(p - 1)
                    swaps.append(p - 1)
                    other = qubit_at[p - 1]
                    qubit_at[p - 1], qubit_at[p] = q, other
                    site_of[q], site_of[other] = p - 1, p
                    p -= 1

        # 2. Beam-search dominant basis strings on the work block [start+1 .. start+n].
        # Each beam entry: (score, x_int, mat_c0, mat_c1) where mat_c* has shape (chi_l, chi_r).
        chi_l = int(self.tensors[start].shape[0])
        chi_r = int(self.tensors[start + n].shape[2])
        ctrl_t = self.tensors[start]  # (chi_l, 2, chi_1)
        beam: list[tuple[float, int, torch.Tensor, torch.Tensor]] = [
            (
                float(ctrl_t[:, 0, :].abs().max().item() + ctrl_t[:, 1, :].abs().max().item()),
                0,
                ctrl_t[:, 0, :],
                ctrl_t[:, 1, :],
            )
        ]

        for offset in range(1, n + 1):
            site_t = self.tensors[start + offset]  # (chi_prev, 2, chi_next)
            M0 = site_t[:, 0, :]
            M1 = site_t[:, 1, :]
            next_beam: list[tuple[float, int, torch.Tensor, torch.Tensor]] = []
            for _, x_pref, B0, B1 in beam:
                for bit, M_bit in ((0, M0), (1, M1)):
                    N0 = B0 @ M_bit
                    N1 = B1 @ M_bit
                    sc = float(N0.norm().item() + N1.norm().item())
                    if sc > 1e-15:
                        next_beam.append((sc, (x_pref << 1) | bit, N0, N1))
            if len(next_beam) > max_terms:
                next_beam.sort(key=lambda item: item[0], reverse=True)
                next_beam = next_beam[:max_terms]
            beam = next_beam

        # 3. Map x -> (c * x) mod N on control=1 branch and assemble sparse MPS via sequential SVD.
        # Build list of (ctrl_bit, y_int, boundary_matrix) terms.
        terms: list[tuple[int, int, torch.Tensor]] = []
        for _, x_val, B0, B1 in beam:
            if float(B0.norm().item()) > 1e-15:
                terms.append((0, x_val, B0))
            if float(B1.norm().item()) > 1e-15:
                y_val = (c * x_val) % N if x_val < N else x_val
                terms.append((1, y_val, B1))

        if not terms:
            for pos in reversed(swaps):
                self._swap_adjacent(pos)
            return

        # Represent the sparse sum of K terms as a rank-K MPS across sites [start .. start+n],
        # then compress right-to-left with SVD down to max_bond_dim.
        K = len(terms)
        local_tensors: list[torch.Tensor] = []

        # Site 0 (control): shape (chi_l, 2, K)
        T0 = torch.zeros((chi_l, 2, K), dtype=torch.complex128, device=self.device)
        for k_idx, (c_bit, _, B_mat) in enumerate(terms):
            T0[:, c_bit, k_idx] = B_mat[:, 0] if chi_r == 1 else 0.0
        if chi_r == 1:
            local_tensors.append(T0)
            for bit_pos in range(n):
                Tk = torch.zeros((K, 2, K), dtype=torch.complex128, device=self.device)
                shift = n - 1 - bit_pos
                for k_idx, (_, y_val, _) in enumerate(terms):
                    b = (y_val >> shift) & 1
                    Tk[k_idx, b, k_idx] = 1.0 + 0.0j
                local_tensors.append(Tk)
            local_tensors[-1] = local_tensors[-1].sum(dim=2, keepdim=True)
        else:
            # General chi_r > 1: carry K * chi_r bond indices
            K_ext = K * chi_r
            T0_ext = torch.zeros((chi_l, 2, K_ext), dtype=torch.complex128, device=self.device)
            for k_idx, (c_bit, _, B_mat) in enumerate(terms):
                T0_ext[:, c_bit, k_idx * chi_r : (k_idx + 1) * chi_r] = B_mat
            local_tensors.append(T0_ext)
            eye_r = torch.eye(chi_r, dtype=torch.complex128, device=self.device)
            for bit_pos in range(n - 1):
                Tk = torch.zeros((K_ext, 2, K_ext), dtype=torch.complex128, device=self.device)
                shift = n - 1 - bit_pos
                for k_idx, (_, y_val, _) in enumerate(terms):
                    b = (y_val >> shift) & 1
                    sl = slice(k_idx * chi_r, (k_idx + 1) * chi_r)
                    Tk[sl, b, sl] = eye_r
                local_tensors.append(Tk)
            Tlast = torch.zeros((K_ext, 2, chi_r), dtype=torch.complex128, device=self.device)
            for k_idx, (_, y_val, _) in enumerate(terms):
                b = y_val & 1
                sl = slice(k_idx * chi_r, (k_idx + 1) * chi_r)
                Tlast[sl, b, :] = eye_r
            local_tensors.append(Tlast)

        # Sweep right-to-left with SVD truncation to compress K back to <= max_bond_dim
        for pos in range(n, 0, -1):
            A = local_tensors[pos]
            cl, phys, cr = A.shape
            mat = A.reshape(cl, phys * cr)
            U_svd, S_svd, Vh_svd = torch.linalg.svd(mat, full_matrices=False)
            keep_mask = S_svd > self.svd_cutoff
            k_keep = max(1, min(int(keep_mask.sum().item()), self.max_bond_dim))
            disc_sq = float(S_svd[k_keep:].pow(2).sum().item()) if k_keep < S_svd.numel() else 0.0
            self.truncation_error_accum += disc_sq

            probs = S_svd[:k_keep].pow(2)
            probs = probs / probs.sum().clamp_min(1.0e-30)
            self.bond_entropies[start + pos - 1] = float(-(probs * probs.log()).sum().item())

            sqrt_S = S_svd[:k_keep].sqrt().to(torch.complex128)
            local_tensors[pos] = (sqrt_S[:, None] * Vh_svd[:k_keep, :]).reshape(k_keep, phys, cr).contiguous()
            left_A = local_tensors[pos - 1]
            local_tensors[pos - 1] = torch.einsum(
                "aib,bc->aic", left_A, U_svd[:, :k_keep] * sqrt_S[None, :]
            ).contiguous()

        for offset in range(n + 1):
            self.tensors[start + offset] = local_tensors[offset]

        # 4. Undo routing swaps.
        for pos in reversed(swaps):
            self._swap_adjacent(pos)

    @torch.no_grad()
    def apply_cmodmul(
        self,
        control: int,
        work: Sequence[int],
        c: int,
        N: int,
    ) -> None:
        """Apply |control>|x> -> |control>|c * x mod N> directly via block permutation.

        Brings [control, *work] onto contiguous MPS sites, contracts the local
        block into a dense tensor of shape (chi_L, 2, 2^n, chi_R), permutes the
        work basis states x -> (c * x) mod N on the control=1 branch, and splits
        the block back into MPS tensors via sequential SVDs.
        """
        n_qubits = self.n_qubits
        if not (0 <= control < n_qubits):
            raise IndexError(f"Control qubit {control} out of range [0, {n_qubits})")
        if N < 2:
            raise ValueError("Modulus N must be >= 2")
        work = [int(q) for q in work]
        if not work:
            raise ValueError("Work register must contain at least one qubit")
        for q in work:
            if not (0 <= q < n_qubits):
                raise IndexError(f"Work qubit {q} out of range [0, {n_qubits})")
        if len(set(work)) != len(work):
            raise ValueError("Work register contains duplicate qubits")
        if control in work:
            raise ValueError("Control qubit must not overlap the work register")

        n = len(work)
        if n > 20:
            if N > (1 << n):
                raise ValueError(f"Modulus N={N} does not fit in a {n}-qubit work register")
            c = int(c) % N
            if math.gcd(c, N) != 1:
                raise ValueError(
                    f"Multiplier c={c} is not invertible mod N={N}; "
                    "controlled modular multiplication would not be unitary"
                )
            if c == 1:
                self.gate_count_2q += 1
                return
            self._apply_cmodmul_sparse_mps(control, work, c, int(N))
            self.gate_count_2q += 1
            return

        dim_w = 1 << n
        if N > dim_w:
            raise ValueError(f"Modulus N={N} does not fit in a {n}-qubit work register")
        c = int(c) % N
        if math.gcd(c, N) != 1:
            raise ValueError(
                f"Multiplier c={c} is not invertible mod N={N}; "
                "controlled modular multiplication would not be unitary"
            )
        if c == 1:
            self.gate_count_2q += 1
            return

        # 1. Move ONLY `control` adjacent to the left of `work` when `work` is contiguous.
        #    When control=0 and work=(1..n) (as in --iterative), this performs ZERO swaps.
        swaps: list[int] = []
        if work == list(range(work[0], work[0] + n)) and control < work[0]:
            p = control
            target = work[0] - 1
            while p < target:
                self._swap_adjacent(p)
                swaps.append(p)
                p += 1
            start = target
        else:
            qubits = [control] + work
            site_of = list(range(n_qubits))
            qubit_at = list(range(n_qubits))
            start = min(qubits)
            for i, q in enumerate(qubits):
                target = start + i
                p = site_of[q]
                while p > target:
                    self._swap_adjacent(p - 1)
                    swaps.append(p - 1)
                    other = qubit_at[p - 1]
                    qubit_at[p - 1], qubit_at[p] = q, other
                    site_of[q], site_of[other] = p - 1, p
                    p -= 1

        # 2. Contract the contiguous (n + 1)-site block: sites start .. start + n.
        block_len = n + 1
        chi_l = int(self.tensors[start].shape[0])
        chi_r = int(self.tensors[start + n].shape[2])

        theta = self.tensors[start]  # (chi_l, 2, chi_1)
        for offset in range(1, block_len):
            nxt = self.tensors[start + offset]  # (chi_k, 2, chi_{k+1})
            theta = torch.einsum("...m,mjr->...jr", theta, nxt)

        # Reshape to (chi_l, 2 [control], 2^n [big-endian work], chi_r)
        theta = theta.reshape(chi_l, 2, dim_w, chi_r)

        # 3. Apply exact permutation |x> -> |(c * x) mod N> on the control=1 branch.
        perm = list(range(dim_w))
        for x in range(N):
            perm[(c * x) % N] = x
        perm_idx = torch.tensor(perm, dtype=torch.long, device=self.device)

        theta_out = theta.clone()
        theta_out[:, 1, :, :] = theta[:, 1, perm_idx, :]

        # 4. Split the (n + 1)-site block back into MPS tensors from left to right.
        rem = theta_out.reshape(chi_l * 2, dim_w * chi_r)
        curr_chi_l = chi_l
        for offset in range(block_len - 1):
            site = start + offset
            U_svd, S_svd, Vh_svd = torch.linalg.svd(rem, full_matrices=False)

            keep_mask = S_svd > self.svd_cutoff
            k_keep = max(1, min(int(keep_mask.sum().item()), self.max_bond_dim))
            disc_sq = float(S_svd[k_keep:].pow(2).sum().item()) if k_keep < S_svd.numel() else 0.0
            self.truncation_error_accum += disc_sq

            U_k = U_svd[:, :k_keep]
            S_k = S_svd[:k_keep]
            Vh_k = Vh_svd[:k_keep, :]

            probs = S_k.pow(2)
            probs = probs / probs.sum().clamp_min(1.0e-30)
            self.bond_entropies[site] = float(-(probs * probs.log()).sum().item())

            sqrt_S = S_k.sqrt().to(torch.complex128)
            self.tensors[site] = (U_k * sqrt_S[None, :]).reshape(curr_chi_l, 2, k_keep).contiguous()

            curr_chi_l = k_keep
            rem = (sqrt_S[:, None] * Vh_k).reshape(curr_chi_l * 2, -1)

        self.tensors[start + n] = rem.reshape(curr_chi_l, 2, chi_r).contiguous()

        # 5. Undo the routing swaps.
        for pos in reversed(swaps):
            self._swap_adjacent(pos)
        self.gate_count_2q += 1

    @torch.no_grad()
    def _norm_and_site_environments(self) -> tuple[list[torch.Tensor], list[torch.Tensor], float]:
        n = self.n_qubits
        L_envs: list[torch.Tensor] = [torch.ones((1, 1), dtype=torch.complex128, device=self.device)]
        for k in range(n):
            Ak = self.tensors[k]
            L_next = torch.einsum("cd,cib,dia->ba", L_envs[-1], Ak.conj(), Ak)
            L_envs.append(L_next)

        R_envs: list[torch.Tensor] = [torch.ones((1, 1), dtype=torch.complex128, device=self.device)] * (n + 1)
        for k in range(n - 1, -1, -1):
            Ak = self.tensors[k]
            R_prev = torch.einsum("aib,cid,bd->ac", Ak.conj(), Ak, R_envs[k + 1])
            R_envs[k] = R_prev

        norm_val = max(float(L_envs[n][0, 0].real.item()), 1.0e-30)
        return L_envs, R_envs, norm_val

    @torch.no_grad()
    def reduced_density_matrix_1q(self, q: int) -> torch.Tensor:
        """Compute the exact 2x2 single-qubit reduced density matrix rho_q = Tr_{!= q}(|psi><psi|)."""
        L_envs, R_envs, norm_val = self._norm_and_site_environments()
        Aq = self.tensors[q]
        # L_envs and R_envs are both stored as (bra, ket) bond overlaps.
        # rho[i, j] = sum_{a, c, b, d} L[a, c] * Aq[c, i, d] * conj(Aq[a, j, b]) * R[b, d]
        rho = torch.einsum("ac,cid,ajb,bd->ij", L_envs[q], Aq, Aq.conj(), R_envs[q + 1]) / norm_val
        return rho

    @torch.no_grad()
    def measure_qubit(self, q: int, cbit: int | None = None, rng: np.random.Generator | None = None, force_outcome: int | None = None) -> int:
        """Projectively measure qubit *q* in the computational Z basis and collapse the MPS wavefunction.

        Computes exact marginal Born probabilities p(0) = rho_q[0, 0], p(1) = rho_q[1, 1],
        draws outcome m in {0, 1}, projects site tensor A[q][:, 1 - m, :] = 0, and
        renormalizes A[q][:, m, :] /= sqrt(p(m)).
        """
        rho_q = self.reduced_density_matrix_1q(q)
        p0 = max(0.0, float(rho_q[0, 0].real.item()))
        p1 = max(0.0, float(rho_q[1, 1].real.item()))
        p_tot = max(p0 + p1, 1.0e-30)
        prob_1 = p1 / p_tot

        if force_outcome is not None:
            outcome = int(force_outcome)
        else:
            r = rng.random() if rng is not None else float(np.random.random())
            outcome = 1 if r < prob_1 else 0

        prob_m = (p1 if outcome == 1 else p0) / p_tot
        scale = 1.0 / math.sqrt(max(prob_m, 1.0e-30))
        Aq_new = torch.zeros_like(self.tensors[q])
        Aq_new[:, outcome, :] = self.tensors[q][:, outcome, :] * scale
        self.tensors[q] = Aq_new
        if cbit is not None and 0 <= cbit < self.n_cbits:
            self.creg[cbit] = outcome
        self.measurement_count += 1
        return outcome

    @torch.no_grad()
    def reset_qubit(self, q: int, rng: np.random.Generator | None = None) -> None:
        """Projectively measure qubit *q* and flip it to |0> if outcome == 1."""
        m = self.measure_qubit(q, cbit=None, rng=rng)
        if m == 1:
            self.apply_1q("X", q)

    @torch.no_grad()
    def expectation_single(self, pauli: str, q: int) -> float:
        L_envs, R_envs, norm_val = self._norm_and_site_environments()
        Op = gate_1q(pauli, (), self.device)
        Aq = self.tensors[q]
        val = torch.einsum("ac,aib,ij,cjd,bd->", L_envs[q], Aq.conj(), Op, Aq, R_envs[q + 1])
        return float(val.real.item()) / norm_val

    @torch.no_grad()
    def expectation_zz(self, q1: int, q2: int) -> float:
        return self.expectation_pauli_string(f"Z{q1} Z{q2}")

    @torch.no_grad()
    def expectation_pauli_string(self, pauli_str: str) -> float:
        """Compute exact expectation <psi| P_{q_1} (x) ... (x) P_{q_k} |psi> in O(n * chi^3) time.

        Accepts either indexed syntax like ``"X0 Z3 Y5"`` or dense string ``"XIIZY"``.
        """
        s = pauli_str.strip().upper()
        site_ops: dict[int, str] = {}
        if not s or s == "I":
            return 1.0
        tokens = s.split()
        if all(re.match(r"^[IXYZ]\d+$", tok) for tok in tokens):
            for tok in tokens:
                p_ch = tok[0]
                q_idx = int(tok[1:])
                if p_ch != "I":
                    site_ops[q_idx] = p_ch
        elif len(s) == self.n_qubits and all(ch in "IXYZ" for ch in s):
            for q_idx, ch in enumerate(s):
                if ch != "I":
                    site_ops[q_idx] = ch
        else:
            raise ValueError(f"Invalid Pauli string {pauli_str!r}; use 'X0 Z2' or length-{self.n_qubits} 'XIZ...'")

        E = torch.ones((1, 1), dtype=torch.complex128, device=self.device)
        norm_E = torch.ones((1, 1), dtype=torch.complex128, device=self.device)
        for k in range(self.n_qubits):
            Ak = self.tensors[k]
            norm_E = torch.einsum("cd,cib,dia->ba", norm_E, Ak.conj(), Ak)
            if k in site_ops:
                Op = gate_1q(site_ops[k], (), self.device)
                E = torch.einsum("cd,cib,ij,dja->ba", E, Ak.conj(), Op, Ak)
            else:
                E = torch.einsum("cd,cib,dia->ba", E, Ak.conj(), Ak)
        denom = max(float(norm_E[0, 0].real.item()), 1.0e-30)
        return float(E[0, 0].real.item()) / denom

    @torch.no_grad()
    def expectation_hamiltonian(self, hamiltonian: dict[str, float]) -> float:
        """Compute <psi| H |psi> for a linear combination of Pauli strings {pauli_str: coeff}."""
        total = 0.0
        for p_str, coeff in hamiltonian.items():
            total += float(coeff) * self.expectation_pauli_string(p_str)
        return total

    @torch.no_grad()
    def inner_product(self, other: Transformer) -> complex:
        """Compute the exact inner product <self | other> between two MPS states in O(n * chi^3)."""
        if self.n_qubits != other.n_qubits:
            raise ValueError("Cannot take inner product of MPS registers with different n_qubits")
        E = torch.ones((1, 1), dtype=torch.complex128, device=self.device)
        n1 = torch.ones((1, 1), dtype=torch.complex128, device=self.device)
        n2 = torch.ones((1, 1), dtype=torch.complex128, device=self.device)
        for k in range(self.n_qubits):
            A1 = self.tensors[k]
            A2 = other.tensors[k].to(self.device)
            E = torch.einsum("cd,cib,dia->ba", E, A1.conj(), A2)
            n1 = torch.einsum("cd,cib,dia->ba", n1, A1.conj(), A1)
            n2 = torch.einsum("cd,cib,dia->ba", n2, A2.conj(), A2)
        denom = math.sqrt(max(float(n1[0, 0].real.item()) * float(n2[0, 0].real.item()), 1.0e-30))
        return complex(E[0, 0].item()) / denom

    @torch.no_grad()
    def fidelity(self, other: Transformer) -> float:
        """Compute state overlap fidelity |<self | other>|^2 in [0, 1]."""
        return abs(self.inner_product(other)) ** 2

    @torch.no_grad()
    def statevector(self) -> torch.Tensor:
        """Contract the MPS into a full (2^n,) statevector (only for small n <= 20)."""
        if self.n_qubits > 20:
            raise ValueError(f"Full 2^{self.n_qubits} statevector requires exponential memory; use MPS methods")
        psi = self.tensors[0]  # (1, 2, chi_1)
        for k in range(1, self.n_qubits):
            psi = torch.einsum("aib,bjc->aijc", psi, self.tensors[k]).reshape(1, -1, self.tensors[k].shape[2])
        vec = psi.reshape(-1)
        return vec / vec.norm().clamp_min(1.0e-30)

    @torch.no_grad()
    def sample_bitstrings(self, num_shots: int = 1024, seed: int = 42) -> dict[str, int]:
        _L_envs, R_envs, _norm = self._norm_and_site_environments()
        rng = np.random.default_rng(seed)
        counts: dict[str, int] = {}

        for _ in range(num_shots):
            v_left = torch.ones((1,), dtype=torch.complex128, device=self.device)
            bits: list[str] = []
            for k in range(self.n_qubits):
                Ak = self.tensors[k]
                v_cand = torch.einsum("a,aib->ib", v_left, Ak)
                Rk = R_envs[k + 1]
                p0 = max(0.0, float(torch.einsum("b,bc,c->", v_cand[0].conj(), Rk, v_cand[0]).real.item()))
                p1 = max(0.0, float(torch.einsum("b,bc,c->", v_cand[1].conj(), Rk, v_cand[1]).real.item()))
                p_tot = p0 + p1
                prob_1 = (p1 / p_tot) if p_tot > 1.0e-30 else 0.5
                bit = 1 if rng.random() < prob_1 else 0
                bits.append("1" if bit else "0")
                norm_b = math.sqrt(max(p1 if bit else p0, 1.0e-30))
                v_left = v_cand[bit] / norm_b
            bstr = "".join(bits)
            counts[bstr] = counts.get(bstr, 0) + 1

        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    @property
    def d_model(self) -> int:
        return self.max_current_bond

    @property
    def attention_bond_dims(self) -> list[int]:
        return self.bond_dims

    def entanglement_entropy(self, bond: int) -> float:
        if not (0 <= bond < self.n_qubits - 1):
            raise IndexError(f"bond {bond} out of range [0, {self.n_qubits - 1})")
        if self.n_qubits <= 20:
            psi = self.statevector().reshape([2] * self.n_qubits)
            m = psi.reshape(2 ** (bond + 1), -1)
            s = torch.linalg.svdvals(m)
            p = s.pow(2)
            p = p[p > 1.0e-15]
            return float(-(p * p.log()).sum().item())
        return float(self.bond_entropies[bond])

    @torch.no_grad()
    def attention_state(self, prefix: str) -> torch.Tensor:
        """Return the running linear-attention key/value state after consuming *prefix*."""
        if len(prefix) > self.n_qubits:
            raise ValueError("prefix longer than n_qubits")
        h = torch.ones((1,), dtype=torch.complex128, device=self.device)
        for k, ch in enumerate(prefix):
            bit = 1 if ch == "1" else 0
            h = h @ self.tensors[k][:, bit, :]
        return h

    @torch.no_grad()
    def amplitudes(self, bitstrings: list[str] | torch.Tensor) -> torch.Tensor:
        """Batched linear-attention read-out of amplitudes for many bitstrings at once."""
        if isinstance(bitstrings, torch.Tensor):
            bits = bitstrings.to(dtype=torch.long, device=self.device)
            if bits.dim() == 1:
                bits = bits[None, :]
        else:
            if not bitstrings:
                return torch.empty((0,), dtype=torch.complex128, device=self.device)
            for b in bitstrings:
                if len(b) != self.n_qubits:
                    raise ValueError(
                        f"Bitstring length {len(b)} != n_qubits {self.n_qubits}"
                    )
            bits = torch.tensor(
                [[1 if c == "1" else 0 for c in b] for b in bitstrings],
                dtype=torch.long,
                device=self.device,
            )
        bsz = int(bits.shape[0])
        h = torch.ones((bsz, 1), dtype=torch.complex128, device=self.device)
        for k in range(self.n_qubits):
            Kk = self.tensors[k][:, bits[:, k], :]
            h = torch.einsum("bl,lbr->br", h, Kk)
        _, _, norm_val = self._norm_and_site_environments()
        return h.reshape(-1) / math.sqrt(norm_val)

    def amplitude(self, bitstring: str) -> complex:
        return complex(self.amplitudes([bitstring])[0].item())


# ---------------------------------------------------------------------------
# 4. ExecutionResult & QuantumSimulator High-Level API
# ---------------------------------------------------------------------------

@dataclass
class ExecutionResult:
    circuit_name: str
    n_qubits: int
    n_cbits: int
    shots: int
    counts: dict[str, int]
    register: Transformer
    elapsed_sec: float
    expectations: dict[str, float] = field(default_factory=dict)

    @property
    def probabilities(self) -> dict[str, float]:
        tot = max(sum(self.counts.values()), 1)
        return {k: v / tot for k, v in self.counts.items()}

    def most_frequent(self) -> str:
        return next(iter(self.counts.keys()), "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_name": self.circuit_name,
            "n_qubits": self.n_qubits,
            "n_cbits": self.n_cbits,
            "shots": self.shots,
            "counts": self.counts,
            "probabilities": self.probabilities,
            "expectations": self.expectations,
            "max_bond_dim": self.register.max_current_bond,
            "bond_entropies": self.register.bond_entropies,
            "memory_bytes": self.register.memory_bytes,
            "elapsed_sec": self.elapsed_sec,
        }


class QuantumSimulator:
    """High-level execution engine for QuantumCircuit programs (unitary + mid-circuit measurement/c_if)."""

    def __init__(
        self,
        max_bond_dim: int = 10_000,
        svd_cutoff: float = 1.0e-12,
        device: str = "cpu",
        verbose: bool = False,
        progress_every: int = 10000,
    ) -> None:
        self.max_bond_dim = int(max_bond_dim)
        self.svd_cutoff = float(svd_cutoff)
        self.device = device
        self.verbose = bool(verbose)
        self.progress_every = max(0, int(progress_every))
        self._macro_context: dict[str, Any] | None = None
        self._active_shot = 0
        self._active_shots = 0

    def _vlog(self, message: str) -> None:
        """Write verbose execution diagnostics to stderr, keeping result JSON clean."""
        if self.verbose:
            print(message, file=sys.stderr, flush=True)

    @staticmethod
    def _has_mid_circuit_feedback(circuit: QuantumCircuit) -> bool:
        """Return True if the circuit contains mid-circuit resets, c_if conditions, or gates after measurements."""
        seen_measure = False
        for ins in circuit.instructions:
            if ins.condition is not None or ins.kind == "reset":
                return True
            if ins.kind == "measure":
                seen_measure = True
            elif seen_measure and ins.kind in ("gate_1q", "gate_2q", "gate_cmodmul", "gate_macro"):
                return True
        return False

    @staticmethod
    def _apply_ccx(reg: Transformer, c1: int, c2: int, target: int) -> None:
        """Apply the circuit API's exact CCX decomposition directly to an MPS register."""
        reg.apply_1q("H", target)
        reg.apply_2q("CX", c2, target)
        reg.apply_1q("TDG", target)
        reg.apply_2q("CX", c1, target)
        reg.apply_1q("T", target)
        reg.apply_2q("CX", c2, target)
        reg.apply_1q("TDG", target)
        reg.apply_2q("CX", c1, target)
        reg.apply_1q("T", c2)
        reg.apply_1q("T", target)
        reg.apply_1q("H", target)
        reg.apply_2q("CX", c1, c2)
        reg.apply_1q("T", c1)
        reg.apply_1q("TDG", c2)
        reg.apply_2q("CX", c1, c2)

    def _execute_qasm_gate(
        self,
        reg: Transformer,
        gate_name: str,
        qubits: tuple[int, ...],
        params: tuple[float, ...],
        gate_definitions: dict[str, Any],
        depth: int = 0,
    ) -> None:
        """Execute a primitive gate or recursively interpret a stored QASM macro.

        In verbose mode, top-level arithmetic macros report start/end statistics,
        with periodic leaf-gate progress while a macro is being expanded.
        """
        if depth > 64:
            raise RuntimeError(f"OpenQASM macro recursion limit exceeded at {gate_name!r}")
        name = gate_name.lower()
        is_top_macro = depth == 0 and name in gate_definitions

        if is_top_macro:
            macro_start = time.perf_counter()
            gate1_before = reg.gate_count_1q
            gate2_before = reg.gate_count_2q
            trunc_before = reg.truncation_error_accum
            self._macro_context = {
                "name": name,
                "start": macro_start,
                "leaf_ops": 0,
                "next_report": self.progress_every if self.progress_every > 0 else None,
                "gate1_before": gate1_before,
                "gate2_before": gate2_before,
                "trunc_before": trunc_before,
            }
            round_match = re.fullmatch(r"cmul(\d+)", name)
            round_note = f" phase-round={int(round_match.group(1)) + 1}/22" if round_match else ""
            self._vlog(
                f"[shot {self._active_shot}/{self._active_shots}] BEGIN macro {name}{round_note} "
                f"(width={reg.n_qubits} qubits, bond_max={reg.max_current_bond}, "
                f"mem={reg.memory_bytes:,} B)"
            )

        if name in gate_definitions:
            formals, body = gate_definitions[name]
            if len(formals) != len(qubits):
                raise RuntimeError(f"Macro {name!r} received {len(qubits)} qubits; expected {len(formals)}")
            env = dict(zip(formals, qubits))
            for sub_name, sub_params, sub_operands in body:
                try:
                    sub_qubits = tuple(env[token] for token in sub_operands)
                except KeyError as exc:
                    raise RuntimeError(
                        f"Macro {name!r} refers to unknown formal qubit {exc.args[0]!r}"
                    ) from exc
                self._execute_qasm_gate(
                    reg, sub_name, sub_qubits, sub_params, gate_definitions, depth + 1
                )

            if is_top_macro:
                elapsed = time.perf_counter() - macro_start
                ctx = self._macro_context or {}
                self._vlog(
                    f"[shot {self._active_shot}/{self._active_shots}] END   macro {name}: "
                    f"{ctx.get('leaf_ops', 0):,} QASM leaf operations, {elapsed:.2f}s, "
                    f"macro_1q_gates={reg.gate_count_1q - ctx['gate1_before']:,}, "
                    f"macro_2q_gates={reg.gate_count_2q - ctx['gate2_before']:,}, "
                    f"width={reg.n_qubits} qubits, bond_max={reg.max_current_bond}, "
                    f"discarded_weight_delta={reg.truncation_error_accum - ctx['trunc_before']:.3e}"
                )
                self._macro_context = None
            return

        # Apply one primitive QASM instruction.
        if name in ("ccx", "toffoli"):
            if len(qubits) != 3:
                raise ValueError("CCX requires exactly three qubits")
            self._apply_ccx(reg, qubits[0], qubits[1], qubits[2])
        elif len(qubits) == 1:
            reg.apply_1q(name.upper(), qubits[0], params)
        elif len(qubits) == 2:
            reg.apply_2q(name.upper(), qubits[0], qubits[1], params)
        else:
            raise ValueError(f"Unsupported QASM macro operation {name!r} on {len(qubits)} qubits")

        # Count only leaf operations inside the current top-level arithmetic macro.
        ctx = self._macro_context
        if ctx is not None and ctx.get("name") == name:
            ctx["leaf_ops"] += 1
            next_report = ctx.get("next_report")
            if next_report is not None and ctx["leaf_ops"] >= next_report:
                elapsed = time.perf_counter() - float(ctx["start"])
                self._vlog(
                    f"[shot {self._active_shot}/{self._active_shots}] ... macro {ctx['name']}: "
                    f"{ctx['leaf_ops']:,} QASM leaf operations, {elapsed:.1f}s, "
                    f"macro_1q_gates={reg.gate_count_1q - ctx['gate1_before']:,}, "
                    f"macro_2q_gates={reg.gate_count_2q - ctx['gate2_before']:,}, "
                    f"width={reg.n_qubits} qubits, bond_max={reg.max_current_bond}, "
                    f"mem={reg.memory_bytes:,} B"
                )
                ctx["next_report"] = int(next_report) + self.progress_every

    def _step_instruction(self, reg: Transformer, ins: Instruction, rng: np.random.Generator) -> None:
        if ins.condition is not None:
            cbit_idx, expected_val = ins.condition
            actual_val = reg.creg[cbit_idx]
            passed = actual_val == expected_val
            self._vlog(
                f"[shot {self._active_shot}/{self._active_shots}] feed-forward "
                f"c[{cbit_idx}]={actual_val}, expected={expected_val}: "
                f"{'APPLY' if passed else 'SKIP'} {ins.name}"
            )
            if not passed:
                return
        if ins.kind == "gate_1q":
            reg.apply_1q(ins.name, ins.qubits[0], ins.params)
        elif ins.kind == "gate_2q":
            reg.apply_2q(ins.name, ins.qubits[0], ins.qubits[1], ins.params)
        elif ins.kind == "measure":
            outcome = reg.measure_qubit(ins.qubits[0], cbit=ins.cbit, rng=rng)
            self._vlog(
                f"[shot {self._active_shot}/{self._active_shots}] MEASURE "
                f"q[{ins.qubits[0]}] -> c[{ins.cbit}] = {outcome}"
            )
        elif ins.kind == "reset":
            before = reg.measurement_count
            reg.reset_qubit(ins.qubits[0], rng=rng)
            self._vlog(
                f"[shot {self._active_shot}/{self._active_shots}] RESET q[{ins.qubits[0]}] "
                f"(measurement_count +{reg.measurement_count - before})"
            )
        elif ins.kind == "gate_cmodmul":
            c_val, n_val, work = ins.params
            reg.apply_cmodmul(ins.qubits[0], work, int(round(c_val)), int(round(n_val)))
            self._vlog(
                f"[shot {self._active_shot}/{self._active_shots}] CMODMUL ctrl=q[{ins.qubits[0]}] "
                f"work={work} c={int(round(c_val))} N={int(round(n_val))}"
            )
        elif ins.kind == "gate_macro":
            self._execute_qasm_gate(
                reg, ins.name, ins.qubits, ins.params, getattr(self, "_active_gate_definitions", {})
            )

    def run(
        self,
        circuit: QuantumCircuit,
        shots: int = 1024,
        seed: int = 42,
        observables: list[str] | None = None,
    ) -> ExecutionResult:
        """Execute *circuit* on the MPS quantum processor and return an ExecutionResult."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        dynamic = self._has_mid_circuit_feedback(circuit)
        self._active_gate_definitions = getattr(circuit, "gate_definitions", {})
        macro_invocations = sum(1 for ins in circuit.instructions if ins.kind == "gate_macro")
        if self.verbose:
            self._vlog(
                f"[run] circuit={circuit.name!r}, qubits={circuit.n_qubits}, "
                f"cbits={circuit.n_cbits}, top_level_instructions={len(circuit.instructions):,}, "
                f"gate_definitions={len(self._active_gate_definitions)}, "
                f"macro_invocations={macro_invocations}, shots={shots}, "
                f"backend={Transformer.__name__}, max_bond_dim={self.max_bond_dim}, "
                f"device={self.device}, dynamic={dynamic}"
            )

        if not dynamic:
            # Pure unitary evolution (plus optional terminal measurements): evolve MPS once!
            reg = Transformer(
                n_qubits=circuit.n_qubits,
                n_cbits=circuit.n_cbits,
                max_bond_dim=self.max_bond_dim,
                svd_cutoff=self.svd_cutoff,
                device=self.device,
            )
            measured_map: list[tuple[int, int]] = []
            for ins in circuit.instructions:
                if ins.kind in ("gate_1q", "gate_2q", "gate_cmodmul", "gate_macro"):
                    self._step_instruction(reg, ins, rng)
                elif ins.kind == "measure" and ins.cbit is not None:
                    measured_map.append((ins.qubits[0], ins.cbit))

            exps = {obs: reg.expectation_pauli_string(obs) for obs in (observables or [])}
            if shots <= 0:
                counts: dict[str, int] = {}
            elif not measured_map or measured_map == [(q, q) for q in range(circuit.n_qubits)]:
                counts = reg.sample_bitstrings(num_shots=shots, seed=seed)
            else:
                raw_counts = reg.sample_bitstrings(num_shots=shots, seed=seed)
                counts = {}
                for full_bstr, cnt in raw_counts.items():
                    creg = ["0"] * circuit.n_cbits
                    for q_i, c_i in measured_map:
                        creg[c_i] = full_bstr[q_i]
                    c_str = "".join(creg)
                    counts[c_str] = counts.get(c_str, 0) + cnt
                counts = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
        else:
            # Dynamic circuit with mid-circuit collapse / reset / classical feed-forward (c_if):
            # Evolve the deterministic prefix before the first non-unitary op once, then branch per shot!
            split_idx = 0
            for idx, ins in enumerate(circuit.instructions):
                if ins.kind in ("measure", "reset") or ins.condition is not None:
                    split_idx = idx
                    break
            base_reg = Transformer(
                n_qubits=circuit.n_qubits,
                n_cbits=circuit.n_cbits,
                max_bond_dim=self.max_bond_dim,
                svd_cutoff=self.svd_cutoff,
                device=self.device,
            )
            if self.verbose:
                self._vlog(f"[run] deterministic prefix: {split_idx} top-level instructions")
            for prefix_idx, ins in enumerate(circuit.instructions[:split_idx], start=1):
                self._step_instruction(base_reg, ins, rng)
                if self.verbose and (prefix_idx == split_idx or prefix_idx % 100 == 0):
                    self._vlog(
                        f"[prefix] {prefix_idx}/{split_idx} instructions, "
                        f"bond_max={base_reg.max_current_bond}, mem={base_reg.memory_bytes:,} B"
                    )

            counts = {}
            last_reg = base_reg
            n_runs = max(1, shots)
            for shot_no in range(n_runs):
                self._active_shot = shot_no + 1
                self._active_shots = n_runs
                shot_reg = base_reg.clone()
                shot_start = time.perf_counter()
                if self.verbose:
                    self._vlog(
                        f"[shot {shot_no + 1}/{n_runs}] START dynamic branch "
                        f"({len(circuit.instructions) - split_idx} instructions)"
                    )
                for rel_idx, ins in enumerate(circuit.instructions[split_idx:], start=split_idx + 1):
                    self._step_instruction(shot_reg, ins, rng)
                    if self.verbose and ins.kind not in ("gate_macro", "measure", "reset") and rel_idx % 100 == 0:
                        self._vlog(
                            f"[shot {shot_no + 1}/{n_runs}] instruction {rel_idx}/"
                            f"{len(circuit.instructions)}, bond_max={shot_reg.max_current_bond}"
                        )
                c_str = "".join(str(b) for b in shot_reg.creg)
                if shots > 0:
                    counts[c_str] = counts.get(c_str, 0) + 1
                if self.verbose:
                    self._vlog(
                        f"[shot {shot_no + 1}/{n_runs}] DONE in {time.perf_counter() - shot_start:.2f}s; "
                        f"measured_bits={c_str}, bond_max={shot_reg.max_current_bond}, "
                        f"memory={shot_reg.memory_bytes:,} B"
                    )
                last_reg = shot_reg
            counts = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
            reg = last_reg
            exps = {obs: reg.expectation_pauli_string(obs) for obs in (observables or [])}

        if self.verbose:
            self._vlog(
                f"[run] COMPLETE in {time.perf_counter() - t0:.2f}s; "
                f"distinct_outcomes={len(counts)}, max_bond={reg.max_current_bond}, "
                f"discarded_weight={reg.truncation_error_accum:.3e}"
            )
        return ExecutionResult(
            circuit_name=circuit.name,
            n_qubits=circuit.n_qubits,
            n_cbits=circuit.n_cbits,
            shots=shots,
            counts=counts,
            register=reg,
            elapsed_sec=time.perf_counter() - t0,
            expectations=exps,
        )

# ---------------------------------------------------------------------------
# 5. Self-Test Suite
# ---------------------------------------------------------------------------

def _bitstrings(n: int) -> list[str]:
    return [
        "".join("1" if (i >> (n - 1 - k)) & 1 else "0" for k in range(n))
        for i in range(1 << n)
    ]


def _dense_pauli_expectation(psi: torch.Tensor, n: int, pauli_str: str) -> float:
    s = pauli_str.strip().upper()
    site_ops: dict[int, str] = {}
    tokens = s.split()
    if all(re.match(r"^[IXYZ]\d+$", tok) for tok in tokens):
        for tok in tokens:
            if tok[0] != "I":
                site_ops[int(tok[1:])] = tok[0]
    elif len(s) == n and all(ch in "IXYZ" for ch in s):
        for q, ch in enumerate(s):
            if ch != "I":
                site_ops[q] = ch
    else:
        raise ValueError(pauli_str)
    t = psi.reshape([2] * n)
    for q, p in site_ops.items():
        op = gate_1q(p, (), psi.device)
        t = torch.tensordot(op, t, dims=([1], [q]))
        t = torch.moveaxis(t, 0, q)
    return float(torch.vdot(psi, t.reshape(-1)).real.item())


def _dense_rho(psi: torch.Tensor, n: int, q: int) -> torch.Tensor:
    t = torch.moveaxis(psi.reshape([2] * n), q, 0).reshape(2, -1)
    return t @ t.conj().T


def _dense_entropy(psi: torch.Tensor, n: int, bond: int) -> float:
    m = psi.reshape(2 ** (bond + 1), -1)
    s = torch.linalg.svdvals(m)
    p = s.pow(2)
    p = p[p > 1.0e-15]
    return float(-(p * p.log()).sum().item())


def run_self_test() -> None:
    print("=== SMQ Quantum Transformer Verification Suite ===")
    sim = QuantumSimulator()

    # Test 1: 64-Qubit GHZ Cat State
    n_ghz = 64
    qc_ghz = QuantumCircuit(n_ghz, n_ghz, name="ghz_64")
    qc_ghz.h(0)
    for q in range(n_ghz - 1):
        qc_ghz.cx(q, q + 1)
    qc_ghz.measure_all()
    res_ghz = sim.run(
        qc_ghz, shots=1000,
        observables=["Z0", f"Z{n_ghz - 1}", f"Z0 Z{n_ghz - 1}", "X0 X1"],
    )
    assert abs(res_ghz.expectations["Z0"]) < 1e-12
    assert abs(res_ghz.expectations[f"Z0 Z{n_ghz - 1}"] - 1.0) < 1e-12
    assert set(res_ghz.counts) <= {"0" * n_ghz, "1" * n_ghz}
    print(
        f"[PASS] 1. 64-Qubit GHZ Circuit ({res_ghz.register.memory_bytes:,} bytes): "
        f"<Z0 Z63>={res_ghz.expectations[f'Z0 Z{n_ghz-1}']:.6f}, "
        f"shots={{0^64: {res_ghz.counts.get('0'*n_ghz, 0)}, "
        f"1^64: {res_ghz.counts.get('1'*n_ghz, 0)}}}"
    )

    # Test 2: Teleportation with mid-circuit collapse + c_if feed-forward
    theta_t, phi_t, lam_t = 1.2345, 0.6789, -0.5432
    qc_ref = QuantumCircuit(1, 1, name="ref_1q").u3(theta_t, phi_t, lam_t, 0)
    rho_target = sim.run(qc_ref, shots=0).register.reduced_density_matrix_1q(0)

    qc_tele = QuantumCircuit(3, 2, name="quantum_teleportation")
    qc_tele.u3(theta_t, phi_t, lam_t, 0)
    qc_tele.h(1).cx(1, 2)
    qc_tele.cx(0, 1).h(0)
    qc_tele.measure(0, 0).measure(1, 1)
    qc_tele.x(2).c_if(1, 1)
    qc_tele.z(2).c_if(0, 1)

    res_tele = sim.run(qc_tele, shots=16, seed=99)
    rho_bob = res_tele.register.reduced_density_matrix_1q(2)
    tele_err = float(torch.abs(rho_bob - rho_target).max().item())
    assert tele_err < 1e-12, f"Teleportation density matrix error {tele_err}"
    print(
        f"[PASS] 2. Mid-Circuit Collapse + c_if Quantum Teleportation: "
        f"max|rho_Bob - rho_Alice| = {tele_err:.2e}, Bell branches = {res_tele.counts}"
    )

    # Test 3: 3-Qubit Grover search for |101>
    qc_grover = QuantumCircuit(3, 3, name="grover_3q_target_101")
    for q in range(3):
        qc_grover.h(q)
    qc_grover.x(1).ccz(0, 1, 2).x(1)
    for q in range(3):
        qc_grover.h(q).x(q)
    qc_grover.ccz(0, 1, 2)
    for q in range(3):
        qc_grover.x(q).h(q)
    qc_grover.measure_all()
    res_grover = sim.run(qc_grover, shots=1000, seed=7)
    p_101 = res_grover.probabilities.get("101", 0.0)
    assert p_101 > 0.72, f"Grover target probability {p_101} too low"
    print(
        f"[PASS] 3. 3-Qubit Grover Search (CCZ/Toffoli decomposition): "
        f"P(|101>) = {100*p_101:.1f}% (theoretical 78.1%)"
    )

    # Test 4: OpenQASM 2.0 round-trip
    qasm_txt = qc_tele.to_qasm()
    qc_parsed = QuantumCircuit.from_qasm(qasm_txt)
    res_parsed = sim.run(qc_parsed, shots=4, seed=12)
    rho_parsed = res_parsed.register.reduced_density_matrix_1q(2)
    assert float(torch.abs(rho_parsed - rho_target).max().item()) < 1e-12
    print(
        f"[PASS] 4. OpenQASM 2.0 Round-Trip Compiler "
        f"({len(qc_parsed.instructions)} instructions parsed & verified)"
    )

    # Test 5: 12-Qubit TFIM Hamiltonian, checked against dense Pauli algebra
    n_ising = 12
    qc_ising = QuantumCircuit(n_ising, n_ising, name="tfim_12q")
    for _ in range(4):
        for q in range(n_ising):
            qc_ising.rx(-0.7 * 0.15, q)
        for q in range(0, n_ising - 1, 2):
            qc_ising.rzz(-2.0 * 1.0 * 0.15, q, q + 1)
        for q in range(1, n_ising - 1, 2):
            qc_ising.rzz(-2.0 * 1.0 * 0.15, q, q + 1)
        for q in range(n_ising):
            qc_ising.rx(-0.7 * 0.15, q)
    res_ising = sim.run(qc_ising, shots=0)
    ham = {f"Z{q} Z{q+1}": -1.0 for q in range(n_ising - 1)}
    ham.update({f"X{q}": -0.7 for q in range(n_ising)})
    energy = res_ising.register.expectation_hamiltonian(ham)
    psi_ising = res_ising.register.statevector()
    dense_energy = sum(
        coeff * _dense_pauli_expectation(psi_ising, n_ising, p)
        for p, coeff in ham.items()
    )
    assert abs(energy - dense_energy) < 1e-10
    print(
        f"[PASS] 5. 12-Qubit TFIM Hamiltonian: <H> = {energy:.6f} "
        f"(dense check |d| = {abs(energy - dense_energy):.2e})"
    )

    # Test 6: Exact linear-attention read-out vs dense statevector
    n_attn = 10
    qc_attn = QuantumCircuit(n_attn, n_attn, name="linear_attention_exactness")
    for q in range(n_attn):
        qc_attn.ry(0.31 * (q + 1), q)
    for q in range(n_attn - 1):
        qc_attn.cx(q, q + 1)
        qc_attn.rz(0.17 * (q + 2), q + 1)
    for q in range(0, n_attn - 2, 2):
        qc_attn.cp(0.23, q, q + 2)

    reg = sim.run(qc_attn, shots=0).register
    psi = reg.statevector()
    bits = _bitstrings(n_attn)
    amps = reg.amplitudes(bits)
    amp_err = float(torch.max(torch.abs(amps - psi)).item())

    exp_err = max(
        abs(reg.expectation_pauli_string(o) - _dense_pauli_expectation(psi, n_attn, o))
        for o in ["Z0", "X3", "Y2 Y4", "Z0 Z9", "X0 X1 X2 X3"]
    )
    rho_err = max(
        float(torch.max(torch.abs(reg.reduced_density_matrix_1q(q) - _dense_rho(psi, n_attn, q))).item())
        for q in range(n_attn)
    )
    ent_err = max(
        abs(reg.entanglement_entropy(b) - _dense_entropy(psi, n_attn, b))
        for b in range(n_attn - 1)
    )
    assert amp_err < 1e-10
    assert exp_err < 1e-10
    assert rho_err < 1e-12
    assert ent_err < 1e-10
    assert abs(reg.fidelity(reg.clone()) - 1.0) < 1e-12

    _, _, norm_val = reg._norm_and_site_environments()
    attn_err = max(
        abs(complex(reg.attention_state(bits[i])[0].item()) / math.sqrt(norm_val) - complex(psi[i]))
        for i in (1, 7, 123, 511, 1023)
    )
    assert attn_err < 1e-12
    assert reg.d_model == reg.max_current_bond
    assert reg.attention_bond_dims == reg.bond_dims

    qc_small = QuantumCircuit(4, 4, name="sampling")
    for q, theta in enumerate((0.7, 1.1, 0.3, 2.0)):
        qc_small.ry(theta, q)
    reg_small = sim.run(qc_small, shots=0).register
    probs = {b: abs(reg_small.amplitude(b)) ** 2 for b in _bitstrings(4)}
    counts = reg_small.sample_bitstrings(num_shots=2000, seed=5)
    sample_err = max(abs(counts.get(b, 0) / 2000.0 - p) for b, p in probs.items())
    assert sample_err < 0.05
    print(
        f"[PASS] 6. Exact linear-attention Transformer: d_model={reg.d_model}, "
        f"|dpsi|={amp_err:.2e}, |d<O>|={exp_err:.2e}, |drho|={rho_err:.2e}, "
        f"|dS|={ent_err:.2e}, |dattn|={attn_err:.2e}, sampling_err={sample_err:.2e}"
    )

    # Test 7: 512-qubit exact linear-attention state with bond dimension 2
    n_big = 512
    qc_big = QuantumCircuit(n_big, n_big, name="linear_attention_512q")
    qc_big.h(0).t(0)
    for q in range(n_big - 1):
        qc_big.cx(q, q + 1)
    reg_big = sim.run(qc_big, shots=0).register
    big_x = reg_big.expectation_pauli_string("X" * n_big)
    big_z = reg_big.expectation_pauli_string("Z" * n_big)
    assert abs(big_x - math.cos(math.pi / 4.0)) < 1e-9
    assert abs(big_z - 1.0) < 1e-9
    assert reg_big.max_current_bond == 2
    amps_big = 2.0 ** n_big
    print(
        f"[PASS] 7. 512-qubit linear-attention state: <X^512>={big_x:.6f}=cos(pi/4), "
        f"<Z^512>={big_z:.6f}, bond_max={reg_big.max_current_bond}, "
        f"register={reg_big.memory_bytes / 1024:.1f} KiB for 2^512={amps_big:.1e} amplitudes"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SMQ Quantum Transformer")
    ap.add_argument("--self-test", action="store_true", help="Run verification suite")
    ap.add_argument("--qasm", type=str, default=None, help="Path to an OpenQASM 2 or 3 file to execute")
    ap.add_argument("--shots", type=int, default=1024, help="Number of measurement shots")
    ap.add_argument("--max-bond-dim", type=int, default=10_000, help="Maximum MPS bond dimension chi")
    ap.add_argument("--parse-only", action="store_true", help="Parse QASM and report circuit/macro counts without simulating")
    ap.add_argument("--verbose", "-v", action="store_true", help="Log phase rounds, measurements, feed-forward, and arithmetic-macro progress")
    ap.add_argument("--progress-every", type=int, default=10000, help="In verbose mode, report every N expanded QASM gate calls inside arithmetic macros (0 disables periodic macro updates)")
    args = ap.parse_args()
    if args.qasm:
        with open(args.qasm, encoding="utf-8") as f:
            qc_in = QuantumCircuit.from_qasm(f.read())
        if args.verbose:
            n_macros = sum(1 for ins in qc_in.instructions if ins.kind == "gate_macro")
            print(
                f"[parse] loaded {args.qasm}: {qc_in.n_qubits} qubits, "
                f"{qc_in.n_cbits} classical bits, "
                f"{len(qc_in.instructions):,} top-level instructions, "
                f"{len(qc_in.gate_definitions)} gate definitions, "
                f"{n_macros} macro invocations",
                file=sys.stderr,
                flush=True,
            )
        if args.parse_only:
            n_macros = sum(1 for ins in qc_in.instructions if ins.kind == "gate_macro")
            print(json.dumps({
                "circuit_name": qc_in.name,
                "n_qubits": qc_in.n_qubits,
                "n_cbits": qc_in.n_cbits,
                "top_level_instructions": len(qc_in.instructions),
                "gate_definitions": len(qc_in.gate_definitions),
                "lazy_macro_invocations": n_macros,
                "message": "QASM parsed successfully; simulation was not started.",
            }, indent=2))
        else:
            sim_cli = QuantumSimulator(
                max_bond_dim=args.max_bond_dim,
                verbose=args.verbose,
                progress_every=args.progress_every,
            )
            res_cli = sim_cli.run(qc_in, shots=args.shots)
            print(json.dumps(res_cli.to_dict(), indent=2))
    else:
        run_self_test()
