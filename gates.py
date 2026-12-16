"""Gate catalogue, circuit helpers, decomposition, and inverse-pair simplification."""

from __future__ import annotations

from collections import deque
from itertools import islice
import math
import os
from typing import Iterable, Sequence

import numpy as np

from .utils import default_device
from .smq_transformer import (
    Instruction,
    QuantumCircuit,
    QuantumSimulator,
    gate_1q,
    gate_2q,
)

# name -> (number of qubits, number of continuous parameters)
GATE_SPECS: dict[str, tuple[int, int]] = {
    "ID": (1, 0), "H": (1, 0), "X": (1, 0), "Y": (1, 0), "Z": (1, 0),
    "S": (1, 0), "SDG": (1, 0), "T": (1, 0), "TDG": (1, 0),
    "SX": (1, 0), "SXDG": (1, 0),
    "RX": (1, 1), "RY": (1, 1), "RZ": (1, 1), "P": (1, 1), "U": (1, 3),
    "CX": (2, 0), "CY": (2, 0), "CZ": (2, 0), "CH": (2, 0),
    "SWAP": (2, 0), "ISWAP": (2, 0),
    "CP": (2, 1), "CRX": (2, 1), "CRY": (2, 1), "CRZ": (2, 1),
    "RZZ": (2, 1), "RXX": (2, 1), "RYY": (2, 1),
    "CCX": (3, 0), "CSWAP": (3, 0),
}

GATE_ALIASES = {
    "CNOT": "CX", "I": "ID", "IDENTITY": "ID", "PHASE": "P", "U3": "U",
    "TOFFOLI": "CCX", "FREDKIN": "CSWAP", "CPHASE": "CP",
}


def norm_gate_name(name: str) -> str:
    n = str(name).strip().upper()
    return GATE_ALIASES.get(n, n)


def is_gate_instruction(ins) -> bool:
    kind = getattr(ins, "kind", "")
    kind = str(getattr(kind, "value", kind)).lower()
    return "gate" in kind


def circuit_num_qubits(qc) -> int:
    for attr in ("num_qubits", "n_qubits", "nqubits", "n_q"):
        v = getattr(qc, attr, None)
        if isinstance(v, (int, np.integer)) and int(v) > 0:
            return int(v)
    q = getattr(qc, "qubits", None)
    if q is not None and not callable(q):
        try:
            return len(q)
        except TypeError:
            pass
    mx = -1
    for ins in qc.instructions:
        for x in ins.qubits:
            mx = max(mx, int(x))
    if mx < 0:
        raise ValueError("cannot determine the number of qubits; pass n_qubits explicitly")
    return mx + 1


_CALL_STYLE: dict[str, str] = {}  # gate -> "params_first" | "qubits_first"


def apply_gate(qc, name: str, qubits: Sequence[int], params: Sequence[float] = ()) -> None:
    mname = "u3" if name == "U" else name.lower()
    fn = getattr(qc, mname)
    style = _CALL_STYLE.get(name, "params_first")
    args = (*params, *qubits) if style == "params_first" else (*qubits, *params)
    fn(*args)


def probe_gates(names: Iterable[str] | None = None, verbose: bool = True) -> list[str]:
    """Find which catalogue gates the installed QuantumCircuit/QuantumSimulator
    supports, and whether parameters come before or after the qubit arguments."""
    sim = QuantumSimulator()
    ok: list[str] = []
    bad: list[str] = []
    for name in (list(names) if names is not None else list(GATE_SPECS)):
        arity, npar = GATE_SPECS[name]
        qubits = [2, 0, 1][:arity]
        params = [0.37, -0.81, 1.23][:npar]
        found = None
        mname = "u3" if name == "U" else name.lower()
        for style in ("params_first", "qubits_first"):
            try:
                qc = QuantumCircuit(3, 3)
                args = (*params, *qubits) if style == "params_first" else (*qubits, *params)
                getattr(qc, mname)(*args)
                gates = [i for i in qc.instructions if is_gate_instruction(i)]
                if not gates:
                    continue
                if len(gates) == 1:
                    if norm_gate_name(gates[0].name) != name:
                        continue
                    g = gates[0]
                    gp = [float(p) for p in (getattr(g, "params", None) or ())]
                    if sorted(int(q) for q in g.qubits) != sorted(qubits):
                        continue
                    if npar and (len(gp) != npar or not np.allclose(gp, params, atol=1e-6)):
                        continue
                reg = sim.run(qc, shots=0).register
                reg.statevector()
                found = style
                break
            except Exception:
                continue
        if found is None:
            bad.append(name)
        else:
            _CALL_STYLE[name] = found
            ok.append(name)
    if verbose:
        print(f"gate probe: {len(ok)} usable gates: {' '.join(ok)}")
        if bad:
            print(f"gate probe: unsupported by this simulator (skipped in random corpus): {' '.join(bad)}")
    if not ok:
        raise RuntimeError("no gate in the catalogue could be built/run with smq_transformer")
    return ok


def gate_unitary_vec(name: str, params: Sequence[float] = ()) -> np.ndarray:
    """Return a 32-float vector encoding the exact 1q (2x2) or 2q (4x4) unitary matrix (real, imag)."""
    up = norm_gate_name(name)
    if up == "ID":
        up = "I"
    elif up == "U":
        up = "U3"
    ar = GATE_SPECS.get(norm_gate_name(name), (1, 0))[0]
    p = tuple(float(x) for x in params)
    vec = np.zeros(32, dtype=np.float32)
    if ar == 1:
        u = gate_1q(up, p).detach().cpu().numpy().reshape(-1)  # 4 complex entries
        vec[:4] = u.real.astype(np.float32)
        vec[4:8] = u.imag.astype(np.float32)
    elif ar == 2:
        u = gate_2q(up, p).detach().cpu().numpy().reshape(-1)  # 16 complex entries
        vec[:16] = u.real.astype(np.float32)
        vec[16:32] = u.imag.astype(np.float32)
    return vec


def extract_gate_ops_ccx(c1: int, c2: int, t: int) -> list[tuple[str, tuple[int, ...], tuple[float, ...]]]:
    return [
        ("H", (t,), ()), ("CX", (c2, t), ()), ("TDG", (t,), ()), ("CX", (c1, t), ()),
        ("T", (t,), ()), ("CX", (c2, t), ()), ("TDG", (t,), ()), ("CX", (c1, t), ()),
        ("T", (c2,), ()), ("T", (t,), ()), ("H", (t,), ()), ("CX", (c1, c2), ()),
        ("T", (c1,), ()), ("TDG", (c2,), ()), ("CX", (c1, c2), ()),
    ]


def iter_gate_ops(circuit, n_qubits: int):
    """Yield primitive 1q/2q gate operations lazily, in execution order.

    Unlike ``extract_gate_ops`` this never materializes the full op list, so a
    lazy QASM instruction stream can be encoded and evolved gate-by-gate.
    """
    for ins in circuit.instructions:
        if not is_gate_instruction(ins):
            continue
        name = norm_gate_name(ins.name)
        qs = tuple(int(q) for q in ins.qubits)
        for q in qs:
            if not 0 <= q < n_qubits:
                raise ValueError(f"gate {name} acts on qubit {q}, outside 0..{n_qubits - 1}")
        ps = tuple(float(p) for p in (getattr(ins, "params", None) or ()))
        if len(qs) == 3 and name == "CCX":
            c1, c2, t = qs
            yield from extract_gate_ops_ccx(c1, c2, t)
        elif len(qs) == 3 and name == "CSWAP":
            c, q1, q2 = qs
            yield ("CX", (q2, q1), ())
            yield from extract_gate_ops_ccx(c, q1, q2)
            yield ("CX", (q2, q1), ())
        else:
            yield (name, qs, ps)


def extract_gate_ops(circuit, n_qubits: int) -> list[tuple[str, tuple[int, ...], tuple[float, ...]]]:
    """Extract primitive 1q/2q gate operations in execution order."""
    return list(iter_gate_ops(circuit, n_qubits))


def count_gate_ops(circuit) -> int:
    """Number of primitive 1q/2q ops produced by ``iter_gate_ops`` without expanding them."""
    pc = getattr(circuit, "primitive_count", None)
    if pc is not None:
        return int(pc)
    total = 0
    for ins in circuit.instructions:
        if not is_gate_instruction(ins):
            continue
        name = norm_gate_name(ins.name)
        if name == "CCX":
            total += 15
        elif name == "CSWAP":
            total += 17
        else:
            total += 1
    return total


# ---------------------------------------------------------------------------
# Inverse-pair gate simplification
# ---------------------------------------------------------------------------

_SELF_INV_1Q = {"H", "X", "Y", "Z", "ID"}
_INV_PAIR_1Q = {"S": "SDG", "SDG": "S", "T": "TDG", "TDG": "T", "SX": "SXDG", "SXDG": "SX"}
_ROT_1Q = {"RX", "RY", "RZ", "P"}
_SELF_INV_2Q = {"CX", "CY", "CZ", "SWAP"}
_ROT_2Q = {"CP", "CRZ", "CRX", "CRY", "RZZ", "RXX", "RYY"}


def _angles_negate(a: float, b: float) -> bool:
    s = (float(a) + float(b)) % (2.0 * math.pi)
    return min(s, 2.0 * math.pi - s) < 1e-9


def _is_ccx_block(op) -> bool:
    # _phase_blocks verifies all 15 primitives. The 17-gate H CCX H is CCZ.
    return op[0] == "_PHASE_BLOCK" and len(op[2]) == 15


def _is_inverse_gate(prev, cur) -> bool:
    pname, pqs, pps = prev
    cname, cqs, cps = cur
    if pname == "_PHASE_BLOCK":
        if _is_ccx_block(prev) and _is_ccx_block(cur):
            # The two controls are interchangeable, the target is fixed.
            return pqs == cqs or pqs == (cqs[1], cqs[0], cqs[2])
        # Never confuse a protected CCZ with a CCX on the same wires.
        return prev == cur
    if tuple(pqs) != tuple(cqs):
        return False
    if len(pqs) == 1:
        if pname in _SELF_INV_1Q:
            return cname == pname
        if pname in _INV_PAIR_1Q:
            return cname == _INV_PAIR_1Q[pname]
        if pname in _ROT_1Q:
            return cname == pname and len(pps) == 1 and len(cps) == 1 and _angles_negate(pps[0], cps[0])
        if pname == "U":
            return (
                cname == "U" and len(pps) == 3 and len(cps) == 3
                and _angles_negate(pps[0], cps[0])
                and _angles_negate(pps[1], cps[2])
                and _angles_negate(pps[2], cps[1])
            )
        return False
    if pname in _SELF_INV_2Q:
        return cname == pname
    if pname in _ROT_2Q:
        return cname == pname and len(pps) == 1 and len(cps) == 1 and _angles_negate(pps[0], cps[0])
    return False


def simplify_gate_ops(ops):
    return list(iter_simplified_ops(ops, window=0))


def _wire_basis(op, q):
    """Pauli basis in which this operator is diagonal on wire q, if known."""
    name, wires, params = op
    if name in ("CZ", "CP", "Z", "RZ", "S", "SDG", "T", "TDG"):
        return "Z"
    if name in ("X", "RX", "SX", "SXDG"):
        return "X"
    if name == "CX" or name == "_PHASE_BLOCK":
        # The protected H CCX H block is a CCZ.
        return "Z" if q != wires[-1] or len(params) == 17 else "X"
    return None


STREAM_SIMPLIFY_WINDOW = int(os.environ.get("SMQ_STREAM_SIMPLIFY_WINDOW", "16384"))
_BLOCK_LOOKAHEAD = 17  # H, the 15 Toffoli primitives, H


class _StreamingSimplifier:
    """Incremental ``simplify_gate_ops`` with a bounded look-back window."""

    __slots__ = ("window", "slots", "alive", "per_q", "next_slot", "_first_removed")

    def __init__(self, window: int = STREAM_SIMPLIFY_WINDOW) -> None:
        self.window = int(window)
        self.slots: dict[int, tuple] = {}
        self.alive: dict[int, None] = {}
        self.per_q: dict[int, list[int]] = {}
        self.next_slot = 0
        self._first_removed: int | None = None

    def _clean(self, q: int) -> list[int]:
        st = self.per_q.get(q)
        if st:
            alive = self.alive
            while st and st[-1] not in alive:
                st.pop()
        return st or []

    def _inverse(self, cur):
        """Find a cancellable slot and the parity of target Z gates crossed."""
        candidate = None
        target = cur[1][-1] if cur[0] == "CX" or _is_ccx_block(cur) else None
        kickback = False
        # Start on the shortest stack so a fresh target of a common control
        # immediately rules out cancellation.
        for q in sorted(cur[1], key=lambda q: len(self.per_q.get(q, ()))):
            basis = _wire_basis(cur, q)
            for sid in reversed(self._clean(q)):
                prev = self.slots.get(sid)
                if prev is None:
                    continue
                if q == target and prev[0] == "Z":
                    # CCX Z_t CCX = Z_t CZ_ab and CX Z_t CX = Z_t Z_a.
                    # Leave Z_t in place. All other crossed gates must
                    # commute with the controlled X and the control phase.
                    kickback = not kickback
                    continue
                if _is_inverse_gate(prev, cur):
                    # Crossing a controlled gate must also preserve global
                    # phase. A lone 2*pi spin rotation contributes a minus.
                    if (sid != self.per_q[q][-1] and cur[0] in ("RX", "RZ")
                            and prev[2][0] != -cur[2][0]):
                        return None
                    if candidate is not None and candidate != sid:
                        return None
                    candidate = sid
                    break
                # A surviving Z can sit between diagonal inverses on one wire.
                if basis == "Z" and prev[0] == "Z":
                    continue
                if basis is None or prev[1] == cur[1] or _wire_basis(prev, q) != basis:
                    return None
            else:
                return None
        return (candidate, kickback) if candidate is not None else None

    def _insert(self, op) -> None:
        name, qs, ps = op
        cur = (name, tuple(qs), tuple(ps))
        qset = cur[1]
        match = self._inverse(cur)
        if match is not None:
            cand, kickback = match
            del self.alive[cand]
            del self.slots[cand]
            if self._first_removed is None or cand < self._first_removed:
                self._first_removed = cand
            if kickback:
                self._insert(("Z" if name == "CX" else "CZ", qset[:-1], ()))
        else:
            sid = self.next_slot
            self.next_slot += 1
            self.slots[sid] = cur
            self.alive[sid] = None
            for q in qset:
                self.per_q.setdefault(int(q), []).append(sid)

    def _settle(self) -> None:
        # A cancellation can leave earlier gates adjacent, e.g. two Zs
        # stranded by kickback. Each changed pass removes at least one
        # primitive, even when it also inserts a control phase.
        while self._first_removed is not None:
            first = self._first_removed
            self._first_removed = None
            # Replay only the affected suffix, including enough preceding
            # blocks for a new pattern spanning the gap. The intact prefix
            # stays indexed, so a match can still reach any earlier wire.
            pending = deque()
            overlap = 0
            while self.alive and overlap < _BLOCK_LOOKAHEAD - 1:
                sid, _ = self.alive.popitem()
                item = self.slots.pop(sid)
                for q in item[1]:
                    self._clean(q)
                pending.appendleft(item)
                if sid < first:
                    overlap += 1
            primitives = (op for item in pending for op in _expand_block(item))
            for op in _controlled_phases(_phase_blocks(primitives)):
                self._insert(op)

    def push(self, op) -> list:
        self._insert(op)
        emit: list = []
        if self.window > 0:
            alive = self.alive
            if len(alive) > self.window:
                # Once emitted, a gate cannot be revisited by a later pass.
                self._settle()
            while len(alive) > self.window:
                oldest = next(iter(alive))
                emit.append(self.slots.pop(oldest))
                del alive[oldest]
            if self.next_slot > 1024 and self.next_slot % 4096 == 0:
                self._compact()
        return emit

    def _compact(self) -> None:
        alive = self.alive
        slots = self.slots
        per_q: dict[int, list[int]] = {}
        for sid in alive:
            for q in slots[sid][1]:
                per_q.setdefault(int(q), []).append(sid)
        self.per_q = per_q

    def flush(self) -> list:
        self._settle()
        out = [self.slots[sid] for sid in self.alive]
        self.slots.clear()
        self.alive.clear()
        for st in self.per_q.values():
            st.clear()
        self.per_q.clear()
        return out


def _controlled_phases(blocks):
    """Expose H(target) CX H(target) as CZ after protecting Toffoli blocks."""
    pending = deque()
    for op in blocks:
        pending.append(op)
        if len(pending) == 3:
            first, middle, last = pending
            if (first[0] == "H" and first == last and middle[0] == "CX"
                    and first[1][0] == middle[1][1]):
                yield "CZ", middle[1], ()
                pending.clear()
            else:
                yield pending.popleft()
    yield from pending


def iter_simplified_ops(ops, window: int = STREAM_SIMPLIFY_WINDOW):
    """Simplify to a fixed point within the live window, or globally for window=0."""
    simplifier = _StreamingSimplifier(window)
    for op in _controlled_phases(_phase_blocks(ops)):
        for item in simplifier.push(op):
            yield from _expand_block(item)
    for item in simplifier.flush():
        yield from _expand_block(item)


def _expand_block(item):
    if item[0] == "_PHASE_BLOCK":
        yield from item[2]
    else:
        yield item


def _phase_blocks(ops):
    """Protect both CCX and H CCX H using at most 17 primitive lookahead slots."""
    source = iter(ops)
    pending = deque(islice(source, _BLOCK_LOOKAHEAD))
    while pending:
        if pending[0][0] == "H" and len(pending) >= 15:
            for j in (1, 0):
                if (len(pending) < 15 + 2*j or pending[j + 1][0] != "CX"
                        or pending[j + 3][0] != "CX"):
                    continue
                t = pending[0][1][0]
                wires = (pending[j + 3][1][0], pending[j + 1][1][0], t)
                body = extract_gate_ops_ccx(*wires)
                if j:
                    body = [pending[0], *body, pending[0]]
                if all(a == b for a, b in zip(body, pending)):
                    yield "_PHASE_BLOCK", wires, tuple(pending.popleft() for _ in body)
                    break
            else:
                yield pending.popleft()
        else:
            yield pending.popleft()
        pending.extend(islice(source, _BLOCK_LOOKAHEAD - len(pending)))
