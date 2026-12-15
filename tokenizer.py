"""Circuit tokenizer and token-stream formatting."""

from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np

from SMQLLM.gates import (
    GATE_SPECS,
    circuit_num_qubits,
    extract_gate_ops_ccx,
    gate_unitary_vec,
    is_gate_instruction,
    iter_gate_ops,
    iter_simplified_ops,
    norm_gate_name,
)


class CircuitTokenizer:
    SPECIAL = ("PAD", "BOS", "SEP", "M0", "M1", "ANGLE")

    def __init__(self, max_qubits: int = 16, extra_gates: Sequence[str] = ()) -> None:
        self.max_qubits = int(max_qubits)
        self.extra_gates = tuple(norm_gate_name(g) for g in extra_gates)
        names = list(self.SPECIAL) + list(GATE_SPECS)
        names += [g for g in self.extra_gates if g not in GATE_SPECS]
        names += [f"Q{q}" for q in range(self.max_qubits)]
        names += [f"N{n}" for n in range(1, self.max_qubits + 1)]
        self.id_to_token = names
        self.token_to_id = {t: i for i, t in enumerate(names)}
        self.vocab_size = len(names)
        g = self.token_to_id
        self.pad, self.bos, self.sep = g["PAD"], g["BOS"], g["SEP"]
        self.m0, self.m1, self.angle = g["M0"], g["M1"], g["ANGLE"]

    def to_dict(self) -> dict:
        return {"max_qubits": self.max_qubits, "extra_gates": list(self.extra_gates)}

    @classmethod
    def from_dict(cls, d: dict) -> "CircuitTokenizer":
        return cls(d["max_qubits"], d.get("extra_gates", ()))

    def _ensure_qubits(self, n: int) -> None:
        """Dynamically extend Q<q> and N<n> tokens if a circuit has more than max_qubits."""
        if n <= self.max_qubits:
            return
        for q in range(self.max_qubits, n):
            tok = f"Q{q}"
            if tok not in self.token_to_id:
                self.token_to_id[tok] = len(self.id_to_token)
                self.id_to_token.append(tok)
        for k in range(self.max_qubits + 1, n + 1):
            tok = f"N{k}"
            if tok not in self.token_to_id:
                self.token_to_id[tok] = len(self.id_to_token)
                self.id_to_token.append(tok)
        self.max_qubits = n

    def encode_prefix(self, circuit, n_qubits: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """-> (token ids, per-token angle values) for ``BOS N<n> gates... SEP``."""
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        if n < 1:
            raise ValueError(f"n_qubits={n} must be >= 1")
        self._ensure_qubits(n)
        ids = [self.bos, self.token_to_id[f"N{n}"]]
        ang = [0.0, 0.0]
        for ins in circuit.instructions:
            if not is_gate_instruction(ins):
                continue
            name = norm_gate_name(ins.name)
            tid = self.token_to_id.get(name)
            if tid is None or name in self.SPECIAL:
                raise ValueError(
                    f"gate '{ins.name}' is not in the vocabulary; add it with extra_gates / --extra-gates"
                )
            ids.append(tid)
            ang.append(0.0)
            for q in ins.qubits:
                q = int(q)
                if not 0 <= q < n:
                    raise ValueError(f"gate {name} acts on qubit {q}, outside 0..{n - 1}")
                ids.append(self.token_to_id[f"Q{q}"])
                ang.append(0.0)
            for p in getattr(ins, "params", None) or ():
                ids.append(self.angle)
                ang.append(float(p))
        ids.append(self.sep)
        ang.append(0.0)
        return np.asarray(ids, dtype=np.int32), np.asarray(ang, dtype=np.float32)

    def iter_gate_tokens(
        self,
        circuit,
        n_qubits: int | None = None,
        *,
        simplify: bool = True,
        window: int | None = None,
    ):
        """Yield each primitive gate as ``(gate_id, name, qubits, params)`` tokens."""
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        if n < 1:
            raise ValueError(f"n_qubits={n} must be >= 1")
        self._ensure_qubits(n)
        ops = iter_gate_ops(circuit, n)
        if simplify:
            ops = iter_simplified_ops(ops, 0 if window is None else int(window))
        for name, qs, ps in ops:
            gid = self.token_to_id.get(name)
            if gid is None:
                raise ValueError(
                    f"gate '{name}' is not in the vocabulary; "
                    "add it with extra_gates / --extra-gates"
                )
            yield gid, name, tuple(int(q) for q in qs), tuple(float(p) for p in ps)

    def tokenize_circuit(
        self,
        circuit,
        n_qubits: int | None = None,
        *,
        simplify: bool = True,
        window: int | None = None,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """Tokenize a circuit directly into ``(n, gate_ids, qubits, params)`` arrays."""
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        if n < 1:
            raise ValueError(f"n_qubits={n} must be >= 1")
        self._ensure_qubits(n)
        ops = iter_gate_ops(circuit, n)
        if simplify:
            ops = iter_simplified_ops(ops, 0 if window is None else int(window))
        token_to_id = self.token_to_id
        gids: list[int] = []
        q0s: list[int] = []
        q1s: list[int] = []
        p0s: list[float] = []
        p1s: list[float] = []
        p2s: list[float] = []
        for name, qs, ps in ops:
            gid = token_to_id.get(name)
            if gid is None:
                raise ValueError(
                    f"gate '{name}' is not in the vocabulary; "
                    "add it with extra_gates / --extra-gates"
                )
            gids.append(gid)
            q0s.append(int(qs[0]) if len(qs) > 0 else -1)
            q1s.append(int(qs[1]) if len(qs) > 1 else -1)
            p0s.append(float(ps[0]) if len(ps) > 0 else 0.0)
            p1s.append(float(ps[1]) if len(ps) > 1 else 0.0)
            p2s.append(float(ps[2]) if len(ps) > 2 else 0.0)
        G = len(gids)
        gid_arr = np.asarray(gids, dtype=np.int32)
        qarr = np.empty((G, 2), dtype=np.int32)
        qarr[:, 0] = q0s
        qarr[:, 1] = q1s
        parr = np.empty((G, 3), dtype=np.float32)
        parr[:, 0] = p0s
        parr[:, 1] = p1s
        parr[:, 2] = p2s
        return n, gid_arr, qarr, parr

    def decode_ops_from_prefix(
        self, ids: np.ndarray, ang: np.ndarray
    ) -> tuple[int, list[tuple[str, tuple[int, ...], tuple[float, ...]]]]:
        """Reconstruct (n_qubits, primitive 1q/2q ops) from a serialized prefix ``BOS N<n> ... SEP``."""
        n = 1
        raw_ops: list[tuple[str, list[int], list[float]]] = []
        for t, a in zip(ids, ang):
            name = self.id_to_token[int(t)]
            if name in ("BOS", "SEP", "PAD", "M0", "M1"):
                continue
            if re.fullmatch(r"N\d+", name):
                n = int(name[1:])
            elif re.fullmatch(r"Q\d+", name):
                if raw_ops:
                    raw_ops[-1][1].append(int(name[1:]))
            elif name == "ANGLE":
                if raw_ops:
                    raw_ops[-1][2].append(float(a))
            else:
                raw_ops.append((name, [], []))
        ops: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = []
        for gname, qs, ps in raw_ops:
            qt = tuple(qs)
            pt = tuple(ps)
            if len(qt) == 3 and gname == "CCX":
                ops.extend(extract_gate_ops_ccx(*qt))
            elif len(qt) == 3 and gname == "CSWAP":
                c, q1, q2 = qt
                ops.append(("CX", (q2, q1), ()))
                ops.extend(extract_gate_ops_ccx(c, q1, q2))
                ops.append(("CX", (q2, q1), ()))
            else:
                ops.append((gname, qt, pt))
        return n, ops

    def encode_ops_arrays(
        self, ops: list[tuple[str, tuple[int, ...], tuple[float, ...]]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert primitive 1q/2q ops into structured step arrays:
        gate_ids: (G,) int32, qubits: (G, 2) int32 (-1 padded), params: (G, 3) float32, unitaries: (G, 32) float32.
        """
        G = len(ops)
        gids = np.zeros(G, dtype=np.int32)
        qarr = np.full((G, 2), -1, dtype=np.int32)
        parr = np.zeros((G, 3), dtype=np.float32)
        uarr = np.zeros((G, 32), dtype=np.float32)
        for i, (gname, qs, ps) in enumerate(ops):
            gids[i] = self.token_to_id.get(gname, self.pad)
            for j, q in enumerate(qs[:2]):
                qarr[i, j] = int(q)
            for j, p in enumerate(ps[:3]):
                parr[i, j] = float(p)
            uarr[i] = gate_unitary_vec(gname, ps)
        return gids, qarr, parr, uarr


def describe_prefix(tok: CircuitTokenizer, ids: np.ndarray, ang: np.ndarray) -> str:
    entries: list[list] = []
    for t, a in zip(ids, ang):
        name = tok.id_to_token[int(t)]
        if name in ("BOS", "SEP", "PAD") or re.fullmatch(r"N\d+", name):
            continue
        if re.fullmatch(r"Q\d+", name):
            entries[-1][1].append(name.lower())
        elif name == "ANGLE":
            entries[-1][2].append(f"{float(a) / math.pi:.3f}pi")
        else:
            entries.append([name, [], []])
    return "; ".join(
        f"{g}{'(' + ','.join(p) + ')' if p else ''} {' '.join(q)}" for g, q, p in entries
    )
