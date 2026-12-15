"""Exact teacher distributions, step-by-step physical observables, and gate supervision."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from SMQLLM.gates import GATE_SPECS, gate_1q, gate_2q, gate_unitary_vec, QuantumSimulator

if TYPE_CHECKING:
    from SMQLLM.tokenizer import CircuitTokenizer

OBS_DIM = 8  # (<X>, <Y>, <Z>, <Z_q Z_{q+1}>, <X_q Z_{q+1}>, <Z_{q-1} X_q Z_{q+1}>, GHZ_cos, GHZ_sin)


def canonicalize_global_phase(psi: np.ndarray) -> np.ndarray:
    """Fix global phase so the largest-magnitude basis state has zero phase (real >= 0)."""
    psi = np.asarray(psi, dtype=np.complex128)
    if psi.size == 0:
        return psi
    idx = int(np.argmax(np.abs(psi)))
    ref = psi.flat[idx]
    if abs(ref) > 1e-12:
        psi = psi * np.exp(-1j * np.angle(ref))
    return np.ascontiguousarray(psi)


def teacher_amplitudes(
    circuit, n_qubits: int, sim=None, bit_order: str = "big", canonical_phase: bool = True
) -> np.ndarray:
    """Exact complex128 statevector amplitudes, index = bitstring with qubit 0 as MSB."""
    sim = sim or QuantumSimulator()
    sv = sim.run(circuit, shots=0).register.statevector()
    if hasattr(sv, "detach"):
        sv = sv.detach().cpu().numpy()
    psi = np.asarray(sv, dtype=np.complex128).reshape(-1)
    if psi.size != (1 << n_qubits):
        raise ValueError(f"statevector has {psi.size} amplitudes, expected 2^{n_qubits}")
    nrm = float(np.linalg.norm(psi))
    if nrm > 0:
        psi = psi / nrm
    if bit_order == "little":
        psi = psi.reshape([2] * n_qubits).transpose(list(range(n_qubits))[::-1]).reshape(-1)
    return canonicalize_global_phase(psi) if canonical_phase else np.ascontiguousarray(psi)


def teacher_probs(circuit, n_qubits: int, sim=None, bit_order: str = "big") -> np.ndarray:
    """Exact Born distribution, index = bitstring with qubit 0 as MSB."""
    sim = sim or QuantumSimulator()
    sv = sim.run(circuit, shots=0).register.statevector()
    if hasattr(sv, "detach"):
        sv = sv.detach().cpu().numpy()
    psi = np.asarray(sv).reshape(-1)
    if psi.size != (1 << n_qubits):
        raise ValueError(f"statevector has {psi.size} amplitudes, expected 2^{n_qubits}")
    p = np.abs(psi) ** 2
    s = float(p.sum())
    p = p / s if s > 0 else np.full_like(p, 1.0 / p.size)
    if bit_order == "little":
        p = p.reshape([2] * n_qubits).transpose(list(range(n_qubits))[::-1]).reshape(-1)
    return np.ascontiguousarray(p)


def _bloch_and_zz_from_psi(psi_t: np.ndarray, n: int) -> np.ndarray:
    """Compute 8 physical & stabilizer observables per qubit in O(n * 2^n), returning (n, 8) float32:
      0: <X_q>, 1: <Y_q>, 2: <Z_q>, 3: <Z_q Z_{q+1}>,
      4: <X_q Z_{q+1}> (2-body cluster stabilizer),
      5: <Z_{q-1} X_q Z_{q+1}> (3-body cluster stabilizer),
      6: Re(<prod_{j in sup} X_j>) (GHZ multi-qubit phase cos),
      7: Im-phase(<Y_q prod_{j != q} X_j>) (GHZ multi-qubit phase sin).
    """
    out = np.zeros((n, OBS_DIM), dtype=np.float32)
    psi_nd = psi_t.reshape([2] * n)
    prob = psi_nd.real ** 2 + psi_nd.imag ** 2
    axes_all = list(range(n))
    z_sign = np.array([1.0, -1.0], dtype=np.float64)

    for q in range(n):
        other = [a for a in axes_all if a != q]
        p_q = prob.sum(axis=tuple(other))
        out[q, 2] = float(p_q[0] - p_q[1])  # <Z_q>

        psi_xq = np.flip(psi_nd, axis=q)
        ov_xq = (psi_nd.conj() * psi_xq).real
        out[q, 0] = float(ov_xq.sum())  # <X_q>

        psi_q = np.moveaxis(psi_nd, q, 0).reshape(2, -1)
        c01 = np.vdot(psi_q[0], psi_q[1])
        out[q, 1] = float(2.0 * c01.imag)  # <Y_q>

        qn = (q + 1) % n
        qp = (q - 1) % n
        if qn != q:
            other2 = [a for a in axes_all if a != q and a != qn]
            p_qq = prob.sum(axis=tuple(other2)) if other2 else prob
            out[q, 3] = float(p_qq[0, 0] + p_qq[1, 1] - p_qq[0, 1] - p_qq[1, 0])
            ov_qz = ov_xq.sum(axis=tuple(other2)) if other2 else ov_xq
            ax_qn_in_pair = 1 if q < qn else 0
            out[q, 4] = float(np.tensordot(ov_qz, z_sign, axes=([ax_qn_in_pair], [0])).sum())
        else:
            out[q, 3] = 1.0
            out[q, 4] = out[q, 0]

        if n >= 3:
            shape_qp = [1] * n
            shape_qp[qp] = 2
            shape_qn = [1] * n
            shape_qn[qn] = 2
            w_z = z_sign.reshape(shape_qp) * z_sign.reshape(shape_qn)
            out[q, 5] = float((ov_xq * w_z).sum())
        else:
            out[q, 5] = out[q, 4]

    sup_qs = [q for q in range(n) if abs(out[q, 2]) < 0.95]
    if len(sup_qs) >= 2:
        sl = [slice(None)] * n
        for q in sup_qs:
            sl[q] = slice(None, None, -1)
        psi_flip_sup = psi_nd[tuple(sl)]
        ov_sup = psi_nd.conj() * psi_flip_sup
        ghz_cos = float(ov_sup.real.sum())
        for q in sup_qs:
            out[q, 6] = ghz_cos
            shape_q = [1] * n
            shape_q[q] = 2
            out[q, 7] = float((ov_sup.imag * z_sign.reshape(shape_q)).sum())
    return out


def teacher_step_trajectory(
    ops: list[tuple[str, tuple[int, ...], tuple[float, ...]]],
    n_qubits: int,
    bit_order: str = "big",
) -> tuple[np.ndarray, np.ndarray]:
    """Fast exact step-by-step statevector evolution for n <= 14.
    Returns:
      step_obs: (T, n_qubits, OBS_DIM) float32 after each gate step
      final_probs: (2^n,) float32 exact Born distribution after the final gate
    """
    psi = np.zeros([2] * n_qubits, dtype=np.complex128)
    psi[(0,) * n_qubits] = 1.0 + 0.0j
    T = len(ops)
    step_obs = np.zeros((T, n_qubits, OBS_DIM), dtype=np.float32)
    for t, (name, qs, ps) in enumerate(ops):
        up = "I" if name == "ID" else ("U3" if name == "U" else name)
        if len(qs) == 1:
            q = qs[0]
            U = gate_1q(up, ps).detach().cpu().numpy()
            psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [q])), 0, q)
        elif len(qs) == 2:
            q0, q1 = qs
            U = gate_2q(up, ps).detach().cpu().numpy()
            psi = np.moveaxis(np.tensordot(U, psi, axes=([2, 3], [q0, q1])), [0, 1], [q0, q1])
        step_obs[t] = _bloch_and_zz_from_psi(psi, n_qubits)
    if bit_order == "little":
        psi = psi.transpose(list(range(n_qubits))[::-1])
    p = (np.abs(psi.reshape(-1)) ** 2).astype(np.float32)
    s = float(p.sum())
    p = p / s if s > 0 else np.full_like(p, 1.0 / p.size)
    return np.ascontiguousarray(step_obs), np.ascontiguousarray(p)


def teacher_samples(circuit, n_qubits: int, shots: int, sim=None, seed: int = 0) -> np.ndarray:
    """Teacher bitstrings from the MPS backend (bit j = qubit j), no 2^n statevector."""
    sim = sim or QuantumSimulator()
    res = sim.run(circuit, shots=int(shots), seed=int(seed))
    rows = []
    for bstr, count in res.counts.items():
        if len(bstr) != n_qubits:
            continue
        bits = (np.frombuffer(bstr.encode("ascii"), dtype=np.uint8) - ord("0")).astype(np.uint8)
        rows.append(np.tile(bits[None, :], (int(count), 1)))
    if not rows:
        return np.zeros((0, n_qubits), dtype=np.uint8)
    return np.concatenate(rows, axis=0)


def sample_teacher_gate_ops(
    tok: "CircuitTokenizer",
    rng: np.random.Generator,
    reps_per_gate: int = 2,
    device: str = "cpu",
) -> dict:
    """Sample a balanced teacher batch of all 1-qubit and 2-qubit quantum operations across random continuous angles."""
    gids, params, u_tgts, is_2q = [], [], [], []
    for gname, (arity, npar) in GATE_SPECS.items():
        if arity not in (1, 2) or gname not in tok.token_to_id:
            continue
        gid = tok.token_to_id[gname]
        n_rep = reps_per_gate if npar > 0 else 1
        for _ in range(n_rep):
            ps = [float(x) for x in rng.uniform(-2 * math.pi, 2 * math.pi, size=npar)]
            par_row = [0.0, 0.0, 0.0]
            for j, p in enumerate(ps[:3]):
                par_row[j] = p
            gids.append(gid)
            params.append(par_row)
            u_tgts.append(gate_unitary_vec(gname, ps))
            is_2q.append(arity == 2)
    return {
        "op_gids": torch.tensor(gids, dtype=torch.long, device=device),
        "op_params": torch.tensor(params, dtype=torch.float32, device=device),
        "op_u_tgt": torch.from_numpy(np.stack(u_tgts)).to(device=device, dtype=torch.float32),
        "op_is_2q": torch.tensor(is_2q, dtype=torch.bool, device=device),
    }
