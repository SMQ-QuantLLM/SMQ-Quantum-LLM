"""Random and structured quantum circuit generation, corpus caching, and batching."""

from __future__ import annotations

import math
import os
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from SMQLLM.gates import (
    GATE_SPECS,
    QuantumCircuit,
    QuantumSimulator,
    apply_gate,
    circuit_num_qubits,
    extract_gate_ops,
)
from SMQLLM.qasm import circuit_from_qasm
from SMQLLM.teacher import (
    OBS_DIM,
    sample_teacher_gate_ops,
    teacher_probs,
    teacher_samples,
    teacher_step_trajectory,
)
from SMQLLM.tokenizer import CircuitTokenizer
from SMQLLM.utils import CKPT_FORMAT


@dataclass
class GenConfig:
    min_qubits: int = 2
    max_qubits: int = 120
    min_gates: int = 1
    max_gates: int = 40
    structured_fraction: float = 0.4  # share of GHZ/QFT/Grover/interference/discrete-angle circuits


ARITY_WEIGHTS = {1: 0.55, 2: 0.40, 3: 0.05}
_PHASE_ANGLES = [k * math.pi / 4 for k in range(-8, 9)]


def random_circuit(
    n: int, n_gates: int, rng: np.random.Generator, pool: dict[int, list[str]]
):
    qc = QuantumCircuit(n, n)
    arities = [a for a in (1, 2, 3) if a <= n and pool.get(a)]
    w = np.array([ARITY_WEIGHTS[a] for a in arities], dtype=np.float64)
    w /= w.sum()
    for _ in range(n_gates):
        a = arities[int(rng.choice(len(arities), p=w))]
        name = pool[a][int(rng.integers(len(pool[a])))]
        qubits = [int(q) for q in rng.choice(n, size=a, replace=False)]
        npar = GATE_SPECS[name][1]
        params = [float(x) for x in rng.uniform(-2 * math.pi, 2 * math.pi, size=npar)]
        apply_gate(qc, name, qubits, params)
    return qc


def _structured_ops(n: int, rng: np.random.Generator, has: set[str], max_gates: int):
    ops: list[tuple[str, list[int], list[float]]] = []

    def add(name: str, qs, ps=()) -> None:
        if name in has:
            ops.append((name, [int(q) for q in qs], [float(x) for x in ps]))

    def phase(q: int) -> None:
        r = rng.random()
        ang = (
            float(rng.choice(_PHASE_ANGLES))
            if rng.random() < 0.5
            else float(rng.uniform(-2 * math.pi, 2 * math.pi))
        )
        if "RZ" in has and r < 0.4:
            add("RZ", [q], [ang])
        elif "P" in has and r < 0.7:
            add("P", [q], [ang])
        else:
            opts = [g for g in ("T", "S", "Z", "TDG", "SDG") if g in has]
            if opts:
                add(opts[int(rng.integers(len(opts)))], [q])

    def mcz() -> None:
        if n == 2:
            add("CZ", [0, 1])
        elif "CCX" in has:
            add("H", [2])
            add("CCX", [0, 1, 2])
            add("H", [2])

    def prep_x(prob: float) -> None:
        for q in range(n):
            if rng.random() < prob:
                add("X", [q])

    kind = (
        "ghz",
        "ghz_phase",
        "cluster",
        "layered",
        "interference",
        "qft",
        "grover",
        "discrete",
    )[int(rng.integers(8))]
    order = [int(q) for q in rng.permutation(n)]
    if kind == "ghz":
        prep_x(0.2)
        k = int(rng.integers(2, n + 1))
        sel = order[:k]
        add("H", [sel[0]])
        star = rng.random() < 0.5
        for i in range(1, k):
            add("CX", [sel[0] if star else sel[i - 1], sel[i]])
        if rng.random() < 0.5:
            phase(int(rng.choice(sel)))
        if rng.random() < 0.5:
            add("H", [int(rng.choice(sel))])
    elif kind == "ghz_phase":
        k = int(rng.integers(2, n + 1))
        sel = sorted(order[:k]) if rng.random() < 0.6 else order[:k]
        uncompute = rng.random() < 0.5
        if not uncompute and rng.random() < 0.25:
            add("X", [int(rng.choice(sel))])
        add("H", [sel[0]])
        star = rng.random() < 0.4
        cx_pairs = [(sel[0] if star else sel[i - 1], sel[i]) for i in range(1, k)]
        for c, t in cx_pairs:
            add("CX", [c, t])
        n_ph = 1 if uncompute else int(rng.integers(1, min(k, 3) + 1))
        for q in rng.choice(sel, size=n_ph, replace=False):
            phase(int(q))
        if uncompute:
            for c, t in reversed(cx_pairs):
                add("CX", [c, t])
            add("H", [sel[0]])
        else:
            for q in sel:
                add("H", [int(q)])
    elif kind == "cluster":
        k = int(rng.integers(2, n + 1))
        sel = sorted(order[:k]) if rng.random() < 0.7 else order[:k]
        for q in sel:
            add("H", [int(q)])
        if "CZ" in has:
            for i in range(k - 1):
                add("CZ", [sel[i], sel[i + 1]])
            if k >= 3 and rng.random() < 0.35:
                add("CZ", [sel[-1], sel[0]])
        else:
            for i in range(k - 1):
                add("H", [sel[i + 1]])
                add("CX", [sel[i], sel[i + 1]])
                add("H", [sel[i + 1]])
        if rng.random() < 0.4:
            phase(int(rng.choice(sel)))
        mode_h = int(rng.integers(4))
        if mode_h == 0:
            for q in sel:
                add("H", [int(q)])
        elif mode_h == 1:
            for i, q in enumerate(sel):
                if i % 2 == 0:
                    add("H", [int(q)])
        elif mode_h == 2:
            for i, q in enumerate(sel):
                if i % 2 == 1:
                    add("H", [int(q)])
        else:
            for q in sel:
                if rng.random() < 0.6:
                    add("H", [int(q)])
    elif kind == "layered":
        # Alternating single-qubit continuous rotation / H layers and nonlocal CX/CZ entangling layers
        n_layers = int(rng.integers(2, 5))
        rot_1q = [g for g in ("RY", "RZ", "RX", "H") if g in has]
        ent_2q = [g for g in ("CX", "CZ") if g in has] or ["CX"]
        for l_idx in range(n_layers):
            for q in range(n):
                if rng.random() < (0.9 if l_idx == 0 else 0.55) and rot_1q:
                    g1 = rot_1q[int(rng.integers(len(rot_1q)))]
                    if GATE_SPECS[g1][1] > 0:
                        add(g1, [q], [float(rng.uniform(-math.pi, math.pi))])
                    else:
                        add(g1, [q])
            perm_q = [int(q) for q in rng.permutation(n)]
            for p_i in range(0, n - 1, 2):
                g2 = ent_2q[int(rng.integers(len(ent_2q)))]
                add(g2, [perm_q[p_i], perm_q[p_i + 1]])
    elif kind == "interference":
        prep_x(0.2)
        for q in order[: int(rng.integers(1, n + 1))]:
            add("H", [q])
            phase(q)
            add("H", [q])
        if rng.random() < 0.5:
            add("CX", order[:2])
    elif kind == "qft":
        prep_x(0.4)
        for j in range(n):
            add("H", [j])
            for k in range(j + 1, n):
                ang = math.pi / 2 ** (k - j)
                if "CP" in has:
                    add("CP", [k, j], [ang])
                elif "CRZ" in has:
                    add("CRZ", [k, j], [ang])
    elif kind == "grover":
        for q in range(n):
            add("H", [q])
        for _ in range(int(rng.integers(1, 3))):
            mask = int(rng.integers(1 << min(n, 3)))
            flips = [q for q in range(min(n, 3)) if not (mask >> q) & 1]
            for q in flips:
                add("X", [q])
            mcz()
            for q in flips:
                add("X", [q])
            for q in range(n):
                add("H", [q])
                add("X", [q])
            mcz()
            for q in range(n):
                add("X", [q])
                add("H", [q])
    else:
        for _ in range(int(rng.integers(2, max(3, max_gates + 1)))):
            name = sorted(has)[int(rng.integers(len(has)))]
            ar, npar = GATE_SPECS[name]
            if ar > n:
                continue
            qs = rng.choice(n, size=ar, replace=False)
            add(name, qs, [float(rng.choice(_PHASE_ANGLES)) for _ in range(npar)])
    return ops


def structured_circuit(
    n: int, max_gates: int, rng: np.random.Generator, pool: dict[int, list[str]]
):
    """GHZ / interference / QFT / Grover / discrete-angle circuits."""
    has = {g for gs in pool.values() for g in gs}
    if n < 2 or not {"H", "CX"} <= has:
        return None
    for _ in range(10):
        ops = _structured_ops(n, rng, has, max_gates)
        if ops and len(ops) <= max_gates:
            qc = QuantumCircuit(n, n)
            for name, qs, ps in ops:
                apply_gate(qc, name, qs, ps)
            return qc
    return None


@dataclass
class Record:
    ids: np.ndarray
    ang: np.ndarray
    n: int
    probs: np.ndarray | None = None
    samples: np.ndarray | None = None
    step_obs: np.ndarray | None = None


def record_from_circuit(
    tok: CircuitTokenizer,
    circuit,
    n_qubits: int | None = None,
    sim=None,
    bit_order: str = "big",
    exact_max_qubits: int = 12,
    samples_per_circuit: int = 16,
    seed: int = 0,
) -> Record:
    n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
    ids, ang = tok.encode_prefix(circuit, n)
    if n <= exact_max_qubits and n <= 14:
        ops = extract_gate_ops(circuit, n)
        step_obs, p = teacher_step_trajectory(ops, n, bit_order)
        return Record(ids, ang, n, probs=p, samples=None, step_obs=step_obs)
    if n <= exact_max_qubits and n <= 20:
        p = teacher_probs(circuit, n, sim, bit_order).astype(np.float32)
        return Record(ids, ang, n, probs=p, samples=None, step_obs=None)
    s = teacher_samples(circuit, n, samples_per_circuit, sim, seed)
    return Record(ids, ang, n, probs=None, samples=s, step_obs=None)


def build_random_corpus(
    num: int,
    rng: np.random.Generator,
    tok: CircuitTokenizer,
    gen: GenConfig,
    pool: dict[int, list[str]],
    bit_order: str,
    max_seq_len: int,
    label: str,
    exact_max_qubits: int = 12,
    samples_per_circuit: int = 16,
) -> list[Record]:
    tok._ensure_qubits(gen.max_qubits)
    sim = QuantumSimulator()
    records: list[Record] = []
    attempts = 0
    t0 = time.perf_counter()
    next_report = max(1, num // 10)

    # Seed training corpora with canonical structured QASM benchmarks that fit the qubit/gate range
    if label in ("train", "quick"):
        qllm_dir = Path(__file__).resolve().parent.parent / "QuantumLLM"
        if qllm_dir.is_dir():
            qasm_files = sorted(qllm_dir.glob("[0-9][0-9]_*.qasm"))
            reps = max(1, min(8, num // max(1, len(qasm_files) * 4)))
            for qf in qasm_files:
                try:
                    qc_b, n_b = circuit_from_qasm(qf.read_text(encoding="utf-8"))
                    if gen.min_qubits <= n_b <= gen.max_qubits:
                        rec_b = record_from_circuit(
                            tok, qc_b, n_b, sim, bit_order, exact_max_qubits, samples_per_circuit
                        )
                        if len(rec_b.ids) + n_b <= max_seq_len:
                            for _ in range(reps):
                                if len(records) < num:
                                    records.append(rec_b)
                except Exception:
                    continue

    while len(records) < num and attempts < num * 20:
        attempts += 1
        n = int(rng.integers(gen.min_qubits, gen.max_qubits + 1))
        g = int(rng.integers(gen.min_gates, gen.max_gates + 1))
        qc = None
        if gen.structured_fraction > 0 and rng.random() < gen.structured_fraction:
            qc = structured_circuit(n, gen.max_gates, rng, pool)
        if qc is None:
            qc = random_circuit(n, g, rng, pool)
        rec = record_from_circuit(
            tok,
            qc,
            n,
            sim,
            bit_order,
            exact_max_qubits,
            samples_per_circuit,
            seed=int(rng.integers(1 << 31)),
        )
        if len(rec.ids) + n > max_seq_len:
            continue
        records.append(rec)
        if len(records) >= next_report:
            print(
                f"  {label}: {len(records)}/{num} circuits ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
            next_report += max(1, num // 10)
    if len(records) < num:
        print(f"warning: only {len(records)}/{num} {label} circuits fit max_seq_len={max_seq_len}")
    return records


def save_corpus(
    path: Path, records: list[Record], tok: CircuitTokenizer, bit_order: str, gen: GenConfig
) -> None:
    obj = {
        "format": CKPT_FORMAT,
        "tokenizer": tok.to_dict(),
        "bit_order": bit_order,
        "gen": asdict(gen),
        "records": [(r.ids, r.ang, r.n, r.probs, r.samples, r.step_obs) for r in records],
    }
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_corpus(
    path: Path, tok: CircuitTokenizer, bit_order: str, gen: GenConfig | None = None
) -> list[Record] | None:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if (
        obj.get("format") != CKPT_FORMAT
        or obj["tokenizer"] != tok.to_dict()
        or obj["bit_order"] != bit_order
        or (gen is not None and obj.get("gen") != asdict(gen))
    ):
        print(
            f"corpus cache {path} does not match tokenizer/bit-order/generator settings; regenerating"
        )
        return None
    return [Record(*t) for t in obj["records"]]


def _bits_of(idx: np.ndarray, n: int) -> np.ndarray:
    return ((idx[:, None] >> (n - 1 - np.arange(n))) & 1).astype(np.int64)


def _record_ops_arrays(r: Record, tok: CircuitTokenizer):
    cached = getattr(r, "_ops_cache", None)
    if cached is None:
        cached = tok.encode_ops_arrays(tok.decode_ops_from_prefix(r.ids, r.ang)[1])
        r._ops_cache = cached
    return cached


def make_batch(
    records: list[Record],
    tok: CircuitTokenizer,
    K: int,
    mode: str,
    rng: np.random.Generator,
    device: str,
) -> dict:
    Jmax = max(r.n for r in records)
    parsed_ops = [_record_ops_arrays(r, tok) for r in records]
    Gmax = max((len(p[0]) for p in parsed_ops), default=0)

    GIDS, QARR, PARR, UARR, SMASK, NVEC = [], [], [], [], [], []
    OBS_TGT, OBS_MSK = [], []
    STATE_IDX, TGT, MSK, W = [], [], [], []
    ent, ent_n = 0.0, 0
    valid_c = 0

    for r, (gids, qarr, parr, uarr) in zip(records, parsed_ops):
        n = r.n
        if r.probs is not None:
            N = 1 << n
            p = r.probs.astype(np.float64)
            p /= p.sum()
            nz = p[p > 0]
            ent += float(-(nz * np.log(nz)).sum())
            ent_n += 1
            if mode == "exact" or (mode == "auto" and N <= K):
                idx = np.nonzero(p > 1e-9)[0]
                w = p[idx] / p[idx].sum()
            else:
                idx = rng.choice(N, size=K, p=p)
                w = np.full(K, 1.0 / K)
            bits = _bits_of(idx, n)
        else:
            if r.samples is None or len(r.samples) == 0:
                continue
            bits = np.asarray(r.samples, dtype=np.int64)
            if len(bits) > K:
                bits = bits[rng.choice(len(bits), size=K, replace=False)]
            w = np.full(len(bits), 1.0 / len(bits))

        G = len(gids)
        gid_pad = np.full(Gmax, tok.pad, dtype=np.int64)
        gid_pad[:G] = gids
        q_pad = np.full((Gmax, 2), -1, dtype=np.int64)
        q_pad[:G] = qarr
        p_pad = np.zeros((Gmax, 3), dtype=np.float32)
        p_pad[:G] = parr
        u_pad = np.zeros((Gmax, 32), dtype=np.float32)
        u_pad[:G] = uarr
        smask = np.zeros(Gmax, dtype=bool)
        smask[:G] = True

        obs_t = np.zeros((Gmax, Jmax, OBS_DIM), dtype=np.float32)
        obs_m = np.zeros((Gmax, Jmax, 1), dtype=np.float32)
        if r.step_obs is not None and len(r.step_obs) == G:
            obs_t[:G, :n, :] = r.step_obs
            obs_m[:G, :n, 0] = 1.0

        GIDS.append(gid_pad[None, :])
        QARR.append(q_pad[None, :, :])
        PARR.append(p_pad[None, :, :])
        UARR.append(u_pad[None, :, :])
        SMASK.append(smask[None, :])
        NVEC.append(np.array([n], dtype=np.int64))
        OBS_TGT.append(obs_t[None, :, :, :])
        OBS_MSK.append(obs_m[None, :, :, :])

        R = len(bits)
        STATE_IDX.append(np.full(R, valid_c, dtype=np.int64))
        tgt = np.zeros((R, Jmax), dtype=np.int64)
        tgt[:, :n] = bits
        msk = np.zeros((R, Jmax), dtype=np.float32)
        msk[:, :n] = 1.0
        TGT.append(tgt)
        MSK.append(msk)
        W.append(w)
        valid_c += 1

    if valid_c == 0:
        raise RuntimeError("empty batch: no usable teacher targets")
    t = lambda x, dt=None: (
        torch.from_numpy(np.concatenate(x)).to(device)
        if dt is None
        else torch.from_numpy(np.concatenate(x)).to(device=device, dtype=dt)
    )
    out_dict = {
        "n_max": Jmax,
        "n_vec": t(NVEC, torch.long),
        "gate_ids": t(GIDS, torch.long),
        "qubits": t(QARR, torch.long),
        "params": t(PARR, torch.float32),
        "unitaries": t(UARR, torch.float32),
        "step_mask": t(SMASK, torch.bool),
        "obs_tgt": t(OBS_TGT, torch.float32),
        "obs_mask": t(OBS_MSK, torch.float32),
        "state_idx": t(STATE_IDX, torch.long),
        "tgt": t(TGT, torch.long),
        "mask": t(MSK, torch.float32),
        "w": t(W, torch.float32),
        "C": valid_c,
        "entropy": ent / max(ent_n, 1),
    }
    out_dict.update(sample_teacher_gate_ops(tok, rng, reps_per_gate=4, device=device))
    return out_dict
