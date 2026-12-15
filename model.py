"""Neural Quantum LLM model with O(log G) Parallel Scan, Neural Gate Synthesis & Causal Readout."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gates import GATE_SPECS
from .teacher import OBS_DIM
from .tensor_register import TensorRegister
from .triple_register import TripleRegister


@dataclass
class ModelConfig:
    vocab_size: int
    angle_id: int
    m0_id: int
    m1_id: int
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4           # causal readout & cross-qubit mixer layers
    d_ff: int = 0               # 0 -> 4 * d_model
    dropout: float = 0.0
    n_angle_freqs: int = 16
    max_seq_len: int = 1024
    max_qubits: int = 120
    n_branches: int = 64        # spinor slots per interacting register
    n_scan_passes: int = 1      # parallel Picard scan passes for multi-hop latent state h
    triple_correction: bool = False  # trained only for the optional amplitude readout


SpinorState = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
RegisterState = SpinorState | tuple[torch.Tensor, TensorRegister, None, None, torch.Tensor]


@dataclass
class IndependentRegisters:
    """Tensor product of local model states, indexed by original wire numbers."""

    parts: list[tuple[torch.Tensor, RegisterState]]
    width: int


EvolvedState = RegisterState | tuple[torch.Tensor, IndependentRegisters, None, None, torch.Tensor]


def register_states(state: EvolvedState):
    """Yield the original wire indices and learned state of each register."""
    if isinstance(state[1], IndependentRegisters):
        yield from state[1].parts
    else:
        yield slice(None), state


def _independent_registers(n: int, qubits: torch.Tensor):
    """Partition the entire gate stream before evolving any chunk.

    A late interaction joins its operands even if the early gates are disjoint.
    Sorting wires within a register preserves the measurement prefix order.
    """
    if n < 4 or qubits.size(0) < 2:
        return []
    wires = qubits.detach().cpu().numpy()
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in wires[wires[:, 1] >= 0].tolist():
        i, j = root(a), root(b)
        if i != j:
            parent[max(i, j)] = min(i, j)
    groups = {}
    for q in range(n):
        groups.setdefault(root(q), []).append(q)
    interacting = [group for group in groups.values() if len(group) > 1]
    if len(interacting) < 2:
        return []

    # Single-wire gates never split a spinor. These wires can share one register.
    singles = [group[0] for group in groups.values() if len(group) == 1]
    if singles:
        interacting.append(singles)
    owner = np.empty(n, dtype=np.int64)
    local = np.empty(n + 1, dtype=np.int64)
    local[-1] = -1  # one-qubit gate sentinel
    indices = [[] for _ in interacting]
    for i, group in enumerate(interacting):
        owner[group] = i
        local[group] = np.arange(len(group))
    for gate, i in enumerate(owner[wires[:, 0]].tolist()):
        indices[i].append(gate)
    return [(group, idx, local[wires[idx]]) for group, idx in zip(interacting, indices)]


def qubit_pos_encoding(
    length: int,
    d_model: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Continuous sinusoidal positional encoding (1, length, d_model) valid for any number of qubits n >= 1."""
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    half = d_model // 2
    div = torch.exp(
        torch.arange(0, half, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / max(1, half))
    )
    ang = pos * div.unsqueeze(0)
    pe = torch.zeros((length, d_model), device=device, dtype=torch.float32)
    pe[:, 0 : 2 * half : 2] = ang.sin()
    pe[:, 1 : 2 * half : 2] = ang.cos()
    return pe.to(dtype).unsqueeze(0)


def _cmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Elementwise complex multiplication on real tensors of shape (..., 2*C) = [real, imag]."""
    xr, xi = x.chunk(2, dim=-1)
    yr, yi = y.chunk(2, dim=-1)
    return torch.cat([xr * yr - xi * yi, xr * yi + xi * yr], dim=-1)


def _blelloch_scan(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Work-efficient O(G) work, O(log_2 G) depth parallel associative prefix scan."""
    G = a.shape[1]
    if G <= 1:
        return a, b
    even = (G // 2) * 2
    a_even, b_even = a[:, 0:even:2], b[:, 0:even:2]
    a_odd, b_odd = a[:, 1:even:2], b[:, 1:even:2]
    a_m = _cmul(a_odd, a_even)
    b_m = _cmul(a_odd, b_even) + b_odd
    a_scan, b_scan = _blelloch_scan(a_m, b_m)
    if even > 2:
        a_ev_hi = _cmul(a_even[:, 1:], a_scan[:, :-1])
        b_ev_hi = _cmul(a_even[:, 1:], b_scan[:, :-1]) + b_even[:, 1:]
        a_ev_all = torch.cat([a_even[:, :1], a_ev_hi], dim=1)
        b_ev_all = torch.cat([b_even[:, :1], b_ev_hi], dim=1)
    else:
        a_ev_all, b_ev_all = a_even[:, :1], b_even[:, :1]
    a_inter = torch.stack([a_ev_all, a_scan], dim=2).flatten(1, 2)
    b_inter = torch.stack([b_ev_all, b_scan], dim=2).flatten(1, 2)
    if G & 1:
        a_last = _cmul(a[:, -1:], a_scan[:, -1:])
        b_last = _cmul(a[:, -1:], b_scan[:, -1:]) + b[:, -1:]
        a_inter = torch.cat([a_inter, a_last], dim=1)
        b_inter = torch.cat([b_inter, b_last], dim=1)
    return a_inter, b_inter


def _complex_affine_scan(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    """O(log_2 G) depth, O(G) work parallel associative prefix scan for h^{(t)} = a_t * h^{(t-1)} + b_t."""
    G = a.shape[1]
    if G == 0:
        return a
    a_scan, b_scan = _blelloch_scan(a, b)
    return _cmul(a_scan, h0.unsqueeze(1)) + b_scan


def _complex_affine_reduce(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    """O(log_2 G) parallel associative tree reduction for the final state h^{(G)}."""
    if a.shape[1] == 0:
        return h0
    while a.shape[1] > 1:
        L = a.shape[1]
        even = (L // 2) * 2
        a_even = a[:, 0:even:2]
        b_even = b[:, 0:even:2]
        a_odd = a[:, 1:even:2]
        b_odd = b[:, 1:even:2]
        a_merged = _cmul(a_odd, a_even)
        b_merged = _cmul(a_odd, b_even) + b_odd
        if L & 1:
            a = torch.cat([a_merged, a[:, -1:]], dim=1)
            b = torch.cat([b_merged, b[:, -1:]], dim=1)
        else:
            a, b = a_merged, b_merged
    return _cmul(a[:, 0], h0) + b[:, 0]


def _overlap_product(
    a: torch.Tensor,
    b: torch.Tensor,
    chunk: int = 512,
    skip_q0: torch.Tensor | None = None,
    skip_q1: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute product over qubits of per-qubit Gram matrices a_q^H b_q -> (B, M, M),
    optionally excluding qubits skip_q0 and skip_q1 (without division or (B, N, 2M, 2) allocation)."""
    B, N, M, _ = a.shape
    eff_chunk = max(1, min(chunk, (1 << 20) // max(1, B * M * M)))
    ov = torch.ones((B, M, M), dtype=a.dtype, device=a.device)
    for s in range(0, N, eff_chunk):
        e = min(N, s + eff_chunk)
        c = e - s
        ac = a[:, s:e].reshape(B * c, M, 2)
        bc = b[:, s:e].reshape(B * c, M, 2)
        g = torch.bmm(ac.conj(), bc.transpose(1, 2)).reshape(B, c, M, M)
        if skip_q0 is not None or skip_q1 is not None:
            q_idx = torch.arange(s, e, device=a.device).unsqueeze(0)  # (1, c)
            skip = torch.zeros((B, c), dtype=torch.bool, device=a.device)
            if skip_q0 is not None:
                skip = skip | (q_idx == skip_q0.unsqueeze(1))
            if skip_q1 is not None:
                skip = skip | (q_idx == skip_q1.unsqueeze(1))
            g = torch.where(skip.view(B, c, 1, 1), torch.ones_like(g), g)
        ov = ov * g.prod(dim=1)
    return ov


class CrossQubitBlock(nn.Module):
    """Bidirectional self-attention block over the n-qubit register slots to propagate entanglement/phase correlations."""

    def __init__(self, d: int, h: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.h, self.dropout = h, dropout
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc1, self.fc2 = nn.Linear(d, d_ff), nn.Linear(d_ff, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, s: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N, D = s.shape
        qkv = (
            self.qkv(self.ln1(s))
            .view(B, N, 3, self.h, D // self.h)
            .permute(2, 0, 3, 1, 4)
        )
        a = F.scaled_dot_product_attention(
            qkv[0],
            qkv[1],
            qkv[2],
            attn_mask=attn_mask,
            is_causal=False,
            dropout_p=self.dropout if self.training else 0.0,
        )
        s = s + self.drop(self.proj(a.transpose(1, 2).reshape(B, N, D)))
        return s + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(s)))))


class CausalReadoutBlock(nn.Module):
    """Causal measurement-bit decoder block with cross-attention into the evolved quantum register S."""

    def __init__(self, d: int, h: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.h, self.dropout = h, dropout
        self.ln1 = nn.LayerNorm(d)
        self.ln_cross = nn.LayerNorm(d)
        self.ln_s = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.cq = nn.Linear(d, d, bias=False)
        self.ckv = nn.Linear(d, 2 * d, bias=False)
        self.cproj = nn.Linear(d, d, bias=False)
        self.fc1, self.fc2 = nn.Linear(d, d_ff), nn.Linear(d_ff, d)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, s: torch.Tensor, cross_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        B, N, D = x.shape
        qkv = (
            self.qkv(self.ln1(x))
            .view(B, N, 3, self.h, D // self.h)
            .permute(2, 0, 3, 1, 4)
        )
        a = F.scaled_dot_product_attention(
            qkv[0],
            qkv[1],
            qkv[2],
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, N, D)))
        q = self.cq(self.ln_cross(x)).view(B, N, self.h, D // self.h).transpose(1, 2)
        kv = (
            self.ckv(self.ln_s(s))
            .view(B, s.shape[1], 2, self.h, D // self.h)
            .permute(2, 0, 3, 1, 4)
        )
        ca = F.scaled_dot_product_attention(
            q,
            kv[0],
            kv[1],
            attn_mask=cross_mask,
            is_causal=False,
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.drop(self.cproj(ca.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))


_SPINOR_EXT = None
_SPINOR_EXT_TRIED = False
_SPINOR_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuComplex.h>
#include <cmath>

__device__ __forceinline__ float cabs2_(cuFloatComplex z) { return z.x * z.x + z.y * z.y; }

__device__ __forceinline__ bool gt_(float ak, int ai, float bk, int bi) {
    // strict total order: larger key first, ties broken by smaller index
    return (ak > bk) || (ak == bk && ai < bi);
}

#define SMQ_THREADS 128
#define SMQ_IPT 4   // sort items held in registers per thread (128 * 4 = 512 = max 2M)

__global__ void __launch_bounds__(SMQ_THREADS)
spinor_kernel(const cuFloatComplex* psi_in, cuFloatComplex* psi_alt,
              const cuFloatComplex* w_in, cuFloatComplex* w_alt,
              const int* qb, const cuFloatComplex* U1c,
              const cuFloatComplex* U2c, int N, int M, int S) {
    __shared__ float uc_r[512][2];
    __shared__ float uc_i[512][2];
    __shared__ float vc_r[512][2];
    __shared__ float vc_i[512][2];
    __shared__ float wc_r[512];
    __shared__ float wc_i[512];
    __shared__ float aw_[512];
    __shared__ float skey[512];   // only used for cross-warp sort stages
    __shared__ int sidx[512];
    __shared__ int top_idx[256];
    __shared__ float redw[2][4];  // double-buffered per-warp partial sums
    __shared__ int any_perm;      // Fix A: nonzero if any kept branch has parent != slot
    const unsigned FULL = 0xffffffffu;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const int B = SMQ_THREADS;
    int rp = 0;                   // parity of the reduction buffer in use
    const cuFloatComplex* cur = psi_in;
    cuFloatComplex* nxt = psi_alt;
    const cuFloatComplex* curw = w_in;
    cuFloatComplex* nxtw = w_alt;

    for (int s = 0; s < S; ++s) {
        int q0 = qb[2 * s];
        int q1 = qb[2 * s + 1];
        if (q0 < 0) continue;
        bool is2 = (q1 >= 0 && q1 != q0);
        if (!is2) {
            // In-place 1q update: each thread owns branches m = tid + k*B, so no
            // full-state copy and no cross-thread hazards; one barrier total.
            cuFloatComplex* pc = (cuFloatComplex*)cur;
            cuFloatComplex* pw = (cuFloatComplex*)curw;
            const cuFloatComplex* U = U1c + s * 4;
            float part = 0.0f;
            for (int m = tid; m < M; m += B) {
                cuFloatComplex a0 = pc[((q0 * M) + m) * 2 + 0];
                cuFloatComplex a1 = pc[((q0 * M) + m) * 2 + 1];
                cuFloatComplex n0 = cuCaddf(cuCmulf(U[0], a0), cuCmulf(U[1], a1));
                cuFloatComplex n1 = cuCaddf(cuCmulf(U[2], a0), cuCmulf(U[3], a1));
                float norm = sqrtf(cabs2_(n0) + cabs2_(n1));
                float inv = norm > 1e-12f ? 1.0f / norm : 0.0f;
                pc[((q0 * M) + m) * 2 + 0] = make_cuFloatComplex(n0.x * inv, n0.y * inv);
                pc[((q0 * M) + m) * 2 + 1] = make_cuFloatComplex(n1.x * inv, n1.y * inv);
                float wr = pw[m].x * norm;
                float wi = pw[m].y * norm;
                pw[m] = make_cuFloatComplex(wr, wi);
                part += wr * wr + wi * wi;
            }
            for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(FULL, part, off);
            if (lane == 0) redw[rp][warp] = part;
            __syncthreads();
            float tot = redw[rp][0] + redw[rp][1] + redw[rp][2] + redw[rp][3];
            rp ^= 1;
            float sc = tot > 1e-30f ? rsqrtf(tot) : 1.0f;
            for (int m = tid; m < M; m += B) {
                pw[m].x *= sc;
                pw[m].y *= sc;
            }
            continue;  // in place: no buffer swap
        } else {
            for (int m = tid; m < M; m += B) {
                cuFloatComplex av0 = cur[((q0 * M) + m) * 2 + 0];
                cuFloatComplex av1 = cur[((q0 * M) + m) * 2 + 1];
                cuFloatComplex bv0 = cur[((q1 * M) + m) * 2 + 0];
                cuFloatComplex bv1 = cur[((q1 * M) + m) * 2 + 1];
                const cuFloatComplex* U = U2c + s * 16;
                cuFloatComplex Phi[4];
                cuFloatComplex av[2] = {av0, av1};
                cuFloatComplex bv[2] = {bv0, bv1};
                for (int i = 0; i < 2; ++i) {
                    for (int j = 0; j < 2; ++j) {
                        cuFloatComplex acc = make_cuFloatComplex(0.0f, 0.0f);
                        for (int a = 0; a < 2; ++a) {
                            for (int c = 0; c < 2; ++c) {
                                acc = cuCaddf(acc, cuCmulf(U[((i * 2 + j) * 2 + a) * 2 + c],
                                                          cuCmulf(av[a], bv[c])));
                            }
                        }
                        Phi[i * 2 + j] = acc;
                    }
                }
                float h00 = cabs2_(Phi[0]) + cabs2_(Phi[2]);
                float h11 = cabs2_(Phi[1]) + cabs2_(Phi[3]);
                cuFloatComplex h01 = cuCaddf(cuCmulf(cuConjf(Phi[0]), Phi[1]),
                                             cuCmulf(cuConjf(Phi[2]), Phi[3]));
                float tr = h00 + h11;
                float disc = sqrtf(fmaxf(((h00 - h11) * 0.5f) * ((h00 - h11) * 0.5f) + cabs2_(h01), 0.0f));
                float lam0 = tr * 0.5f + disc;
                float lam1 = fmaxf(tr * 0.5f - disc, 0.0f);
                float s0v = sqrtf(fmaxf(lam0, 0.0f));
                float s1v = sqrtf(lam1);
                float va1 = lam0 - h00;
                float na2 = cabs2_(h01) + va1 * va1;
                float vb0 = lam0 - h11;
                float nb2 = vb0 * vb0 + cabs2_(h01);
                float v0r[2], v0i[2];
                if (na2 >= nb2 && na2 > 1e-30f) {
                    float inv = 1.0f / sqrtf(na2);
                    v0r[0] = h01.x * inv; v0i[0] = h01.y * inv;
                    v0r[1] = va1 * inv;   v0i[1] = 0.0f;
                } else if (nb2 > 1e-30f) {
                    float inv = 1.0f / sqrtf(nb2);
                    v0r[0] = vb0 * inv;   v0i[0] = 0.0f;
                    v0r[1] = h01.x * inv; v0i[1] = -h01.y * inv;
                } else {
                    v0r[0] = 1.0f; v0i[0] = 0.0f; v0r[1] = 0.0f; v0i[1] = 0.0f;
                }
                float v1r[2], v1i[2];
                v1r[0] = -v0r[1]; v1i[0] = v0i[1];
                v1r[1] = v0r[0];  v1i[1] = -v0i[0];
                cuFloatComplex Pv0_0 = cuCaddf(cuCmulf(Phi[0], make_cuFloatComplex(v0r[0], v0i[0])),
                                               cuCmulf(Phi[1], make_cuFloatComplex(v0r[1], v0i[1])));
                cuFloatComplex Pv0_1 = cuCaddf(cuCmulf(Phi[2], make_cuFloatComplex(v0r[0], v0i[0])),
                                               cuCmulf(Phi[3], make_cuFloatComplex(v0r[1], v0i[1])));
                cuFloatComplex Pv1_0 = cuCaddf(cuCmulf(Phi[0], make_cuFloatComplex(v1r[0], v1i[0])),
                                               cuCmulf(Phi[1], make_cuFloatComplex(v1r[1], v1i[1])));
                cuFloatComplex Pv1_1 = cuCaddf(cuCmulf(Phi[2], make_cuFloatComplex(v1r[0], v1i[0])),
                                               cuCmulf(Phi[3], make_cuFloatComplex(v1r[1], v1i[1])));
                cuFloatComplex U0v[2], U1v[2];
                if (s0v > 1e-12f) {
                    float inv = 1.0f / s0v;
                    U0v[0] = make_cuFloatComplex(Pv0_0.x * inv, Pv0_0.y * inv);
                    U0v[1] = make_cuFloatComplex(Pv0_1.x * inv, Pv0_1.y * inv);
                } else {
                    U0v[0] = make_cuFloatComplex(1.0f, 0.0f);
                    U0v[1] = make_cuFloatComplex(0.0f, 0.0f);
                }
                if (s1v > 1e-12f) {
                    float inv = 1.0f / s1v;
                    U1v[0] = make_cuFloatComplex(Pv1_0.x * inv, Pv1_0.y * inv);
                    U1v[1] = make_cuFloatComplex(Pv1_1.x * inv, Pv1_1.y * inv);
                } else {
                    U1v[0] = make_cuFloatComplex(-U0v[1].x, U0v[1].y);
                    U1v[1] = make_cuFloatComplex(U0v[0].x, -U0v[0].y);
                }
                // candidate s0 at index m, s1 at index M+m
                uc_r[m][0] = U0v[0].x; uc_i[m][0] = U0v[0].y;
                uc_r[m][1] = U0v[1].x; uc_i[m][1] = U0v[1].y;
                vc_r[m][0] = v0r[0];   vc_i[m][0] = -v0i[0];
                vc_r[m][1] = v0r[1];   vc_i[m][1] = -v0i[1];
                wc_r[m] = curw[m].x * s0v; wc_i[m] = curw[m].y * s0v;
                aw_[m] = sqrtf(wc_r[m] * wc_r[m] + wc_i[m] * wc_i[m]);
                int c1 = M + m;
                uc_r[c1][0] = U1v[0].x; uc_i[c1][0] = U1v[0].y;
                uc_r[c1][1] = U1v[1].x; uc_i[c1][1] = U1v[1].y;
                vc_r[c1][0] = v1r[0];   vc_i[c1][0] = -v1i[0];
                vc_r[c1][1] = v1r[1];   vc_i[c1][1] = -v1i[1];
                wc_r[c1] = curw[m].x * s1v; wc_i[c1] = curw[m].y * s1v;
                aw_[c1] = sqrtf(wc_r[c1] * wc_r[c1] + wc_i[c1] * wc_i[c1]);
            }
            if (tid == 0) any_perm = 0;
            __syncthreads();   // barrier 1: candidates visible
            {
                // Top-M selection of the 2M candidates by |weight| (descending).
                // 128 threads x 4 register items.  Stages with j<4 are in-thread,
                // 4<=j<128 use __shfl_xor (no barrier); only j>=128 (M>64) touch smem.
                int C = 2 * M;
                int P = 1;
                while (P < C) P <<= 1;
                float kk[SMQ_IPT];
                int ii[SMQ_IPT];
                #pragma unroll
                for (int r = 0; r < SMQ_IPT; ++r) {
                    int p = tid * SMQ_IPT + r;
                    kk[r] = (p < C) ? aw_[p] : -1.0f;
                    ii[r] = p;
                }
                for (int k = 2; k <= P; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        float nk[SMQ_IPT];
                        int ni[SMQ_IPT];
                        if (j < SMQ_IPT) {
                            #pragma unroll
                            for (int r = 0; r < SMQ_IPT; ++r) {
                                int p = r ^ j;
                                int idx = tid * SMQ_IPT + r;
                                bool lower = ((r & j) == 0);
                                bool desc = ((idx & k) == 0);
                                bool want_max = (lower == desc);
                                bool pgt = gt_(kk[p], ii[p], kk[r], ii[r]);
                                bool take = (pgt == want_max);
                                nk[r] = take ? kk[p] : kk[r];
                                ni[r] = take ? ii[p] : ii[r];
                            }
                        } else if (j < SMQ_THREADS) {
                            int lm = j / SMQ_IPT;
                            #pragma unroll
                            for (int r = 0; r < SMQ_IPT; ++r) {
                                float ok = __shfl_xor_sync(FULL, kk[r], lm);
                                int oi = __shfl_xor_sync(FULL, ii[r], lm);
                                int idx = tid * SMQ_IPT + r;
                                bool lower = ((idx & j) == 0);
                                bool desc = ((idx & k) == 0);
                                bool want_max = (lower == desc);
                                bool pgt = gt_(ok, oi, kk[r], ii[r]);
                                bool take = (pgt == want_max);
                                nk[r] = take ? ok : kk[r];
                                ni[r] = take ? oi : ii[r];
                            }
                        } else {
                            // cross-warp stage (only when P >= 256)
                            #pragma unroll
                            for (int r = 0; r < SMQ_IPT; ++r) {
                                skey[tid * SMQ_IPT + r] = kk[r];
                                sidx[tid * SMQ_IPT + r] = ii[r];
                            }
                            __syncthreads();
                            #pragma unroll
                            for (int r = 0; r < SMQ_IPT; ++r) {
                                int idx = tid * SMQ_IPT + r;
                                float ok = skey[idx ^ j];
                                int oi = sidx[idx ^ j];
                                bool lower = ((idx & j) == 0);
                                bool desc = ((idx & k) == 0);
                                bool want_max = (lower == desc);
                                bool pgt = gt_(ok, oi, kk[r], ii[r]);
                                bool take = (pgt == want_max);
                                nk[r] = take ? ok : kk[r];
                                ni[r] = take ? oi : ii[r];
                            }
                            __syncthreads();
                        }
                        #pragma unroll
                        for (int r = 0; r < SMQ_IPT; ++r) { kk[r] = nk[r]; ii[r] = ni[r]; }
                    }
                }
                float part = 0.0f;
                int local_perm = 0;
                #pragma unroll
                for (int r = 0; r < SMQ_IPT; ++r) {
                    int p = tid * SMQ_IPT + r;
                    if (p < M) {
                        top_idx[p] = ii[r];
                        part += kk[r] * kk[r];
                        if ((ii[r] % M) != p) local_perm = 1;
                    }
                }
                for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(FULL, part, off);
                if (__any_sync(FULL, local_perm)) atomicOr(&any_perm, 1);
                if (lane == 0) redw[rp][warp] = part;
            }
            __syncthreads();   // barrier 2: top_idx + norm partials visible
            float tot = redw[rp][0] + redw[rp][1] + redw[rp][2] + redw[rp][3];
            rp ^= 1;
            float s_scale = tot > 1e-30f ? rsqrtf(tot) : 1.0f;
            if (any_perm == 0) {
                // Fix A: every kept branch keeps its slot -> update only rows q0, q1
                // and the weights, in place (traffic ~2/N of the full scatter).
                cuFloatComplex* pc = (cuFloatComplex*)cur;
                cuFloatComplex* pw = (cuFloatComplex*)curw;
                for (int m = tid; m < M; m += B) {
                    int sidx_ = top_idx[m];
                    pc[((q0 * M) + m) * 2 + 0] = make_cuFloatComplex(uc_r[sidx_][0], uc_i[sidx_][0]);
                    pc[((q0 * M) + m) * 2 + 1] = make_cuFloatComplex(uc_r[sidx_][1], uc_i[sidx_][1]);
                    pc[((q1 * M) + m) * 2 + 0] = make_cuFloatComplex(vc_r[sidx_][0], vc_i[sidx_][0]);
                    pc[((q1 * M) + m) * 2 + 1] = make_cuFloatComplex(vc_r[sidx_][1], vc_i[sidx_][1]);
                    pw[m] = make_cuFloatComplex(wc_r[sidx_] * s_scale, wc_i[sidx_] * s_scale);
                }
                __syncthreads();
                continue;  // in place: no buffer swap
            }
            {
                int total = N * M;
                for (int idx = tid; idx < total; idx += B) {
                    int q = idx / M;
                    int m = idx - q * M;
                    int sidx_ = top_idx[m];
                    int parent = sidx_ % M;
                    cuFloatComplex val0, val1;
                    if (q == q0) {
                        val0 = make_cuFloatComplex(uc_r[sidx_][0], uc_i[sidx_][0]);
                        val1 = make_cuFloatComplex(uc_r[sidx_][1], uc_i[sidx_][1]);
                    } else if (q == q1) {
                        val0 = make_cuFloatComplex(vc_r[sidx_][0], vc_i[sidx_][0]);
                        val1 = make_cuFloatComplex(vc_r[sidx_][1], vc_i[sidx_][1]);
                    } else {
                        val0 = cur[((q * M) + parent) * 2 + 0];
                        val1 = cur[((q * M) + parent) * 2 + 1];
                    }
                    nxt[idx * 2 + 0] = val0;
                    nxt[idx * 2 + 1] = val1;
                }
            }
            for (int m = tid; m < M; m += B) {
                int sidx_ = top_idx[m];
                nxtw[m] = make_cuFloatComplex(wc_r[sidx_] * s_scale, wc_i[sidx_] * s_scale);
            }
            __syncthreads();   // barrier 3: next gate may read nxt
        }
        {
            const cuFloatComplex* tp = cur; cur = nxt; nxt = (cuFloatComplex*)tp;
            const cuFloatComplex* tw = curw; curw = nxtw; nxtw = (cuFloatComplex*)tw;
        }
    }
    __syncthreads();
    if (cur != psi_in) {
        int total = N * M * 2;
        for (int i = tid; i < total; i += B) ((cuFloatComplex*)psi_in)[i] = cur[i];
        for (int m = tid; m < M; m += B) ((cuFloatComplex*)w_in)[m] = curw[m];
    }
}

void spinor_loop(torch::Tensor psi0, torch::Tensor w0, torch::Tensor psi1, torch::Tensor w1,
                 torch::Tensor qb, torch::Tensor U1c, torch::Tensor U2c) {
    int N = (int)psi0.size(0);
    int M = (int)psi0.size(1);
    int S = (int)qb.size(0);
    spinor_kernel<<<1, SMQ_THREADS>>>((const cuFloatComplex*)psi0.data_ptr(),
                               (cuFloatComplex*)psi1.data_ptr(),
                               (const cuFloatComplex*)w0.data_ptr(),
                               (cuFloatComplex*)w1.data_ptr(),
                               (const int*)qb.data_ptr(),
                               (const cuFloatComplex*)U1c.data_ptr(),
                               (const cuFloatComplex*)U2c.data_ptr(), N, M, S);
}
"""


def _load_spinor_ext():
    global _SPINOR_EXT, _SPINOR_EXT_TRIED
    if _SPINOR_EXT_TRIED:
        return _SPINOR_EXT
    _SPINOR_EXT_TRIED = True
    if not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        decl = (
            "void spinor_loop(torch::Tensor psi0, torch::Tensor w0, torch::Tensor psi1, "
            "torch::Tensor w1, torch::Tensor qb, torch::Tensor U1c, torch::Tensor U2c);"
        )
        _SPINOR_EXT = load_inline(
            name="smq_spinor_exact_v4",
            cpp_sources=[decl],
            cuda_sources=[_SPINOR_CUDA_SRC],
            functions=["spinor_loop"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    except Exception:
        _SPINOR_EXT = None
    return _SPINOR_EXT


def _build_depth_layers_from_np(q_np: np.ndarray, n_qubits: int) -> list[np.ndarray]:
    """Group disjoint gates into parallel depth layers using fast integer arrays on CPU."""
    last = np.full(n_qubits, -1, dtype=np.int32)
    layers: list[list[int]] = []
    q0_arr = q_np[:, 0]
    q1_arr = q_np[:, 1]
    for idx in range(len(q_np)):
        a = int(q0_arr[idx])
        b = int(q1_arr[idx])
        if a < 0:
            continue
        la = last[a] + 1
        lb = (last[b] + 1) if (b >= 0 and b != a) else 0
        lvl = la if la >= lb else lb
        while len(layers) <= lvl:
            layers.append([])
        layers[lvl].append(idx)
        last[a] = lvl
        if b >= 0 and b != a:
            last[b] = lvl
    return [np.asarray(l, dtype=np.int64) for l in layers if l]


def _spinor_apply_levelized_gpu(
    psi: torch.Tensor,
    w_b: torch.Tensor,
    qubits_t: torch.Tensor,
    u1_t: torch.Tensor,
    u2_t: torch.Tensor,
    q_np: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Levelized batched spinor evolution that keeps the gate unitaries on the GPU.

    Integer qubit indices (``q_np`` if already on host, else one small copy)
    schedule disjoint gates into depth layers; batched 1q contractions and a
    batched ``torch.linalg.svd`` per layer then run on-device without copying
    the complex operator tensors back to the CPU.
    """
    device = psi.device
    N, M = int(psi.shape[1]), int(psi.shape[2])
    G = int(qubits_t.shape[1])
    if G == 0:
        return psi, w_b

    if q_np is None:
        q_np = qubits_t[0].detach().cpu().numpy()

    layers = _build_depth_layers_from_np(q_np, N)
    if not layers:
        return psi, w_b

    u1 = u1_t[0].detach().float()
    u2 = u2_t[0].detach().float()
    U1_t = torch.complex(u1[:, :4], u1[:, 4:8]).reshape(G, 2, 2)
    U2_t = torch.complex(u2[:, :16], u2[:, 16:32]).reshape(G, 2, 2, 2, 2)
    qb_t = qubits_t[0]
    w = w_b[0]

    with torch.no_grad():
        for layer_np in layers:
            idx_t = torch.from_numpy(layer_np).to(device=device, dtype=torch.long)
            qs_t = qb_t[idx_t]
            is2 = (qs_t[:, 1] >= 0) & (qs_t[:, 0] != qs_t[:, 1])

            if bool((~is2).any()):
                one_pos = torch.nonzero(~is2).flatten()
                one_idx = idx_t[one_pos]
                qq = qs_t[one_pos, 0].clamp(0, N - 1)
                spin = psi[0, qq]
                new = torch.einsum("gij,gmj->gmi", U1_t[one_idx], spin)
                norms = new.norm(dim=-1)
                psi[0, qq] = new / norms.clamp_min(1e-8).unsqueeze(-1)
                logf = torch.log(norms.clamp_min(1e-30)).sum(dim=0)
                w = w * torch.exp(logf - logf.max())
                w = w / w.norm().clamp_min(1e-8)

            if not bool(is2.any()):
                continue

            two_pos = torch.nonzero(is2).flatten()
            two_idx = idx_t[two_pos]
            q0s = qs_t[two_pos, 0].clamp(0, N - 1)
            q1s = qs_t[two_pos, 1].clamp(0, N - 1)
            aa = psi[0, q0s]
            bb = psi[0, q1s]
            Phi = torch.einsum("gijac,gma,gmc->gmij", U2_t[two_idx], aa, bb)
            g2 = int(two_idx.numel())

            U_svd, S_svd, Vh_svd = torch.linalg.svd(Phi.reshape(-1, 2, 2))
            U_all = U_svd.reshape(g2, M, 2, 2)
            S_all = S_svd.reshape(g2, M, 2)
            Vh_all = Vh_svd.reshape(g2, M, 2, 2)

            q0_cpu = q0s.tolist()
            q1_cpu = q1s.tolist()
            orig = torch.arange(M, device=device)

            for pos in range(g2):
                Sg = S_all[pos][orig]
                wcand = torch.cat([w * Sg[:, 0], w * Sg[:, 1]])
                Ug = U_all[pos][orig]
                Vhg = Vh_all[pos][orig]
                left_all = torch.cat([Ug[:, :, 0], Ug[:, :, 1]], dim=0)
                right_all = torch.cat([Vhg[:, 0, :], Vhg[:, 1, :]], dim=0)
                top = torch.topk(wcand.abs(), k=M).indices
                parent_slot = top % M
                psi = psi.index_select(2, parent_slot)
                psi[0, q0_cpu[pos]] = left_all[top]
                psi[0, q1_cpu[pos]] = right_all[top]
                w = wcand[top]
                w = w / w.norm().clamp_min(1e-8)
                orig = orig[parent_slot]

    return psi, w.unsqueeze(0)


class QuantumLLM(nn.Module):
    """Multi-Hop Parallel Associative Scan & Neural Gate-Synthesized Spinor State Updater.

    Combines two coupled neural evolution pathways:
      1. **Multi-Hop O(log_2 G) Parallel Associative Scan on Latent Register ``h``**:
         Evolves the per-qubit neural state ``h`` in O(K * log_2 G) parallel GPU steps
         with circuit-graph attention bias (``_build_entanglement_bias``), ``qubit_pos_encoding``,
         and ``CrossQubitBlock`` self-attention (``final_mixers``).
      2. **Learned Neural Gate Synthesizer + Interference-Folding Spinor Branch Updater**:
         ``synthesize_gates`` predicts the learned 1q (``u1_vec``) and 2q (``u2_vec``)
         complex operators purely from neural weights (``u1_basis``, ``neural_u1``,
         ``u2_basis``, ``neural_u2``) and evolves the M-branch neural spinor register
         ``(psi, w_b)`` with collinear branch interference folding and neural ``branch_scorer``.
      3. **Causal Conditional Readout (``CausalReadoutBlock`` + ``readout_mlp``)**:
         Conditions each measurement bit prediction on all previously measured bits
         ``(b_0, ..., b_{k-1})`` and cross-attends into the evolved latent register ``h``.
    """

    def __init__(self, cfg: ModelConfig, id_to_token: Sequence[str] | None = None) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0 and cfg.d_model % 8 == 0
        self.cfg = cfg
        d = cfg.d_model
        d_ff = cfg.d_ff or 4 * d
        self.n_branches = cfg.n_branches
        self.n_scan_passes = max(1, int(getattr(cfg, "n_scan_passes", 1)))
        self.k_fiber = 8
        self.m_ch = d // self.k_fiber
        self.id_to_token = list(id_to_token) if id_to_token is not None else []

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.ket0_state = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pos_scale = nn.Parameter(torch.tensor(0.25))

        K = cfg.n_angle_freqs
        self.register_buffer("freqs", torch.arange(1, K + 1, dtype=torch.float32), persistent=False)
        self.b_ang = 6 * K + 7  # 6*K Fourier harmonics + 1 constant + 6 U3 cross-angle trig features
        self.ln_g = nn.LayerNorm(d)

        # Learned Gate-Bilinear Basis + MLP Operation Synthesizers
        synth_in_dim = d + self.b_ang
        self.u1_basis = nn.Embedding(cfg.vocab_size, self.b_ang * 8)
        self.u2_basis = nn.Embedding(cfg.vocab_size, self.b_ang * 32)
        self.neural_u1 = nn.Sequential(
            nn.Linear(synth_in_dim, d_ff), nn.GELU(), nn.Linear(d_ff, 8)
        )
        self.neural_u2 = nn.Sequential(
            nn.Linear(synth_in_dim, d_ff), nn.GELU(), nn.Linear(d_ff, 32)
        )
        gate_in_dim = d + self.b_ang + 8 + 32
        self.gate_enc = nn.Sequential(
            nn.Linear(gate_in_dim, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d),
            nn.LayerNorm(d),
        )

        # Coupled 1q/2q fiber-wise bilinear + MLP operator heads (run in O(1) parallel depth across G)
        self.ln_h = nn.LayerNorm(d)
        self.mat_1q = nn.Linear(d, self.k_fiber * self.k_fiber)
        self.op_1q = nn.Sequential(
            nn.Linear(3 * d, d_ff), nn.GELU(), nn.Linear(d_ff, 2 * d)
        )
        self.mat_2q = nn.Linear(d, (2 * self.k_fiber) * (2 * self.k_fiber))
        self.op_2q = nn.Sequential(
            nn.Linear(5 * d, d_ff), nn.GELU(), nn.Linear(d_ff, 4 * d)
        )
        self.branch_scorer = nn.Sequential(
            nn.Linear(3 * d + 4, d), nn.GELU(), nn.Linear(d, 1)
        )

        # Pairwise entanglement graph attention bias from 2-qubit gates
        self.edge_bias_proj = nn.Linear(d, cfg.n_heads)
        self.step_mixer_2q = CrossQubitBlock(d, cfg.n_heads, 2 * d, cfg.dropout)
        self.final_mixers = nn.ModuleList(
            CrossQubitBlock(d, cfg.n_heads, d_ff, cfg.dropout)
            for _ in range(max(2, cfg.n_layers))
        )

        # Per-step physical & stabilizer observable head from latent state h + spinor Bloch features
        self.obs_head = nn.Sequential(
            nn.LayerNorm(d + 4),
            nn.Linear(d + 4, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, OBS_DIM),
        )
        self.obs_residual_scale = nn.Parameter(torch.tensor(0.05))

        # Neural residual spinor modulation head from evolved latent state h
        self.ln_spinor = nn.LayerNorm(d)
        self.spinor_head = nn.Sequential(
            nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, self.n_branches * 4)
        )
        self.branch_w_head = nn.Sequential(
            nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, self.n_branches * 2)
        )

        # Causal measurement-bit Transformer decoder conditioned on prefix bits (b_0 .. b_{k-1})
        self.bit_bos = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.bit_emb = nn.Embedding(2, d)
        self.branch_in_proj = nn.Linear(2, d)
        self.readout_blocks = nn.ModuleList(
            CausalReadoutBlock(d, cfg.n_heads, d_ff, cfg.dropout)
            for _ in range(cfg.n_layers)
        )
        self.readout_norm = nn.LayerNorm(d)
        self.readout_head = nn.Linear(d, 2)
        self.readout_mlp = nn.Sequential(
            nn.LayerNorm(d + 2),
            nn.Linear(d + 2, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, 2),
        )
        self.neural_readout_scale = nn.Parameter(torch.tensor(0.05))
        self.causal_readout_scale = nn.Parameter(torch.tensor(0.05))

        self.apply(self._init)
        nn.init.zeros_(self.readout_mlp[-1].weight)
        nn.init.zeros_(self.readout_mlp[-1].bias)
        nn.init.zeros_(self.readout_head.weight)
        nn.init.zeros_(self.readout_head.bias)
        nn.init.zeros_(self.obs_head[-1].weight)
        nn.init.zeros_(self.obs_head[-1].bias)
        if cfg.triple_correction:
            from .triple_correction import SignCorrection
            self.triple_correction = SignCorrection()

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def set_vocab(self, id_to_token: Sequence[str]) -> None:
        self.id_to_token = list(id_to_token)

    def _gate_name_params(self, gate_ids: torch.Tensor, params: torch.Tensor, t: int):
        gid = int(gate_ids[0, t].item())
        name = self.id_to_token[gid] if 0 <= gid < len(self.id_to_token) else ""
        if name not in GATE_SPECS:
            return name, ()
        npar = GATE_SPECS[name][1]
        ps = tuple(float(x) for x in params[0, t, :npar].detach().cpu().tolist())
        return name, ps

    def angle_features(self, angles: torch.Tensor) -> torch.Tensor:
        a = angles.unsqueeze(-1) * 0.5 * self.freqs
        fourier = torch.cat([a.sin(), a.cos()], dim=-1).flatten(-2)
        th, ph, lm = angles[..., 0], angles[..., 1], angles[..., 2]
        ct, st = torch.cos(0.5 * th), torch.sin(0.5 * th)
        ones = torch.ones_like(th)
        cross = torch.stack(
            [
                ones,
                ct * torch.cos(ph + lm),
                ct * torch.sin(ph + lm),
                st * torch.cos(ph),
                st * torch.sin(ph),
                st * torch.cos(lm),
                st * torch.sin(lm),
            ],
            dim=-1,
        )
        return torch.cat([fourier, cross], dim=-1)

    def init_state(
        self, batch_size: int, n_qubits: int, device: torch.device | str
    ) -> torch.Tensor:
        """Initialize neural register h (B, N, D) for |0...0> with subtle positional symmetry breaking."""
        base = self.ket0_state.expand(batch_size, n_qubits, -1)
        pe = qubit_pos_encoding(n_qubits, self.cfg.d_model, device, base.dtype)
        return base + torch.tanh(self.pos_scale) * 0.1 * pe

    def init_spinor_branches(
        self, batch_size: int, n_qubits: int, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Initialize M-branch neural spinor register (psi, w_b) for |0...0>."""
        M = self.n_branches
        psi = torch.zeros((batch_size, n_qubits, M, 2), dtype=torch.complex64, device=device)
        psi[:, :, :, 0] = 1.0 + 0.0j
        w_b = torch.zeros((batch_size, M), dtype=torch.complex64, device=device)
        w_b[:, 0] = 1.0 + 0.0j
        return psi, w_b

    def _synthesize_gates_dense(
        self, gate_ids: torch.Tensor, params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_emb = self.tok_emb(gate_ids)
        with torch.autocast(device_type=gate_ids.device.type, enabled=False):
            af = self.angle_features(params.float())
            g_norm = self.ln_g(g_emb.float())
            synth_inp = torch.cat([g_norm, af], dim=-1)
            w1 = self.u1_basis(gate_ids).float().view(*gate_ids.shape, self.b_ang, 8)
            w2 = self.u2_basis(gate_ids).float().view(*gate_ids.shape, self.b_ang, 32)
            u1_vec = torch.einsum("...b,...bo->...o", af, w1) + 0.1 * self.neural_u1(synth_inp)
            u2_vec = torch.einsum("...b,...bo->...o", af, w2) + 0.1 * self.neural_u2(synth_inp)
            enc_inp = torch.cat([g_norm, af, u1_vec.detach(), u2_vec.detach()], dim=-1)
            g_enc = self.gate_enc(enc_inp)
        return g_enc.to(g_emb.dtype), u1_vec, u2_vec

    def synthesize_gates(
        self, gate_ids: torch.Tensor, params: torch.Tensor, only_enc: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Synthesize neural gate embeddings and learned 1q (8 floats) / 2q (32 floats) operator vectors.
        At inference, evaluates the V vocabulary zero-angle gates once and only runs the full basis
        contraction on parameterized gates, avoiding the (G, b_ang, 32) allocation entirely."""
        if (not self.training and not torch.is_grad_enabled() and
                gate_ids.ndim == 2 and gate_ids.size(0) == 1 and gate_ids.numel()):
            # Use one learned prediction per zero-angle token. Different
            # GEMM tail rows for identical tokens can otherwise introduce
            # spurious transitions in a parity map between scan chunks.
            width = self.tok_emb.num_embeddings
            ids = torch.arange((width + 63) // 64 * 64, device=gate_ids.device) % width
            table = self._synthesize_gates_dense(ids, params.new_zeros((len(ids), 3)))
            result = [value[gate_ids] for value in table]
            rows = params[0].ne(0).any(-1).nonzero().flatten()
            if len(rows):
                for block in rows.split(16384):
                    values = self._synthesize_gates_dense(gate_ids[0, block], params[0, block])
                    for dst, src in zip(result, values):
                        dst[0, block] = src
            return (result[0], None, None) if only_enc else tuple(result)
        if not self.training and gate_ids.numel() > 64:
            # Pure-GPU inference path: no blake2 digest, no np.unique, no host
            # round-trips.  Gates are synthesized densely in large chunks.
            flat_ids = gate_ids.reshape(-1)
            flat_par = params.reshape(-1, params.shape[-1])
            n = flat_ids.numel()
            SYN_CH = 16384
            ge_l, u1_l, u2_l = [], [], []
            for s0 in range(0, n, SYN_CH):
                e0 = min(n, s0 + SYN_CH)
                g_c, u1_c, u2_c = self._synthesize_gates_dense(flat_ids[s0:e0], flat_par[s0:e0])
                ge_l.append(g_c)
                if not only_enc:
                    u1_l.append(u1_c)
                    u2_l.append(u2_c)
            ge = ge_l[0] if len(ge_l) == 1 else torch.cat(ge_l, dim=0)
            ge = ge.reshape(*gate_ids.shape, ge.shape[-1])
            if only_enc:
                return ge, None, None
            u1 = u1_l[0] if len(u1_l) == 1 else torch.cat(u1_l, dim=0)
            u2 = u2_l[0] if len(u2_l) == 1 else torch.cat(u2_l, dim=0)
            return ge, u1.reshape(*gate_ids.shape, u1.shape[-1]), u2.reshape(*gate_ids.shape, u2.shape[-1])
        return self._synthesize_gates_dense(gate_ids, params)

    @staticmethod
    def _to_complex_affine(raw_a: torch.Tensor, raw_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map unconstrained neural outputs (..., D) to stable complex multiplier a (|a| <= 1) and shift b."""
        mag_logit, phase_raw = raw_a.chunk(2, dim=-1)
        r = torch.sigmoid(mag_logit + 2.0)
        theta = math.pi * torch.tanh(phase_raw)
        a = torch.cat([r * torch.cos(theta), r * torch.sin(theta)], dim=-1)
        b = 0.35 * torch.tanh(raw_b)
        return a, b

    @staticmethod
    def _scatter_gate_affine(
        B: int,
        G: int,
        N: int,
        D: int,
        q0: torch.Tensor,
        q1: torch.Tensor,
        is_2q: torch.Tensor,
        act: torch.Tensor,
        a0: torch.Tensor,
        b0: torch.Tensor,
        a1: torch.Tensor,
        b1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scatter per-gate complex affine operators (a0, b0) and (a1, b1) into an (B, G, N, D) tensor."""
        half = D // 2
        a_id = torch.cat(
            [
                torch.ones((B, G, N, half), dtype=a0.dtype, device=a0.device),
                torch.zeros((B, G, N, half), dtype=a0.dtype, device=a0.device),
            ],
            dim=-1,
        )
        b_id = torch.zeros((B, G, N, D), dtype=b0.dtype, device=b0.device)

        act_m = act.unsqueeze(-1)
        act_2q = (act & is_2q).unsqueeze(-1)
        id_1 = a_id[:, :, 0, :]

        a0_eff = torch.where(act_m, a0, id_1)
        b0_eff = torch.where(act_m, b0, torch.zeros_like(b0))
        a1_eff = torch.where(act_2q, a1, id_1)
        b1_eff = torch.where(act_2q, b1, torch.zeros_like(b1))

        idx0 = q0.view(B, G, 1, 1).expand(-1, -1, 1, D)
        idx1 = q1.view(B, G, 1, 1).expand(-1, -1, 1, D)

        a_step = a_id.scatter(2, idx1, a1_eff.unsqueeze(2)).scatter(2, idx0, a0_eff.unsqueeze(2))
        b_step = b_id.scatter(2, idx1, b1_eff.unsqueeze(2)).scatter(2, idx0, b0_eff.unsqueeze(2))
        return a_step, b_step

    def _build_entanglement_bias(
        self,
        N: int,
        qubits: torch.Tensor,
        gate_embs: torch.Tensor,
        step_mask: torch.Tensor | None,
        valid_slot: torch.Tensor,
    ) -> torch.Tensor | None:
        """Build an (B, n_heads, N, N) attention bias matrix encoding the 2-qubit entanglement graph.
        Returns None for large N (> 256) so SDPA uses O(N)-memory FlashAttention instead of O(N^2) bias.
        """
        if N > 64:
            return None
        B, G, _ = gate_embs.shape
        H = self.cfg.n_heads
        device = gate_embs.device
        dtype = gate_embs.dtype
        bias = torch.zeros((B, N * N, H), dtype=dtype, device=device)
        if G > 0:
            q0 = qubits[:, :, 0].clamp(0, N - 1)
            q1 = qubits[:, :, 1].clamp(0, N - 1)
            act = step_mask if step_mask is not None else (qubits[:, :, 0] >= 0)
            is_2q = act & (qubits[:, :, 1] >= 0) & (qubits[:, :, 0] != qubits[:, :, 1])
            w = self.edge_bias_proj(gate_embs) * is_2q.unsqueeze(-1).to(dtype)
            flat_01 = (q0 * N + q1).unsqueeze(-1).expand(-1, -1, H)
            flat_10 = (q1 * N + q0).unsqueeze(-1).expand(-1, -1, H)
            bias.scatter_add_(1, flat_01, w)
            bias.scatter_add_(1, flat_10, w)
        bias = torch.tanh(bias.view(B, N, N, H).permute(0, 3, 1, 2) * 0.5)
        invalid_key = (~valid_slot).view(B, 1, 1, N)
        return bias.masked_fill(invalid_key, -1.0e4)

    def _sparse_local_h_chunk(
        self,
        h: torch.Tensor,
        qubits: torch.Tensor,
        gate_embs: torch.Tensor,
        step_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Memory-bounded O(B * D) batched local state updater for massive N where (B, G, N, D) would be large."""
        B, N, D = h.shape
        G = qubits.shape[1]
        if G == 0:
            return h
        kf = self.k_fiber
        mc = self.m_ch
        q0_all = qubits[:, :, 0].clamp(0, N - 1)
        q1_all = qubits[:, :, 1].clamp(0, N - 1)
        is_2q_all = (qubits[:, :, 1] >= 0) & (qubits[:, :, 0] != qubits[:, :, 1])
        act_all = step_mask if step_mask is not None else (qubits[:, :, 0] >= 0)

        # Evaluate neural gate operators across all G steps in one batched pass (O(1) kernel launches)
        idx0_all = q0_all.unsqueeze(-1).expand(-1, -1, D)
        idx1_all = q1_all.unsqueeze(-1).expand(-1, -1, D)
        h0 = h.gather(1, idx0_all)  # (B, G, D)
        h1 = h.gather(1, idx1_all)  # (B, G, D)
        h0_n, h1_n = self.ln_h(h0), self.ln_h(h1)

        W1 = self.mat_1q(gate_embs).view(B, G, kf, kf)
        h0_lin = torch.einsum("bgmk,bgkl->bgml", h0_n.view(B, G, mc, kf), W1).reshape(B, G, D)
        d1, m1 = self.op_1q(torch.cat([h0_n, h0_lin, gate_embs], dim=-1)).chunk(2, dim=-1)
        b0_1q = 0.25 * h0_lin + 0.25 * torch.sigmoid(m1) * d1

        W2 = self.mat_2q(gate_embs).view(B, G, 2 * kf, 2 * kf)
        pair_f = torch.cat([h0_n.view(B, G, mc, kf), h1_n.view(B, G, mc, kf)], dim=-1)
        pair_lin = torch.einsum("bgmk,bgkl->bgml", pair_f, W2)
        h0_lin2 = pair_lin[:, :, :, :kf].reshape(B, G, D)
        h1_lin2 = pair_lin[:, :, :, kf:].reshape(B, G, D)
        d2_0, m2_0, d2_1, m2_1 = self.op_2q(
            torch.cat([h0_n, h1_n, h0_lin2, h1_lin2, gate_embs], dim=-1)
        ).chunk(4, dim=-1)
        b0_2q = 0.25 * h0_lin2 + 0.25 * torch.sigmoid(m2_0) * d2_0
        b1_2q = 0.25 * h1_lin2 + 0.25 * torch.sigmoid(m2_1) * d2_1

        act_m = act_all.unsqueeze(-1).to(h.dtype)
        is2_m = (act_all & is_2q_all).unsqueeze(-1).to(h.dtype)
        delta0 = torch.where(is_2q_all.unsqueeze(-1), b0_2q, b0_1q) * act_m
        delta1 = b1_2q * is2_m

        h = h.clone()
        h.scatter_add_(1, idx0_all, delta0)
        h.scatter_add_(1, idx1_all, delta1)
        return h

    def _parallel_scan_chunk(
        self,
        h: torch.Tensor,
        qubits: torch.Tensor,
        gate_embs: torch.Tensor,
        step_mask: torch.Tensor | None = None,
        return_trajectory: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Evolve G gates on latent state h via Multi-Hop Picard Parallel Associative Scan in O(K * log_2 G) steps."""
        B, N, D = h.shape
        G = qubits.shape[1]
        if G == 0:
            return h, (h.unsqueeze(1)[:, :0] if return_trajectory else None)

        # If (B * G * N * D) reaches ~8M floats (~32 MB) and trajectory is not needed, use O(B*D)-memory sparse update.
        # evolve_state sizes chunks to this same element budget, so equality is
        # the common large-chunk case and must take the sparse path too.
        max_scan_elems = int(os.environ.get("SMQ_MAX_SCAN_ELEMS", str(1 << 23)))
        if (not return_trajectory) and (B * G * N * D >= max_scan_elems or N > 128):
            return self._sparse_local_h_chunk(h, qubits, gate_embs, step_mask=step_mask), None

        kf = self.k_fiber
        mc = self.m_ch
        q0 = qubits[:, :, 0].clamp(0, N - 1)
        q1 = qubits[:, :, 1].clamp(0, N - 1)
        is_2q = (qubits[:, :, 1] >= 0) & (qubits[:, :, 0] != qubits[:, :, 1])
        act = step_mask if step_mask is not None else (qubits[:, :, 0] >= 0)
        is_2q_col = is_2q.unsqueeze(-1)

        idx0 = q0.view(B, G, 1, 1).expand(-1, -1, 1, D)
        idx1 = q1.view(B, G, 1, 1).expand(-1, -1, 1, D)

        W1 = self.mat_1q(gate_embs).view(B, G, kf, kf)
        W2 = self.mat_2q(gate_embs).view(B, G, 2 * kf, 2 * kf)

        n_passes = self.n_scan_passes if G > 1 else 1
        h_prev = h.unsqueeze(1).expand(B, G, N, D)
        h_traj = None
        h_final = h

        for p_idx in range(n_passes):
            last_pass = p_idx == n_passes - 1
            h0 = h_prev.gather(2, idx0).squeeze(2)
            h1 = h_prev.gather(2, idx1).squeeze(2)
            h0_n, h1_n = self.ln_h(h0), self.ln_h(h1)

            h0_lin = torch.einsum("bgmk,bgkl->bgml", h0_n.view(B, G, mc, kf), W1).reshape(B, G, D)
            d1, m1 = self.op_1q(torch.cat([h0_n, h0_lin, gate_embs], dim=-1)).chunk(2, dim=-1)
            b0_1q = 0.25 * h0_lin + 0.25 * torch.sigmoid(m1) * d1
            a0_1q, _ = self._to_complex_affine(m1, d1)

            pair_f = torch.cat([h0_n.view(B, G, mc, kf), h1_n.view(B, G, mc, kf)], dim=-1)
            pair_lin = torch.einsum("bgmk,bgkl->bgml", pair_f, W2)
            h0_lin2 = pair_lin[:, :, :, :kf].reshape(B, G, D)
            h1_lin2 = pair_lin[:, :, :, kf:].reshape(B, G, D)
            d2_0, m2_0, d2_1, m2_1 = self.op_2q(
                torch.cat([h0_n, h1_n, h0_lin2, h1_lin2, gate_embs], dim=-1)
            ).chunk(4, dim=-1)
            b0_2q = 0.25 * h0_lin2 + 0.25 * torch.sigmoid(m2_0) * d2_0
            b1_2q = 0.25 * h1_lin2 + 0.25 * torch.sigmoid(m2_1) * d2_1
            a0_2q, _ = self._to_complex_affine(m2_0, d2_0)
            a1_2q, _ = self._to_complex_affine(m2_1, d2_1)

            a0 = torch.where(is_2q_col, a0_2q, a0_1q)
            b0 = torch.where(is_2q_col, b0_2q, b0_1q)
            a_step, b_step = self._scatter_gate_affine(
                B, G, N, D, q0, q1, is_2q, act, a0, b0, a1_2q, b1_2q
            )

            if last_pass and not return_trajectory:
                h_final = _complex_affine_reduce(a_step, b_step, h)
            else:
                h_scan = _complex_affine_scan(a_step, b_step, h)
                h_final = h_scan[:, -1]
                if last_pass:
                    h_traj = h_scan
                else:
                    h_prev = torch.cat([h.unsqueeze(1), h_scan[:, :-1]], dim=1)

        return h_final, h_traj

    def _apply_neural_spinor_step(
        self,
        psi: torch.Tensor,
        w_b: torch.Tensor,
        h_step: torch.Tensor,
        qubits_t: torch.Tensor,
        gate_emb_t: torch.Tensor,
        u1_t: torch.Tensor,
        u2_t: torch.Tensor,
        act_t: torch.Tensor,
        q_pair_cpu: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evolve neural spinor branches (psi, w_b) using synthesized neural operators (u1_t, u2_t)
        without ever allocating (B, N, 2M, 2) or redundant (B, N, M, 2) clones."""
        B, N, M, _ = psi.shape
        D = h_step.shape[-1]

        with torch.no_grad(), torch.autocast(device_type=psi.device.type, enabled=False):
            # Sync-free fast path when B == 1 and CPU qubit indices (q0_i, q1_i) are supplied
            if B == 1 and q_pair_cpu is not None:
                q0_i, q1_i = q_pair_cpu
                if q0_i < 0:
                    return psi, w_b
                q0_i = max(0, min(N - 1, q0_i))
                if q1_i < 0 or q1_i == q0_i:
                    psi0 = psi[:, q0_i]
                    U1 = torch.complex(u1_t[:, :4].view(1, 2, 2), u1_t[:, 4:8].view(1, 2, 2))
                    psi0_1q = torch.einsum("bij,bmj->bmi", U1, psi0)
                    n1q_raw = torch.linalg.norm(psi0_1q, dim=-1)  # (1, M)
                    psi[:, q0_i] = psi0_1q / n1q_raw.clamp_min(1e-8).unsqueeze(-1)
                    # Fold the (non-unitary synthesized) norm into branch weights
                    # instead of discarding it by renormalizing spinors alone.
                    w_b = w_b * n1q_raw
                    w_b = w_b / torch.linalg.norm(w_b, dim=-1, keepdim=True).clamp_min(1e-8)
                    return psi, w_b
                q1_i = max(0, min(N - 1, q1_i))
                psi0 = psi[:, q0_i]
                psi1 = psi[:, q1_i]
                U2 = torch.complex(u2_t[:, :16].view(1, 2, 2, 2, 2), u2_t[:, 16:32].view(1, 2, 2, 2, 2))
                Phi = torch.einsum("bijac,bma,bmc->bmij", U2, psi0, psi1)
                # Schmidt split via batched SVD: Phi_m = sum_s S[m,s] * U[m,:,s] (x) Vh[m,s,:].
                # The previous QR A/B split is exact before pruning but its
                # non-orthogonal components make weight pruning catastrophic on
                # uncomputation circuits (QFT/IQFT); Schmidt components are the
                # optimal per-gate truncation basis.
                U_svd, S_svd, Vh_svd = torch.linalg.svd(Phi)
                w_cand = torch.cat([w_b * S_svd[:, :, 0], w_b * S_svd[:, :, 1]], dim=1)
                u_cand = torch.cat([U_svd[:, :, :, 0], U_svd[:, :, :, 1]], dim=1)
                v_cand = torch.cat([Vh_svd[:, :, 0, :], Vh_svd[:, :, 1, :]], dim=1)

                ov_u = torch.bmm(u_cand.conj(), u_cand.transpose(1, 2))
                ov_v = torch.bmm(v_cand.conj(), v_cand.transpose(1, 2))
                # Full-register rest overlap at every N: candidates may only be
                # merged when their full product states coincide, not merely
                # their spinors on the gated pair.
                q0_t = qubits_t[:, 0].clamp(0, N - 1)
                q1_t = qubits_t[:, 1].clamp(0, N - 1)
                ov_rest = _overlap_product(psi, psi, skip_q0=q0_t, skip_q1=q1_t)
                ov = ov_rest.repeat(1, 2, 2) * ov_u * ov_v

                self_ov = ov.diagonal(dim1=1, dim2=2).real.clamp_min(1e-12)
                inv = torch.rsqrt(self_ov)
                ov = ov * inv.unsqueeze(2) * inv.unsqueeze(1)
                same = ov.abs() > 1.0 - 1e-5
                upper = torch.triu(
                    torch.ones((2 * M, 2 * M), dtype=torch.bool, device=psi.device), diagonal=1
                ).unsqueeze(0)
                dup = (same & upper).any(dim=1)
                w_folded = torch.einsum("bij,bj->bi", same.to(ov.dtype) * ov, w_cand).masked_fill(dup, 0.0)

                # Prune by folded weight only.  The learned scorer sits inside
                # no_grad and therefore never trains; its random modulation
                # must not perturb which branches survive.
                top_idx = torch.topk(w_folded.abs(), k=M, dim=1).indices
                w_2q = w_folded.gather(1, top_idx)
                w_b = w_2q / torch.linalg.norm(w_2q, dim=1, keepdim=True).clamp_min(1e-8)

                parent_idx = top_idx % M
                idx_t2 = top_idx.unsqueeze(-1).expand(-1, -1, 2)
                u_sel = u_cand.gather(1, idx_t2)
                v_sel = v_cand.gather(1, idx_t2)
                psi = psi.index_select(2, parent_idx[0])
                psi[:, q0_i] = u_sel
                psi[:, q1_i] = v_sel
                return psi, w_b

            q0 = qubits_t[:, 0].clamp(0, N - 1)
            q1 = qubits_t[:, 1].clamp(0, N - 1)
            is_2q = (qubits_t[:, 1] >= 0) & (qubits_t[:, 0] != qubits_t[:, 1])

            idx0_p = q0.view(B, 1, 1, 1).expand(-1, 1, M, 2)
            idx1_p = q1.view(B, 1, 1, 1).expand(-1, 1, M, 2)
            psi0 = psi.gather(1, idx0_p).squeeze(1)  # (B, M, 2)
            psi1 = psi.gather(1, idx1_p).squeeze(1)  # (B, M, 2)

            U1 = torch.complex(u1_t[:, :4].view(B, 2, 2), u1_t[:, 4:8].view(B, 2, 2))
            psi0_1q = torch.einsum("bij,bmj->bmi", U1, psi0)
            n1q_raw = torch.linalg.norm(psi0_1q, dim=-1)  # (B, M)
            psi0_1q = psi0_1q / n1q_raw.clamp_min(1e-8).unsqueeze(-1)

            U2 = torch.complex(u2_t[:, :16].view(B, 2, 2, 2, 2), u2_t[:, 16:32].view(B, 2, 2, 2, 2))
            Phi = torch.einsum("bijac,bma,bmc->bmij", U2, psi0, psi1)
            # Schmidt split via batched SVD (see fast path).
            U_svd, S_svd, Vh_svd = torch.linalg.svd(Phi)
            w_cand = torch.cat([w_b * S_svd[:, :, 0], w_b * S_svd[:, :, 1]], dim=1)  # (B, 2M)
            u_cand = torch.cat([U_svd[:, :, :, 0], U_svd[:, :, :, 1]], dim=1)  # (B, 2M, 2)
            v_cand = torch.cat([Vh_svd[:, :, 0, :], Vh_svd[:, :, 1, :]], dim=1)  # (B, 2M, 2)

            # Compute 2M x 2M overlap with the full-register rest overlap at every N.
            ov_u = torch.bmm(u_cand.conj(), u_cand.transpose(1, 2))
            ov_v = torch.bmm(v_cand.conj(), v_cand.transpose(1, 2))
            ov_rest = _overlap_product(psi, psi, skip_q0=q0, skip_q1=q1)  # (B, M, M)
            ov = ov_rest.repeat(1, 2, 2) * ov_u * ov_v

            self_ov = ov.diagonal(dim1=1, dim2=2).real.clamp_min(1e-12)
            inv = torch.rsqrt(self_ov)
            ov = ov * inv.unsqueeze(2) * inv.unsqueeze(1)
            same = ov.abs() > 1.0 - 1e-5
            upper = torch.triu(
                torch.ones((2 * M, 2 * M), dtype=torch.bool, device=psi.device), diagonal=1
            ).unsqueeze(0)
            dup = (same & upper).any(dim=1)
            w_folded = torch.einsum("bij,bj->bi", same.to(ov.dtype) * ov, w_cand).masked_fill(dup, 0.0)

            # Prune by folded weight only (see fast path: scorer never trains).
            top_idx = torch.topk(w_folded.abs(), k=M, dim=1).indices  # (B, M) in 0..2M-1

            w_2q = w_folded.gather(1, top_idx)
            w_2q = w_2q / torch.linalg.norm(w_2q, dim=1, keepdim=True).clamp_min(1e-8)

            parent_idx = top_idx % M  # (B, M) in 0..M-1
            idx_t2 = top_idx.unsqueeze(-1).expand(-1, -1, 2)
            u_sel = u_cand.gather(1, idx_t2)  # (B, M, 2)
            v_sel = v_cand.gather(1, idx_t2)  # (B, M, 2)

            if B == 1:
                if bool(act_t[0]):
                    q0_i = int(q0[0].item())
                    if bool(is_2q[0]):
                        q1_i = int(q1[0].item())
                        psi = psi.index_select(2, parent_idx[0])
                        psi[:, q0_i] = u_sel
                        psi[:, q1_i] = v_sel
                        w_b = w_2q
                    else:
                        psi[:, q0_i] = psi0_1q
                        w_b = w_b * n1q_raw
                        w_b = w_b / torch.linalg.norm(w_b, dim=-1, keepdim=True).clamp_min(1e-8)
                return psi, w_b

            act_2q = act_t & is_2q
            act_1q = act_t & (~is_2q)
            eff_parent = torch.where(
                act_2q.unsqueeze(1),
                parent_idx,
                torch.arange(M, device=psi.device).unsqueeze(0).expand(B, -1),
            )
            psi_next = psi.gather(2, eff_parent.view(B, 1, M, 1).expand(-1, N, -1, 2))
            q0_new = torch.where(
                act_2q.view(B, 1, 1),
                u_sel,
                torch.where(act_1q.view(B, 1, 1), psi0_1q, psi0),
            )
            q1_new = torch.where(act_2q.view(B, 1, 1), v_sel, psi1)
            psi_next.scatter_(1, idx1_p, q1_new.unsqueeze(1))
            psi_next.scatter_(1, idx0_p, q0_new.unsqueeze(1))
            w_1q = w_b * n1q_raw
            w_1q = w_1q / torch.linalg.norm(w_1q, dim=-1, keepdim=True).clamp_min(1e-8)
            w_next = torch.where(
                act_2q.view(B, 1), w_2q, torch.where(act_1q.view(B, 1), w_1q, w_b)
            )

        return psi_next, w_next

    def _branch_bloch_4(
        self,
        psi: torch.Tensor | TensorRegister | IndependentRegisters,
        w_b: torch.Tensor | None,
        right_envs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute local (<X_q>, <Y_q>, <Z_q>, <Z_q Z_{q+1}>) from learned spinor branches (psi, w_b)
        with O(B * M * M) working memory (never allocates ov or z_op of shape (B, N, M, M))."""
        if isinstance(psi, TensorRegister):
            return psi.observables()
        if isinstance(psi, IndependentRegisters):
            device = psi.parts[0][0].device
            out = torch.empty((1, psi.width, 4), device=device)
            owner = torch.empty(psi.width, dtype=torch.long, device=device)
            for i, (wires, state) in enumerate(psi.parts):
                out[:, wires] = self._branch_bloch_4(*state[1:4])
                owner[wires] = i
            # Consecutive wires in distinct registers have independent Z values.
            z = out[0, :, 2]
            out[0, :, 3] = torch.where(owner == owner.roll(-1), out[0, :, 3], z * z.roll(-1))
            return out
        with torch.no_grad(), torch.autocast(device_type=psi.device.type, enabled=False):
            B, N, M, _ = psi.shape
            device = psi.device
            if right_envs is None:
                n_vec = torch.full((B,), N, dtype=torch.long, device=device)
                suff_t = self._build_right_envs(psi, n_vec)
            else:
                suff_t = right_envs

            W = torch.einsum("bm,bk->bmk", w_b.conj(), w_b)
            ex_l, ey_l, ez_l, ezz_l = [], [], [], []
            pref_q = torch.ones((B, M, M), dtype=psi.dtype, device=device)
            mid_prod = (
                _overlap_product(psi[:, 1 : N - 1], psi[:, 1 : N - 1])
                if N > 2
                else torch.ones_like(W)
            )

            for q in range(N):
                pq = psi[:, q]  # (B, M, 2)
                suff_q = suff_t[:, q]
                env_1q = W * pref_q * suff_q
                p0 = torch.einsum("bmk,bm,bk->b", env_1q, pq[:, :, 0].conj(), pq[:, :, 0]).real
                p1 = torch.einsum("bmk,bm,bk->b", env_1q, pq[:, :, 1].conj(), pq[:, :, 1]).real
                c01 = torch.einsum("bmk,bm,bk->b", env_1q, pq[:, :, 0].conj(), pq[:, :, 1])
                norm_q = (p0 + p1).clamp_min(1e-8)
                ex_l.append((2.0 * c01.real) / norm_q)
                ey_l.append((2.0 * c01.imag) / norm_q)
                ez_l.append((p0 - p1) / norm_q)

                qn = (q + 1) % N
                if qn == q:
                    ezz_l.append(torch.ones((B,), device=device, dtype=torch.float32))
                else:
                    pqn = psi[:, qn]
                    z_q = (
                        pq[:, :, 0].conj().unsqueeze(2) * pq[:, :, 0].unsqueeze(1)
                        - pq[:, :, 1].conj().unsqueeze(2) * pq[:, :, 1].unsqueeze(1)
                    )
                    z_qn = (
                        pqn[:, :, 0].conj().unsqueeze(2) * pqn[:, :, 0].unsqueeze(1)
                        - pqn[:, :, 1].conj().unsqueeze(2) * pqn[:, :, 1].unsqueeze(1)
                    )
                    env_2q = (W * pref_q * suff_t[:, qn]) if qn == q + 1 else (W * mid_prod)
                    val = (env_2q * z_q * z_qn).sum(dim=(-1, -2)).real
                    ezz_l.append(val / norm_q)

                ov_q = torch.bmm(pq.conj(), pq.transpose(1, 2))
                pref_q = pref_q * ov_q

            return torch.stack(
                [
                    torch.stack(ex_l, dim=1),
                    torch.stack(ey_l, dim=1),
                    torch.stack(ez_l, dim=1),
                    torch.stack(ezz_l, dim=1),
                ],
                dim=-1,
            ).clamp(-1.0, 1.0)

    def apply_gate_step(
        self,
        h: torch.Tensor,
        qubits: torch.Tensor,
        gate_emb: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-step sync-free neural gate transition on latent state h (B, N, D)."""
        _ = attn_mask
        smask = active_mask.unsqueeze(1) if active_mask is not None else None
        h_next, _ = self._parallel_scan_chunk(
            h, qubits.unsqueeze(1), gate_emb.unsqueeze(1), step_mask=smask, return_trajectory=False
        )
        return h_next

    def project_readout_state(
        self,
        h: torch.Tensor,
        n_vec: torch.Tensor,
        op_loss: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project evolved neural latent state h (B, N, D) into (h, psi, w_b, right_envs, op_loss) in O(1) depth."""
        B, n_qubits, _ = h.shape
        device = h.device
        M = self.n_branches
        with torch.autocast(device_type=device.type, enabled=False):
            hf = self.ln_spinor(h.float())
            q_valid_b = torch.arange(n_qubits, device=device).unsqueeze(0) < n_vec.unsqueeze(1)
            q_valid_f = q_valid_b.unsqueeze(-1).float()
            h_mean = (hf * q_valid_f).sum(dim=1) / n_vec.unsqueeze(1).clamp_min(1).float()

            sp_raw = self.spinor_head(hf).view(B, n_qubits, M, 2, 2)
            psi = torch.complex(sp_raw[..., 0], sp_raw[..., 1])
            psi = psi / torch.linalg.norm(psi, dim=-1, keepdim=True).clamp_min(1e-6)

            w_raw = self.branch_w_head(h_mean).view(B, M, 2)
            w_b = torch.complex(w_raw[..., 0], w_raw[..., 1])
            w_b = w_b / torch.linalg.norm(w_b, dim=-1, keepdim=True).clamp_min(1e-6)

        right_envs_t = self._build_right_envs(psi, n_vec)
        return (h, psi, w_b, right_envs_t, op_loss)

    def _build_right_envs(
        self, psi: torch.Tensor, n_vec: torch.Tensor
    ) -> torch.Tensor:
        """Compute right-to-left overlap environments (B, N, M, M) in-place with zero extra (B, N, M, M) temporaries."""
        B, n_qubits, M, _ = psi.shape
        device = psi.device
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            out = torch.empty((B, n_qubits, M, M), dtype=psi.dtype, device=device)
            if n_qubits == 0:
                return out
            run = torch.ones((B, M, M), dtype=psi.dtype, device=device)
            out[:, n_qubits - 1] = run
            for k in range(n_qubits - 1, 0, -1):
                pk = psi[:, k]  # (B, M, 2)
                ov_k = torch.bmm(pk.conj(), pk.transpose(1, 2))  # (B, M, M)
                valid_k = (k < n_vec).view(B, 1, 1)
                ov_k = torch.where(valid_k, ov_k, torch.ones_like(ov_k))
                run = run * ov_k
                out[:, k - 1] = run
            return out

    @torch.no_grad()
    def _evolve_registers(self, n, gate_ids, params, partition, progress_cb, gate_cb):
        """Reuse the same learned model for independent factors, without a Cartesian product."""
        device = gate_ids.device
        total = gate_ids.size(1)
        h = self.ket0_state.new_empty((1, n, self.cfg.d_model))
        parts = []
        # Repeated registers can share immutable predictions, including their
        # overlap environments. The sampler still draws each register separately.
        ids_cpu = gate_ids[0].detach().cpu().numpy()
        angles_cpu = params[0].detach().float().cpu().numpy()
        cache = {}
        done = 0
        for group, indices, local in partition:
            wires = torch.tensor(group, device=device)
            key = (len(group), ids_cpu[indices].tobytes(), local.tobytes(),
                   angles_cpu[indices].tobytes())

            def progress(step, _total):
                progress_cb(done + step, total)

            def gate(step, _total, name, qs, angles):
                gate_cb(done + step, total, name, tuple(group[q] for q in qs), angles)

            state = cache.get(key)
            if state is None:
                index = torch.tensor(indices, dtype=torch.long, device=device)
                state, _ = self.evolve_state(
                    len(group), gate_ids.index_select(1, index),
                    torch.as_tensor(local, device=device).unsqueeze(0),
                    params.index_select(1, index),
                    progress_cb=progress if progress_cb is not None else None,
                    gate_cb=gate if gate_cb is not None else None,
                )
                cache[key] = state
            else:
                if gate_cb is not None and indices:
                    name, angles = self._gate_name_params(gate_ids, params, indices[-1])
                    gate(len(indices), total, name, [q for q in local[-1] if q >= 0], angles)
                if progress_cb is not None:
                    progress(len(indices), total)
            h[:, wires] = state[0]
            parts.append((wires, state))
            done += len(indices)
        return (h, IndependentRegisters(parts, n), None, None, h.new_zeros(())), None

    def evolve_state(
        self,
        n_qubits: int,
        gate_ids: torch.Tensor,
        qubits: torch.Tensor,
        params: torch.Tensor,
        unitaries: torch.Tensor | None = None,
        step_mask: torch.Tensor | None = None,
        n_vec: torch.Tensor | None = None,
        return_trajectory: bool = False,
        progress_cb=None,
        gate_cb=None,
        force_neural: bool = True,
    ) -> tuple[EvolvedState, torch.Tensor | None]:
        """Run the parallel scan on h and evolve the register with learned gates."""
        _ = force_neural
        B, G = gate_ids.shape
        device = gate_ids.device
        psi = None
        if B == 1 and not self.training and not return_trajectory and step_mask is None:
            if n_vec is None or int(n_vec[0]) == n_qubits:
                partition = _independent_registers(n_qubits, qubits[0])
                if partition:
                    return self._evolve_registers(
                        n_qubits, gate_ids, params, partition, progress_cb, gate_cb
                    )
                psi = TensorRegister.for_circuit(n_qubits, qubits[0], self.n_branches)
        if n_vec is None:
            n_vec = torch.full((B,), n_qubits, dtype=torch.long, device=device)

        valid_slot = torch.arange(n_qubits, device=device).unsqueeze(0) < n_vec.unsqueeze(1)
        h = self.init_state(B, n_qubits, device)
        if psi is None:
            psi, w_b = self.init_spinor_branches(B, n_qubits, device)
        else:
            w_b = None
        op_loss = torch.zeros((), device=device, dtype=torch.float32)
        traj_b4 = [] if return_trajectory else None
        traj_in = [] if return_trajectory else None
        base_ch = max(1, int(os.environ.get("SMQ_GATE_CHUNK", "16384")))
        max_scan_elems = int(os.environ.get("SMQ_MAX_SCAN_ELEMS", str(1 << 23)))
        CH = max(1, min(base_ch, max_scan_elems // max(1, B * n_qubits * self.cfg.d_model)))
        attn_bias = None

        def apply_chunk(psi, w_b, start, end, u1, u2):
            qs = qubits[:, start:end]
            if isinstance(psi, TensorRegister):
                psi.apply(qs, u1, u2, last=end == G)
                return psi, None
            return self._spinor_apply_fused(psi, w_b, qs, u1, u2)

        if G > 0 and G <= CH:
            if progress_cb is not None:
                progress_cb(0, G)
            last_prog_t = time.perf_counter()
            gate_embs, u1_all, u2_all = self.synthesize_gates(gate_ids, params)
            if unitaries is not None and self.training:
                act_all = step_mask if step_mask is not None else (qubits[:, :, 0] >= 0)
                is_2q_all = (qubits[:, :, 1] >= 0) & (qubits[:, :, 0] != qubits[:, :, 1])
                m1 = (act_all & (~is_2q_all)).unsqueeze(-1).float()
                m2 = (act_all & is_2q_all).unsqueeze(-1).float()
                l1 = ((u1_all - unitaries[:, :, :8].float()) ** 2 * m1).sum() / (
                    m1.sum() * 8.0
                ).clamp_min(1.0)
                l2 = ((u2_all - unitaries[:, :, :32].float()) ** 2 * m2).sum() / (
                    m2.sum() * 32.0
                ).clamp_min(1.0)
                op_loss = l1 + l2

            # 1. Evolve latent register h across all G gates via Multi-Hop O(log_2 G) Parallel Scan.
            h, h_traj = self._parallel_scan_chunk(
                h, qubits, gate_embs, step_mask=step_mask, return_trajectory=return_trajectory
            )
            attn_bias = self._build_entanglement_bias(
                n_qubits, qubits, gate_embs, step_mask, valid_slot
            )

            # 2. Evolve neural spinor branches (psi, w_b) using synthesized neural operators (u1_all, u2_all)
            if B == 1 and not self.training and not return_trajectory and step_mask is None:
                psi, w_b = apply_chunk(psi, w_b, 0, G, u1_all, u2_all)
                if progress_cb is not None:
                    progress_cb(G, G)
            else:
                # 2. Evolve neural spinor branches (psi, w_b) using synthesized neural operators (u1_all, u2_all)
                u1_det, u2_det = u1_all.detach(), u2_all.detach()
                q_cpu_list = qubits[0].detach().cpu().tolist() if B == 1 else None
                act_cpu_list = (
                    step_mask[0].detach().cpu().tolist()
                    if (B == 1 and step_mask is not None)
                    else None
                )
                for t in range(G):
                    act_t = step_mask[:, t] if step_mask is not None else (qubits[:, t, 0] >= 0)
                    if gate_cb is not None and (act_cpu_list[t] if act_cpu_list is not None else bool(act_t[0])):
                        step_name, step_ps = self._gate_name_params(gate_ids, params, t)
                        if step_name not in ("", "ID"):
                            gate_cb(
                                t + 1,
                                G,
                                step_name,
                                tuple(int(q) for q in qubits[0, t] if int(q) >= 0),
                                step_ps,
                            )
                    h_t = h_traj[:, t] if h_traj is not None else h
                    qp_cpu = None
                    if q_cpu_list is not None:
                        if act_cpu_list is not None and not act_cpu_list[t]:
                            qp_cpu = (-1, -1)
                        else:
                            qp_cpu = (int(q_cpu_list[t][0]), int(q_cpu_list[t][1]))
                    psi, w_b = self._apply_neural_spinor_step(
                        psi, w_b, h_t, qubits[:, t], gate_embs[:, t], u1_det[:, t], u2_det[:, t], act_t, q_pair_cpu=qp_cpu
                    )
                    if return_trajectory:
                        b4 = self._branch_bloch_4(psi, w_b)
                        traj_b4.append(b4)
                        traj_in.append(torch.cat([h_t, b4.to(h_t.dtype)], dim=-1))
                    if progress_cb is not None and ((t & 15) == 15 or t == G - 1):
                        now = time.perf_counter()
                        if now - last_prog_t >= 0.08 or t == G - 1:
                            progress_cb(t + 1, G)
                            last_prog_t = now
        elif G > 0:
            if progress_cb is not None:
                progress_cb(0, G)
            op_num1 = torch.zeros((), device=device, dtype=torch.float32)
            op_den1 = torch.zeros((), device=device, dtype=torch.float32)
            op_num2 = torch.zeros((), device=device, dtype=torch.float32)
            op_den2 = torch.zeros((), device=device, dtype=torch.float32)
            for s in range(0, G, CH):
                e = min(G, s + CH)
                ge_c, _u1_c, _u2_c = self.synthesize_gates(
                    gate_ids[:, s:e], params[:, s:e]
                )
                sm_c = step_mask[:, s:e] if step_mask is not None else None
                if unitaries is not None and self.training:
                    act_c = sm_c if sm_c is not None else (qubits[:, s:e, 0] >= 0)
                    is2_c = (qubits[:, s:e, 1] >= 0) & (
                        qubits[:, s:e, 0] != qubits[:, s:e, 1]
                    )
                    m1 = (act_c & (~is2_c)).unsqueeze(-1).float()
                    m2 = (act_c & is2_c).unsqueeze(-1).float()
                    op_num1 = op_num1 + (
                        (_u1_c - unitaries[:, s:e, :8].float()) ** 2 * m1
                    ).sum()
                    op_den1 = op_den1 + m1.sum() * 8.0
                    op_num2 = op_num2 + (
                        (_u2_c - unitaries[:, s:e, :32].float()) ** 2 * m2
                    ).sum()
                    op_den2 = op_den2 + m2.sum() * 32.0
                h, h_traj = self._parallel_scan_chunk(
                    h, qubits[:, s:e], ge_c, step_mask=sm_c, return_trajectory=return_trajectory
                )
                cbias = self._build_entanglement_bias(
                    n_qubits, qubits[:, s:e], ge_c, sm_c, valid_slot
                )
                if cbias is not None:
                    attn_bias = cbias if attn_bias is None else (attn_bias + cbias)
                # Evolve spinor branches gate-by-gate inside the chunk, exactly as
                # the G <= CH path does.  Projecting psi from final h instead would
                # silently switch to the (largely untrained) spinor head on large
                # circuits and corrupt branch phases / branch_logp.
                if B == 1 and not self.training and not return_trajectory and sm_c is None:
                    psi, w_b = apply_chunk(psi, w_b, s, e, _u1_c, _u2_c)
                else:
                    u1_det_c, u2_det_c = _u1_c.detach(), _u2_c.detach()
                    q_cpu_c = qubits[0, s:e].detach().cpu().tolist() if B == 1 else None
                    act_cpu_c = (
                        sm_c[0].detach().cpu().tolist()
                        if (B == 1 and sm_c is not None)
                        else None
                    )
                    for t in range(e - s):
                        act_t = (
                            sm_c[:, t]
                            if sm_c is not None
                            else (qubits[:, s + t, 0] >= 0)
                        )
                        h_t = h_traj[:, t] if h_traj is not None else h
                        qp_cpu = None
                        if q_cpu_c is not None:
                            if act_cpu_c is not None and not act_cpu_c[t]:
                                qp_cpu = (-1, -1)
                            else:
                                qp_cpu = (int(q_cpu_c[t][0]), int(q_cpu_c[t][1]))
                        psi, w_b = self._apply_neural_spinor_step(
                            psi,
                            w_b,
                            h_t,
                            qubits[:, s + t],
                            ge_c[:, t],
                            u1_det_c[:, t],
                            u2_det_c[:, t],
                            act_t,
                            q_pair_cpu=qp_cpu,
                        )
                        if return_trajectory:
                            b4 = self._branch_bloch_4(psi, w_b)
                            traj_b4.append(b4)
                            traj_in.append(torch.cat([h_t, b4.to(h_t.dtype)], dim=-1))
                if gate_cb is not None:
                    step_name, step_ps = self._gate_name_params(gate_ids, params, e - 1)
                    if step_name not in ("", "ID"):
                        gate_cb(
                            e,
                            G,
                            step_name,
                            tuple(int(q) for q in qubits[0, e - 1] if int(q) >= 0),
                            step_ps,
                        )
                if progress_cb is not None:
                    progress_cb(e, G)
            if unitaries is not None and self.training:
                op_loss = op_num1 / op_den1.clamp_min(1.0) + op_num2 / op_den2.clamp_min(1.0)
        else:
            attn_bias = None if n_qubits > 256 else valid_slot.unsqueeze(1).unsqueeze(2)

        pe = qubit_pos_encoding(n_qubits, self.cfg.d_model, device, h.dtype)
        h = h + torch.tanh(self.pos_scale) * pe
        for mix in self.final_mixers:
            h = mix(h, attn_mask=attn_bias)

        if isinstance(psi, TensorRegister):
            psi.finish()
            return (h, psi, None, None, op_loss), None
        right_envs_t = self._build_right_envs(psi, n_vec)
        state_tuple = (h, psi, w_b, right_envs_t, op_loss)
        if return_trajectory and traj_in:
            b4_stack = torch.stack(traj_b4, dim=1)
            in_stack = torch.stack(traj_in, dim=1)
            n_obs = self.obs_head(in_stack).float()
            base_obs = torch.cat([b4_stack, torch.zeros_like(b4_stack)], dim=-1)
            obs_t = (base_obs + torch.tanh(self.obs_residual_scale.float()) * n_obs).clamp(-1.0, 1.0)
        else:
            obs_t = (
                torch.zeros((B, 0, n_qubits, OBS_DIM), device=device)
                if return_trajectory
                else None
            )
        return state_tuple, obs_t

    @staticmethod
    def _fuse_spinor_segments(qubits_np, U1_np, U2_np, cache=None):
        """Sweep-fuse a gate chunk into exact composite segments.

        One forward sweep over the chunk (the plane): each qubit/pair keeps a
        pending composite unitary that accumulates gates across interleaved
        *disjoint* gates (which commute, so reordering is unitary-exact).
        A pending segment flushes only when a later gate conflicts with its
        qubits.  Multi-gate compositions are memoized by relative pattern +
        gate matrices.  Returns ``[(qubits, U_matrix), ...]`` in flush order
        with U of shape (2,2) or (4,4) in segment qubit order.
        """
        from collections import defaultdict

        q_list = qubits_np.tolist()
        G = len(q_list)
        pending: dict = {}  # key -> [order, first_idx, [(gqs, Ug), ...]]
        by_qubit: dict[int, set] = defaultdict(set)
        segs: list[tuple[tuple[int, ...], np.ndarray]] = []

        def emit(order, gates):
            if len(gates) == 1:
                segs.append((order, gates[0][1]))
                return
            key = None
            if cache is not None:
                rel = tuple(tuple(order.index(q) for q in gqs) for gqs, _ in gates)
                key = (rel, tuple(U.tobytes() for _, U in gates))
                hit = cache.get(key)
                if hit is not None:
                    segs.append((order, hit))
                    return
            Ucur = gates[0][1].copy()
            for _gqs, Ug in gates[1:]:
                Ucur = Ug @ Ucur
            if key is not None:
                if len(cache) > 8192:
                    cache.clear()
                cache[key] = Ucur.copy()
            segs.append((order, Ucur))

        def flush_key(key):
            ent = pending.pop(key, None)
            if ent is None:
                return
            order, _first, gates = ent
            for q in order:
                by_qubit[q].discard(key)
            emit(order, gates)

        pending_get = pending.get
        for i in range(G):
            a, b = q_list[i]
            if a < 0:
                continue
            if b < 0 or a == b:
                q = a
                bq = by_qubit.get(q)
                if bq:
                    for k in list(bq):
                        if k[0] == "2":
                            flush_key(k)
                key = ("1", q)
                ent = pending_get(key)
                if ent is None:
                    pending[key] = [(q,), i, [((q,), U1_np[i])]]
                    by_qubit[q].add(key)
                else:
                    ent[2].append(((q,), U1_np[i]))
            else:
                gqs = (a, b)
                key = ("2", gqs)
                bqa = by_qubit.get(a)
                bqb = by_qubit.get(b)
                if bqa or bqb:
                    conflict = set(bqa or ()) | set(bqb or ())
                    for k in conflict:
                        if k != key:
                            flush_key(k)
                ent = pending_get(key)
                Ug = U2_np[i].reshape(4, 4)
                if ent is None:
                    pending[key] = [gqs, i, [(gqs, Ug)]]
                    by_qubit[a].add(key); by_qubit[b].add(key)
                else:
                    ent[2].append((gqs, Ug))
        for k in sorted(list(pending.keys()), key=lambda kk: pending[kk][1]):
            flush_key(k)
        return segs

    def _spinor_apply_kernel(self, psi, w_b, segs):
        """Persistent-kernel exact spinor folding over fused segments (CUDA, B=1).

        Returns ``(psi, w_b)`` or ``None`` when unavailable/ineligible, in which
        case the caller falls back to the eager fused loop.  Semantics match
        ``_apply_neural_spinor_step`` minus overlap-dedup merging (Schmidt
        weight top-k only), as validated against exact teacher amplitudes.
        """
        try:
            if (
                not psi.is_cuda
                or psi.dtype != torch.complex64
                or psi.shape[0] != 1
                or psi.shape[2] > 256
                or not segs
            ):
                return None
            ext = _load_spinor_ext()
            if ext is None:
                return None
            device = psi.device
            N, M = int(psi.shape[1]), int(psi.shape[2])
            S = len(segs)
            qb_np = np.full((S, 2), -1, dtype=np.int32)
            U1_np = np.tile(np.eye(2, dtype=np.complex64), (S, 1, 1))
            U2_np = np.tile(np.eye(4, dtype=np.complex64).reshape(2, 2, 2, 2), (S, 1, 1, 1, 1))
            for i, (qs, U) in enumerate(segs):
                qb_np[i, : len(qs)] = qs
                if len(qs) == 1:
                    U1_np[i] = U
                else:
                    U2_np[i] = U.reshape(2, 2, 2, 2)
            psi0 = psi[0].detach().clone().contiguous()
            w0 = w_b[0].detach().clone().contiguous()
            psi1 = torch.empty_like(psi0)
            w1 = torch.empty_like(w0)
            qb_t = torch.from_numpy(qb_np).to(device=device)
            U1_t = torch.from_numpy(U1_np).to(device=device)
            U2_t = torch.from_numpy(U2_np).to(device=device)
            ext.spinor_loop(psi0, w0, psi1, w1, qb_t, U1_t, U2_t)
            if os.environ.get("SMQ_SPINOR_SYNC", "0") == "1":
                torch.cuda.synchronize(device)
                if not bool(torch.isfinite(psi0).all()) or not bool(torch.isfinite(w0).all()):
                    return None
            return psi0.unsqueeze(0), w0.unsqueeze(0)
        except Exception:
            return None

    def _spinor_apply_kernel_gpu(self, psi, w_b, qubits_t, u1_t, u2_t):
        """Unfused, fully on-device spinor evolution (CUDA, B=1).

        Builds the (G,2,2)/(G,2,2,2,2) complex operators and int32 qubit table
        directly on the GPU and launches the persistent kernel: no host copies,
        no CPU segment fusion, no stream synchronisation.  Returns ``None`` when
        ineligible so the caller can fall back to the CPU-fused path.
        """
        try:
            if (
                not psi.is_cuda
                or psi.dtype != torch.complex64
                or psi.shape[0] != 1
                or psi.shape[2] > 256
                or qubits_t.shape[1] == 0
            ):
                return None
            ext = _load_spinor_ext()
            if ext is None:
                return None
            G = int(qubits_t.shape[1])
            u1 = u1_t[0].detach().float()
            u2 = u2_t[0].detach().float()
            U1 = torch.complex(u1[:, :4], u1[:, 4:8]).reshape(G, 2, 2).contiguous()
            U2 = torch.complex(u2[:, :16], u2[:, 16:32]).reshape(G, 2, 2, 2, 2).contiguous()
            qb = qubits_t[0].detach().to(torch.int32).contiguous()
            psi0 = psi[0].detach().clone().contiguous()
            w0 = w_b[0].detach().clone().contiguous()
            psi1 = torch.empty_like(psi0)
            w1 = torch.empty_like(w0)
            ext.spinor_loop(psi0, w0, psi1, w1, qb, U1, U2)
            if os.environ.get("SMQ_SPINOR_SYNC", "0") == "1":
                torch.cuda.synchronize(psi.device)
                if not bool(torch.isfinite(psi0).all()) or not bool(torch.isfinite(w0).all()):
                    return None
            return psi0.unsqueeze(0), w0.unsqueeze(0)
        except Exception:
            return None

    def _spinor_apply_levelized(self, psi, w_b, segs):
        """Levelized batched spinor evolution over fused segments (B=1).

        Segments are grouped into depth layers of disjoint qubits.  Per layer:
        1q gates apply fully batched; 2q Phi/SVD for every gate in the layer is
        precomputed in one batched SVD, then gates fold sequentially (weight
        top-k) gathering precomputed candidates by branch origin.  Sequential
        folding semantics are preserved; only the expensive per-gate
        precomputation is batched across the layer.
        """
        device = psi.device
        N, M = int(psi.shape[1]), int(psi.shape[2])
        S = len(segs)
        if S == 0:
            return psi, w_b
        qb_np = np.full((S, 2), -1, dtype=np.int64)
        U1_np = np.tile(np.eye(2, dtype=np.complex64), (S, 1, 1))
        U2_np = np.tile(np.eye(4, dtype=np.complex64).reshape(2, 2, 2, 2), (S, 1, 1, 1, 1))
        for i, (qs, U) in enumerate(segs):
            qb_np[i, : len(qs)] = qs
            if len(qs) == 1:
                U1_np[i] = U
            else:
                U2_np[i] = U.reshape(2, 2, 2, 2)
        qb_t = torch.from_numpy(qb_np).to(device=device, dtype=torch.long)
        U1_t = torch.from_numpy(U1_np).to(device=device)
        U2_t = torch.from_numpy(U2_np).to(device=device)
        # Greedy levelization by qubit conflicts.
        last = [-1] * N
        layers: list[list[int]] = []
        for idx, (qs, _U) in enumerate(segs):
            L = 0
            for q in qs:
                if last[q] + 1 > L:
                    L = last[q] + 1
            while len(layers) <= L:
                layers.append([])
            layers[L].append(idx)
            for q in qs:
                last[q] = L
        w = w_b[0]
        with torch.no_grad():
            for layer in layers:
                if not layer:
                    continue
                idx_t = torch.tensor(layer, dtype=torch.long, device=device)
                qs_t = qb_t[idx_t]  # (g, 2)
                is2 = (qs_t[:, 1] >= 0) & (qs_t[:, 0] != qs_t[:, 1])
                # Batched 1q updates (disjoint qubits, exact).
                if bool((~is2).any()):
                    one_pos = torch.nonzero(~is2).flatten()
                    one_idx = idx_t[one_pos]
                    qq = qs_t[one_pos, 0].clamp(0, N - 1)
                    spin = psi[0, qq]  # (g1, M, 2)
                    new = torch.einsum("gij,gmj->gmi", U1_t[one_idx], spin)
                    norms = new.norm(dim=-1)  # (g1, M)
                    psi[0, qq] = new / norms.clamp_min(1e-8).unsqueeze(-1)
                    logf = torch.log(norms.clamp_min(1e-30)).sum(dim=0)
                    w = w * torch.exp(logf - logf.max())
                    w = w / w.norm().clamp_min(1e-8)
                if not bool(is2.any()):
                    continue
                two_pos = torch.nonzero(is2).flatten()
                two_idx = idx_t[two_pos]
                q0s = qs_t[two_pos, 0].clamp(0, N - 1)
                q1s = qs_t[two_pos, 1].clamp(0, N - 1)
                aa = psi[0, q0s]; bb = psi[0, q1s]  # (g2, M, 2)
                Phi = torch.einsum("gijac,gma,gmc->gmij", U2_t[two_idx], aa, bb)
                g2 = int(two_idx.numel())
                U_svd, S_svd, Vh_svd = torch.linalg.svd(Phi.reshape(-1, 2, 2))
                U_all = U_svd.reshape(g2, M, 2, 2)
                S_all = S_svd.reshape(g2, M, 2)
                Vh_all = Vh_svd.reshape(g2, M, 2, 2)
                orig = torch.arange(M, device=device)
                for pos in range(g2):
                    Sg = S_all[pos][orig]  # (M, 2)
                    wcand = torch.cat([w * Sg[:, 0], w * Sg[:, 1]])
                    Ug = U_all[pos][orig]  # (M, 2, 2): [m, i, s]
                    Vhg = Vh_all[pos][orig]  # (M, 2, 2): [m, s, j]
                    left_all = torch.cat([Ug[:, :, 0], Ug[:, :, 1]], dim=0)
                    right_all = torch.cat([Vhg[:, 0, :], Vhg[:, 1, :]], dim=0)
                    top = torch.topk(wcand.abs(), k=M).indices
                    parent_slot = top % M
                    psi = psi.index_select(2, parent_slot)
                    q0_i = int(q0s[pos].item()); q1_i = int(q1s[pos].item())
                    psi[0, q0_i] = left_all[top]
                    psi[0, q1_i] = right_all[top]
                    w = wcand[top]
                    w = w / w.norm().clamp_min(1e-8)
                    orig = orig[parent_slot]
        w_b = w.unsqueeze(0)
        return psi, w_b

    def _spinor_apply_fused(self, psi, w_b, qubits_t, u1_t, u2_t, q_np=None):
        """Dispatch one gate chunk to a spinor backend (B=1).

        ``SMQ_SPINOR_MODE``: ``auto`` (default: persistent CUDA kernel when
        eligible, else levelized GPU), ``kernel``, ``levelized`` or
        ``cpu`` (legacy CPU sweep-fusion).  Legacy ``SMQ_SPINOR_LEVELIZED=1`` /
        ``SMQ_SPINOR_CPU_FUSE=1`` map to ``levelized`` / ``cpu``.
        """
        G = qubits_t.shape[1]
        if G == 0 or psi.shape[0] != 1:
            return psi, w_b
        mode = os.environ.get("SMQ_SPINOR_MODE", "auto").lower()
        if os.environ.get("SMQ_SPINOR_CPU_FUSE", "0") == "1":
            mode = "cpu"
        elif os.environ.get("SMQ_SPINOR_LEVELIZED", "0") == "1":
            mode = "levelized"
        if mode == "cpu":
            return self._spinor_apply_fused_cpu(psi, w_b, qubits_t, u1_t, u2_t)
        if mode == "levelized":
            return _spinor_apply_levelized_gpu(psi, w_b, qubits_t, u1_t, u2_t, q_np=q_np)
        gpu_res = self._spinor_apply_kernel_gpu(psi, w_b, qubits_t, u1_t, u2_t)
        if gpu_res is not None:
            return gpu_res
        return _spinor_apply_levelized_gpu(psi, w_b, qubits_t, u1_t, u2_t, q_np=q_np)

    def _spinor_apply_fused_cpu(self, psi, w_b, qubits_t, u1_t, u2_t):
        """Apply one chunk of gates to spinor branches via fused segments (B=1)."""
        device = psi.device
        G = qubits_t.shape[1]
        if G == 0 or psi.shape[0] != 1:
            return psi, w_b
        q_np = qubits_t[0].detach().cpu().numpy()
        U1_np = torch.complex(
            u1_t[0, :, :4].reshape(G, 2, 2), u1_t[0, :, 4:8].reshape(G, 2, 2)
        ).detach().cpu().numpy()
        U2_np = torch.complex(
            u2_t[0, :, :16].reshape(G, 2, 2, 2, 2),
            u2_t[0, :, 16:32].reshape(G, 2, 2, 2, 2),
        ).detach().cpu().numpy()
        segs = self._fuse_spinor_segments(
            q_np, U1_np, U2_np, cache=self.__dict__.setdefault("_segment_cache", {})
        )
        if not segs:
            return psi, w_b
        kernel_res = self._spinor_apply_kernel(psi, w_b, segs)
        if kernel_res is not None:
            return kernel_res
        S = len(segs)
        p1 = np.zeros((S, 8), dtype=np.float32)
        p2 = np.zeros((S, 32), dtype=np.float32)
        sq = np.full((S, 2), -1, dtype=np.int64)
        for i, (qs, U) in enumerate(segs):
            sq[i, : len(qs)] = qs
            if len(qs) == 1:
                p1[i, :4] = U.real.reshape(-1); p1[i, 4:8] = U.imag.reshape(-1)
            else:
                p2[i, :16] = U.real.reshape(-1); p2[i, 16:32] = U.imag.reshape(-1)
        p1t = torch.from_numpy(p1).to(device=device)
        p2t = torch.from_numpy(p2).to(device=device)
        sqt = torch.from_numpy(sq).to(device=device, dtype=torch.long)
        # _apply only uses h_step shape (scorer removed); a minimal dummy suffices.
        h_dummy = torch.zeros((1, 1, 1), device=device)
        ge_dummy = torch.zeros((1, 1), device=device)
        act_all = torch.ones((1,), dtype=torch.bool, device=device)
        with torch.no_grad():
            for i, (qs, _U) in enumerate(segs):
                psi, w_b = self._apply_neural_spinor_step(
                    psi, w_b, h_dummy, sqt[i : i + 1], ge_dummy,
                    p1t[i : i + 1], p2t[i : i + 1], act_all,
                    q_pair_cpu=tuple(int(x) for x in qs),
                )
        return psi, w_b

    def _stream_chunk(self, h, register, qubits, embeddings, u1, u2, valid_slot, attn_bias):
        """Use the same learned operators for compiled and streamed inference."""
        if os.environ.get("SMQ_SKIP_H_SCAN", "0") != "1":
            h, _ = self._parallel_scan_chunk(h, qubits, embeddings, return_trajectory=False)
            bias = self._build_entanglement_bias(h.size(1), qubits, embeddings, None, valid_slot)
            if bias is not None:
                attn_bias = bias if attn_bias is None else attn_bias + bias
        register.apply(qubits, u1, u2, last=False)
        return h, attn_bias

    @torch.no_grad()
    def evolve_compiled_batches(
        self,
        n_qubits: int,
        batches,
        total: int | None = None,
        progress_cb=None,
        gate_cb=None,
    ):
        """Evolve pre-tokenized NumPy chunks (gids, qubits, params) using the Triple register."""
        device = self.ket0_state.device
        n = int(n_qubits)
        total = int(total or 0)
        h = self.init_state(1, n, device)
        psi = TripleRegister(range(n), device)
        valid_slot = torch.ones((1, n), dtype=torch.bool, device=device)
        op_loss = torch.zeros((), device=device, dtype=torch.float32)
        attn_bias = None

        if progress_cb is not None:
            progress_cb(0, total or 1)
        done = 0
        for g_np, q_np, p_np in batches:
            G = len(g_np)
            if G == 0:
                continue
            gid_t = torch.from_numpy(np.ascontiguousarray(g_np)).to(
                device=device, dtype=torch.long, non_blocking=True
            ).unsqueeze(0)
            q_t = torch.from_numpy(np.ascontiguousarray(q_np)).to(
                device=device, dtype=torch.long, non_blocking=True
            ).unsqueeze(0)
            p_t = torch.from_numpy(np.ascontiguousarray(p_np)).to(
                device=device, dtype=torch.float32, non_blocking=True
            ).unsqueeze(0)
            ge, _u1, _u2 = self.synthesize_gates(gid_t, p_t, only_enc=False)
            h, attn_bias = self._stream_chunk(
                h, psi, q_t, ge, _u1, _u2, valid_slot, attn_bias
            )
            done += G
            if gate_cb is not None:
                last_gid = int(g_np[-1])
                gname = self.id_to_token[last_gid] if 0 <= last_gid < len(self.id_to_token) else ""
                if gname not in ("", "ID"):
                    npar = GATE_SPECS.get(gname, (1, 0))[1]
                    qs_last = tuple(int(q) for q in q_np[-1] if int(q) >= 0)
                    ps_last = tuple(float(x) for x in p_np[-1, :npar])
                    gate_cb(done, total or done, gname, qs_last, ps_last)
            if progress_cb is not None:
                progress_cb(min(done, total or done), total or done)

        if progress_cb is not None:
            progress_cb(total or done, total or done or 1)

        if os.environ.get("SMQ_SKIP_H_SCAN", "0") != "1":
            pe = qubit_pos_encoding(n, self.cfg.d_model, device, h.dtype)
            h = h + torch.tanh(self.pos_scale) * pe
            for mix in self.final_mixers:
                h = mix(h, attn_mask=attn_bias)

        psi.finish()
        return (h, psi, None, None, op_loss), None

    @torch.no_grad()
    def evolve_tokens_stream(
        self,
        n_qubits: int,
        tokens,
        total: int | None = None,
        progress_cb=None,
        gate_cb=None,
        chunk: int | None = None,
    ):
        """Stream an iterable of ``(gate_id, name, qubits, params)`` tokens through the neural state updater."""
        device = self.ket0_state.device
        n = int(n_qubits)
        total = int(total or 0)
        base_ch = max(1, int(os.environ.get("SMQ_NEURAL_STREAM_CHUNK", "16384")))
        max_scan_elems = int(os.environ.get("SMQ_MAX_SCAN_ELEMS", str(1 << 23)))
        auto_ch = max(64, min(base_ch, max_scan_elems // max(1, n * self.cfg.d_model)))
        chunk = auto_ch if chunk is None else max(1, int(chunk))

        h = self.init_state(1, n, device)
        psi = TripleRegister(range(n), device)
        valid_slot = torch.ones((1, n), dtype=torch.bool, device=device)
        op_loss = torch.zeros((), device=device, dtype=torch.float32)
        attn_bias = None

        if progress_cb is not None:
            progress_cb(0, total or 1)
        last_report = time.perf_counter()
        t = 0
        buf: list[tuple] = []

        def flush(batch: list[tuple]) -> None:
            nonlocal h, attn_bias, last_report
            active_batch = [b for b in batch if b[1] not in ("", "ID")]
            if not active_batch:
                return
            G = len(active_batch)
            # Stage on host NumPy arrays: one H2D copy per tensor instead of
            # O(5*G) scalar CUDA writes.
            gid_np = np.empty(G, dtype=np.int64)
            q_np = np.full((G, 2), -1, dtype=np.int64)
            p_np = np.zeros((G, 3), dtype=np.float32)
            for i, (gid, _name, qs, ps) in enumerate(active_batch):
                gid_np[i] = int(gid)
                for j, q in enumerate(qs[:2]):
                    q_np[i, j] = int(q)
                for j, p in enumerate(ps[:3]):
                    p_np[i, j] = float(p)
            gid_t = torch.from_numpy(gid_np).to(device=device, non_blocking=True).unsqueeze(0)
            q_t = torch.from_numpy(q_np).to(device=device, non_blocking=True).unsqueeze(0)
            p_t = torch.from_numpy(p_np).to(device=device, non_blocking=True).unsqueeze(0)
            ge, _u1, _u2 = self.synthesize_gates(gid_t, p_t, only_enc=False)
            h, attn_bias = self._stream_chunk(
                h, psi, q_t, ge, _u1, _u2, valid_slot, attn_bias
            )
            if gate_cb is not None:
                _, last_name, last_qs, last_ps = active_batch[-1]
                gate_cb(t, total or t, last_name, tuple(last_qs), last_ps)
            if progress_cb is not None:
                progress_cb(min(t, max(total - 1, 0)), total or 1)
                last_report = time.perf_counter()

        for token in tokens:
            buf.append(token)
            t += 1
            if len(buf) >= chunk:
                flush(buf)
                buf.clear()
        if buf:
            flush(buf)
        if progress_cb is not None:
            progress_cb(total, total or 1)

        if os.environ.get("SMQ_SKIP_H_SCAN", "0") != "1":
            pe = qubit_pos_encoding(n, self.cfg.d_model, device, h.dtype)
            h = h + torch.tanh(self.pos_scale) * pe
            for mix in self.final_mixers:
                h = mix(h, attn_mask=attn_bias)

        psi.finish()
        return (h, psi, None, None, op_loss), None

    def _compute_branch_logp_and_neural(
        self,
        state_tuple: EvolvedState,
        bits_in: torch.Tensor,
        state_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (branch_logp, neural_logits) of shape (R, J, 2) with full CausalReadoutBlock conditioning."""
        h, psi, w_b, right_envs, _ = state_tuple
        R, J = bits_in.shape
        if isinstance(psi, IndependentRegisters):
            branch = h.new_empty((R, J, 2), dtype=torch.float32)
            neural = torch.empty_like(branch)
            for wires, state in psi.parts:
                prefix = wires[wires < J]
                if prefix.numel():
                    local = bits_in.index_select(1, prefix)
                    branch[:, prefix], neural[:, prefix] = self._compute_branch_logp_and_neural(
                        state, local, state_idx
                    )
            return branch, neural
        b_clamped = bits_in.clamp(0, 1)

        if isinstance(psi, TensorRegister):
            branch_logp = psi.log_probs(b_clamped)
            h_r = h.expand(R, -1, -1)
        elif state_idx is None and h.shape[0] == 1:
            psi_c, G_c, w_c = psi[0], right_envs[0], w_b[0]
            with torch.autocast(device_type=psi.device.type, enabled=False):
                L = w_c.unsqueeze(0).expand(R, -1)
                lps = []
                for k in range(J):
                    pk, Gk = psi_c[k], G_c[k]
                    v0 = L * pk[:, 0]
                    v1 = L * pk[:, 1]
                    p0 = ((v0.conj() @ Gk) * v0).real.sum(dim=-1).clamp_min(1e-12)
                    p1 = ((v1.conj() @ Gk) * v1).real.sum(dim=-1).clamp_min(1e-12)
                    pt = (p0 + p1).clamp_min(2e-12)
                    lps.append(torch.stack([(p0 / pt).log(), (p1 / pt).log()], dim=-1))
                    bk = b_clamped[:, k].unsqueeze(-1)
                    vc = torch.where(bk == 1, v1, v0)
                    L = vc / vc.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
            branch_logp = torch.stack(lps, dim=1)
            h_r = h.expand(R, -1, -1)
        else:
            if state_idx is not None:
                h_r = h.index_select(0, state_idx)
                w_r = w_b.index_select(0, state_idx)
            elif h.shape[0] == 1 and R > 1:
                h_r = h.expand(R, -1, -1)
                w_r = w_b.expand(R, -1)
            else:
                h_r, w_r = h, w_b

            with torch.autocast(device_type=h.device.type, enabled=False):
                L = w_r
                branch_logp_list = []
                for k in range(J):
                    if state_idx is not None:
                        psi_k = psi[:, k].index_select(0, state_idx)
                        Gk = right_envs[:, k].index_select(0, state_idx)
                    elif psi.shape[0] == 1 and R > 1:
                        psi_k = psi[:, k].expand(R, -1, -1)
                        Gk = right_envs[:, k].expand(R, -1, -1)
                    else:
                        psi_k = psi[:, k]
                        Gk = right_envs[:, k]
                    v0 = L * psi_k[:, :, 0]
                    v1 = L * psi_k[:, :, 1]
                    p0 = torch.einsum("rm,rmk,rk->r", v0.conj(), Gk, v0).real.clamp_min(1e-12)
                    p1 = torch.einsum("rm,rmk,rk->r", v1.conj(), Gk, v1).real.clamp_min(1e-12)
                    ptot = (p0 + p1).clamp_min(2e-12)
                    lp = torch.stack([(p0 / ptot).log(), (p1 / ptot).log()], dim=-1)
                    branch_logp_list.append(lp)
                    bk = b_clamped[:, k].unsqueeze(-1)
                    v_chosen = torch.where(bk == 1, v1, v0)
                    scale = v_chosen.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
                    L = v_chosen / scale
                branch_logp = torch.stack(branch_logp_list, dim=1)

        return self._decode_readout(h_r, b_clamped, branch_logp)

    def _decode_readout(self, h_r, b_clamped, branch_logp):
        # Causal measurement-bit Transformer decoder conditioned on prefix bits (b_0 .. b_{k-1})
        R, J = b_clamped.shape
        D = h_r.shape[-1]
        q_pos = qubit_pos_encoding(J, D, h_r.device, h_r.dtype)
        if J > 1:
            prev_bits = self.bit_emb(b_clamped[:, :-1])
            tok_in = torch.cat([self.bit_bos.expand(R, 1, D), prev_bits], dim=1)
        else:
            tok_in = self.bit_bos.expand(R, 1, D)
        x = (
            tok_in
            + q_pos
            + h_r[:, :J]
            + self.branch_in_proj(branch_logp.detach().to(h_r.dtype))
        )
        for blk in self.readout_blocks:
            x = blk(x, h_r)
        causal_logits = self.readout_head(self.readout_norm(x)).float()
        mlp_logits = self.readout_mlp(
            torch.cat([h_r[:, :J].float(), branch_logp.detach()], dim=-1)
        ).float()
        neural_logits = (
            torch.tanh(self.causal_readout_scale.float()) * causal_logits
            + torch.tanh(self.neural_readout_scale.float()) * mlp_logits
        )
        return branch_logp, neural_logits

    def readout_logits(
        self,
        state_tuple: EvolvedState,
        bits_in: torch.Tensor,
        n_qubits: int,
        state_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute autoregressive logits (R, J, 2) from evolved neural branches + CausalReadoutBlock decoder."""
        _ = n_qubits
        branch_logp, neural_logits = self._compute_branch_logp_and_neural(
            state_tuple, bits_in, state_idx=state_idx
        )
        return branch_logp + neural_logits


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
