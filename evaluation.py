"""Neural state evolution wrappers, probability evaluation, bitstring sampling, and metrics."""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from .corpus import Record, _bits_of
from .gates import simplify_gate_ops
from .model import EvolvedState, IndependentRegisters, QuantumLLM, register_states
from .tensor_register import TensorRegister
from .tokenizer import CircuitTokenizer, describe_prefix


def _counts_from_bits(bits_np: np.ndarray) -> dict[str, int]:
    """(shots, n) 0/1 array -> {bitstring: count}, sorted by (-count, bitstring)."""
    if bits_np.shape[0] == 0:
        return {}
    n = int(bits_np.shape[1])
    rows = np.ascontiguousarray((bits_np == 1).astype(np.uint8) + 48)
    u, c = np.unique(rows.view(f"S{n}").ravel(), return_counts=True)
    counts = {k.decode("ascii"): int(v) for k, v in zip(u.tolist(), c.tolist())}
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _idx_to_bitstrings(idx: np.ndarray, n: int, chunk: int = 1 << 16) -> list[str]:
    """Basis-state indices -> big-endian n-bit strings."""
    if n < 1:
        return [format(int(i), f"0{max(n, 1)}b") for i in idx]
    sh = np.arange(n - 1, -1, -1, dtype=np.int64)
    out: list[str] = []
    for s0 in range(0, len(idx), chunk):
        part = np.asarray(idx[s0 : s0 + chunk], dtype=np.int64)
        chars = np.ascontiguousarray((((part[:, None] >> sh) & 1) + 48).astype(np.uint8))
        out.extend(chars.view(f"S{n}").ravel().astype(f"U{n}").tolist())
    return out


@torch.no_grad()
def _state_from_tokenized(
    model: QuantumLLM,
    n: int,
    gids: np.ndarray,
    qarr: np.ndarray,
    parr: np.ndarray,
    device: str,
    progress_cb=None,
    gate_cb=None,
    neural: bool = True,
) -> EvolvedState:
    """Evolve once from already-tokenized (gate_ids, qubits, params) arrays via the neural network."""
    _ = neural
    gids_t = torch.from_numpy(gids).to(device=device, dtype=torch.long).unsqueeze(0)
    qarr_t = torch.from_numpy(qarr).to(device=device, dtype=torch.long).unsqueeze(0)
    parr_t = torch.from_numpy(parr).to(device=device, dtype=torch.float32).unsqueeze(0)
    state_tuple, _ = model.evolve_state(
        n,
        gids_t,
        qarr_t,
        parr_t,
        unitaries=None,
        return_trajectory=False,
        progress_cb=progress_cb,
        gate_cb=gate_cb,
        force_neural=True,
    )
    return state_tuple


@torch.no_grad()
def _evolve_circuit(
    model: QuantumLLM,
    tok: CircuitTokenizer,
    circuit,
    n: int,
    device: str,
    *,
    simplify: bool = True,
    window: int | None = None,
    progress_cb=None,
    gate_cb=None,
    neural: bool = True,
) -> EvolvedState:
    """Tokenize a circuit's gates and evolve it once via the neural network.

    Every circuit, regardless of qubit or gate count, takes this same
    tokenized ``model.evolve_state`` path (with ``force_neural=True``).
    ``evolve_state`` chunks internally for memory, but there is no
    size-based switch to a compiled/streaming/exact evolution path.
    """
    tok._ensure_qubits(int(n))
    n, gids, qarr, parr = tok.tokenize_circuit(
        circuit, n, simplify=simplify, window=window
    )
    model.set_vocab(tok.id_to_token)
    if progress_cb is not None and len(gids) == 0:
        progress_cb(1, 1)
    return _state_from_tokenized(
        model,
        n,
        gids,
        qarr,
        parr,
        device,
        progress_cb=progress_cb,
        gate_cb=gate_cb,
        neural=neural,
    )


@torch.no_grad()
def _evolve_single_circuit(
    model: QuantumLLM,
    tok: CircuitTokenizer,
    ids: np.ndarray,
    ang: np.ndarray,
    n: int,
    device: str,
    progress_cb=None,
    gate_cb=None,
    neural: bool = True,
) -> EvolvedState:
    """Evolve a serialized prefix (``BOS N<n> gates... SEP``) via the neural network."""
    model.set_vocab(tok.id_to_token)
    _, ops = tok.decode_ops_from_prefix(ids, ang)
    ops = simplify_gate_ops(ops)
    if progress_cb is not None and len(ops) == 0:
        progress_cb(1, 1)
    gids, qarr, parr, _ = tok.encode_ops_arrays(ops)
    return _state_from_tokenized(
        model,
        n,
        gids,
        qarr,
        parr,
        device,
        progress_cb=progress_cb,
        gate_cb=gate_cb,
        neural=neural,
    )


@torch.no_grad()
def _branch_amplitudes_from_state(
    state, bits_t: torch.Tensor, n: int, *, triple: bool = False
) -> torch.Tensor:
    """Contract learned spinors for bits_t (R, n), multiplying independent factors."""
    logmag, phase = _branch_log_amplitudes(state, bits_t, n, triple=triple)
    return logmag.exp() * phase


@torch.no_grad()
def _branch_log_amplitudes(state, bits_t, n, *, triple=False):
    """Keep magnitude in log space until all registers and any display scaling are combined."""
    _, psi, w_b, _, _ = state
    if isinstance(psi, TensorRegister):
        if triple:
            return psi.triple_log_amplitudes(bits_t)
        return psi.log_amplitudes(bits_t)
    if isinstance(psi, IndependentRegisters):
        logmag = torch.zeros(len(bits_t), dtype=torch.float64, device=bits_t.device)
        phase = torch.ones(len(bits_t), dtype=torch.complex128, device=bits_t.device)
        for wires, local in psi.parts:
            local_logmag, local_phase = _branch_log_amplitudes(
                local, bits_t.index_select(1, wires), wires.numel(), triple=triple
            )
            logmag += local_logmag
            phase *= local_phase
        return logmag, phase
    psi0 = psi[0, :n]  # (n, M, 2) complex64
    w0 = w_b[0]        # (M,) complex64
    R = bits_t.shape[0]
    b_clamped = bits_t[:, :n].clamp(0, 1)
    with torch.autocast(device_type=psi0.device.type, enabled=False):
        acc = w0.unsqueeze(0).expand(R, -1).clone()  # (R, M)
        log_scale = torch.zeros((R,), dtype=torch.float64, device=psi.device)
        for k in range(n):
            pk = psi0[k]  # (M, 2)
            bk = b_clamped[:, k].unsqueeze(-1)  # (R, 1)
            spin_k = torch.where(bk == 1, pk[:, 1].unsqueeze(0), pk[:, 0].unsqueeze(0))
            acc = acc * spin_k
            scale = acc.abs().amax(dim=-1)  # (R,)
            log_scale = log_scale + torch.log(scale.double().clamp_min(1e-300))
            acc = acc / scale.clamp_min(1e-30).unsqueeze(-1)
        raw_amp = acc.sum(dim=-1).to(torch.complex128)  # (R,)
        mag_raw = raw_amp.abs()
        logmag = mag_raw.log() + log_scale
        phase = torch.where(
            mag_raw > 0,
            raw_amp / mag_raw.clamp_min(1e-300),
            torch.ones_like(raw_amp),
        )
        return logmag, phase


@torch.no_grad()
def _amplitudes_bits_from_state(
    model: QuantumLLM,
    state,
    bits: np.ndarray,
    n: int,
    device: str,
    chunk: int = 512,
    canonical_phase: bool = True,
    normalize_subspace: bool = False,
    triple: bool = False,
) -> np.ndarray:
    """Evolved-spinor amplitudes for explicit bitstrings (R, n).

    Amplitudes are the product of the branch contractions of the independent
    registers. They are absolute by default. Pass ``normalize_subspace=True``
    only to renormalize over the requested subset for visualization.
    (``model`` is retained for API
    compatibility; magnitudes no longer come from the neural readout, whose
    extrapolation errors otherwise corrupt out-of-range amplitudes.)
    """
    _ = model
    R = len(bits)
    if R == 0:
        return np.empty(0, dtype=np.complex128)
    eff_chunk = max(1, min(chunk, (1 << 14) // max(1, n)))
    out = np.empty(R, dtype=np.complex128)
    if normalize_subspace:
        logs = np.empty(R, dtype=np.float64)

    for s in range(0, R, eff_chunk):
        b = np.asarray(bits[s : s + eff_chunk], dtype=np.int64)
        tgt = torch.from_numpy(b).to(device)
        if normalize_subspace:
            logmag, phase = _branch_log_amplitudes(state, tgt, n, triple=triple)
            logs[s : s + len(b)] = logmag.cpu().numpy()
            out[s : s + len(b)] = phase.cpu().numpy()
        else:
            amps = _branch_amplitudes_from_state(state, tgt, n, triple=triple)
            out[s : s + len(b)] = amps.cpu().numpy()

    if normalize_subspace:
        peak = logs.max()
        if np.isneginf(peak):
            return np.zeros_like(out)
        out *= np.exp(logs - peak)
        nrm = float(np.linalg.norm(out))
        if nrm > 0:
            out = out / nrm
    if canonical_phase and out.size > 0:
        idx = int(np.argmax(np.abs(out)))
        if abs(out[idx]) > 0:
            out = out * np.exp(-1j * np.angle(out[idx]))
    return out


@torch.no_grad()
def _amplitudes_all_from_state(
    model: QuantumLLM,
    state,
    n: int,
    device: str,
    chunk: int = 2048,
    canonical_phase: bool = True,
    triple: bool = False,
) -> np.ndarray:
    """Full 2^n complex amplitude vector from an already-evolved neural state."""
    N = 1 << n
    idx = np.arange(N)
    bits = _bits_of(idx, n)
    out = _amplitudes_bits_from_state(
        model,
        state,
        bits,
        n,
        device,
        chunk=chunk,
        canonical_phase=canonical_phase,
        normalize_subspace=False,
        triple=triple,
    )
    nrm = float(np.linalg.norm(out))
    if nrm > 0:
        out = out / nrm
    return out


@torch.no_grad()
def _log_probs_all_from_state(
    model: QuantumLLM, state, n: int, device: str, chunk: int = 2048
) -> np.ndarray:
    """log q(b) for all 2^n outcomes from an already-evolved state."""
    N = 1 << n
    out = np.empty(N, dtype=np.float64)
    eff_chunk = max(1, min(chunk, (1 << 14) // max(1, n)))
    for s in range(0, N, eff_chunk):
        idx = np.arange(s, min(N, s + eff_chunk))
        bits = _bits_of(idx, n)
        tgt = torch.from_numpy(bits).to(device)
        logits = model.readout_logits(state, tgt, n)
        logp = F.log_softmax(logits.float(), dim=-1)
        out[s : s + len(idx)] = (
            logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(1).cpu().numpy()
        )
    return out


@torch.no_grad()
def model_log_probs_all(
    model: QuantumLLM,
    tok: CircuitTokenizer,
    ids: np.ndarray,
    ang: np.ndarray,
    n: int,
    device: str,
    chunk: int = 2048,
) -> np.ndarray:
    """log q(b) for all 2^n outcomes b (exactly normalized). Evolves the circuit ONCE."""
    state_1 = _evolve_single_circuit(model, tok, ids, ang, n, device)
    return _log_probs_all_from_state(model, state_1, n, device, chunk=chunk)


@torch.no_grad()
def model_log_probs_bits(
    model: QuantumLLM,
    tok: CircuitTokenizer,
    ids: np.ndarray,
    ang: np.ndarray,
    bits: np.ndarray,
    n: int,
    device: str,
    chunk: int = 512,
) -> np.ndarray:
    """log q(b) for an explicit set of bitstrings (no 2^n enumeration). Evolves the circuit ONCE."""
    out = np.empty(len(bits), dtype=np.float64)
    state_1 = _evolve_single_circuit(model, tok, ids, ang, n, device)
    eff_chunk = max(1, min(chunk, (1 << 14) // max(1, n)))
    for s in range(0, len(bits), eff_chunk):
        b = np.asarray(bits[s : s + eff_chunk], dtype=np.int64)
        tgt = torch.from_numpy(b).to(device)
        logits = model.readout_logits(state_1, tgt, n)
        logp = F.log_softmax(logits.float(), dim=-1)
        out[s : s + len(b)] = (
            logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(1).cpu().numpy()
        )
    return out


class _GeometrySampler:
    """Use measured parities directly and request neural corrections on demand."""

    def __init__(self, model, state, temperature, *, readout=None, enforce_parities=False):
        self.model, self.h, self.temp = model, state[0], temperature
        self.register = state[1]
        self.readout = self.register if readout is None else readout
        self.constraints = getattr(self.readout, "constraints", {})
        # An approximate parity view supplies its own measurement plan.
        # Local moments supply conditionals only. Keep the register intact.
        geometry = getattr(self.readout, "geometry", None)
        # The causal head's final LayerNorm has a
        # pre-affine vector of norm <= sqrt(D), for every possible prefix.
        norm, head = model.readout_norm, model.readout_head
        scale = model.causal_readout_scale.double().tanh()
        w = head.weight.double()
        self.offset = scale * (w @ norm.bias.double() + head.bias.double())
        self.radius = abs(scale) * w.size(1)**0.5 * (w * norm.weight.double()).norm(dim=1)
        self.direction = w.new_tensor([-1, 1])
        self.mlp_scale = model.neural_readout_scale.float().tanh()
        self.table = None
        if geometry is not None and geometry.plan is not None:
            self.register._check_workspace(128 * self.h.size(1))
            self.parents = {i: (flip, deps) for i, flip, deps in geometry.dependencies()}
            self.table = geometry.readout_table(self.h.device)
            self.wires = torch.arange(self.h.size(1), device=self.h.device)
            self.lower, self.upper = self._bounds(self.h.expand(2, -1, -1), self.table)
            if enforce_parities:
                # An affine pivot is a logical consequence of the prefix.
                # Do not let temperature or the decoder soften a hard zero.
                fixed = [i for i, (_, p) in enumerate(geometry.plan) if p == 0]
                if fixed:
                    forced = self.table.new_tensor([[[1., 0.]], [[0., 1.]]])
                    self.lower[:, fixed] = self.upper[:, fixed] = forced

    def _bounds(self, h, logp):
        mlp = self.model.readout_mlp(torch.cat((h, logp), -1)).float()
        center = (logp + self.mlp_scale * mlp).double() + self.offset
        # Enlarge the interval for float32 projection and softmax roundoff.
        radius = self.radius * 1.01 + 16 * torch.finfo(torch.float32).eps * (1 + abs(center))
        step = radius * self.direction
        return (torch.softmax(((center - step) / self.temp).float(), -1),
                torch.softmax(((center + step) / self.temp).float(), -1))

    def _resolve(self, prefix, logp, noise):
        _, correction = self.model._decode_readout(
            self.h.expand(len(prefix), -1, -1), prefix, logp
        )
        logits = (logp[:, -1] + correction[:, -1]) / self.temp
        return (torch.softmax(logits, -1) / noise).argmax(-1)

    def _sample_interference(self, batch, generator):
        """With interference, use each new conditional as soon as it arrives."""
        bits = torch.zeros((batch, self.h.size(1)), dtype=torch.long, device=self.h.device)
        history = self.h.new_empty((*bits.shape, 2))
        exact_zeros = getattr(self.readout, "exact_zeros", False)
        for i, logp in enumerate(self.readout.conditionals(bits)):
            if exact_zeros:
                forbidden = torch.isneginf(logp)
                logp = logp.masked_fill(forbidden, np.log(1e-12))
            history[:, i] = logp
            if i in self.constraints:
                # Preserve the seeded random stream on all subsequent wires.
                torch.empty_like(logp).exponential_(generator=generator)
                bits[:, i] = logp.argmax(-1)
                continue
            lower, upper = self._bounds(self.h[:, i].expand(batch, -1), logp)
            if exact_zeros:
                # Coherent cancellation can rule out a bit for this prefix
                # alone. Keep finite decoder inputs without reviving it.
                fixed = forbidden.any(dim=-1, keepdim=True)
                allowed = (~forbidden).float()
                lower = torch.where(fixed, allowed, lower)
                upper = torch.where(fixed, allowed, upper)
            noise = torch.empty_like(lower).exponential_(generator=generator)
            bits[:, i] = (lower / noise).argmax(-1)
            rows = (bits[:, i] != (upper / noise).argmax(-1)).nonzero().flatten()
            if len(rows):
                bits[rows, i] = self._resolve(
                    bits[rows, :i + 1], history[rows, :i + 1], noise[rows]
                )
        return bits

    def sample(self, batch, generator):
        if self.table is None:
            return self._sample_interference(batch, generator)
        # The same two exponential variates decide a categorical draw under
        # both bounds and, if necessary, under the exact neural logits.
        # Draw in wire order to preserve the single-sample multinomial RNG.
        width = len(self.wires)
        self.register._check_workspace(128 * width * batch)
        noise = self.table.new_empty((width, batch, 2))
        for wire in noise:
            wire.exponential_(generator=generator)
        noise = noise.transpose(0, 1)
        low = (self.lower[:, None] / noise).argmax(-1)
        high = (self.upper[:, None] / noise).argmax(-1)
        uncertain = low != high
        need = set(uncertain.any((0, 1)).nonzero().flatten().tolist())
        bits = low[0].clone()
        orientation = torch.zeros_like(bits)
        for i in sorted(need | self.parents.keys()):
            if i in self.parents:
                flip, deps = self.parents[i]
                axis = orientation[:, i]
                axis.fill_(int(flip))
                for j in deps:
                    axis ^= bits[:, j]
                bits[:, i] = torch.where(axis.bool(), low[1, :, i], low[0, :, i])
            if i not in need:
                continue
            unsure = torch.where(orientation[:, i].bool(), uncertain[1, :, i], uncertain[0, :, i])
            rows = unsure.nonzero().flatten()
            if not len(rows):
                continue
            prefix = bits[rows, :i + 1]
            logp = self.table[orientation[rows, :i + 1], self.wires[:i + 1]]
            bits[rows, i] = self._resolve(prefix, logp, noise[rows, i])
        return bits


@torch.no_grad()
def _triple_magnitude_estimates(model, state, words, *, sampler_only=False):
    """Prefer a complete block sum when it fits the cost of a preview.

    While a wider sign sum is already running, Studio requests only the
    unit-temperature sampler estimate. It carries no complex phase.
    """
    from .triple_correction import block_plan

    if not words:
        return {}
    parts = list(register_states(state))
    n = len(words[0])
    chunk = max(1, (1 << 14) // n)
    views = []
    for wires, local in parts:
        h, reg = local[:2]
        reader = getattr(reg, "_separator", None)
        if reader is None and not sampler_only:
            reader = block_plan(model, reg)
        if reader is not None:
            if len(parts) == 1:
                chunk = max(chunk, reader.query_batch)
            views.append((wires, h, None, reader))
            continue
        view = reg._moments or reg._parity or reg
        views.append((wires, h, view, None))
        chunk = min(chunk, view.readout_batch)

    estimates = {}
    for start in range(0, len(words), chunk):
        group = words[start:start + chunk]
        raw = np.frombuffer("".join(group).encode("ascii"), dtype=np.uint8)
        bits = torch.from_numpy((raw - 48).reshape(-1, n)).to(parts[0][1][0].device, torch.long)
        log_prob = torch.zeros(len(group), device=bits.device, dtype=torch.float64)
        for wires, h, view, reader in views:
            block = bits[:, wires]
            if reader is not None:
                logmag, _ = reader.log_amplitudes(block)
                log_prob += 2 * logmag
                continue
            history = torch.stack(list(view.conditionals(block)), dim=1)
            forbidden = torch.isneginf(history)
            history = history.masked_fill(forbidden, np.log(1e-12))
            _, correction = model._decode_readout(h.expand(len(group), -1, -1), block, history)
            logits = (history + correction).masked_fill(forbidden, -torch.inf)
            # The sampler solves parity pivots exactly, bypassing its decoder.
            fixed = set(getattr(view, "constraints", {}))
            plan = getattr(getattr(view, "geometry", None), "plan", None)
            if plan is not None:
                fixed.update(i for i, (_, p) in enumerate(plan) if p == 0)
            for i in fixed:
                logits[:, i] = -torch.inf
                logits[:, i].scatter_(1, history[:, i].argmax(-1, keepdim=True), 0.)
            chosen = logits.double().log_softmax(-1).gather(2, block.unsqueeze(-1))
            log_prob += chosen.sum((1, 2))
        values = (0.5 * log_prob).exp()
        if not torch.isfinite(values).all():
            raise FloatingPointError("Nonfinite conditional probability")
        estimates.update(zip(group, values.tolist()))
    return estimates


@torch.no_grad()
def _sample_counts_from_state(
    model: QuantumLLM,
    n: int,
    shots: int,
    temperature: float,
    seed: int,
    device: str,
    sample_progress_cb=None,
    state=None,
    batch: int = 1024,
    triple_moments: int | None = None,
    triple_coherent: bool = False,
    triple_sweeps: int | None = None,
    sign_info: list | None = None,
) -> dict[str, int]:
    """Sample in wire order, using geometric parity constraints where available."""
    temp = max(temperature, 1e-6)
    sign_sampler = None
    if triple_sweeps is not None:
        if type(triple_sweeps) is not int or triple_sweeps < 1:
            raise ValueError("triple_sweeps must be a positive integer")
        if triple_coherent:
            raise ValueError("Choose either triple_coherent or triple_sweeps")
        from .triple_sampling import SignReadout, sign_readout
        if triple_moments is None:
            triple_moments = 5

        def sign_sampler(reg):
            return sign_readout(model, reg, triple_sweeps, temp)
    if sample_progress_cb is not None:
        sample_progress_cb(0, int(shots))

    gen = torch.Generator(device=device).manual_seed(int(seed))
    width_max = max(local[0].size(1) for _, local in register_states(state))
    eff_batch = max(1, min(batch, (1 << 14) // max(1, width_max)))
    samplers = {}
    direct_views = {}
    for _, local in register_states(state):
        if isinstance(local[1], TensorRegister):
            readout = local[1]
            use_triple = triple_moments is not None or triple_coherent
            if use_triple:
                if model.training or local[0].dtype != torch.float32:
                    raise ValueError("Triple sampling requires float32 inference")
                readout = direct_views.get(id(local[1]))
                if readout is None:
                    readout = local[1].sampling_view(
                        triple_moments, coherent=triple_coherent,
                        correction=getattr(model, "triple_correction", None),
                        sign_sampler=sign_sampler, direct=temp == 1.,
                    )
                signs = sign_sampler is not None and isinstance(readout, SignReadout)
                if signs and sign_info is not None:
                    sign_info.append(dict(sweeps=readout.sweeps, crossings=readout.crossings,
                                          pairs=readout.pairs, factor_bytes=readout.factor_bytes))
                if signs or (temp == 1. and hasattr(readout, "draw_batches")):
                    direct_views[id(local[1])] = readout
                    eff_batch = min(eff_batch, readout.draw_batch)
                    continue
            eff_batch = min(eff_batch, readout.readout_batch)
            if (getattr(local[1], "geometry", None) is not None
                    and not model.training and local[0].dtype == torch.float32):
                samplers[id(local[1])] = _GeometrySampler(
                    model, local, temp, readout=readout, enforce_parities=use_triple
                )
    # Identical subcircuits share a readout plan. Each wire group needs
    # its own iterator for all shots, drawing from the same seeded RNG.
    draws = {}
    if direct_views:
        rng = np.random.default_rng(gen.initial_seed())
        for group, (_, local) in enumerate(register_states(state)):
            view = direct_views.get(id(local[1]))
            if view is not None:
                draws[group] = view.draw_batches(shots, eff_batch, rng, device)
    counts = Counter()
    done = 0
    while done < shots:
        b = min(eff_batch, shots - done)
        bits = torch.zeros((b, n), dtype=torch.long, device=device)
        for group, (wires, local) in enumerate(register_states(state)):
            if group in draws:
                bits[:, wires] = next(draws[group])
                continue
            sampler = samplers.get(id(local[1]))
            if sampler is not None:
                bits[:, wires] = sampler.sample(b, gen)
                continue
            width = local[0].size(1)
            block = bits.new_zeros((b, width))
            cond = None
            if isinstance(local[1], TensorRegister):
                cond = local[1].conditionals(block)
                logp = local[0].new_empty((b, width, 2), dtype=torch.float32)
            for k in range(width):
                prefix = block[:, : k + 1]
                if cond is None:
                    logits_k = model.readout_logits(local, prefix, width)[:, k] / temp
                else:
                    logp[:, k] = next(cond)
                    _, neural = model._decode_readout(
                        local[0].expand(b, -1, -1), prefix, logp[:, : k + 1]
                    )
                    logits_k = (logp[:, k] + neural[:, k]) / temp
                nxt = torch.multinomial(torch.softmax(logits_k.float(), dim=-1), 1, generator=gen)
                block[:, k] = nxt.squeeze(1)
            bits[:, wires] = block
        counts.update(_counts_from_bits(bits.cpu().numpy()))
        done += b
        if sample_progress_cb is not None:
            sample_progress_cb(done, int(shots))
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


@torch.no_grad()
def sample_bitstrings(
    model: QuantumLLM,
    tok: CircuitTokenizer,
    ids: np.ndarray,
    ang: np.ndarray,
    n: int,
    shots: int,
    temperature: float,
    seed: int,
    device: str,
    batch: int = 4096,
    progress_cb=None,
    sample_progress_cb=None,
    gate_cb=None,
) -> dict[str, int]:
    state = _evolve_single_circuit(
        model, tok, ids, ang, n, device, progress_cb=progress_cb, gate_cb=gate_cb
    )
    return _sample_counts_from_state(
        model,
        n,
        shots,
        temperature,
        seed,
        device,
        sample_progress_cb=sample_progress_cb,
        state=state,
        batch=batch,
    )


@torch.no_grad()
def sample_bitstrings_stream(
    model: QuantumLLM,
    tok: CircuitTokenizer,
    circuit,
    n: int,
    shots: int,
    temperature: float,
    seed: int,
    device: str,
    batch: int = 4096,
    progress_cb=None,
    sample_progress_cb=None,
    gate_cb=None,
    total: int | None = None,
    simplify: bool = True,
    simplify_window: int | None = None,
    neural: bool = True,
) -> dict[str, int]:
    """Sample from the neural-evolved circuit.

    Kept for API compatibility: despite the historical ``stream`` name, every
    circuit size is evolved through the same tokenized neural path as
    ``_evolve_circuit`` (``model.evolve_state`` with ``force_neural=True``).
    """
    _ = neural, total
    state = _evolve_circuit(
        model,
        tok,
        circuit,
        n,
        device,
        simplify=simplify,
        window=simplify_window,
        progress_cb=progress_cb,
        gate_cb=gate_cb,
        neural=True,
    )
    return _sample_counts_from_state(
        model,
        n,
        shots,
        temperature,
        seed,
        device,
        sample_progress_cb=sample_progress_cb,
        state=state,
        batch=batch,
    )


@torch.no_grad()
def evaluate(
    model: QuantumLLM,
    tok: CircuitTokenizer,
    records: list[Record],
    device: str,
    max_eval_qubits: int = 10,
    max_circuits: int | None = None,
    keep_per_circuit: bool = False,
) -> dict:
    was_training = model.training
    model.eval()
    tvds, fids, unis, kls = [], [], [], []
    by_n: dict[int, list[float]] = {}
    per: list[tuple[int, float]] = []
    sample_nlls: list[float] = []
    sample_by_n: dict[int, list[float]] = {}
    used = 0
    for ri, r in enumerate(records):
        if max_circuits is not None and used >= max_circuits:
            break
        if r.probs is not None and r.n <= max_eval_qubits:
            used += 1
            q = np.exp(model_log_probs_all(model, tok, r.ids, r.ang, r.n, device))
            q /= q.sum()
            p = r.probs.astype(np.float64)
            p /= p.sum()
            tv = 0.5 * float(np.abs(p - q).sum())
            tvds.append(tv)
            per.append((ri, tv))
            fids.append(float(np.sqrt(p * q).sum()) ** 2)
            unis.append(0.5 * float(np.abs(p - 1.0 / p.size).sum()))
            m = p > 0
            kls.append(
                float((p[m] * (np.log(p[m]) - np.log(np.maximum(q[m], 1e-30)))).sum())
            )
            by_n.setdefault(r.n, []).append(tv)
        elif r.probs is None and r.samples is not None and len(r.samples):
            used += 1
            nll = model_log_probs_bits(model, tok, r.ids, r.ang, r.samples, r.n, device)
            sample_nlls.extend((-nll).tolist())
            sample_by_n.setdefault(r.n, []).append(float(-nll.mean()))
    if was_training:
        model.train()
    res: dict = {}
    if tvds:
        by_qubits = {int(k): float(np.mean(v)) for k, v in sorted(by_n.items())}
        res.update(
            {
                "n_eval": len(tvds),
                "tvd_mean": float(np.mean(tvds)),
                "tvd_max": float(np.max(tvds)),
                "tvd_macro_mean": float(np.mean(list(by_qubits.values()))),
                "fidelity_mean": float(np.mean(fids)),
                "kl_mean": float(np.mean(kls)),
                "uniform_tvd_mean": float(np.mean(unis)),
                "tvd_by_qubits": by_qubits,
            }
        )
    if sample_nlls:
        res.update(
            {
                "n_sample_eval": len(sample_nlls),
                "sample_nll_mean": float(np.mean(sample_nlls)),
                "sample_nll_by_qubits": {
                    int(k): float(np.mean(v)) for k, v in sorted(sample_by_n.items())
                },
            }
        )
    if not res:
        return {}
    if keep_per_circuit:
        res["per_circuit"] = per
    return res


def print_worst_circuits(
    model: QuantumLLM,
    tok: CircuitTokenizer,
    records: list[Record],
    per: list[tuple[int, float]],
    device: str,
    k: int,
    prefix: str = "  ",
) -> None:
    """Dump the k circuits with the highest TVD, with their gate list and modal probabilities."""
    if not per or k <= 0:
        return
    print(f"{prefix}worst {k} circuits by TVD:")
    for ri, tv in sorted(per, key=lambda x: -x[1])[:k]:
        r = records[ri]
        q = np.exp(model_log_probs_all(model, tok, r.ids, r.ang, r.n, device))
        q /= q.sum()
        i = int(np.argmax(r.probs))
        try:
            desc = describe_prefix(tok, r.ids, r.ang)
        except Exception:
            desc = "<unprintable>"
        print(
            f"{prefix}  TVD={tv:.4f} n={r.n} mode={format(i, f'0{r.n}b')} "
            f"exact={r.probs[i]:.3f} llm={q[i]:.3f} | {desc}"
        )
