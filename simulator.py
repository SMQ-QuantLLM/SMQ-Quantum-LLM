"""High-level inference wrapper (LLMQuantumSimulator) for executing quantum circuits."""

from __future__ import annotations

import os
import warnings
from math import sqrt
from typing import Sequence

import numpy as np
import torch

from .checkpoint import load_checkpoint
from .corpus import _bits_of
from .evaluation import (
    _amplitudes_all_from_state,
    _amplitudes_bits_from_state,
    _evolve_circuit,
    _log_probs_all_from_state,
    _sample_counts_from_state,
    sample_bitstrings_stream,
)
from .gates import circuit_num_qubits, count_gate_ops
from .model import QuantumLLM, register_states
from .qasm import _LazyInstructions, circuit_from_qasm
from .tensor_register import NeuralAmplitudeRegister, TensorBudgetExceeded, _wire_order
from .tetrahedron import TetrahedralMap
from .tokenizer import CircuitTokenizer
from .triple_register import TripleRegister
from .utils import default_device


class LLMQuantumSimulator:
    """Quantum execution engine backed by the trained neural LLM."""

    def __init__(
        self,
        model: QuantumLLM,
        tokenizer: CircuitTokenizer,
        device: str | None = None,
        max_enumerate_qubits: int | None = None,
        neural: bool = True,
    ) -> None:
        self.device = device or default_device()
        self.model = model.to(self.device).eval()
        self.tok = tokenizer
        self.max_enumerate_qubits = max_enumerate_qubits
        self.neural = bool(neural)
        self._cache_circuit = None
        self._cache_key: tuple | None = None
        self._cache_state = None
        self._amplitude_cache = None

    def _state_key(self, circuit, n, simplify=True, window=None):
        instructions = getattr(circuit, "instructions", ())
        # QASM instructions expand lazily. Never expand them to check the cache.
        if isinstance(instructions, _LazyInstructions):
            revision = instructions, len(instructions)
        else:
            revision = tuple((op.kind, op.name, op.qubits, op.params) for op in instructions)
        versions = tuple((id(p), p._version) for p in self.model.parameters() if not p.is_inference())
        return (revision, versions, int(n), bool(simplify), window,
                os.environ.get("SMQ_GATE_CHUNK", "16384"),
                os.environ.get("SMQ_MAX_SCAN_ELEMS", str(1 << 23)),
                os.environ.get("SMQ_TENSOR_MB", "5120"),
                os.environ.get("SMQ_PHASE_MAX_LEAKAGE", "1e-4"))

    def _get_state(
        self,
        circuit,
        n: int,
        *,
        simplify: bool = True,
        window: int | None = None,
        progress_cb=None,
        gate_cb=None,
    ):
        key = self._state_key(circuit, n, simplify, window)
        if (
            self._cache_circuit is circuit
            and self._cache_key == key
            and self._cache_state is not None
            and progress_cb is None
            and gate_cb is None
        ):
            return self._cache_state
        state = _evolve_circuit(
            self.model,
            self.tok,
            circuit,
            n,
            self.device,
            simplify=simplify,
            window=window,
            progress_cb=progress_cb,
            gate_cb=gate_cb,
            neural=True,
        )
        self._cache_circuit = circuit
        self._cache_key = key
        self._cache_state = state
        return state

    @classmethod
    def from_checkpoint(cls, path, device: str | None = None, **kw) -> "LLMQuantumSimulator":
        device = device or default_device()
        model, tok, _ = load_checkpoint(path, device)
        return cls(model, tok, device, **kw)

    def distribution(self, circuit, n_qubits: int | None = None) -> np.ndarray:
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        if self.max_enumerate_qubits is not None and n > self.max_enumerate_qubits:
            raise ValueError(
                f"{n} qubits exceeds max_enumerate_qubits={self.max_enumerate_qubits}; use execute()"
            )
        state = self._get_state(circuit, n)
        q = np.exp(_log_probs_all_from_state(self.model, state, n, self.device))
        return q / q.sum()

    def amplitudes(
        self, circuit, n_qubits: int | None = None, canonical_phase: bool = True, *, triple: bool = False
    ) -> np.ndarray:
        """Full complex vector. Opt into the fitted Triple calculation with triple=True."""
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        if self.max_enumerate_qubits is not None and n > self.max_enumerate_qubits:
            raise ValueError(
                f"{n} qubits exceeds max_enumerate_qubits={self.max_enumerate_qubits}; use amplitudes_for_bitstrings()"
            )
        state = self._get_state(circuit, n)
        return _amplitudes_all_from_state(
            self.model, state, n, self.device, canonical_phase=canonical_phase, triple=triple
        )

    def amplitudes_for_bitstrings(
        self,
        circuit,
        bitstrings: Sequence[str],
        n_qubits: int | None = None,
        canonical_phase: bool = True,
        *,
        triple: bool = False,
    ) -> dict[str, complex]:
        """Query absolute complex amplitudes without enumerating all outcomes.

        triple=True uses direct maps or coherently sums fitted Pauli rotations.
        It raises ValueError if the bounded plan is unavailable. Set
        canonical_phase=False to compare phases across separate requests.
        """
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        if not bitstrings:
            return {}
        rows = np.zeros((len(bitstrings), n), dtype=np.int64)
        for i, bstr in enumerate(bitstrings):
            if triple and (len(bstr) != n or set(bstr) - {"0", "1"}):
                raise ValueError(f"Expected exactly {n} binary digits per bitstring")
            rows[i] = (
                np.frombuffer(bstr.encode("ascii"), dtype=np.uint8) - ord("0")
            )[:n]
        state = self._get_state(circuit, n)
        amps = _amplitudes_bits_from_state(
            self.model,
            state,
            rows,
            n,
            self.device,
            canonical_phase=canonical_phase,
            normalize_subspace=False,
            triple=triple,
        )
        return {bstr: complex(a) for bstr, a in zip(bitstrings, amps.tolist())}

    def _predict_operators(self, reg, ids, wires, angles):
        """Only the learned gate matrices are needed for amplitude queries."""
        chunk = max(1, int(os.environ.get("SMQ_GATE_CHUNK", "16384")))
        for start in range(0, len(ids), chunk):
            end = min(start + chunk, len(ids))
            gates = torch.as_tensor(ids[start:end], dtype=torch.long, device=self.device)[None]
            params = torch.as_tensor(angles[start:end], device=self.device)[None]
            _, u1, u2 = self.model.synthesize_gates(gates, params)
            reg.apply(torch.from_numpy(wires[start:end])[None], u1, u2, last=end == len(ids))

    def _amplitude_registers(self, circuit, n, state, max_bond, pair_wires):
        """Use Studio's register, a cached map, or just the gate synthesizer."""
        stream = tokens = cache_key = None
        if state is None and max_bond is not None and not self.model.training:
            key = self._state_key(circuit, n)
            cache_key = key, max_bond, pair_wires
            cached = self._amplitude_cache
            if cached is not None and cached[0] is circuit and cached[1] == cache_key:
                return [(slice(None), cached[2])]
            self._amplitude_cache = cached = None
            if self._cache_circuit is circuit and self._cache_key == key:
                state = self._cache_state
            else:
                tokens = self.tok.tokenize_circuit(circuit, n)[1:]
                direct = TripleRegister(range(n), "cpu")
                try:
                    self._predict_operators(direct, *tokens)
                    direct.finish(direct_only=True)
                except TensorBudgetExceeded:
                    # The streaming estimator need not retain all gate matrices.
                    del direct
                else:
                    if direct.geometry is not None:
                        self._amplitude_cache = circuit, cache_key, direct
                        return [(slice(None), direct)]
                    stream = direct.predicted_stream

        if state is not None:
            parts = [(w, local[1]) for w, local in register_states(state)]
            if all(isinstance(reg.geometry, TetrahedralMap) and
                   (max_bond is not None or not getattr(reg.geometry, "leakage_bound", 0.))
                   for _, reg in parts):
                return parts
            if len(parts) == 1:
                stream = parts[0][1].predicted_stream

        # A general interfering field may not have a direct complex map.
        # Keep the estimator's wire order and reuse the original predictions.
        if stream is not None:
            pairs = [(a, b) for a, b, _ in stream.gates(len(stream.wiring)) if b >= 0]
        else:
            if tokens is None:
                tokens = self.tok.tokenize_circuit(circuit, n)[1:]
            pairs = [(int(a), int(b)) for a, b in tokens[1] if b >= 0 and a != b]
        reg = NeuralAmplitudeRegister(_wire_order(n, pairs), max_bond=max_bond, pair_wires=pair_wires)
        if stream is not None:
            reg.apply_stream(stream)
        else:
            self._predict_operators(reg, *tokens)
        reg.finish()
        if cache_key is not None:
            self._amplitude_cache = circuit, cache_key, reg
        return [(slice(None), reg)]

    @torch.no_grad()
    def neural_amplitudes_for_bitstrings(
        self, circuit, bitstrings: Sequence[str], n_qubits: int | None = None, *,
        max_bond: int | None = 32, pair_wires: bool = True, return_info: bool = False,
        _state=None,
    ):
        """Read complex amplitudes from the model's predicted gate matrices.

        Reuse a compact Triple map of the learned gates when available.
        A symbolic phase reduction reports its estimated error separately.
        Otherwise the matrix product is normalized over all outcomes.
        max_bond limits the rank between sites. Interior sites can hold two
        wires, leaving their internal cut unsplit. Set pair_wires=False
        for a limit between individual wires. None retains all numerical
        directions subject to the workspace. return_info identifies the
        method and reports any phase error bound or bond truncations.
        """
        info = {"max_bond": max_bond, "truncations": 0, "paired_sites": 0, "method": "mps"}
        if not bitstrings:
            return ({}, info) if return_info else {}
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        if any(len(word) != n or set(word) - {"0", "1"} for word in bitstrings):
            raise ValueError(f"Expected exactly {n} binary digits per bitstring")
        if max_bond is not None and max_bond < 1:
            raise ValueError("max_bond must be positive or None")

        parts = self._amplitude_registers(circuit, n, _state, max_bond, pair_wires)
        if isinstance(parts[0][1], TripleRegister):
            chunk = min(512, max(1, (1 << 14) // n))
            losses = [getattr(reg.geometry, "leakage_bound", 0.) for _, reg in parts]
            info.update(method="triple", leakage_bound=min(1., sum(losses)))
            if any(losses):
                # A norm perturbation sqrt(p) before normalization bounds
                # the angle by asin(sqrt(p)). Convert it to a chord length.
                error = sum(sqrt(2 * p / (1 + sqrt(1 - p))) for p in losses)
                info["amplitude_error_bound"] = min(2., error)
                if not return_info:
                    warnings.warn("Triple used ideal phase cancellation. Estimated absolute "
                                  f"amplitude error bound {info['amplitude_error_bound']:.3g}.",
                                  RuntimeWarning, stacklevel=2)
        else:
            reg = parts[0][1]
            chunk = min(512, reg.readout_batch)
            info.update(truncations=reg.truncations, paired_sites=n - len(reg.groups))

        result = {}
        parts = [(w.cpu() if torch.is_tensor(w) else w, reg) for w, reg in parts]
        first_wires, first = parts[0]
        for start in range(0, len(bitstrings), chunk):
            words = bitstrings[start:start + chunk]
            digits = np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8)
            bits = torch.from_numpy((digits - ord("0")).reshape(-1, n))
            logmag, phase = first.log_amplitudes(bits[:, first_wires])
            for wires, reg in parts[1:]:
                mag, factor = reg.log_amplitudes(bits[:, wires])
                logmag += mag
                phase *= factor
            result.update(zip(words, (logmag.exp() * phase).tolist()))
        return (result, info) if return_info else result

    def triple_strip_plan(self, circuit, *, strip_rows: int | None = None):
        """Plan a streamed amplitude sum on a repeated four-layer CZ grid.

        plan.term(word, i) and plan.partial(word, start, stop) use the raw
        fitted phase. Only all plan.term_count terms together give an amplitude.
        """
        from .triple_amplitudes import AmplitudesUnavailable
        from .triple_strips import StripPlan, compile_strips

        n = circuit_num_qubits(circuit)
        reg = self._get_state(circuit, n)[1]
        cached = getattr(reg, "_amplitudes", None)
        if isinstance(cached, StripPlan):
            return StripPlan(cached.local, cached.scalar, cached.error,
                             reg.budget - reg.storage + cached.nbytes, strip_rows)
        stream = getattr(reg, "_readout_stream", None) or getattr(reg, "_amp_stream", None)
        if stream is None:
            raise AmplitudesUnavailable("The strip plan requires one retained connected gate stream")
        return compile_strips(n, stream, reg.budget - reg.storage, strip_rows)

    @torch.no_grad()
    def observables(self, circuit, n_qubits: int | None = None) -> np.ndarray:
        """Predict per-qubit physical & stabilizer observables (n, 8) from the evolved neural state."""
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        state = self._get_state(circuit, n)
        h, psi, w_b, right_envs, _ = state
        b4 = self.model._branch_bloch_4(psi, w_b, right_envs=right_envs)
        n_obs = self.model.obs_head(torch.cat([h, b4.to(h.dtype)], dim=-1)).float()
        base_obs = torch.cat([b4, torch.zeros_like(b4)], dim=-1)
        obs = (base_obs + torch.tanh(self.model.obs_residual_scale.float()) * n_obs).clamp(-1.0, 1.0)
        return obs[0].cpu().numpy()

    def logits(
        self,
        circuit,
        bits=None,
        n_qubits: int | None = None,
        separate: bool = False,
    ):
        """Per-qubit readout logits (branch + causal neural) as an (n, 2) float array."""
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        state = self._get_state(circuit, n)
        if bits is None:
            b = torch.zeros((1, n), dtype=torch.long, device=self.device)
        else:
            b = torch.as_tensor(bits, dtype=torch.long, device=self.device).view(1, -1)
        with torch.no_grad():
            branch_logp, neural_out = self.model._compute_branch_logp_and_neural(state, b)
            total = branch_logp + neural_out
        if separate:
            return (
                branch_logp[0].float().cpu().numpy(),
                neural_out[0].float().cpu().numpy(),
            )
        return total[0].float().cpu().numpy()

    def execute(
        self,
        circuit,
        shots: int = 1024,
        temperature: float = 1.0,
        seed: int = 42,
        n_qubits: int | None = None,
        progress_cb=None,
        sample_progress_cb=None,
        gate_cb=None,
        stream: bool | None = None,
        simplify: bool = True,
        simplify_window: int | None = None,
        triple_moments: int | None = None,
    ) -> dict[str, int]:
        """Set triple_moments to try global parity sampling, then local moments of that order."""
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        state = self._get_state(
            circuit,
            n,
            simplify=simplify,
            window=None if simplify_window is None else simplify_window,
            progress_cb=progress_cb,
            gate_cb=gate_cb,
        )
        return _sample_counts_from_state(
            self.model,
            n,
            shots,
            temperature,
            seed,
            self.device,
            sample_progress_cb=sample_progress_cb,
            state=state,
            triple_moments=triple_moments,
        )

    def execute_qasm(
        self,
        qasm: str,
        shots: int = 1024,
        temperature: float = 1.0,
        seed: int = 42,
        progress_cb=None,
        sample_progress_cb=None,
        gate_cb=None,
        stream: bool | None = None,
        simplify: bool = True,
        simplify_window: int | None = None,
        triple_moments: int | None = None,
    ) -> dict[str, int]:
        qc, n = circuit_from_qasm(qasm)
        return self.execute(
            qc,
            shots,
            temperature,
            seed,
            n_qubits=n,
            progress_cb=progress_cb,
            sample_progress_cb=sample_progress_cb,
            gate_cb=gate_cb,
            stream=stream,
            simplify=simplify,
            simplify_window=simplify_window,
            triple_moments=triple_moments,
        )

    def expectation_z(
        self, circuit, qubits: Sequence[int], n_qubits: int | None = None
    ) -> float:
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        p = self.distribution(circuit, n)
        bits = _bits_of(np.arange(1 << n), n)
        sign = 1 - 2 * (bits[:, list(qubits)].sum(1) % 2)
        return float((p * sign).sum())
