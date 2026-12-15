"""High-level inference wrapper (LLMQuantumSimulator) for executing quantum circuits."""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import torch

from SMQLLM.checkpoint import load_checkpoint
from SMQLLM.corpus import _bits_of
from SMQLLM.evaluation import (
    _amplitudes_all_from_state,
    _amplitudes_bits_from_state,
    _evolve_circuit,
    _log_probs_all_from_state,
    _sample_counts_from_state,
    sample_bitstrings_stream,
)
from SMQLLM.gates import circuit_num_qubits, count_gate_ops
from SMQLLM.model import QuantumLLM
from SMQLLM.qasm import _LazyInstructions, circuit_from_qasm
from SMQLLM.tensor_register import NeuralAmplitudeRegister, _wire_order
from SMQLLM.tokenizer import CircuitTokenizer
from SMQLLM.utils import default_device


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
        n_ins = len(getattr(circuit, "instructions", ()))
        key = (n_ins, int(n), bool(simplify), window,
               os.environ.get("SMQ_GATE_CHUNK", "16384"),
               os.environ.get("SMQ_MAX_SCAN_ELEMS", str(1 << 23)),
               os.environ.get("SMQ_TENSOR_MB", "5120"),
               os.environ.get("SMQ_PHASE_MAX_LEAKAGE", "1e-4"))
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

    @torch.no_grad()
    def neural_amplitudes_for_bitstrings(
        self, circuit, bitstrings: Sequence[str], n_qubits: int | None = None, *,
        max_bond: int | None = 32, pair_wires: bool = True, return_info: bool = False,
    ):
        """Read complex amplitudes from the model's predicted gate matrices.

        Every width uses the same matrix-product calculation. The state is
        normalized across all outcomes, independently of the requested words.
        max_bond limits the rank between sites. Interior sites can hold two
        wires, leaving their internal cut unsplit. Set pair_wires=False
        for a limit between individual wires. None retains all numerical
        directions subject to the workspace. return_info reports the number
        of paired sites and projections.
        """
        info = {"max_bond": max_bond, "truncations": 0, "paired_sites": 0}
        if not bitstrings:
            return ({}, info) if return_info else {}
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        if any(len(word) != n or set(word) - {"0", "1"} for word in bitstrings):
            raise ValueError(f"Expected exactly {n} binary digits per bitstring")
        _, ids, wires, angles = self.tok.tokenize_circuit(circuit, n)
        pairs = [(int(a), int(b)) for a, b in wires if b >= 0 and a != b]
        # This register only stores the neural gate product for readout.
        # Sampling remains independent and uses the original Triple state.
        reg = NeuralAmplitudeRegister(_wire_order(n, pairs), max_bond=max_bond, pair_wires=pair_wires)
        info["paired_sites"] = n - len(reg.groups)
        chunk = max(1, int(os.environ.get("SMQ_GATE_CHUNK", "16384")))
        for start in range(0, len(ids), chunk):
            end = min(start + chunk, len(ids))
            gates = torch.as_tensor(ids[start:end], dtype=torch.long, device=self.device)[None]
            params = torch.as_tensor(angles[start:end], device=self.device)[None]
            _, u1, u2 = self.model.synthesize_gates(gates, params)
            reg.apply(torch.from_numpy(wires[start:end])[None], u1, u2, last=end == len(ids))
        reg.finish()
        info["truncations"] = reg.truncations

        result = {}
        chunk = min(512, reg.readout_batch)
        for start in range(0, len(bitstrings), chunk):
            words = bitstrings[start:start + chunk]
            digits = np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8)
            bits = torch.from_numpy((digits - ord("0")).reshape(-1, n))
            logmag, phase = reg.log_amplitudes(bits)
            result.update(zip(words, (logmag.exp() * phase).tolist()))
        return (result, info) if return_info else result

    def triple_strip_plan(self, circuit, *, strip_rows: int | None = None):
        """Plan a streamed amplitude sum on a repeated four-layer CZ grid.

        plan.term(word, i) and plan.partial(word, start, stop) use the raw
        fitted phase. Only all plan.term_count terms together give an amplitude.
        """
        from SMQLLM.triple_amplitudes import AmplitudesUnavailable
        from SMQLLM.triple_strips import StripPlan, compile_strips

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
