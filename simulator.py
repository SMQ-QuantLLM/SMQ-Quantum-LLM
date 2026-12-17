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
from .model import QuantumLLM, _independent_registers, register_states
from .qasm import _LazyInstructions, circuit_from_qasm
from .tetrahedron import TetrahedralMap
from .tokenizer import CircuitTokenizer
from .triple_amplitudes import AmplitudePlan, AmplitudesUnavailable
from .triple_correction import CoherentSigns, block_plan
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
        triple_exact: bool = False,
    ) -> dict[str, complex]:
        """Query absolute complex amplitudes without enumerating all outcomes.

        triple=True uses direct maps or coherently sums fitted Pauli rotations.
        triple_exact=True uses the specified circuit gates and streams wide sums.
        Set canonical_phase=False to compare phases across separate requests.
        """
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        if not bitstrings:
            return {}
        if triple_exact:
            if triple:
                raise ValueError("Choose either triple or triple_exact")
            from .triple_exact import exact_circuit_amplitudes
            budget = int(os.environ.get("SMQ_TENSOR_MB", "5120")) << 20
            values = exact_circuit_amplitudes(circuit, n, budget, bitstrings)
            if canonical_phase:
                reference = max(values.values(), key=abs)
                if reference:
                    rotation = reference.conjugate() / abs(reference)
                    values = {word: amp * rotation for word, amp in values.items()}
            return values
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

    def amplitudes_for_wid(self, circuit, positions, n_qubits: int | None = None):
        """Query Triple Exact by Wid coordinates, retaining the circuit phase."""
        from .wid_field import address

        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        keys = [tuple(p) for p in positions]
        words = [format(address(n, *key), f"0{n}b") for key in keys]
        values = self.amplitudes_for_bitstrings(
            circuit, words, n, canonical_phase=False, triple_exact=True
        )
        return {key: values[word] for key, word in zip(keys, words)}

    def _predict_operators(self, reg, ids, wires, angles):
        """Only the learned gate matrices are needed for amplitude queries."""
        chunk = max(1, int(os.environ.get("SMQ_GATE_CHUNK", "16384")))
        if np.any(angles):
            # Match Studio's batch boundaries for angle-dependent predictions.
            # Different GEMM tail rows can otherwise change a near-tied rotation.
            scan = int(os.environ.get("SMQ_MAX_SCAN_ELEMS", str(1 << 23)))
            chunk = max(1, min(chunk, scan // (reg.n * self.model.cfg.d_model)))
        for start in range(0, len(ids), chunk):
            end = min(start + chunk, len(ids))
            gates = torch.as_tensor(ids[start:end], dtype=torch.long, device=self.device)[None]
            params = torch.as_tensor(angles[start:end], device=self.device)[None]
            _, u1, u2 = self.model.synthesize_gates(gates, params)
            reg.apply(torch.from_numpy(wires[start:end])[None], u1, u2, last=end == len(ids))

    def _predict_registers(self, circuit, n):
        """Partition direct amplitude queries the same way as shot evolution."""
        _, ids, wires, angles = self.tok.tokenize_circuit(circuit, n)

        def predict(width, gates, local, params):
            reg = TripleRegister(range(width), "cpu")
            self._predict_operators(reg, gates, local, params)
            reg.finish(direct_only=True)
            return reg

        groups = _independent_registers(n, torch.from_numpy(wires))
        if not groups:
            return [(slice(None), predict(n, ids, wires, angles))]
        parts, shared = [], {}
        for group, indices, local in groups:
            gates, params = ids[indices], angles[indices]
            key = (len(group), gates.tobytes(), local.tobytes(), params.tobytes())
            if key not in shared:
                shared[key] = predict(len(group), gates, local, params)
            parts.append((torch.tensor(group, device="cpu"), shared[key]))
        return parts

    def _amplitude_registers(self, circuit, n, state):
        """Reuse the learned registers, or synthesize only the gates for Triple."""
        if state is None:
            key = self._state_key(circuit, n)
            if not self.model.training and self._cache_circuit is circuit and self._cache_key == key:
                state = self._cache_state
            else:
                cached = self._amplitude_cache
                if not self.model.training and cached is not None and cached[0] is circuit and cached[1] == key:
                    return cached[2]
                self._amplitude_cache = None
                parts = self._predict_registers(circuit, n)
                if not self.model.training:
                    self._amplitude_cache = circuit, key, parts
                return parts
        return [(w.cpu() if torch.is_tensor(w) else w, local[1])
                for w, local in register_states(state)]

    @torch.no_grad()
    def neural_amplitudes_for_bitstrings(
        self, circuit, bitstrings: Sequence[str], n_qubits: int | None = None, *,
        max_bond: int | None = 32, pair_wires: bool = True, return_info: bool = False,
        max_sign_work: int | None = None, one_shot: bool = False, _state=None, _sign_progress=None,
    ):
        """Evaluate learned gates with Triple, preserving absolute complex phase.

        Stream shared signs when the entire sum cannot fit in one pass.
        max_sign_work optionally limits the total number of binary table
        entries processed across all sign passes and requested words.
        one_shot permits approximate link projection when multiple passes
        would otherwise be needed. Set return_info for projection details.
        An incomplete sum raises AmplitudesUnavailable.
        Positive max_bond values are equivalent. None disables approximate
        cancellations and learned sign corrections. pair_wires is ignored.
        """
        info = {"max_bond": max_bond, "truncations": 0, "paired_sites": 0, "method": "triple"}
        if not bitstrings:
            return ({}, info) if return_info else {}
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        if any(len(word) != n or set(word) - {"0", "1"} for word in bitstrings):
            raise ValueError(f"Expected exactly {n} binary digits per bitstring")
        if max_bond is not None and max_bond < 1:
            raise ValueError("max_bond must be positive or None")

        parts = self._amplitude_registers(circuit, n, _state)
        losses = [getattr(reg.geometry, "leakage_bound", 0.) for _, reg in parts]
        info["leakage_bound"] = min(1., sum(losses))
        if any(losses):
            if max_bond is None:
                raise AmplitudesUnavailable("This phase reduction requires the ideal-state approximation.")
            # A norm perturbation sqrt(p) bounds the angle by asin(sqrt(p)).
            error = sum(sqrt(2 * p / (1 + sqrt(1 - p))) for p in losses)
            info["amplitude_error_bound"] = min(2., error)
            if not return_info:
                warnings.warn("Triple used ideal phase cancellation. Estimated absolute "
                              f"amplitude error bound {info['amplitude_error_bound']:.3g}.",
                              RuntimeWarning, stacklevel=2)

        readers = []
        prepared = {}
        sign_work = 0
        for wires, reg in parts:
            if isinstance(reg.geometry, TetrahedralMap):
                readers.append((wires, reg))
                continue
            # A repeated register has the same complex response, but each
            # occurrence still reads its own wires and contributes a factor.
            plan = prepared.get(reg)
            if plan is None:
                plan = reg.neural_amplitude_plan(
                    max_bond, correction=getattr(self.model, "triple_correction", None))
                if isinstance(plan, AmplitudePlan):
                    prepared[reg] = plan
            if isinstance(plan, CoherentSigns):
                # When local responses are cheap, finish all signs in one
                # batched sweep and skip the phase-free sampler preview.
                grouped = block_plan(self.model, reg, learned=max_bond is not None,
                                     alternative=plan, one_shot=one_shot)
                if grouped is not None:
                    if grouped.phase_basis:
                        info["unprojected_passes"] = info.get("unprojected_passes", 0) + plan.term_count
                        info["projected_crossings"] = info.get("projected_crossings", 0) + grouped.projected_crossings
                        if getattr(grouped, "projected_cz_pairs", 0):
                            info["projected_cz_pairs"] = info.get("projected_cz_pairs", 0) + grouped.projected_cz_pairs
                            info["pair_projection_bound"] = info.get("pair_projection_bound", 0.) + grouped.pair_projection_bound
                        info["resolved_crossings"] = info.get("resolved_crossings", 0) + grouped.resolved_crossings
                        info["resolution_bound"] = info.get("resolution_bound", 0.) + grouped.resolution_bound
                        info["independent_signs"] = info.get("independent_signs", 0) + grouped.independent_signs
                        info["projection_cycles"] = max(info.get("projection_cycles", 0), grouped.projection_cycles)
                        if grouped.on_demand:
                            info["on_demand_responses"] = True
                        if grouped.local_assignments:
                            info["local_assignments"] = info.get("local_assignments", 0) + grouped.local_assignments
                        if grouped.tile_windows:
                            info["tile_windows"] = info.get("tile_windows", 0) + grouped.tile_windows
                            info["tiled_workspace_bytes"] = max(
                                info.get("tiled_workspace_bytes", 0), grouped.workspace_bytes + reg.storage)
                    plan = grouped
                    info["block_readout"] = True
                elif one_shot and plan.term_count > 1:
                    if max_bond is None:
                        raise AmplitudesUnavailable("A single pass needs projection, disabled by max_bond=None.")
                    raise AmplitudesUnavailable("No one-pass Triple projection fits the workspace.")
                del grouped
            readers.append((wires, plan))
            if hasattr(plan, "shared_signs"):
                info["shared_signs"] = max(info.get("shared_signs", 0), plan.shared_signs)
                continue
            if hasattr(plan, "sign_width"):
                sign_work += plan.work_per_term * plan.term_count * len(bitstrings)
                if max_sign_work is not None and sign_work > max_sign_work:
                    raise AmplitudesUnavailable(
                        "Triple sign sum exceeds the requested work limit. "
                        "Use triple_sign_plan to read individual contributions."
                    )
                info["sign_width"] = max(info.get("sign_width", 0), plan.sign_width)
                info["sign_passes"] = info.get("sign_passes", 0) + plan.term_count
                if plan.learned:
                    info["correction_width"] = max(info.get("correction_width", 0), plan.sign_width)
                    continue
            info["fit_error"] = max(info.get("fit_error", 0.), plan.error)
            if getattr(plan, "cancelled_cz_pairs", 0):
                info["cancelled_cz_pairs"] = info.get("cancelled_cz_pairs", 0) + plan.cancelled_cz_pairs
            if getattr(plan, "regroup_error_bound", 0.):
                info["regroup_error_bound"] = info.get("regroup_error_bound", 0.) + plan.regroup_error_bound
        if not return_info and info.get("projected_crossings"):
            warnings.warn("Triple used one-pass link projection. Amplitude accuracy is unknown.",
                          RuntimeWarning, stacklevel=2)
        elif not return_info and "correction_width" in info:
            warnings.warn("Triple used learned sign corrections. Amplitude accuracy is unknown.",
                          RuntimeWarning, stacklevel=2)
        elif not return_info and "fit_error" in info:
            extra = (f" Additional rounding error bound from regrouping "
                     f"{info['regroup_error_bound']:.3g}." if "regroup_error_bound" in info else "")
            warnings.warn("Triple amplitudes use fitted operators. Estimated maximum per-register "
                          f"relative operator error bound {info['fit_error']:.3g}.{extra}",
                          RuntimeWarning, stacklevel=2)

        result = {}
        chunk = min(512, max(1, (1 << 14) // n))
        # Let grouped readers see related words before splitting the batch.
        if len(readers) == 1:
            chunk = max(chunk, getattr(readers[0][1], "query_batch", 0))
        if "projected_crossings" in info:
            chunk = min(chunk, *(r.batch for _, r in readers if getattr(r, "phase_basis", False)))
            info["projection_batches"] = (len(bitstrings) + chunk - 1) // chunk
        for start in range(0, len(bitstrings), chunk):
            words = bitstrings[start:start + chunk]
            digits = np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8)
            bits = torch.from_numpy((digits - ord("0")).reshape(-1, n))
            for i, (wires, reader) in enumerate(readers):
                if (_sign_progress is not None and hasattr(reader, "sign_width")
                        and not getattr(reader, "skip_preview", False)):
                    mag, factor = reader.log_amplitudes(
                        bits[:, wires], progress=lambda offset, *args: _sign_progress(start + offset, *args))
                else:
                    mag, factor = reader.log_amplitudes(bits[:, wires])
                if i == 0:
                    logmag, phase = mag, factor
                else:
                    logmag += mag
                    phase *= factor
            result.update(zip(words, (logmag.exp() * phase).tolist()))
        return (result, info) if return_info else result

    @torch.no_grad()
    def triple_sign_plan(self, circuit, *, workspace_mb: int | None = None, learned: bool = True):
        """Prepare a random-access sign sum without evaluating any contributions.

        The leftmost digit is qubit zero. Only the sum of all term_count terms
        is an amplitude. Use the same plan and workspace when resuming a range.
        """
        from .triple_correction import coherent_signs

        n = circuit_num_qubits(circuit)
        reg = TripleRegister(range(n), "cpu")
        if workspace_mb is not None:
            if workspace_mb < 1:
                raise ValueError("workspace_mb must be positive")
            reg.budget = min(reg.budget, int(workspace_mb) << 20)
        self._predict_operators(reg, *self.tok.tokenize_circuit(circuit, n)[1:])
        head = getattr(self.model, "triple_correction", None) if learned else None
        stream = reg.predicted_stream
        plan = coherent_signs(head, n, stream, reg.budget - stream.nbytes)
        if plan is None:
            raise AmplitudesUnavailable("No supported Triple sign plan fits the workspace.")
        return plan

    @torch.no_grad()
    def triple_householder_blocks(self, circuit, *, row_width, block_shape=(2, 4),
                                  probes=8, seed=803, signs=None):
        """Reconstruct local QR responses on a row-major grid.

        Supply a matrix of shared +/-1 signs to select specific histories,
        or use probes and seed for reproducible random assignments. These
        results check local amplitudes and do not constitute global shots.
        """
        from .triple_block_qr import block_responses
        from .triple_correction import _sign_ops

        n = circuit_num_qubits(circuit)
        reg = TripleRegister(range(n), "cpu")
        self._predict_operators(reg, *self.tok.tokenize_circuit(circuit, n)[1:])
        stream = reg.predicted_stream
        available = reg.budget - stream.nbytes
        fitted = _sign_ops(getattr(self.model, "triple_correction", None), n, stream, available)
        if fitted is None:
            raise AmplitudesUnavailable("No supported Triple phase stream fits the workspace")
        ops, _, _, reserve = fitted
        return block_responses(n, ops, available - reserve, row_width, block_shape, probes, seed, signs)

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
        triple_coherent: bool = False,
        triple_sweeps: int | None = None,
        triple_exact: bool = False,
        return_amplitudes: bool = False,
    ) -> dict[str, int] | tuple[dict[str, int], dict[str, complex]]:
        """Triple modes try global parity and coherent amplitude groups.

        triple_exact draws from the specified unitary circuit at temperature
        one, bypassing learned gates and the decoder. Oversized sign sums
        stream in slices and can take exponential time. With triple_exact,
        return_amplitudes=True returns (counts, amplitudes) for the observed
        words, retaining the circuit's global phase.

        triple_moments allows local moments of that order when necessary.
        triple_coherent uses the full sign sum instead, which can take
        exponential time. At unit temperature, a Householder QR plan samples
        the fitted gates directly. triple_sweeps enables sign sampling from
        the one-pass plan. It draws directly when suffix factors fit, otherwise
        it uses that many finite sweeps per shot. Projection and finite
        sweeps can introduce bias. Incompatible plans retain the requested
        moment order (default 5) and any proven parity checks.
        """
        if return_amplitudes and not triple_exact:
            raise ValueError("return_amplitudes requires triple_exact=True")
        if triple_coherent and triple_moments is not None:
            raise ValueError("Choose either triple_coherent or triple_moments")
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        if triple_exact:
            if triple_coherent or triple_moments is not None or triple_sweeps is not None:
                raise ValueError("Use triple_exact on its own")
            from .triple_exact import exact_amplitudes, exact_counts
            counts, plan = exact_counts(circuit, n, shots, seed, temperature=temperature,
                                        progress_cb=progress_cb, gate_cb=gate_cb,
                                        sample_progress_cb=sample_progress_cb, return_plan=True)
            if return_amplitudes:
                return counts, exact_amplitudes(plan, list(counts))
            return counts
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
            triple_coherent=triple_coherent,
            triple_sweeps=triple_sweeps,
        )

    @staticmethod
    def iter_wid_shots(qasm: str, shots=1024, seed=42, *, workspace_mib=None, progress=None):
        """Stream exact (bitstring, amplitude) draws in seed order, including repeats.

        Uses the regular Wid Step sampler without building a record or histogram.
        """
        from .wid_register import iter_shots
        return iter_shots(qasm, shots, seed, workspace_mib=workspace_mib, progress=progress)

    @staticmethod
    def iter_wid_amplitudes(qasm: str, *, workspace_mib=None, progress=None):
        """Stream nonzero (bitstring, amplitude) pairs in component order, q[0] first.

        The iterator reads exact Wid digits and skips sampling and ranking. Stop
        consumption at any time. Reading all outputs can take exponential time.
        An optional progress(code, output_bits, visits) tracks local digit work.
        """
        from .wid_register import iter_amplitudes
        return iter_amplitudes(qasm, workspace_mib=workspace_mib, progress=progress)

    @staticmethod
    def wid_amplitudes(qasm_or_record, bitstrings, *, jump_only=True, progress=None):
        """Return exact Wid coefficients for full words in declaration order (q[0] first).

        Supply QASM text to compute new coefficients or a saved integer (or its hex text) to
        select stored entries. Duplicate requests keep their first position.
        """
        from .wid_register import encode_run, read_position, read_run, select_amplitudes

        if isinstance(qasm_or_record, str) and qasm_or_record.lstrip().startswith(("0x", "0X")):
            qasm_or_record = int(qasm_or_record, 16)
        if not isinstance(qasm_or_record, str):
            return read_run(select_amplitudes(qasm_or_record, bitstrings)).amplitudes
        request = encode_run(qasm_or_record, bitstrings=bitstrings)
        _, result = read_position(request, jump_only=jump_only, progress=progress)
        if result is None:
            raise ValueError("Wid could not compute the requested amplitudes within the available workspace.")
        return result.amplitudes

    @staticmethod
    def wid_step(register: int, *, on_raw=None, on_jump=None, on_address=None, on_preview=None,
                 progress=None, allow_estimates=False, evaluate=True, saved=None, jump_only=False):
        """Publish on_address(position) from the clock thread while the oracle runs.

        Set evaluate=False for a synchronous integer-only read. Saved records
        decode as usual. Requests read a matching WidSnapshot passed as saved,
        or return (address, None) without launching work.

        With jump_only=True the oracle can read packed digits or bounded groups
        without invoking the full interference solver or dense row storage.
        If no readout is available this returns (address, None).

        With jump_only or allow_estimates, on_preview(value, ranking) requests a
        ranking while the oracle works. The ranking may include
        states absent from the seeded shots. on_jump(value, result) publishes a replayable integer including
        seeded, ordered shots for archive requests. Wide circuits can use bounded
        sampling and mark approximations in result.projected. When result.probable_half
        is true, the shots are conditioned on the estimated upper half of basis
        probabilities. Amplitudes retain their original scale. With estimates
        disabled on_jump receives the clock address and None.
        Evaluation returns the completed record. Replay never invokes the clock.
        """
        from .wid_register import read_position
        return read_position(register, on_raw=on_raw, on_jump=on_jump, on_address=on_address,
                             on_preview=on_preview, progress=progress, allow_estimates=allow_estimates,
                             evaluate=evaluate, saved=saved, jump_only=jump_only)

    @staticmethod
    def execute_wid(register: int, *, workspace_mib=None, progress_cb=None, sample_progress_cb=None,
                    gate_cb=None, counts_cb=None) -> int:
        """Run the separate Wid reference with an independent address step.

        The returned integer retains the input and the completed readout.
        wid_register.read_run recovers it without sampling again.
        """
        from .wid_register import execute_run
        return execute_run(register, workspace_mib=workspace_mib, progress_cb=progress_cb,
                           sample_progress_cb=sample_progress_cb,
                           gate_cb=gate_cb, counts_cb=counts_cb)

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
        triple_coherent: bool = False,
        triple_sweeps: int | None = None,
        triple_exact: bool = False,
        return_amplitudes: bool = False,
    ) -> dict[str, int] | tuple[dict[str, int], dict[str, complex]]:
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
            triple_coherent=triple_coherent,
            triple_sweeps=triple_sweeps,
            triple_exact=triple_exact,
            return_amplitudes=return_amplitudes,
        )

    def expectation_z(
        self, circuit, qubits: Sequence[int], n_qubits: int | None = None
    ) -> float:
        n = int(n_qubits) if n_qubits is not None else circuit_num_qubits(circuit)
        p = self.distribution(circuit, n)
        bits = _bits_of(np.arange(1 << n), n)
        sign = 1 - 2 * (bits[:, list(qubits)].sum(1) % 2)
        return float((p * sign).sum())
