#!/usr/bin/env python3
"""SMQLLM Quantum Studio, shared GUI workers and the Tk compatibility view."""

from __future__ import annotations

import argparse
import colorsys
import csv
from decimal import Decimal
import math
import queue
import threading
import time
import traceback
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk
except ImportError:
    tk = None

if not __package__:
    from _smq_bootstrap import local_package

    __package__ = local_package(__file__)

import numpy as np

from .checkpoint import load_checkpoint, save_checkpoint
from .corpus import GenConfig, build_random_corpus, make_batch
from .evaluation import (
    _amplitudes_all_from_state,
    _amplitudes_bits_from_state,
    _evolve_circuit,
    _sample_counts_from_state,
    _triple_magnitude_estimates,
)
from .gates import (
    GATE_SPECS,
    STREAM_SIMPLIFY_WINDOW,
    count_gate_ops,
    is_gate_instruction,
    iter_simplified_ops,
    probe_gates,
)
from .model import ModelConfig, QuantumLLM, count_params, register_states
from .qasm import QASMExpansionError, _LazyInstructions, _is_qasm3, circuit_from_qasm
from .simulator import LLMQuantumSimulator
from .teacher import OBS_DIM, teacher_amplitudes, teacher_probs
from .tensor_register import TensorBudgetExceeded
from .tokenizer import CircuitTokenizer
from .triple_amplitudes import AmplitudesUnavailable
from .ui_text import LANGUAGES, SAMPLING_TIP, ZH_CN, Message, UiLanguage, joined
from .utils import default_device, format_gate_step, torch
from .wid_precision import wide


# ---------------------------------------------------------------------------
# Hue 160° (Emerald / Mint / Cyber-Jade) Color System
# ---------------------------------------------------------------------------

HUE_BASE = 160.0  # degrees


def hsl_to_hex(h_deg: float, s_pct: float, l_pct: float) -> str:
    """Convert HSL (h in 0..360, s/l in 0..100) to #rrggbb hex string."""
    h = (h_deg % 360.0) / 360.0
    s = max(0.0, min(1.0, s_pct / 100.0))
    l = max(0.0, min(1.0, l_pct / 100.0))
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return f"#{int(round(r * 255)):02x}{int(round(g * 255)):02x}{int(round(b * 255)):02x}"


def phase_to_hex(phase_rad: float, s_pct: float = 82.0, l_pct: float = 52.0) -> str:
    """Map quantum phase angle (-pi..pi) to color wheel anchored at Hue 160° for phase = 0."""
    deg = (HUE_BASE + math.degrees(float(phase_rad))) % 360.0
    return hsl_to_hex(deg, s_pct, l_pct)


THEME = {
    "bg_root": hsl_to_hex(160, 50, 6),       # #081712
    "bg_panel": hsl_to_hex(160, 46, 10),     # #0e251d
    "bg_card": hsl_to_hex(160, 42, 13),      # #132f25
    "bg_input": hsl_to_hex(160, 45, 8),      # #0b1e17
    "bg_hover": hsl_to_hex(160, 50, 20),     # #1a4d3c
    "border": hsl_to_hex(160, 45, 24),       # #225946
    "accent": hsl_to_hex(160, 88, 45),       # #0ed893
    "accent_hi": hsl_to_hex(160, 95, 58),    # #2ef9b5
    "accent_dim": hsl_to_hex(160, 62, 28),   # #1b7456
    "accent_soft": hsl_to_hex(160, 70, 72),  # #85e6c5
    "exact_bar": hsl_to_hex(185, 85, 55),    # #29d6eb (harmonic cyan-mint contrast)
    "sample_bar": hsl_to_hex(140, 75, 48),   # #1fd65c
    "text": hsl_to_hex(160, 55, 93),         # #e3f8f1
    "text_muted": hsl_to_hex(160, 28, 64),   # #88bdab
    "warning": hsl_to_hex(42, 92, 58),       # #f6b931
}


PRESET_QASMS: dict[str, str] = {
    "Bell Pair (2Q)": """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0],q[1];
measure q -> c;
""",
    "Bell Pair (OpenQASM 3)": """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
ctrl @ x q[0], q[1];
c = measure q;
""",
    "GHZ State (4Q)": """OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
creg c[4];
h q[0];
cx q[0],q[1];
cx q[1],q[2];
cx q[2],q[3];
measure q -> c;
""",
    "GHZ Phase Interferometer (4Q)": """OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
creg c[4];
h q[0];
cx q[0],q[1];
cx q[1],q[2];
cx q[2],q[3];
rz(pi/3) q[2];
cx q[2],q[3];
cx q[1],q[2];
cx q[0],q[1];
h q[0];
measure q -> c;
""",
    "Grover Mark |11> (2Q)": """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
h q[1];
cz q[0],q[1];
h q[0];
h q[1];
x q[0];
x q[1];
cz q[0],q[1];
x q[0];
x q[1];
h q[0];
h q[1];
measure q -> c;
""",
    "Cluster State Mixed-Basis (4Q)": """OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
creg c[4];
h q[0];
h q[1];
h q[2];
h q[3];
cz q[0],q[1];
cz q[1],q[2];
cz q[2],q[3];
h q[0];
h q[2];
measure q -> c;
""",
    "QFT Superposition (3Q)": """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c[3];
x q[0];
x q[2];
h q[0];
cp(pi/2) q[1],q[0];
cp(pi/4) q[2],q[0];
h q[1];
cp(pi/2) q[2],q[1];
h q[2];
swap q[0],q[2];
measure q -> c;
""",
}


def format_flex(v: float) -> str:
    """Fixed-point normally; scientific when %.4f would round a nonzero to zero."""
    if v != 0.0 and abs(v) < 5e-5:
        return f"{v:.2e}"
    return f"{v:.4f}"


def _phase(z):
    return float(wide.arg(z)) if isinstance(z, wide.mpc) else math.atan2(z.imag, z.real)


def _bar_fraction(value, limit):
    # Only convert the dimensionless pixel ratio to a machine float.
    if isinstance(limit, Decimal):
        return float(Decimal(value) / limit)
    return float(value) / limit


def format_complex(z: complex) -> str:
    if isinstance(z, wide.mpc):
        re_v, im_v = Decimal(str(z.real)), Decimal(str(z.imag))
    else:
        re_v, im_v = float(z.real), float(z.imag)
    sign = "+" if im_v >= 0 else "-"
    if max(abs(re_v), abs(im_v)) < 5e-5 and (re_v != 0.0 or im_v != 0.0):
        return f"{re_v:+.2e} {sign} {abs(im_v):.2e}i"
    return f"{re_v:+.4f} {sign} {abs(im_v):.4f}i"


def format_phase_pi(z: complex, mag_tol: float = 0.0) -> str:
    if abs(z) < mag_tol:
        return "0.00π (0°)"
    ang = _phase(z)
    return f"{ang / math.pi:+.2f}π ({math.degrees(ang):+.0f}°)"


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as human-readable e.g. '0.8s', '01m 24s', '02h 15m 09s'."""
    if not math.isfinite(seconds) or seconds < 0:
        return "—"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    total_sec = int(round(seconds))
    m, s = divmod(total_sec, 60)
    if m < 60:
        return f"{m:02d}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h:02d}h {m:02d}m {s:02d}s"


SAMPLING_MODES = {
    "Standard": None,
    "Triple approx. · Order 4": 4,
    "Triple approx. · Order 5": 5,
    "Triple · Sign sampling": "signs",
    "Triple · Exact sampling": "exact",
    "Wid Step": "wid",
}


def _comparison_probs(qc, n, bit_order):
    """Independent unitary reference for Studio's small, highly connected grids."""
    from .gates import gate_1q, gate_2q, iter_gate_ops

    # Compare is explicitly enabled and the caller has checked n <= 20.
    # Apply ideal matrices to axes directly, avoiding per-swap factorizations.
    psi = np.zeros((2,) * n, dtype=complex)
    psi.flat[0] = 1.
    for name, wires, params in iter_gate_ops(qc, n):
        if len(wires) not in (1, 2) or len(set(wires)) != len(wires):
            return teacher_probs(qc, n, None, bit_order=bit_order)
        gate = gate_1q if len(wires) == 1 else gate_2q
        matrix = gate({"U": "U3", "ID": "I"}.get(name, name), params).numpy()
        axes = tuple(range(len(wires)))
        rows = np.moveaxis(psi, wires, axes).reshape(1 << len(wires), -1)
        out = np.einsum("ij,jk->ik", matrix.reshape(len(rows), -1), rows)
        psi = np.moveaxis(out.reshape(psi.shape), axes, wires)
    probs = abs(psi.T if bit_order == "little" else psi).ravel() ** 2
    return probs / probs.sum()


class _StudioJobs:
    """GUI tasks shared by the desktop and compatibility views.

    Worker threads post data to self.q. Only the GUI event loop touches widgets.
    """

    _wid_value = None
    _wid_width = 0
    _wid_early = None
    _wid_saved = None
    _projected_titles = {"exact_amp": "Estimated amplitude", "exact_mag": "Est. |ψ|",
                         "exact_phase": "Estimated phase", "exact_prob": "Est. P"}
    _overlap_titles = {"bits": "Product state", "exact_amp": "Overlap",
                       "exact_mag": "|Overlap|", "exact_prob": "|Overlap|²"}

    def _wid_hex(self):
        return f"0x{self._wid_value:0{self._wid_width // 4}x}"

    def _post_wid(self, run, kind, value):
        self.q.put(("wid_update", (run, kind, value)))

    def _next_message(self):
        kind, value = self.q.get_nowait()
        if kind == "wid_update":
            run, kind, value = value
            # A new run may have started after the jump exposed its address.
            if run is not getattr(self, "_stop_amplitudes", None):
                return None, None
            if kind == "result" and isinstance(value, dict) and "wid_snapshot" in value:
                self._wid_saved = value.pop("wid_snapshot")
        return kind, value

    def _raw_wid(self, value, oracle):
        width = oracle.input_bits if oracle else (value.bit_length() + 7) & ~7
        preview = hex(value) if width <= 96 else f"0x{value >> (width - 32):08x}…{value & 0xffffffff:08x}"
        summary = Message("Wid endpoint · {:,} bits · {}", width, preview)
        note = "No shots or amplitudes are stored at this position."
        if oracle:
            summary = Message("Wid · Virtual tick 2^{:,} − 1 · {}", oracle.clock_bits, preview)
        self.q.put(("wid_position", (value, width, summary, note)))

    def _read_wid(self, text, shots, seed, top, *, top_only=False, allow_estimates=False,
                  jump_only=False, stop=None, bitstrings=None):
        """Run QASM or inspect a pasted integer at its saved position."""
        from .wid_register import WidOracle, WidSnapshot, _inspect_position, encode_run

        started = time.perf_counter()
        if text.lstrip().startswith(("0x", "0X")):
            # Pasted integers are read-only, even when they contain a request.
            value = int(text.strip(), 16)
            if not value:
                raise ValueError("Expected a positive Wid register")
            value, result = _inspect_position(value, None, self._raw_wid, bitstrings=bitstrings,
                                              saved=self._wid_saved if jump_only else None)
            if result is not None:
                self._post_wid(stop, "result", self._wid_result(value, result, started))
            return

        if bitstrings is not None:
            allow_estimates = False
        source = encode_run(text, shots, seed, top, top_only=top_only or shots == 0,
                            bitstrings=bitstrings)
        width = (source.bit_length() + 7) & ~7
        summary = Message("Jump read · {:,} bits", width)
        early_read = jump_only or allow_estimates
        last = 0.
        def progress(kind, index, size, step, steps):
            nonlocal last
            if stop is None:
                return
            if stop.is_set():
                raise InterruptedError
            now = time.perf_counter()
            if now - last < .2:
                return
            last = now
            if kind == "coefficients":
                note = Message("Wid Step · Reading {:,} requested amplitudes", size)
            elif kind == "gates" and not size:
                note = Message("Wid Step · Reading gate {:,}", index + 1)
            elif kind == "blocks":
                note = Message("Wid Step · Full interference · Block {:,} of 2^{} · May take exponential time",
                               index + 1, size)
            elif jump_only:
                note = (Message("Wid Step · Gate {:,} of {:,}", index + 1, size) if kind == "gates"
                        else Message("Wid Step · Stage {:,} of {:,}", step + 1, steps))
            elif kind == "gates":
                note = Message("Wid Step · Full interference · Gate {:,} of {:,}", index + 1, size)
            else:
                note = Message("Wid Step · Full interference · Stage {:,} of {:,}", step + 1, steps)
            self._post_wid(stop, "exact_progress", note)

        published = None
        address = None

        def completed(value, result):
            data = self._wid_result(value, result, started)
            if address is not None:
                data["wid_snapshot"] = WidSnapshot.capture(source, value)
            self._post_wid(stop, "result", data)

        def publish(position, early=None):
            nonlocal published
            if stop is not None and stop.is_set():
                raise InterruptedError
            if early is not None:
                raw = hex(position)
                caption = (Message("Copy Wid amplitudes · {:,} states", len(early.amplitudes))
                           if early.top_only else Message("Copy Wid archive · {:,} shots", len(early.shots)))
                if early.overlap is not None:
                    caption = "Copy Wid overlap"
            else:
                width = (source.bit_length() + 7) // 8
                raw = f"0x{position:0{2*width}x}"
                preview = raw if len(raw) <= 20 else raw[:10] + "…" + raw[-8:]
                caption = (Message("Copy jump address · {}", preview) if early_read
                           else Message("Copy jump · {} · No record", preview))
            self._post_wid(stop, "wid_jump", (raw, caption))
            if early is not None:
                completed(position, early)
                published = position

        def read_jump(position):
            nonlocal address
            address = position
            # Reporting the address must never start a second QASM 3 compiler.
            label = summary if _is_qasm3(text) else Message(
                "Jump read · {:,} qubits · {:,} bits", WidOracle.submit(source).qubits, width)
            # A requested-coefficient lookup has no intermediate ranking.
            # Keep it active until the actual result or a terminal address.
            if early_read and bitstrings is None:
                note = "No shots or amplitudes stored yet. The oracle is running in the background."
                self._post_wid(stop, "wid_position", (position, width, label, note))
            else:
                self._post_wid(stop, "status", label)
            publish(position)

        def preview(position, ranking):
            result = self._wid_result(position, ranking, started)
            result["sampling_note"] = "Wid Step · Early amplitudes · Oracle running"
            self._post_wid(stop, "result", result)

        def address_only(position, endpoint):
            note = ("No early amplitudes available. Jump only skipped full interference."
                    if endpoint.unavailable is None else
                    Message("Address only. The oracle produced no shots or amplitudes. {}", endpoint.unavailable))
            self._post_wid(stop, "wid_position", (position, width, summary, note))

        try:
            value, result = LLMQuantumSimulator.wid_step(
                source, on_raw=address_only if jump_only else self._raw_wid,
                on_jump=publish if allow_estimates else None, jump_only=jump_only,
                on_address=read_jump, on_preview=preview if early_read else None,
                saved=self._wid_saved if jump_only else None,
                allow_estimates=allow_estimates, progress=progress)
        except QASMExpansionError as exc:
            if address is None:
                raise
            note = Message("Address only. The oracle produced no shots or amplitudes. {}", str(exc))
            self._post_wid(stop, "wid_position", (address, width, summary, note))
            return
        if value == published:
            return
        if stop is not None and stop.is_set():
            raise InterruptedError
        if result is None:
            return
        completed(value, result)

    @staticmethod
    def _wid_result(value, result, started):
        values = result.amplitudes
        if result.requested:
            note = "Wid Step · Requested amplitudes · q[0] first · No shots"
        elif result.overlap is not None:
            ket, amplitude = result.overlap
            values = {ket: amplitude}
            note = "Wid Step · Overlap only · |0⟩ on measured wires, |+⟩ on the rest · No bitstring ranking"
        elif result.probable_half:
            note = "Wid Step · Approximate · Shots conditioned on the estimated upper half"
        elif result.projected:
            note = "Wid Step · Approximate · Samples ranked by estimated probability"
        else:
            note = ("Wid Step · Top states only" if result.top_only
                    else "Wid Step · Amplitudes and ordered shots")
        return dict(
            n=len(next(iter(values))), gates=0, shots=len(result.shots), top=result.top,
            counts=result.counts, exact_amp_map=values, wid_register=value,
            wid_overlap=result.overlap is not None,
            wid_requested=result.requested,
            triple_moments="wid", neural_amplitudes=False,
            top_only=result.top_only,
            sampling_note=note, wid_projected=result.projected,
            obs=None, llm_amp_map=None, llm_probs=None, exact_amps=None, exact_probs=None,
            tvd=None, fidelity=None, amp_fidelity=None, compare_note=None, warn=None,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def _new_model(self, device):
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        tok = CircuitTokenizer(max_qubits=32)
        cfg = ModelConfig(
            vocab_size=tok.vocab_size,
            angle_id=tok.angle,
            m0_id=tok.m0,
            m1_id=tok.m1,
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            n_angle_freqs=8,
            max_qubits=32,
            n_branches=32,
        )
        model = QuantumLLM(cfg, id_to_token=tok.id_to_token)
        try:
            model = model.to(device)
        except Exception:
            device = "cpu"
            model = model.to("cpu")
        self.sim = LLMQuantumSimulator(model, tok, device)
        self.ck = {
            "bit_order": "big",
            "train_args": {"min_qubits": 2, "max_qubits": 32, "max_gates": 256},
            "progress": {"global_step": 0},
        }

    def _start_load(self, path, device):
        self._stop_amplitudes = None
        def work() -> None:
            try:
                try:
                    model, tok, ck = load_checkpoint(path, device)
                    sim = LLMQuantumSimulator(model, tok, device)
                except Exception:
                    model, tok, ck = load_checkpoint(path, "cpu")
                    sim = LLMQuantumSimulator(model, tok, "cpu")
                self.q.put(("loaded", (sim, ck, count_params(model))))
            except Exception:
                self.q.put(("error", traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()

    def _start_training(self, sim):
        self._stop_amplitudes = None
        def work() -> None:
            try:
                device = sim.device
                model = sim.model
                tok = sim.tok
                supported = probe_gates(verbose=False)
                pool: dict[int, list[str]] = {1: [], 2: [], 3: []}
                for g in supported:
                    if g != "ID":
                        pool[GATE_SPECS[g][0]].append(g)
                gen = GenConfig(min_qubits=2, max_qubits=6, min_gates=1, max_gates=26, structured_fraction=0.65)
                self.q.put(("status", "Building 160 teacher circuits (2-6 qubits) for quick training ..."))
                recs = build_random_corpus(
                    160, np.random.default_rng(42), tok, gen, pool, "big", model.cfg.max_seq_len, "quick"
                )
                model.train()
                basis_ids = {id(p) for p in (*model.u1_basis.parameters(), *model.u2_basis.parameters())}
                basis_params = [p for p in model.parameters() if id(p) in basis_ids]
                other_params = [p for p in model.parameters() if id(p) not in basis_ids]
                opt = torch.optim.AdamW(
                    [
                        {"params": basis_params, "lr": 1e-2, "weight_decay": 0.0},
                        {"params": other_params, "lr": 1.2e-3, "weight_decay": 1e-2},
                    ]
                )
                epochs = 16
                bs = 32
                for ep in range(epochs):
                    rng = np.random.default_rng([100, ep])
                    perm = rng.permutation(len(recs))
                    ep_ce = 0.0
                    nb = 0
                    for s in range(0, len(recs), bs):
                        batch_recs = [recs[int(i)] for i in perm[s : s + bs]]
                        batch = make_batch(batch_recs, tok, 16, "auto", rng, device)
                        state_tuple, obs_pred = model.evolve_state(
                            batch["n_max"],
                            batch["gate_ids"],
                            batch["qubits"],
                            batch["params"],
                            batch["unitaries"],
                            batch["step_mask"],
                            n_vec=batch["n_vec"],
                            return_trajectory=True,
                        )
                        logits = model.readout_logits(
                            state_tuple, batch["tgt"], batch["n_max"], state_idx=batch["state_idx"]
                        )
                        _, op_u1, op_u2 = model.synthesize_gates(batch["op_gids"], batch["op_params"])
                        m2_op = batch["op_is_2q"].unsqueeze(-1).float()
                        m1_op = 1.0 - m2_op
                        cat_op_loss = (
                            ((op_u1 - batch["op_u_tgt"][:, :8]) ** 2 * m1_op).sum()
                            / (m1_op.sum() * 8.0).clamp_min(1.0)
                            + ((op_u2 - batch["op_u_tgt"]) ** 2 * m2_op).sum()
                            / (m2_op.sum() * 32.0).clamp_min(1.0)
                        )
                        op_loss = state_tuple[4] + cat_op_loss
                        logp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
                        ll = logp.gather(-1, batch["tgt"].unsqueeze(-1)).squeeze(-1) * batch["mask"]
                        ce_loss = (batch["w"] * (-ll.sum(1))).sum() / batch["C"]
                        obs_diff = (obs_pred.float() - batch["obs_tgt"]) ** 2 * batch["obs_mask"]
                        obs_loss = obs_diff.sum() / (batch["obs_mask"].sum() * OBS_DIM).clamp_min(1.0)
                        loss = ce_loss + 2.0 * obs_loss + 10.0 * op_loss
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        ep_ce += float(ce_loss.item())
                        nb += 1
                    progress = Message("Quick Train ep {}/{} CE={:.3f}", ep + 1, epochs, ep_ce / max(1, nb))
                    self.q.put(("progress", (ep + 1, epochs, progress)))
                model.eval()
                if self.ck is not None:
                    self.ck["progress"]["global_step"] = self.ck["progress"].get("global_step", 0) + epochs * nb
                self.q.put(("quick_trained", (count_params(model), self.ck["progress"]["global_step"])))
            except Exception:
                self.q.put(("error", traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()

    def _start_execution(self, qasm, sim, ck, shots, temp, seed, top, compare,
                         triple_moments=None, *, neural_amplitudes=False, one_shot=False,
                         wid_top_only=False, wid_estimates=False, wid_jump_only=False, wid_bitstrings=None):
        stop = self._stop_amplitudes = threading.Event()

        def work() -> None:
            sampling = False
            try:
                if triple_moments == "wid":
                    try:
                        self._read_wid(qasm, shots, seed, top, top_only=wid_top_only,
                                       allow_estimates=wid_estimates, jump_only=wid_jump_only,
                                       stop=stop, bitstrings=wid_bitstrings)
                    except InterruptedError:
                        self._post_wid(stop, "exact_stopped", None)
                    except Exception as e:
                        msg = (Message("Wid Step failed. {}", e)
                               if isinstance(e, (ValueError, FloatingPointError)) else traceback.format_exc())
                        self._post_wid(stop, "error", msg)
                    return
                t0 = time.perf_counter()
                self.q.put(("status", "Parsing OpenQASM ..."))
                current_gate = [""]
                last_gate = [0.0]
                evolve_t0 = [time.perf_counter()]

                def _gate(step: int, total: int, name: str, qubits, params) -> None:
                    now = time.perf_counter()
                    if now - last_gate[0] < 0.08 and step < total:
                        return
                    last_gate[0] = now
                    current_gate[0] = format_gate_step(name, qubits, params)

                def _prog(done: int, total: int) -> None:
                    self.q.put(("progress", (int(done), int(total), current_gate[0], evolve_t0[0])))

                def _sample_prog(done: int, total: int) -> None:
                    self.q.put(("sample_progress", (int(done), int(total))))

                evolve_t0[0] = time.perf_counter()
                qc, n = circuit_from_qasm(qasm)
                n_gates = int(
                    getattr(qc, "primitive_count", 0)
                    or count_gate_ops(qc)
                )
                ta = (ck or {}).get("train_args", {})
                warn = None
                if n > ta.get("max_qubits", n) or n_gates > ta.get("max_gates", n_gates):
                    warn = Message("outside trained range ({}q, {}g)", ta.get("max_qubits"), ta.get("max_gates"))
                self.q.put(("progress", (0, max(1, n_gates), "", evolve_t0[0])))

                if triple_moments == "exact":
                    sampling = True
                    last_pass = [0.]
                    res = None

                    def slice_progress(index, cut_bits):
                        if stop.is_set():
                            raise InterruptedError
                        now = time.perf_counter()
                        if now - last_pass[0] >= .2:
                            label = "Triple exact · Current sum · Pass {:,} of 2^{}"
                            self.q.put(("exact_progress" if sampling else "sign_progress",
                                        Message(label, index, cut_bits)))
                            last_pass[0] = now

                    def counts_ready(width, gates, counts):
                        nonlocal sampling, res
                        sampling = False
                        note = "Triple · Exact Born sampling from circuit gates"
                        res = dict(
                            n=width, gates=gates, shots=shots, counts=counts, top=top, warn=None,
                            triple_moments=triple_moments, neural_amplitudes=False, sampling_note=note,
                            obs=None, llm_amp_map=None, llm_probs=None, exact_amps=None, exact_probs=None,
                            tvd=None, fidelity=None, amp_fidelity=None, compare_note=None,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0)
                        if last_pass[0]:
                            self.q.put(("amplitude_preview", res.copy()))

                    callbacks = dict(gate_cb=_gate, progress_cb=_prog, sample_progress_cb=_sample_prog)
                    try:
                        from .triple_exact import exact_amplitudes, exact_counts
                        counts, plan = exact_counts(qc, n, shots, seed, temperature=temp,
                                                    return_plan=True, slice_progress=slice_progress, **callbacks)
                        counts_ready(n, n_gates, counts)
                        res["exact_amp_map"] = exact_amplitudes(plan, list(counts)[:top])
                    except InterruptedError:
                        if sampling:
                            self.q.put(("exact_stopped", None))
                            return
                        res["amplitude_stopped"] = True
                    except FloatingPointError as exc:
                        if sampling:
                            raise
                        res["warn"] = Message("Amplitudes unavailable. {}", str(exc))
                    res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
                    self.q.put(("result", res))
                    return

                # The sampler and optional fitted readout share one evolved state.
                with torch.no_grad():
                    state = _evolve_circuit(
                        sim.model,
                        sim.tok,
                        qc,
                        n,
                        sim.device,
                        progress_cb=_prog,
                        gate_cb=_gate,
                        neural=True,
                    )

                leakage = sum(getattr(local[1].geometry, "leakage_bound", 0.)
                              for _, local in register_states(state))
                if leakage:
                    note = Message("Triple used ideal phase cancellation. Estimated upper bound on "
                                   "off-target probability before neural readout is {:.6g}.", min(1., leakage))
                    warn = joined(" | ", [warn, note]) if warn else note

                # Sample measurement shots from the already-evolved state
                sampling = True
                use_signs = triple_moments == "signs"
                sign_info = []
                counts = _sample_counts_from_state(
                    sim.model,
                    n,
                    shots,
                    temp,
                    seed,
                    sim.device,
                    sample_progress_cb=_sample_prog,
                    state=state,
                    triple_moments=5 if use_signs else triple_moments,
                    triple_sweeps=2 if use_signs else None,
                    sign_info=sign_info,
                )
                sampling = False

                res = dict(n=n, gates=n_gates, shots=shots, counts=counts, top=top, warn=warn,
                           triple_moments=triple_moments)
                if triple_moments is not None:
                    # A probability-only view cannot supply complex phases.
                    registers = [local[1] for _, local in register_states(state)]
                    views = [reg._moments for reg in registers if getattr(reg, "_moments", None) is not None]
                    parity = [reg.parity_info for reg in registers if getattr(reg, "_parity", None) is not None]
                    complete = all(getattr(getattr(reg, "_parity", None), "columns", None) is not None
                                   for reg in registers)
                    notes = ["Triple direct sampling · Parity readout"]
                    separators = [view for reg in registers
                                  for view in (getattr(reg, "_separator", None), getattr(reg, "_echo", None))
                                  if temp == 1. and view is not None]
                    if views or parity:
                        notes = [Message("Triple approximate sampling · Order {} · Fidelity unknown",
                                         5 if use_signs else triple_moments)]
                    if sign_info:
                        res["sign_info"] = sign_info
                        if not (views or parity):
                            notes = []
                        direct = [s for s in sign_info if not s["sweeps"]]
                        if direct:
                            notes.append(Message("Triple sign sampling · Suffix factors {:,} bytes",
                                                 sum(s["factor_bytes"] for s in direct)))
                        sweeps = max(s["sweeps"] for s in sign_info)
                        if sweeps:
                            notes.append(Message("Approximate sign sampling · {} sweeps per shot", sweeps))
                        notes.append(Message("Shots · {:,} projected crossings · {:,} fitted CZ pairs · Fidelity unknown",
                                             sum(s["crossings"] for s in sign_info),
                                             sum(s["pairs"] for s in sign_info)))
                    if use_signs and views:
                        notes.append("Sign sampling unavailable · Using local moments")
                    if separators:
                        if len(separators) == len(registers):
                            notes = ["Triple · Direct Born sampling from learned gates"]
                        signs = sum(view.shared_signs for view in separators)
                        notes.append("Coherent readout · One shared sign" if signs == 1
                                     else Message("Coherent readout · {} shared signs", signs))
                    if parity:
                        width = max(info["largest_support"] for info in parity)
                        error = max(info["relative_operator_error_bound"] for info in parity)
                        coherent = [info for info in parity if "interference_directions" in info]
                        if coherent:
                            rank = max(info["peak_parity_rank"] for info in coherent)
                            notes.append(Message("Coherent parity · Peak parity rank {}", rank))
                        qr = [info for info in parity if "householder_columns" in info]
                        if qr:
                            if len(qr) == len(registers) and temp == 1.:
                                notes = ["Triple · Direct Born sampling from learned gates"
                                         if all(info.get("raw_operators") for info in qr)
                                         else "Triple · Direct Born sampling from fitted gates"]
                            notes.append(Message("Householder QR · {} crossings · Peak columns {}",
                                                 sum(info["householder_crossings"] for info in qr),
                                                 max(info["householder_columns"] for info in qr)))
                        if len(coherent) + len(qr) < len(parity):
                            notes.append("Global parity")
                        if width:
                            notes.append(Message("Widest rotation spans {} wire{}", width, "s" if width != 1 else ""))
                        if not all(info.get("raw_operators") for info in parity):
                            notes.append(Message("Max per-register operator error bound {:.3g}", error))
                    if views:
                        checks = sum(len(view.constraints) for view in views)
                        if checks:
                            notes.append(Message("Local moments with {} global parity check{}", checks,
                                                 "s" if checks != 1 else ""))
                        limited = [view for view in views if view.limited]
                        if limited:
                            kept = sum(len(view.moments) for view in limited)
                            highest = max(view.max_order for view in limited)
                            notes.append(Message("Workspace limited to {:,} groups up to order {}", kept, highest))
                        layered = [view for view in views if view.layer_residual is not None]
                        if layered:
                            width = max(view.max_order for view in layered)
                            residual = max(view.layer_residual for view in layered)
                            notes.append(Message("Layer groups up to {} wires · Max local residual {:.2g}", width, residual))
                        elif any(view.tables is not None for view in views):
                            notes.append("Local conditional probabilities")
                        projected = sum(view.projected for view in views)
                        if projected:
                            notes.append(Message("{} local distributions projected onto the probability simplex", projected))
                    words = list(counts)[:top]
                    res.update(obs=None, llm_amp_map=None, llm_probs=None, exact_amps=None, exact_probs=None,
                               tvd=None, fidelity=None, amp_fidelity=None, compare_note=None,
                               neural_amplitudes=False)
                    # With no remaining interactions Triple already holds the
                    # normalized one-wire spinors, including their phases.
                    use_estimator = neural_amplitudes and any(reg.pair_updates for reg in registers)
                    if use_estimator:
                        self.q.put(("status", "Estimating complex amplitudes with the neural network …"))
                        last_update = None

                        def sign_progress(offset, index, cut_bits, step, steps):
                            nonlocal last_update
                            if stop.is_set():
                                raise InterruptedError
                            if last_update is None:
                                # Retain an independent, phase-free estimate while the
                                # full complex sum is pending. Never use shot frequencies.
                                if views:
                                    try:
                                        res["magnitude_estimates"] = _triple_magnitude_estimates(
                                            sim.model, state, words, sampler_only=True)
                                    except (TensorBudgetExceeded, FloatingPointError, RuntimeError) as exc:
                                        # A failed preview must not suppress the complex sum.
                                        notes.append(Message("Magnitude preview unavailable. {}", str(exc)))
                                    else:
                                        notes.insert(0, "Sampler |ψ| preview at unit temperature · Can be highly inaccurate")
                                self.q.put(("amplitude_preview", dict(
                                    res, sampling_note=joined(" · ", ["Complex sum in progress", *notes]),
                                    elapsed_ms=(time.perf_counter() - t0) * 1000.0)))
                            now = time.perf_counter()
                            if last_update is None or now - last_update >= .2:
                                last_update = now
                                passes = f"2^{cut_bits}" if cut_bits > 20 else f"{1 << cut_bits:,}"
                                self.q.put(("sign_progress", Message(
                                    "Triple · Batch starts at word {:,}/{:,} · Pass {:,}/{} · Sign {:,}/{:,}",
                                    offset + 1, len(words), index + 1, passes, step + 1, steps)))

                        try:
                            amp_map, info = sim.neural_amplitudes_for_bitstrings(
                                qc, words, n, return_info=True, _state=state,
                                _sign_progress=sign_progress, one_shot=one_shot,
                            )
                        except InterruptedError:
                            amp_map = None
                            res["amplitude_stopped"] = True
                            notes.insert(0, "Complex sum stopped")
                        except (AmplitudesUnavailable, TensorBudgetExceeded, FloatingPointError,
                                torch.linalg.LinAlgError) as exc:
                            amp_map = None
                            notes[:0] = ["Neural estimates unavailable", str(exc)]
                        else:
                            if res.pop("magnitude_estimates", None) is not None:
                                notes.pop(0)
                            res["neural_info"] = info
                            details = ["Neural amplitude estimates"]
                            if info.get("projected_crossings"):
                                details.append(Message(
                                    "One-pass projection · {:,} crossings approximated · Accuracy unknown",
                                    info["projected_crossings"]))
                            elif info.get("block_readout"):
                                details.append("Triple summed all signs in wire groups")
                            if info.get("sign_passes", 0) > 1:
                                details.append(Message("Triple streamed {:,} sign passes", info["sign_passes"]))
                            if info.get("projected_crossings"):
                                details.append(Message("{:,} independent signs · Batches processed {:,}",
                                                       info["independent_signs"], info["projection_batches"]))
                            elif "correction_width" in info:
                                details.append(Message(
                                    "Triple learned sign corrections · Peak width {} · Amplitude accuracy unknown",
                                    info["correction_width"]))
                            elif complete:
                                details.append("Amplitudes from the completed Householder basis")
                            elif "fit_error" in info:
                                details.append(Message("Triple parity sum · Max per-register operator error bound {:.3g}",
                                                       info["fit_error"]))
                            elif "amplitude_error_bound" in info:
                                details.append(Message("Triple phase reduction · Estimated absolute amplitude error ≤ {:.3g}",
                                                       info["amplitude_error_bound"]))
                            else:
                                details.append("Triple direct amplitudes from learned gates")
                            if "regroup_error_bound" in info:
                                details.append(Message("Triple regrouping · Additional rounding error ≤ {:.3g}",
                                                       info["regroup_error_bound"]))
                            notes[:0] = details
                    else:
                        self.q.put(("status", "Computing Triple amplitudes for displayed states …"))
                        bits = np.frombuffer("".join(words).encode("ascii"), np.uint8).reshape(-1, n) - 48
                        try:
                            amps = _amplitudes_bits_from_state(
                                sim.model, state, bits, n, sim.device, canonical_phase=False, triple=True,
                            )
                        except (AmplitudesUnavailable, TensorBudgetExceeded) as exc:
                            amp_map = None
                            notes.extend(["Amplitudes unavailable", str(exc),
                                          "Enable neural amplitude estimates to stream the complex sum."])
                        else:
                            amp_map = dict(zip(words, amps.tolist()))
                            fitted = complete or any(getattr(reg, "_amplitudes", None) is not None for reg in registers)
                            notes.append("Absolute amplitudes from fitted gates" if fitted else "Absolute amplitudes")
                    res.update(
                        sampling_note=joined(" · ", notes), neural_amplitudes=use_estimator and amp_map is not None,
                        llm_amp_map=amp_map,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                    self.q.put(("result", res))
                    return

                # Compute per-qubit observables from the already-evolved state
                with torch.no_grad():
                    h_st, psi_st, w_st, renv_st, _ = state
                    b4 = sim.model._branch_bloch_4(psi_st, w_st, right_envs=renv_st)
                    n_obs = sim.model.obs_head(torch.cat([h_st, b4.to(h_st.dtype)], dim=-1)).float()
                    base_obs = torch.cat([b4, torch.zeros_like(b4)], dim=-1)
                    obs = (
                        (base_obs + torch.tanh(sim.model.obs_residual_scale.float()) * n_obs)
                        .clamp(-1.0, 1.0)[0]
                        .cpu()
                        .numpy()
                    )

                # Compute Neural LLM Amplitudes from the already-evolved state (no re-evolution!)
                bit_order = (ck or {}).get("bit_order", "big")
                llm_amp_map: dict[str, complex] = {}
                llm_probs_full: np.ndarray | None = None
                exact_amps_full: np.ndarray | None = None
                exact_probs_full: np.ndarray | None = None
                tvd = None
                fidelity = None
                amp_fidelity = None
                compare_note = None

                if n <= 12:
                    llm_amps = _amplitudes_all_from_state(
                        sim.model, state, n, sim.device, canonical_phase=True
                    )
                    llm_probs_full = (np.abs(llm_amps) ** 2).astype(np.float64)
                    llm_probs_full /= max(float(llm_probs_full.sum()), 1e-12)
                    for idx in range(1 << n):
                        bstr = format(idx, f"0{n}b")
                        llm_amp_map[bstr] = complex(llm_amps[idx])
                else:
                    top_bstrs = list(counts.keys())[: max(top * 2, 32)]
                    if top_bstrs:
                        rows_b = np.zeros((len(top_bstrs), n), dtype=np.int64)
                        for i, bstr in enumerate(top_bstrs):
                            rows_b[i] = (
                                np.frombuffer(bstr.encode("ascii"), dtype=np.uint8) - ord("0")
                            )[:n]
                        # Display amps are renormalized over the shown subset so
                        # large-n magnitudes stay visible (absolute amps are
                        # ~2^-64 at 128 qubits and would all read as 0.0000).
                        amps_sub = _amplitudes_bits_from_state(
                            sim.model,
                            state,
                            rows_b,
                            n,
                            sim.device,
                            canonical_phase=True,
                            normalize_subspace=True,
                        )
                        llm_amp_map = {
                            bstr: complex(a) for bstr, a in zip(top_bstrs, amps_sub.tolist())
                        }

                if compare:
                    if n <= 12:
                        exact_amps_full = teacher_amplitudes(
                            qc, n, None, bit_order=bit_order, canonical_phase=True
                        )
                        exact_probs_full = (np.abs(exact_amps_full) ** 2).astype(np.float64)
                        exact_probs_full /= max(float(exact_probs_full.sum()), 1e-12)
                        assert llm_probs_full is not None
                        tvd = 0.5 * float(np.abs(exact_probs_full - llm_probs_full).sum())
                        fidelity = float(np.sqrt(exact_probs_full * llm_probs_full).sum()) ** 2
                        amp_fidelity = float(abs(np.vdot(exact_amps_full, llm_amps)) ** 2)
                    elif n <= 20:
                        if any(getattr(local[1], "_standard", None) is not None
                               for _, local in register_states(state)):
                            exact_probs_full = _comparison_probs(qc, n, bit_order)
                        else:
                            exact_probs_full = teacher_probs(qc, n, None, bit_order=bit_order)
                    else:
                        compare_note = Message("exact statevector skipped (n={} > 20)", n)

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                res.update({
                    "obs": obs,
                    "llm_amp_map": llm_amp_map,
                    "llm_probs": llm_probs_full,
                    "exact_amps": exact_amps_full,
                    "exact_probs": exact_probs_full,
                    "tvd": tvd,
                    "fidelity": fidelity,
                    "amp_fidelity": amp_fidelity,
                    "compare_note": compare_note,
                    "elapsed_ms": elapsed_ms,
                })
                self.q.put(("result", res))
            except Exception as e:
                if sampling and isinstance(e, ValueError) and triple_moments is not None:
                    self.q.put(("error", Message("Triple sampling failed. {}", e)))
                    return
                self.q.put(
                    (
                        "qasm_error" if isinstance(e, ValueError) else "error",
                        str(e) if isinstance(e, ValueError) else traceback.format_exc(),
                    )
                )
            finally:
                if triple_moments != "wid" and torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass

        threading.Thread(target=work, daemon=True).start()

    def _collect_display_rows(self, res: dict) -> list[dict]:
        """Build ordered list of basis state rows with counts, complex amplitudes, magnitudes, phases, and probs."""
        n = res["n"]
        shots = res["shots"]
        counts = res["counts"]
        llm_amp_map = res["llm_amp_map"]
        llm_probs = res["llm_probs"]
        exact_amps = res["exact_amps"]
        exact_probs = res["exact_probs"]

        # Combine top sampled outcomes and top exact/LLM outcomes if n <= 12
        seen: list[str] = []
        # The oracle already sorted the sampled candidates before packing.
        ranked = res.get("top_only") or res.get("triple_moments") == "wid"
        for b in (res["exact_amp_map"] if ranked else counts):
            seen.append(b)
            if len(seen) >= res["top"]:
                break
        if exact_probs is not None and len(seen) < res["top"]:
            for idx in np.argsort(-exact_probs):
                bstr = format(int(idx), f"0{n}b")
                if bstr not in seen:
                    seen.append(bstr)
                if len(seen) >= res["top"]:
                    break

        rows = []
        for bstr in seen[: res["top"]]:
            cnt = int(counts.get(bstr, 0))
            ps = cnt / max(1, shots)
            lamp = llm_amp_map.get(bstr, 0j) if llm_amp_map is not None else None
            lmag = abs(lamp) if lamp is not None else res.get("magnitude_estimates", {}).get(bstr)
            lphase = (math.atan2(lamp.imag, lamp.real) if lmag else 0.0) if lamp is not None else None
            idx = int(bstr, 2) if n <= 20 and not res.get("wid_overlap") else -1
            lprob = lmag * lmag if lmag is not None else None
            if llm_probs is not None and idx >= 0:
                lprob = float(llm_probs[idx])
            eamp = (complex(exact_amps[idx]) if exact_amps is not None and idx >= 0
                    else res.get("exact_amp_map", {}).get(bstr))
            emag = abs(eamp) if eamp is not None else None
            ephase = (_phase(eamp) if emag else 0.0) if eamp is not None else None
            eprob = float(exact_probs[idx]) if (exact_probs is not None and idx >= 0) else None
            if isinstance(eamp, wide.mpc):
                emag = Decimal(str(emag))
                eprob = Decimal(str(eamp.real**2 + eamp.imag**2))
            elif eamp is not None and eprob is None:
                # On wide circuits a nonzero amplitude can have a square
                # below the float64 range. Preserve it in the table and CSV.
                eprob = Decimal(emag) ** 2 if 0 < emag < 1e-154 else emag * emag
            rows.append(
                {
                    "bits": bstr,
                    "count": None if res.get("top_only") else cnt,
                    "sampled_p": None if res.get("top_only") else ps,
                    "llm_amp": lamp,
                    "llm_mag": lmag,
                    "llm_phase": lphase,
                    "llm_prob": lprob,
                    "exact_amp": eamp,
                    "exact_mag": emag,
                    "exact_phase": ephase,
                    "exact_prob": eprob,
                }
            )
        return rows

    def _write_csv(self, p):
        res = self.last
        rows = res.get("display_rows") or self._collect_display_rows(res)
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if res.get("triple_moments") is not None:
                columns = (["bitstring"] if res.get("top_only") else
                           ["bitstring", "shots_count", "sampled_prob", "sampling"])
                if res.get("wid_overlap"):
                    columns = ["product_ket"]
                source = "exact" if res.get("exact_amp_map") is not None else "llm"
                if res.get(source + "_amp_map") is not None:
                    label = "estimated" if res.get("wid_projected") else source
                    if res.get("wid_overlap"):
                        label = "overlap"
                    columns.extend(label + suffix for suffix in ("_amp_real", "_amp_imag", "_mag", "_phase_rad", "_prob"))
                elif res.get("magnitude_estimates"):
                    columns.extend(["estimated_magnitude", "estimated_probability"])
                w.writerow(columns)
                for r in rows:
                    row = ([r["bits"]] if res.get("top_only") else
                           [r["bits"], r["count"], r["sampled_p"], res["sampling_note"]])
                    amp = r[source + "_amp"]
                    if amp is not None:
                        row.extend([amp.real, amp.imag, r[source + "_mag"], r[source + "_phase"], r[source + "_prob"]])
                    elif res.get("magnitude_estimates"):
                        row.extend([r["llm_mag"], r["llm_prob"]])
                    w.writerow(row)
                return
            w.writerow(
                [
                    "bitstring",
                    "shots_count",
                    "sampled_prob",
                    "llm_amp_real",
                    "llm_amp_imag",
                    "llm_mag",
                    "llm_phase_rad",
                    "llm_prob",
                    "exact_amp_real",
                    "exact_amp_imag",
                    "exact_mag",
                    "exact_prob",
                ]
            )
            for r in rows:
                lamp = r["llm_amp"]
                eamp = r["exact_amp"]
                w.writerow(
                    [
                        r["bits"],
                        r["count"],
                        r["sampled_p"],
                        lamp.real,
                        lamp.imag,
                        r["llm_mag"],
                        r["llm_phase"],
                        r["llm_prob"],
                        eamp.real if eamp is not None else "",
                        eamp.imag if eamp is not None else "",
                        r["exact_mag"] if r["exact_mag"] is not None else "",
                        r["exact_prob"] if r["exact_prob"] is not None else "",
                    ]
                )


class SMQLLMGuiApp(_StudioJobs):
    """Hue-160° themed GUI for SMQLLM circuit execution and amplitude inspection."""

    def __init__(self, root: tk.Tk, checkpoint: str | None = None, qasm_path: str | None = None) -> None:
        self.root = root
        self.ui = UiLanguage()
        self.ui.bind(self.root.title, "SMQLLM Quantum Studio — Neural Gate Evolution & Amplitude Inspector (H160°)")
        self.root.geometry("1380x860")
        self.root.minsize(1024, 680)
        self.root.configure(bg=THEME["bg_root"])

        self.sim: LLMQuantumSimulator | None = None
        self.ck: dict | None = None
        self.q: queue.Queue = queue.Queue()
        self.last: dict | None = None
        self.busy = False

        self.var_ckpt = tk.StringVar(value=checkpoint or "")
        self.var_device = tk.StringVar(value=default_device())
        self.var_shots = tk.StringVar(value="4096")
        self.var_temp = tk.StringVar(value="1.0")
        self.var_seed = tk.StringVar(value="42")
        self.var_top = tk.StringVar(value="16")
        self.var_compare = tk.BooleanVar(value=True)
        self.var_view_mode = tk.StringVar(value="amplitudes")
        self.var_preset = tk.StringVar(value="Bell Pair (2Q)")
        self.var_info = tk.StringVar(value="No model loaded — load a .pt checkpoint or click 'Init Neural Model'.")
        self.var_status = tk.StringVar(value="Ready (Hue 160° Emerald Theme).")
        self.var_metrics = tk.StringVar(value="Amplitudes: — | Fidelity: — | TVD: —")
        self.var_eta = tk.StringVar(value="Gates: 0 / 0 (0.0%)  |  Speed: — gates/s  |  Elapsed: 0.0s  |  ETA: —")
        self._prog_t0 = 0.0
        self._prog_last_t = 0.0
        self._prog_last_done = 0
        self._prog_ewma_rate = 0.0

        self._apply_theme()
        self._build_ui()
        self._bind_labels(self.root)
        for var in (self.var_info, self.var_status, self.var_metrics, self.var_eta):
            self.ui.bind(var.set, var.get())

        if qasm_path:
            self._read_qasm_file(qasm_path)
        else:
            self._on_preset_selected()

        self.root.after(80, self._poll)
        if checkpoint and Path(checkpoint).exists():
            self.load_model()
        else:
            # Automatically initialize a ready-to-use neural model so the GUI can run immediately
            self.init_fresh_model(silent=True)

    # ------------------------------------------------------------------ Styling
    def _apply_theme(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", background=THEME["bg_panel"], foreground=THEME["text"], font=("Sans", 10))
        style.configure("TFrame", background=THEME["bg_panel"])
        style.configure("Root.TFrame", background=THEME["bg_root"])
        style.configure(
            "TLabelframe",
            background=THEME["bg_panel"],
            foreground=THEME["accent_hi"],
            bordercolor=THEME["border"],
            lightcolor=THEME["border"],
            darkcolor=THEME["border"],
        )
        style.configure(
            "TLabelframe.Label",
            background=THEME["bg_panel"],
            foreground=THEME["accent_hi"],
            font=("Sans", 10, "bold"),
        )
        style.configure("TLabel", background=THEME["bg_panel"], foreground=THEME["text"])
        style.configure("Muted.TLabel", background=THEME["bg_panel"], foreground=THEME["text_muted"])
        style.configure(
            "Banner.TLabel",
            background=THEME["bg_root"],
            foreground=THEME["accent_hi"],
            font=("Sans", 12, "bold"),
        )
        style.configure(
            "Metrics.TLabel",
            background=THEME["bg_card"],
            foreground=THEME["accent_soft"],
            font=("Courier", 10, "bold"),
            padding=(8, 4),
        )
        style.configure(
            "Status.TLabel",
            background=THEME["bg_input"],
            foreground=THEME["accent_soft"],
            padding=(8, 4),
        )
        style.configure(
            "TButton",
            background=THEME["bg_card"],
            foreground=THEME["text"],
            bordercolor=THEME["border"],
            focuscolor=THEME["accent"],
            padding=(10, 5),
        )
        style.map(
            "TButton",
            background=[("active", THEME["bg_hover"]), ("disabled", THEME["bg_input"])],
            foreground=[("disabled", THEME["text_muted"])],
        )
        style.configure(
            "Accent.TButton",
            background=THEME["accent_dim"],
            foreground=THEME["text"],
            bordercolor=THEME["accent"],
            font=("Sans", 10, "bold"),
            padding=(12, 5),
        )
        style.map(
            "Accent.TButton",
            background=[("active", THEME["accent"]), ("disabled", THEME["bg_input"])],
            foreground=[("active", THEME["bg_root"]), ("disabled", THEME["text_muted"])],
        )
        style.configure(
            "TEntry",
            fieldbackground=THEME["bg_input"],
            foreground=THEME["text"],
            insertcolor=THEME["accent_hi"],
            bordercolor=THEME["border"],
        )
        style.configure(
            "TCombobox",
            fieldbackground=THEME["bg_input"],
            background=THEME["bg_card"],
            foreground=THEME["text"],
            arrowcolor=THEME["accent_hi"],
            bordercolor=THEME["border"],
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", THEME["bg_input"])],
            selectbackground=[("readonly", THEME["accent_dim"])],
            selectforeground=[("readonly", THEME["text"])],
        )
        style.configure(
            "TCheckbutton",
            background=THEME["bg_panel"],
            foreground=THEME["text"],
            indicatorbackground=THEME["bg_input"],
            indicatorforeground=THEME["accent_hi"],
        )
        style.map("TCheckbutton", background=[("active", THEME["bg_panel"])])
        style.configure(
            "TRadiobutton",
            background=THEME["bg_panel"],
            foreground=THEME["text"],
            indicatorbackground=THEME["bg_input"],
            indicatorforeground=THEME["accent_hi"],
        )
        style.map("TRadiobutton", background=[("active", THEME["bg_panel"])])
        style.configure(
            "Horizontal.TProgressbar",
            troughcolor=THEME["bg_input"],
            background=THEME["accent"],
            bordercolor=THEME["border"],
            lightcolor=THEME["accent_hi"],
            darkcolor=THEME["accent_dim"],
        )
        style.configure(
            "Treeview",
            background=THEME["bg_input"],
            fieldbackground=THEME["bg_input"],
            foreground=THEME["text"],
            rowheight=24,
            bordercolor=THEME["border"],
            font=("Courier", 9),
        )
        style.configure(
            "Treeview.Heading",
            background=THEME["bg_card"],
            foreground=THEME["accent_hi"],
            font=("Sans", 9, "bold"),
            bordercolor=THEME["border"],
        )
        style.map(
            "Treeview",
            background=[("selected", THEME["accent_dim"])],
            foreground=[("selected", THEME["text"])],
        )
        style.configure("TPanedwindow", background=THEME["bg_root"])

    # ------------------------------------------------------------------ Layout
    def _build_ui(self) -> None:
        pad = {"padx": 6, "pady": 4}

        # Top header bar
        header = ttk.Frame(self.root, style="Root.TFrame")
        header.pack(fill="x", padx=10, pady=(8, 2))
        self.language = ttk.Combobox(header, values=LANGUAGES, state="readonly", width=10)
        self.language.current(0)
        self.language.pack(side="right", padx=(6, 0))
        self.language.bind("<<ComboboxSelected>>", self._language_changed)
        ttk.Label(header, text="Language", style="Muted.TLabel").pack(side="right", padx=(12, 0))
        ttk.Label(
            header,
            text="◆ SMQLLM QUANTUM STUDIO  |  O(log G) Neural Gate Evolution & Amplitude Analyzer",
            style="Banner.TLabel",
        ).pack(side="left")
        ttk.Label(header, textvariable=self.var_metrics, style="Metrics.TLabel").pack(side="right")

        # Model & Checkpoint Bar
        model_frame = ttk.LabelFrame(self.root, text="Neural Quantum Model & Checkpoint")
        model_frame.pack(fill="x", padx=10, pady=4)
        ttk.Label(model_frame, text="Checkpoint:").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(model_frame, textvariable=self.var_ckpt).grid(row=0, column=1, sticky="ew", **pad)
        ttk.Button(model_frame, text="Browse...", command=self._browse_ckpt).grid(row=0, column=2, **pad)
        ttk.Label(model_frame, text="Device:").grid(row=0, column=3, **pad)
        ttk.Combobox(
            model_frame,
            textvariable=self.var_device,
            values=("cpu", "cuda"),
            width=6,
            state="readonly",
        ).grid(row=0, column=4, **pad)
        self.btn_load = ttk.Button(model_frame, text="Load .pt", command=self.load_model)
        self.btn_load.grid(row=0, column=5, **pad)
        self.btn_init = ttk.Button(
            model_frame, text="Init Neural Model", command=lambda: self.init_fresh_model(silent=False)
        )
        self.btn_init.grid(row=0, column=6, **pad)
        self.btn_qtrain = ttk.Button(
            model_frame, text="Quick Train (16 ep)", command=self.quick_train
        )
        self.btn_qtrain.grid(row=0, column=7, **pad)
        ttk.Label(model_frame, textvariable=self.var_info, style="Muted.TLabel").grid(
            row=1, column=0, columnspan=8, sticky="w", **pad
        )
        model_frame.columnconfigure(1, weight=1)

        # Execution & Amplitude Controls Bar
        ctrl = ttk.LabelFrame(self.root, text="Simulation & Amplitude Readout Controls")
        ctrl.pack(fill="x", padx=10, pady=4)
        col = 0
        self.shot_fields = []
        for label, var, width in (
            ("Shots", self.var_shots, 7),
            ("Temperature", self.var_temp, 5),
            ("Seed", self.var_seed, 5),
            ("Top States", self.var_top, 4),
        ):
            ttk.Label(ctrl, text=label + ":").grid(row=0, column=col, **pad)
            entry = ttk.Entry(ctrl, textvariable=var, width=width)
            entry.grid(row=0, column=col + 1, **pad)
            if var is self.var_temp:
                self.temp_entry = entry
                self._wid_temp = None
            if var is self.var_shots or var is self.var_seed:
                self.shot_fields.append(entry)
            col += 2
        sampling = ttk.Frame(ctrl)
        sampling.grid(row=0, column=col, **pad)
        ttk.Label(sampling, text="Sampling").pack(side="left", padx=(0, 6))
        self.sampling = ttk.Combobox(sampling, values=list(SAMPLING_MODES), width=24, state="readonly")
        self.sampling.current(0)
        self.sampling.pack(side="left")
        self.sampling.bind("<<ComboboxSelected>>", self._sampling_changed)
        options = ttk.Frame(ctrl)
        options.grid(row=1, column=0, columnspan=col + 4, sticky="ew", padx=6)
        self.wid_options = ttk.Frame(ctrl)
        self.wid_options.grid(row=2, column=0, columnspan=col + 4, sticky="w", padx=6)
        self.wid_copy = ttk.Button(self.wid_options, text="Copy register", command=self._copy_wid)
        self.wid_copy.grid(row=0, column=0)
        self.var_wid_top = tk.BooleanVar(value=True)
        self.wid_top = ttk.Checkbutton(self.wid_options, text="Top states only",
                                       variable=self.var_wid_top, command=self._sampling_changed)
        self.wid_top.grid(row=0, column=1, padx=8)
        self.var_wid_estimates = tk.BooleanVar(value=False)
        self.wid_estimates = ttk.Checkbutton(self.wid_options, text="Allow estimates",
                                             variable=self.var_wid_estimates)
        self.wid_estimates.grid(row=0, column=2, padx=8)
        self.var_wid_jump_only = tk.BooleanVar(value=False)
        self.wid_jump_only = ttk.Checkbutton(self.wid_options, text="Jump only",
                                             variable=self.var_wid_jump_only, command=self._sampling_changed)
        self.wid_jump_only.grid(row=0, column=3, padx=8)
        self.var_wid_bits = tk.StringVar()
        ttk.Label(self.wid_options, text="Amplitudes · q[0] first").grid(row=0, column=4, padx=4)
        self.wid_bits = ttk.Entry(self.wid_options, textvariable=self.var_wid_bits, width=25)
        self.wid_bits.grid(row=0, column=5, sticky="ew")
        self.var_wid_bits.trace_add("write", lambda *_: self._sampling_changed())
        self.wid_early = ttk.Button(self.wid_options, command=self._copy_wid_jump)
        self.wid_early.grid(row=1, column=0, columnspan=3, sticky="ew")
        self.wid_early.grid_remove()
        self.wid_options.grid_remove()
        self.compare = ttk.Checkbutton(options, text="Compare with exact simulator", variable=self.var_compare)
        self.compare.pack(side="left")
        self.var_neural_amps = tk.BooleanVar(value=False)
        self.neural_amps = ttk.Checkbutton(
            options, text="Neural amplitude estimates", variable=self.var_neural_amps,
            state="disabled", command=self._sampling_changed
        )
        self.neural_amps.pack(side="left", padx=12)
        self.var_one_shot = tk.BooleanVar(value=True)
        self.one_shot = ttk.Checkbutton(options, text="One-pass projection",
                                        variable=self.var_one_shot, state="disabled")
        self.one_shot.pack(side="left", padx=(0, 12))
        ttk.Label(options, text=SAMPLING_TIP, style="Muted.TLabel", wraplength=510).pack(side="left")
        self.btn_parse = ttk.Button(ctrl, text="Validate QASM", command=self.validate_qasm)
        self.btn_parse.grid(row=0, column=col + 1, **pad)
        self.btn_run = ttk.Button(
            ctrl, text="▶ Evolve & Compute Amplitudes", style="Accent.TButton", command=self.run
        )
        self.btn_run.grid(row=0, column=col + 2, **pad)
        self.btn_csv = ttk.Button(
            ctrl, text="Export CSV...", command=self.save_csv, state="disabled"
        )
        self.btn_csv.grid(row=0, column=col + 3, **pad)
        ctrl.columnconfigure(col, weight=1)

        # Dedicated Gate Evolution Progress Bar + Live Throughput & ETA Row
        prog_row = ttk.Frame(ctrl)
        prog_row.grid(row=2, column=0, columnspan=col + 4, sticky="ew", padx=6, pady=(2, 6))
        self.progress = ttk.Progressbar(
            prog_row, style="Horizontal.TProgressbar", mode="determinate", length=340
        )
        self.progress.pack(side="left", fill="x", expand=True, padx=(0, 10))
        ttk.Label(
            prog_row,
            textvariable=self.var_eta,
            style="Metrics.TLabel",
            anchor="e",
        ).pack(side="right")

        # Main Horizontal Split: Left = OpenQASM Editor, Right = Amplitudes Table + Canvas
        panes = ttk.PanedWindow(self.root, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=10, pady=4)

        left = ttk.LabelFrame(panes, text="OpenQASM Circuit")
        bar = ttk.Frame(left)
        bar.pack(fill="x", padx=2, pady=2)
        ttk.Label(bar, text="Preset:").pack(side="left", padx=(4, 2))
        self.preset_cb = ttk.Combobox(
            bar,
            textvariable=self.var_preset,
            values=list(PRESET_QASMS.keys()),
            width=26,
            state="readonly",
        )
        self.preset_cb.pack(side="left", padx=4)
        self.preset_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_preset_selected())
        ttk.Button(bar, text="Open .qasm...", command=self._open_qasm).pack(side="left", padx=3)
        ttk.Button(bar, text="Save .qasm...", command=self._save_qasm).pack(side="left", padx=3)
        ttk.Button(bar, text="Clear", command=lambda: self.text.delete("1.0", "end")).pack(
            side="left", padx=3
        )

        self.text = scrolledtext.ScrolledText(
            left,
            wrap="none",
            font=("Courier", 11),
            undo=True,
            bg=THEME["bg_input"],
            fg=THEME["text"],
            insertbackground=THEME["accent_hi"],
            selectbackground=THEME["accent_dim"],
            selectforeground=THEME["text"],
            relief="flat",
            borderwidth=1,
            highlightthickness=1,
            highlightbackground=THEME["border"],
            highlightcolor=THEME["accent"],
        )
        self.text.pack(fill="both", expand=True, padx=6, pady=6)
        panes.add(left, weight=2)

        right = ttk.PanedWindow(panes, orient="vertical")
        panes.add(right, weight=5)

        # Amplitude & Probability Table
        tree_frame = ttk.LabelFrame(right, text="Quantum State Amplitudes (ψ = |ψ| e^{iφ}) & Probabilities")
        cols = (
            "bits",
            "count",
            "sampled_p",
            "llm_amp",
            "llm_mag",
            "llm_phase",
            "llm_prob",
            "exact_amp",
            "exact_mag",
            "exact_prob",
            "exact_phase",
        )
        self.tree = ttk.Treeview(tree_frame, columns=cols, show="headings", height=10)
        self.headings = (
            ("bits", "Basis |x⟩", 95),
            ("count", "Shots", 62),
            ("sampled_p", "Sampled P", 78),
            ("llm_amp", "LLM Amp ψ (Re + Im i)", 168),
            ("llm_mag", "LLM |ψ|", 74),
            ("llm_phase", "LLM Phase φ", 115),
            ("llm_prob", "LLM |ψ|²", 78),
            ("exact_amp", "Exact Amp ψ (Re + Im i)", 168),
            ("exact_mag", "Exact |ψ|", 74),
            ("exact_prob", "Exact |ψ|²", 78),
            ("exact_phase", "Exact phase", 115),
        )
        self._update_headings()
        for c, _, w in self.headings:
            self.tree.column(c, width=w, anchor="center")

        sb_y = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        sb_x = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=sb_y.set, xscrollcommand=sb_x.set)
        self.tree.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=(6, 0))
        sb_y.grid(row=0, column=1, sticky="ns", pady=(6, 0))
        sb_x.grid(row=1, column=0, sticky="ew", padx=(6, 0), pady=(0, 6))
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)
        right.add(tree_frame, weight=2)

        # Visual Amplitude & Phase Chart Frame
        chart_frame = ttk.LabelFrame(right, text="Quantum State Visualization")
        view_bar = ttk.Frame(chart_frame)
        view_bar.pack(fill="x", padx=6, pady=(4, 0))
        ttk.Label(view_bar, text="View Mode:", style="Muted.TLabel").pack(side="left", padx=(2, 8))
        self.view_buttons = {}
        for label, val in (
            ("Amplitudes |ψ| & Phase φ (H160° Wheel)", "amplitudes"),
            ("Born Probabilities |ψ|² & Shots", "probabilities"),
            ("Latent Qubit Observables ⟨X⟩, ⟨Y⟩, ⟨Z⟩, ⟨ZZ⟩", "observables"),
        ):
            self.view_buttons[val] = ttk.Radiobutton(
                view_bar,
                text=label,
                value=val,
                variable=self.var_view_mode,
                command=self._draw_chart,
            )
            self.view_buttons[val].pack(side="left", padx=8)

        self.canvas = tk.Canvas(
            chart_frame,
            background=THEME["bg_input"],
            highlightthickness=1,
            highlightbackground=THEME["border"],
        )
        self.canvas.pack(fill="both", expand=True, padx=6, pady=6)
        self.canvas.bind("<Configure>", lambda _e: self._draw_chart())
        right.add(chart_frame, weight=3)

        # Bottom Status Bar
        ttk.Label(self.root, textvariable=self.var_status, style="Status.TLabel", anchor="w").pack(
            fill="x", side="bottom"
        )

    def _bind_labels(self, parent):
        for widget in parent.winfo_children():
            if isinstance(widget, (ttk.LabelFrame, ttk.Button, ttk.Label, ttk.Radiobutton, ttk.Checkbutton)):
                text = str(widget.cget("text"))
                if text in ZH_CN and not ("textvariable" in widget.keys() and widget.cget("textvariable")):
                    self.ui.bind(lambda value, w=widget: w.configure(text=value), text)
            self._bind_labels(widget)

    def _language_changed(self, _event=None):
        self.ui.select(self.language.current())
        for combo, keys in ((self.preset_cb, PRESET_QASMS), (self.sampling, SAMPLING_MODES)):
            index = combo.current()
            combo.configure(values=[self.ui(key) for key in keys])
            if index >= 0:
                combo.current(index)
        self._sampling_changed()
        self._update_headings()
        self._draw_chart()

    def _update_headings(self):
        neural = self.last and self.last.get("neural_amplitudes")
        for column, title, _ in self.headings:
            if column == "llm_amp" and neural:
                title = "Neural ψ (estimate)"
            if self.last and self.last.get("magnitude_estimates"):
                title = {"llm_mag": "Est. |ψ|", "llm_prob": "Est. P"}.get(column, title)
            if self.last and self.last.get("wid_projected"):
                title = self._projected_titles.get(column, title)
            if self.last and self.last.get("wid_overlap"):
                title = self._overlap_titles.get(column, title)
            self.tree.heading(column, text=self.ui(title))

    # ------------------------------------------------------------------ Actions
    def _on_preset_selected(self) -> None:
        index = self.preset_cb.current()
        if index < 0:
            return
        name = tuple(PRESET_QASMS)[index]
        qasm = PRESET_QASMS.get(name)
        if qasm:
            self.text.delete("1.0", "end")
            self.text.insert("1.0", qasm)
            self.ui.bind(self.var_status.set, Message("Loaded preset '{}'.", Message(name)))

    def _browse_ckpt(self) -> None:
        p = filedialog.askopenfilename(
            title=self.ui("Select SMQLLM Checkpoint"),
            filetypes=[(self.ui("PyTorch checkpoint"), "*.pt"), (self.ui("All files"), "*.*")],
        )
        if p:
            self.var_ckpt.set(p)
            self.load_model()

    def _open_qasm(self) -> None:
        p = filedialog.askopenfilename(
            title=self.ui("Open OpenQASM File"),
            filetypes=[("OpenQASM", "*.qasm *.qasm3"), (self.ui("All files"), "*.*")],
        )
        if p:
            self._read_qasm_file(p)

    def _save_qasm(self) -> None:
        p = filedialog.asksaveasfilename(
            title=self.ui("Save OpenQASM File"),
            defaultextension=".qasm",
            filetypes=[("OpenQASM", "*.qasm *.qasm3"), (self.ui("All files"), "*.*")],
        )
        if p:
            Path(p).write_text(self.text.get("1.0", "end"), encoding="utf-8")
            self.ui.bind(self.var_status.set, Message("Saved QASM to {}", p))

    def _read_qasm_file(self, path: str) -> None:
        try:
            content = Path(path).read_text(encoding="utf-8")
        except OSError as e:
            messagebox.showerror(self.ui("Cannot read file"), str(e))
            return
        self.text.delete("1.0", "end")
        self.text.insert("1.0", content)
        self.ui.bind(self.var_status.set, Message("Loaded {}", path))

    def validate_qasm(self) -> None:
        qasm = self.text.get("1.0", "end")
        try:
            qc, n = circuit_from_qasm(qasm)
            n_gates = int(
                getattr(qc, "primitive_count", 0)
                or sum(1 for i in qc.instructions if is_gate_instruction(i))
            )
            defs = getattr(qc, "gate_definitions", {})
            msg = Message("Valid OpenQASM {}: {} qubit(s), {} custom macro(s), {:,} primitive gate(s).",
                          qc.qasm_version, n, len(defs), n_gates)
            self.ui.bind(self.var_status.set, msg)
        except Exception as e:
            messagebox.showerror(self.ui("QASM Validation Error"), str(e))

    def _copy_wid_jump(self):
        if self._wid_early is not None:
            self.root.clipboard_clear()
            self.root.clipboard_append(self._wid_early)

    def _copy_wid(self):
        if self._wid_value is not None:
            self.root.clipboard_clear()
            self.root.clipboard_append(self._wid_hex())
            self.ui.bind(self.var_status.set, "Copied Wid register as hexadecimal")

    def _sampling_changed(self, _event=None):
        mode = tuple(SAMPLING_MODES.values())[self.sampling.current()]
        triple = mode is not None
        wid = mode == "wid"
        selected = wid and bool(self.var_wid_bits.get().strip())
        self.compare.configure(state="disabled" if self.busy or triple else "normal")
        amps = triple and mode != "exact" and not wid and not self.busy
        if wid:
            self.wid_options.grid()
            self.wid_copy.configure(state="disabled" if self.busy or self._wid_value is None else "normal")
            self.wid_top.configure(state="disabled" if self.busy or selected else "normal")
            self.wid_bits.configure(state="disabled" if self.busy else "normal")
            self.wid_jump_only.configure(state="disabled" if self.busy else "normal")
            self.wid_estimates.configure(state="disabled" if self.busy or selected else "normal")
        else:
            self.wid_options.grid_remove()
        for entry in self.shot_fields:
            entry.configure(state="disabled" if self.busy or selected else "normal")
        if wid and self._wid_temp is None:
            self._wid_temp = self.var_temp.get()
            self.var_temp.set("1.0")
            self.temp_entry.configure(state="readonly")
        elif not wid and self._wid_temp is not None:
            self.temp_entry.configure(state="normal")
            self.var_temp.set(self._wid_temp)
            self._wid_temp = None
        self.neural_amps.configure(state="normal" if amps else "disabled")
        enabled = amps and self.var_neural_amps.get()
        self.one_shot.configure(state="normal" if enabled else "disabled")
        caption = "▶ Sample & Show Amplitudes" if triple else "▶ Evolve & Compute Amplitudes"
        if mode == "wid":
            caption = "▶ Run Wid Step"
        if self.busy == "summing":
            caption = "Stop amplitude sum"
        self.btn_run.configure(text=self.ui(caption))

    def _set_busy(self, busy: bool, msg: str | None = None) -> None:
        self.busy = busy
        self.sampling.configure(state="disabled" if busy else "readonly")
        self._sampling_changed()
        for b in (self.btn_load, self.btn_init, self.btn_qtrain, self.btn_parse):
            b.configure(state="disabled" if busy else "normal")
        mode = tuple(SAMPLING_MODES.values())[self.sampling.current()]
        needs_model = mode != "wid" and self.sim is None
        self.btn_run.configure(state="disabled" if busy or needs_model else "normal")
        if not busy:
            self.progress.stop()
            self.progress.configure(mode="determinate", value=0)
        if msg:
            self.ui.bind(self.var_status.set, msg)

    def init_fresh_model(self, silent: bool = False) -> None:
        """Initialize an in-memory QuantumLLM so users can inspect amplitudes immediately."""
        device = self.var_device.get()
        self._new_model(device)
        device = self.sim.device
        self.var_device.set(device)
        model = self.sim.model
        cfg = model.cfg
        nparams = count_params(model)
        self.ui.bind(self.var_info.set, Message(
            "Active Neural Model: {:,} params (d={}, branches={}) | O(log G) Parallel Scan | device: {}",
            nparams, cfg.d_model, cfg.n_branches, device,
        ))
        self.btn_run.configure(state="normal")
        if not silent:
            self.ui.bind(self.var_status.set, "Initialized fresh neural model. Click 'Quick Train' or 'Evolve & Compute Amplitudes'.")

    def load_model(self) -> None:
        path = self.var_ckpt.get().strip()
        if not path or not Path(path).exists():
            messagebox.showerror(self.ui("Checkpoint"), self.ui("Select an existing checkpoint (.pt) file first."))
            return
        device = self.var_device.get()
        if device == "cuda" and not torch.cuda.is_available():
            messagebox.showerror(self.ui("Device"), self.ui("CUDA is not available; switching to CPU."))
            device = "cpu"
            self.var_device.set("cpu")
        self._set_busy(True, Message("Loading checkpoint {} ...", path))

        self._start_load(path, device)

    def quick_train(self) -> None:
        """Train the current in-memory model on 2-6 qubit structured & random circuits in the background."""
        if self.sim is None:
            self.init_fresh_model(silent=True)
        sim = self.sim
        assert sim is not None
        self._set_busy(True, "Quick-training neural gate evolution on teacher circuits ...")

        self._start_training(sim)

    # ------------------------------------------------------------------ Execution
    def run(self) -> None:
        if self.busy == "summing":
            self._stop_amplitudes.set()
            self.btn_run.configure(state="disabled")
            self.ui.bind(self.var_eta.set, "Stopping complex sum…")
            return
        order = tuple(SAMPLING_MODES.values())[self.sampling.current()]
        wid = order == "wid"
        if wid:
            self._wid_early = None
            self.wid_early.grid_remove()
        qasm = self.text.get("1.0", "end-1c" if wid else "end")
        words = self.var_wid_bits.get().strip() if wid else ""
        if wid and (words or qasm.lstrip().startswith(("0x", "0X"))):
            self.ui.bind(self.var_eta.set, "")
            self._set_busy(True, "Reading Wid register…")
            self._start_execution(qasm, None, None, None, None, None, None, False, triple_moments=order,
                                  wid_jump_only=self.var_wid_jump_only.get(), wid_bitstrings=words or None)
            return
        if self.sim is None and not wid:
            self.init_fresh_model(silent=True)
        try:
            top_only = wid and self.var_wid_top.get()
            shots = int(self.var_shots.get())
            temp = float(self.var_temp.get())
            seed = int(self.var_seed.get())
            top = max(1, int(self.var_top.get()))
            if shots < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                self.ui("Invalid Parameters"),
                self.ui("Shots, Temperature, Seed, and Top States must be valid numbers."),
            )
            return

        compare = self.var_compare.get() and order is None
        sim, ck = self.sim, self.ck
        assert wid or sim is not None
        self._prog_t0 = time.perf_counter()
        self._prog_last_t = self._prog_t0
        self._prog_last_done = 0
        self._prog_ewma_rate = 0.0
        self.ui.bind(self.var_eta.set, "" if order == "wid" else "Parsing QASM & preparing gate stream ...  |  ETA: calculating...")
        self._set_busy(True, "Reading Wid register…" if order == "wid"
                       else "Preparing circuit…" if order == "exact"
                       else "Evolving quantum circuit via O(log G) neural scan ...")

        self._start_execution(qasm, sim, ck, shots, temp, seed, top, compare, triple_moments=order,
                              neural_amplitudes=not wid and self.var_neural_amps.get(),
                              one_shot=not wid and self.var_one_shot.get(), wid_top_only=top_only,
                              wid_estimates=wid and self.var_wid_estimates.get(),
                              wid_jump_only=wid and self.var_wid_jump_only.get())

    # ------------------------------------------------------------------ Polling & Display
    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self._next_message()
                if kind == "loaded":
                    sim, ck, nparams = payload
                    self.sim, self.ck = sim, ck
                    ta = ck.get("train_args", {})
                    self.ui.bind(self.var_info.set, Message(
                        "Loaded Checkpoint: {:,} params | trained on {}–{}q, up to {} gates | steps: {} | device: {}",
                        nparams, ta.get("min_qubits", "?"), ta.get("max_qubits", "?"),
                        ta.get("max_gates", "?"), ck.get("progress", {}).get("global_step", "?"), sim.device,
                    ))
                    self._set_busy(False, "Checkpoint loaded. Ready to evolve QASM and inspect amplitudes.")
                elif kind == "quick_trained":
                    nparams, steps = payload
                    self.ui.bind(self.var_info.set, Message(
                        "Quick-Trained Neural Model: {:,} params | steps: {} | device: {}", nparams, steps, self.sim.device,
                    ))
                    self._set_busy(False, "Quick training complete! Click '▶ Evolve & Compute Amplitudes' to test.")
                    self.run()
                elif kind == "status":
                    self.ui.bind(self.var_status.set, payload)
                elif kind == "progress":
                    if len(payload) == 4:
                        done, total, gate, t_start = payload
                    elif len(payload) == 3:
                        done, total, gate = payload
                        t_start = self._prog_t0 or time.perf_counter()
                    else:
                        done, total = payload
                        gate, t_start = "", (self._prog_t0 or time.perf_counter())
                    total = max(1, int(total))
                    done = min(max(0, int(done)), total)
                    now = time.perf_counter()
                    elapsed = max(1e-4, now - float(t_start))
                    dt = now - self._prog_last_t
                    dd = done - self._prog_last_done
                    if dt >= 0.05 and dd > 0:
                        inst_rate = dd / dt
                        self._prog_ewma_rate = (
                            inst_rate
                            if self._prog_ewma_rate <= 0.0
                            else 0.3 * inst_rate + 0.7 * self._prog_ewma_rate
                        )
                        self._prog_last_t = now
                        self._prog_last_done = done
                    avg_rate = done / elapsed if done > 0 else 0.0
                    eff_rate = (
                        0.5 * self._prog_ewma_rate + 0.5 * avg_rate
                        if self._prog_ewma_rate > 0.0
                        else avg_rate
                    )
                    rem = max(0, total - done)
                    eta_sec = (rem / eff_rate) if eff_rate > 1e-6 else float("inf")
                    pct = 100.0 * done / total
                    self.progress.configure(mode="determinate", maximum=total, value=done)
                    rate_str = f"{eff_rate:,.0f}" if eff_rate >= 1.0 else "—"
                    eta_str = "0.0s" if rem == 0 else format_duration(eta_sec)
                    eta_banner = Message(
                        "Gates: {:,} / {:,} ({:5.1f}%)  |  {} gates/s  |  Elapsed: {}  |  ETA: {}",
                        done, total, pct, rate_str, format_duration(elapsed), eta_str,
                    )
                    self.ui.bind(self.var_eta.set, eta_banner)
                    status_txt = joined("  |  ", [eta_banner, gate]) if gate else eta_banner
                    self.ui.bind(self.var_status.set, status_txt)
                elif kind == "sample_progress":
                    done, total = payload
                    total = max(1, int(total))
                    done = min(int(done), total)
                    self.progress.configure(mode="determinate", maximum=total, value=done)
                    self.ui.bind(self.var_status.set, Message("Sampling readout: {:,}/{:,} ({:.0f}%)", done, total, 100.0 * done / total))
                elif kind == "exact_progress":
                    if not self._stop_amplitudes.is_set():
                        self.busy = "summing"
                        self._sampling_changed()
                        self.btn_run.configure(state="normal", text=self.ui("Stop sampling"))
                        self.ui.bind(self.var_eta.set, payload)
                elif kind == "exact_stopped":
                    self._set_busy(False, "Sampling stopped")
                    self.ui.bind(self.var_eta.set, "")
                elif kind == "amplitude_preview":
                    self.busy = "summing"
                    self._sampling_changed()
                    self.btn_run.configure(state="normal")
                    self.progress.configure(mode="indeterminate")
                    self.progress.start()
                    self._show_result(payload)
                elif kind == "sign_progress":
                    if not self._stop_amplitudes.is_set():
                        self.ui.bind(self.var_eta.set, payload)
                elif kind == "wid_jump":
                    self._wid_early, caption = payload
                    self.ui.bind(lambda text: self.wid_early.configure(text=text), caption)
                    self.wid_early.grid()
                elif kind == "wid_position":
                    self._wid_value, self._wid_width, summary, note = payload
                    self.last = None
                    self.tree.delete(*self.tree.get_children())
                    self.btn_csv.configure(state="disabled")
                    self._draw_chart()
                    self.ui.bind(self.var_metrics.set, summary)
                    self.ui.bind(self.var_eta.set, "")
                    self._set_busy(False, note)
                elif kind == "result":
                    if "wid_register" in payload:
                        self._wid_value = payload["wid_register"]
                        self._wid_width = (self._wid_value.bit_length() + 7) & ~7
                    self._set_busy(False)
                    if payload.get("triple_moments") == "wid":
                        self.ui.bind(self.var_eta.set, "")
                        self._show_result(payload)
                        continue
                    n_g = payload.get("gates", 0)
                    el_s = payload.get("elapsed_ms", 0.0) / 1000.0
                    rate_s = f"{n_g / max(el_s, 1e-6):,.0f}" if n_g > 0 else "—"
                    self.ui.bind(self.var_eta.set, Message(
                        "Gates: {:,} / {:,} (100.0%)  |  {} gates/s  |  Total: {}  |  ETA: 0.0s (Complete)",
                        n_g, n_g, rate_s, format_duration(el_s),
                    ))
                    if payload.get("amplitude_stopped"):
                        self.ui.bind(self.var_eta.set, "Complex sum stopped")
                    self._show_result(payload)
                elif kind == "qasm_error":
                    self._set_busy(False, "QASM error")
                    messagebox.showerror(self.ui("QASM Error"), payload)
                elif kind == "error":
                    self._set_busy(False, "Error")
                    messagebox.showerror(self.ui("Execution Error"), self.ui(payload)[-1500:])
        except queue.Empty:
            pass
        self.root.after(80, self._poll)

    def _show_result(self, res: dict) -> None:
        self.last = res
        rows = self._collect_display_rows(res)
        res["display_rows"] = rows
        has_exact_amp = res["exact_amps"] is not None
        has_exact_prob = res["exact_probs"] is not None
        exact_only = res.get("exact_amp_map") is not None
        magnitudes = bool(res.get("magnitude_estimates"))
        shots_only = res["llm_amp_map"] is None and not magnitudes and not exact_only
        self._update_headings()
        self.view_buttons["amplitudes"].configure(state="disabled" if shots_only else "normal")
        self.view_buttons["observables"].configure(state="disabled" if res["obs"] is None else "normal")
        if res["obs"] is None and self.var_view_mode.get() == "observables":
            self.var_view_mode.set("probabilities")

        if shots_only:
            self.var_view_mode.set("probabilities")
            self.tree["displaycolumns"] = ("bits", "count", "sampled_p")
        elif exact_only:
            fields = ("bits",) if res.get("top_only") else ("bits", "count", "sampled_p")
            self.tree["displaycolumns"] = fields + ("exact_amp", "exact_mag", "exact_phase", "exact_prob")
        elif magnitudes:
            self.tree["displaycolumns"] = ("bits", "count", "sampled_p", "llm_mag", "llm_prob")
        elif has_exact_amp:
            self.tree["displaycolumns"] = (
                "bits",
                "count",
                "sampled_p",
                "llm_amp",
                "llm_mag",
                "llm_phase",
                "llm_prob",
                "exact_amp",
                "exact_mag",
                "exact_prob",
            )
        elif has_exact_prob:
            self.tree["displaycolumns"] = (
                "bits",
                "count",
                "sampled_p",
                "llm_amp",
                "llm_mag",
                "llm_phase",
                "llm_prob",
                "exact_prob",
            )
        else:
            self.tree["displaycolumns"] = (
                "bits",
                "count",
                "sampled_p",
                "llm_amp",
                "llm_mag",
                "llm_phase",
                "llm_prob",
            )

        self.tree.delete(*self.tree.get_children())
        for r in rows:
            if shots_only:
                self.tree.insert("", "end", values=(f"|{r['bits']}⟩", r["count"], format_flex(r["sampled_p"])))
                continue
            self.tree.insert(
                "",
                "end",
                values=(
                    f"|{r['bits']}⟩",
                    r["count"],
                    format_flex(r["sampled_p"]) if r["sampled_p"] is not None else "—",
                    format_complex(r["llm_amp"]) if r["llm_amp"] is not None else "—",
                    format_flex(r["llm_mag"]) if r["llm_mag"] is not None else "—",
                    format_phase_pi(r["llm_amp"]) if r["llm_amp"] is not None else "—",
                    format_flex(r["llm_prob"]) if r["llm_prob"] is not None else "—",
                    format_complex(r["exact_amp"]) if r["exact_amp"] is not None else "—",
                    format_flex(r["exact_mag"]) if r["exact_mag"] is not None else "—",
                    format_flex(r["exact_prob"]) if r["exact_prob"] is not None else "—",
                    format_phase_pi(r["exact_amp"]) if r["exact_amp"] is not None else "—",
                ),
            )

        if res.get("wid_requested"):
            metrics = Message("{:,} qubits · {:,} requested amplitudes · {:.1f} ms", res["n"], len(rows), res["elapsed_ms"])
        elif res.get("wid_overlap"):
            metrics = Message("{:,} qubits · One overlap · {:.1f} ms", res["n"], res["elapsed_ms"])
        elif res.get("top_only"):
            metrics = Message("{:,} qubits · {:,} ranked states · {:.1f} ms", res["n"], len(rows), res["elapsed_ms"])
        elif res.get("triple_moments") == "wid":
            metrics = Message("{:,} qubits · {:,} stored shots · {:.1f} ms", res["n"], res["shots"], res["elapsed_ms"])
        elif res["tvd"] is not None:
            metrics = Message(
                "Classical Fidelity: {:.4f}  |  State Overlap |⟨ψ_exact|ψ_LLM⟩|²: {:.4f}  |  TVD: {:.4f}  |  {:.1f} ms",
                res["fidelity"], res["amp_fidelity"], res["tvd"], res["elapsed_ms"],
            )
        else:
            metrics = Message("{} Qubits  |  {:,} Gates  |  {:.1f} ms", res["n"], res["gates"], res["elapsed_ms"])
        self.ui.bind(self.var_metrics.set, metrics)

        parts = [Message("Executed {} qubits, {:,} gates in {:.1f} ms ({} distinct sampled states)",
                         res["n"], res["gates"], res["elapsed_ms"], len(res["counts"]))]
        if res.get("triple_moments") == "wid":
            parts = [res["sampling_note"]]
        elif res.get("triple_moments") is not None:
            parts.insert(0, res["sampling_note"])
        if res["tvd"] is not None:
            parts.append(Message("TVD = {:.4f}  |  Overlap = {:.4f}", res["tvd"], res["amp_fidelity"]))
        if res["compare_note"]:
            parts.append(res["compare_note"])
        if res["warn"]:
            parts.append(Message("Note: {}", res["warn"]))
        self.ui.bind(self.var_status.set, joined("  |  ", parts))
        self.btn_csv.configure(state="normal")
        self._draw_chart()

    # ------------------------------------------------------------------ Canvas Charts
    def _draw_chart(self) -> None:
        c = self.canvas
        c.delete("all")
        res = self.last
        if not res:
            return
        w, h = c.winfo_width(), c.winfo_height()
        if w < 120 or h < 120:
            return
        mode = self.var_view_mode.get()
        if mode == "amplitudes":
            self._draw_amplitudes_chart(c, res, w, h)
        elif mode == "probabilities":
            self._draw_probabilities_chart(c, res, w, h)
        else:
            self._draw_observables_chart(c, res, w, h)

    def _draw_phase_wheel(self, c: tk.Canvas, cx: float, cy: float, radius: float) -> None:
        """Draw a Hue-160° anchored quantum phase color wheel legend."""
        steps = 36
        for i in range(steps):
            a0 = i * (360.0 / steps)
            ph_rad = math.radians(a0)
            col = phase_to_hex(ph_rad, s_pct=85.0, l_pct=52.0)
            c.create_arc(
                cx - radius,
                cy - radius,
                cx + radius,
                cy + radius,
                start=a0,
                extent=360.0 / steps + 1.0,
                fill=col,
                outline=col,
            )
        inner = radius * 0.48
        c.create_oval(
            cx - inner,
            cy - inner,
            cx + inner,
            cy + inner,
            fill=THEME["bg_input"],
            outline=THEME["border"],
        )
        c.create_text(cx, cy, text="φ", fill=THEME["accent_hi"], font=("Sans", 9, "bold"))
        c.create_text(cx + radius + 14, cy, text="0", fill=THEME["text_muted"], font=("Courier", 8))
        c.create_text(cx, cy - radius - 8, text="+π/2", fill=THEME["text_muted"], font=("Courier", 8))
        c.create_text(cx - radius - 14, cy, text="±π", fill=THEME["text_muted"], font=("Courier", 8))
        c.create_text(cx, cy + radius + 9, text="-π/2", fill=THEME["text_muted"], font=("Courier", 8))

    def _draw_amplitudes_chart(self, c: tk.Canvas, res: dict, w: int, h: int) -> None:
        rows = res.get("display_rows") or self._collect_display_rows(res)
        if not rows:
            return
        exact_only = res.get("exact_amp_map") is not None
        has_exact = not exact_only and any(r["exact_mag"] is not None for r in rows)
        ymax = max(
            max(r["llm_mag"] or 0.0, r["exact_mag"] or 0.0) for r in rows
        ) or 1.0
        ymax = ymax * 118 / 100
        absolute = res.get("triple_moments") is not None
        ymax = min(ymax if absolute else max(ymax, 0.2), 1.15)

        left, right_pad, top, bottom = 54, 110, 42, (68 if res["n"] > 4 else 46)
        pw, ph = max(40, w - left - right_pad), max(40, h - top - bottom)

        # Grid & Axes
        for k in range(5):
            y = top + ph - ph * k / 4.0
            c.create_line(left, y, left + pw, y, fill=THEME["bg_card"], dash=(2, 4))
            c.create_text(
                left - 8,
                y,
                text=format(ymax * k / 4, ".2g" if absolute else ".2f"),
                anchor="e",
                fill=THEME["text_muted"],
                font=("Courier", 8),
            )
        c.create_line(left, top, left, top + ph, fill=THEME["border"], width=2)
        c.create_line(left, top + ph, left + pw, top + ph, fill=THEME["border"], width=2)
        c.create_text(
            left + 6,
            14,
            text=self.ui("Overlap" if res.get("wid_overlap") else
                         "Sampler |ψ| preview at unit temperature · Can be highly inaccurate"
                         if res.get("magnitude_estimates") else
                         "Amplitude Magnitude |ψ(x)| & Quantum Phase φ = arg(ψ)  [Bar Fill = Phase Angle, Dial = Phasor e^{iφ}]"),
            anchor="w",
            fill=THEME["accent_hi"],
            font=("Sans", 9, "bold"),
        )

        slot = pw / len(rows)
        bw = slot * (0.36 if has_exact else 0.62)

        for i, r in enumerate(rows):
            x0 = left + i * slot + slot * 0.12
            lmag = r["exact_mag" if exact_only else "llm_mag"]
            lph = r["exact_phase" if exact_only else "llm_phase"]
            lcol = THEME["accent"] if lph is None else phase_to_hex(lph, s_pct=85.0, l_pct=48.0)
            y_llm = top + ph - ph * _bar_fraction(lmag, ymax)
            c.create_rectangle(
                x0, y_llm, x0 + bw, top + ph, fill=lcol, outline=THEME["accent_hi"], width=1
            )

            # Phasor dial above LLM bar
            dial_r = min(10.0, max(5.0, bw * 0.42))
            dcx = x0 + bw * 0.5
            dcy = max(top + dial_r + 2, y_llm - dial_r - 5)
            if lph is not None:
                c.create_oval(dcx - dial_r, dcy - dial_r, dcx + dial_r, dcy + dial_r,
                              fill=THEME["bg_panel"], outline=lcol)
            if lph is not None and lmag > (0 if absolute else 1e-4):
                c.create_line(
                    dcx,
                    dcy,
                    dcx + dial_r * math.cos(lph),
                    dcy - dial_r * math.sin(lph),
                    fill=THEME["accent_hi"],
                    width=2,
                )

            if has_exact and r["exact_mag"] is not None:
                emag = r["exact_mag"]
                eph = r["exact_phase"] or 0.0
                ecol = phase_to_hex(eph, s_pct=55.0, l_pct=34.0)
                x1 = x0 + bw + 3
                y_ex = top + ph - ph * _bar_fraction(emag, ymax)
                c.create_rectangle(
                    x1, y_ex, x1 + bw, top + ph, fill=ecol, outline=THEME["exact_bar"], width=1
                )
                dcx2 = x1 + bw * 0.5
                dcy2 = max(top + dial_r + 2, y_ex - dial_r - 5)
                c.create_oval(
                    dcx2 - dial_r,
                    dcy2 - dial_r,
                    dcx2 + dial_r,
                    dcy2 + dial_r,
                    fill=THEME["bg_panel"],
                    outline=THEME["exact_bar"],
                )
                if emag > 1e-4:
                    c.create_line(
                        dcx2,
                        dcy2,
                        dcx2 + dial_r * math.cos(eph),
                        dcy2 - dial_r * math.sin(eph),
                        fill=THEME["exact_bar"],
                        width=2,
                    )

            cx_label = x0 + (bw if has_exact else bw * 0.5)
            lbl = f"|{r['bits']}⟩"
            if res["n"] > 4:
                c.create_text(
                    cx_label,
                    top + ph + 8,
                    text=lbl,
                    anchor="e",
                    angle=65,
                    fill=THEME["text"],
                    font=("Courier", 8),
                )
            else:
                c.create_text(
                    cx_label,
                    top + ph + 8,
                    text=lbl,
                    anchor="n",
                    fill=THEME["text"],
                    font=("Courier", 9),
                )

        # Phase wheel legend on the right
        if not res.get("magnitude_estimates"):
            self._draw_phase_wheel(c, w - 54, top + 54, 28)
        c.create_rectangle(w - 95, top + 108, w - 83, top + 118, fill=THEME["accent"], outline=THEME["accent_hi"])
        c.create_text(w - 78, top + 113, text=self.ui("|Overlap|" if res.get("wid_overlap") else
                                                    "Est. |ψ|" if res.get("wid_projected") else
                                                    "Exact |ψ|" if exact_only else "LLM |ψ|"),
                      anchor="w", fill=THEME["text"], font=("Sans", 8))
        if has_exact:
            c.create_rectangle(w - 95, top + 124, w - 83, top + 134, fill=THEME["accent_dim"], outline=THEME["exact_bar"])
            c.create_text(w - 78, top + 129, text=self.ui("Exact |ψ|"), anchor="w", fill=THEME["text"], font=("Sans", 8))

    def _draw_probabilities_chart(self, c: tk.Canvas, res: dict, w: int, h: int) -> None:
        rows = res.get("display_rows") or self._collect_display_rows(res)
        if not rows:
            return
        shots_only = res["llm_amp_map"] is None and res.get("exact_amp_map") is None
        series = [] if res.get("top_only") else [("Sampled", "sampled_p", THEME["sample_bar"])]
        if res["llm_amp_map"] is not None:
            series.insert(0, ("LLM |ψ|²", "llm_prob", THEME["accent"]))
        if res["exact_probs"] is not None or res.get("exact_amp_map") is not None:
            series.append(("|Overlap|²" if res.get("wid_overlap") else
                           "Est. P" if res.get("wid_projected") else "Exact |ψ|²",
                           "exact_prob", THEME["exact_bar"]))
        ymax = max(r[key] or 0.0 for r in rows for _, key, _ in series) * 115 / 100 or 1.0

        left, right_pad, top, bottom = 54, 24, 36, (68 if res["n"] > 4 else 46)
        pw, ph = max(40, w - left - right_pad), max(40, h - top - bottom)

        for k in range(5):
            y = top + ph - ph * k / 4.0
            c.create_line(left, y, left + pw, y, fill=THEME["bg_card"], dash=(2, 4))
            c.create_text(
                left - 8,
                y,
                text=format(ymax * k / 4, ".2g" if shots_only or ymax < .01 else ".2f"),
                anchor="e",
                fill=THEME["text_muted"],
                font=("Courier", 8),
            )
        c.create_line(left, top, left, top + ph, fill=THEME["border"], width=2)
        c.create_line(left, top + ph, left + pw, top + ph, fill=THEME["border"], width=2)
        c.create_text(
            left + 6,
            14,
            text=self.ui("|Overlap|²" if res.get("wid_overlap") else
                         "Estimated probabilities" if res.get("wid_projected") else
                         "Born probabilities" if res.get("top_only") else
                         "Sampled shot frequencies" if shots_only else "Born Probabilities |ψ(x)|² & Sampled Shot Frequencies"),
            anchor="w",
            fill=THEME["accent_hi"],
            font=("Sans", 9, "bold"),
        )

        slot = pw / len(rows)
        n_bars = len(series)
        bw = (slot * 0.78) / n_bars

        for i, r in enumerate(rows):
            x0 = left + i * slot + slot * 0.11
            for j, (_, key, color) in enumerate(series):
                if r[key] is not None:
                    x = x0 + j * (bw + 1)
                    y = top + ph - ph * _bar_fraction(r[key], ymax)
                    c.create_rectangle(x, y, x + bw, top + ph, fill=color, outline="")
            cx_label = x0 + (n_bars * bw) * 0.5
            lbl = f"|{r['bits']}⟩"
            if res["n"] > 4:
                c.create_text(
                    cx_label,
                    top + ph + 8,
                    text=lbl,
                    anchor="e",
                    angle=65,
                    fill=THEME["text"],
                    font=("Courier", 8),
                )
            else:
                c.create_text(
                    cx_label,
                    top + ph + 8,
                    text=lbl,
                    anchor="n",
                    fill=THEME["text"],
                    font=("Courier", 9),
                )

        # Legend
        lx = left + pw - 96 * len(series)
        for label, _, col in series:
            c.create_rectangle(lx, 10, lx + 12, 20, fill=col, outline="")
            c.create_text(lx + 16, 15, text=self.ui(label), anchor="w", fill=THEME["text"], font=("Sans", 8))
            lx += 92

    def _draw_observables_chart(self, c: tk.Canvas, res: dict, w: int, h: int) -> None:
        obs = res.get("obs")
        if obs is None or len(obs) == 0:
            return
        n = min(len(obs), 32)
        left, right_pad, top, bottom = 54, 24, 36, 42
        pw, ph = max(40, w - left - right_pad), max(40, h - top - bottom)
        mid_y = top + ph * 0.5

        for k, val in enumerate((1.0, 0.5, 0.0, -0.5, -1.0)):
            y = top + ph * (k / 4.0)
            c.create_line(left, y, left + pw, y, fill=THEME["bg_card"], dash=(2, 4))
            c.create_text(
                left - 8, y, text=f"{val:+.1f}", anchor="e", fill=THEME["text_muted"], font=("Courier", 8)
            )
        c.create_line(left, top, left, top + ph, fill=THEME["border"], width=2)
        c.create_line(left, mid_y, left + pw, mid_y, fill=THEME["border"], width=1)
        c.create_text(
            left + 6,
            14,
            text=self.ui("Neural Latent Qubit Observables ⟨X_q⟩, ⟨Y_q⟩, ⟨Z_q⟩, ⟨Z_q Z_{q+1}⟩ ∈ [-1, +1]"),
            anchor="w",
            fill=THEME["accent_hi"],
            font=("Sans", 9, "bold"),
        )

        cols = (
            ("⟨X⟩", hsl_to_hex(160, 95, 58)),
            ("⟨Y⟩", hsl_to_hex(140, 75, 45)),
            ("⟨Z⟩", hsl_to_hex(180, 85, 52)),
            ("⟨ZZ⟩", hsl_to_hex(200, 80, 60)),
        )
        slot = pw / n
        bw = (slot * 0.76) / 4.0
        for q in range(n):
            x0 = left + q * slot + slot * 0.12
            for j, (_name, col) in enumerate(cols):
                v = float(obs[q, j])
                y_val = mid_y - (v * ph * 0.5)
                y_top, y_bot = min(mid_y, y_val), max(mid_y, y_val)
                c.create_rectangle(
                    x0 + j * bw, y_top, x0 + (j + 1) * bw - 1, max(y_bot, y_top + 2), fill=col, outline=""
                )
            c.create_text(
                x0 + 2 * bw,
                top + ph + 8,
                text=f"q{q}",
                anchor="n",
                fill=THEME["text"],
                font=("Courier", 9),
            )

        lx = left + pw - 260
        for name, col in cols:
            c.create_rectangle(lx, 10, lx + 12, 20, fill=col, outline="")
            c.create_text(lx + 16, 15, text=name, anchor="w", fill=THEME["text"], font=("Sans", 8))
            lx += 62

    # ------------------------------------------------------------------ CSV Export
    def save_csv(self) -> None:
        if not self.last:
            return
        p = filedialog.asksaveasfilename(
            title=self.ui("Export Amplitudes & Probabilities CSV"),
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not p:
            return
        self._write_csv(p)
        self.ui.bind(self.var_status.set, Message("Exported amplitudes & probabilities to {}", p))


def launch_gui(checkpoint: str | None = None, qasm: str | None = None) -> None:
    # Keep Qt optional, including for installations that use the CLI only.
    try:
        from .studio import launch_studio
    except ModuleNotFoundError as exc:
        if exc.name != "PyQt5" or tk is None:
            raise
    else:
        return launch_studio(checkpoint, qasm)
    root = tk.Tk()
    SMQLLMGuiApp(root, checkpoint=checkpoint, qasm_path=qasm)
    root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="SMQLLM Quantum Studio for amplitude analysis with OpenQASM 2 or 3"
    )
    ap.add_argument("--checkpoint", default=None, help="optional path to .pt checkpoint")
    ap.add_argument("--qasm", default=None, help="optional path to .qasm or .qasm3 file")
    args = ap.parse_args()
    launch_gui(checkpoint=args.checkpoint, qasm=args.qasm)


if __name__ == "__main__":
    main()
