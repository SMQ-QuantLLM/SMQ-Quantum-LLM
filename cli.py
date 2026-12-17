"""Command-line interface for SMQLLM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if not __package__:
    from _smq_bootstrap import local_package

    __package__ = local_package(__file__)

import numpy as np

from .checkpoint import load_checkpoint
from .corpus import GenConfig, build_random_corpus, random_circuit
from .evaluation import evaluate, model_log_probs_all
from .gates import GATE_SPECS, STREAM_SIMPLIFY_WINDOW, probe_gates
from .model import count_params
from .qasm import circuit_from_qasm
from .refinement import refine
from .simulator import LLMQuantumSimulator
from .teacher import teacher_probs
from .tokenizer import CircuitTokenizer, describe_prefix
from .training import train
from .utils import default_device, make_gate_streamer


def _fresh_records(ck: dict, tok: CircuitTokenizer, args, n: int, seed: int):
    ta = ck.get("train_args", {})
    gen = GenConfig(
        args.min_qubits or ta.get("min_qubits", 2),
        args.max_qubits or ta.get("max_qubits", 120),
        args.min_gates or ta.get("min_gates", 1),
        args.max_gates or ta.get("max_gates", 40),
        args.structured_fraction
        if args.structured_fraction is not None
        else ta.get("structured_fraction", 0.4),
    )
    if gen.max_qubits > tok.max_qubits:
        gen.max_qubits = tok.max_qubits
        gen.min_qubits = min(gen.min_qubits, gen.max_qubits)
    supported = probe_gates(verbose=False)
    pool: dict[int, list[str]] = {1: [], 2: [], 3: []}
    for g in supported:
        if g != "ID":
            pool[GATE_SPECS[g][0]].append(g)
    return (
        build_random_corpus(
            n,
            np.random.default_rng([seed, 99]),
            tok,
            gen,
            pool,
            ck["bit_order"],
            ck["model_config"]["max_seq_len"],
            "eval",
            ta.get("exact_max_qubits", 12),
            ta.get("samples_per_circuit", 16),
        ),
        gen,
    )


def cmd_eval(args) -> None:
    device = args.device or default_device()
    model, tok, ck = load_checkpoint(args.checkpoint, device)
    recs, gen = _fresh_records(ck, tok, args, args.circuits, args.seed)
    m = evaluate(
        model, tok, recs, device, args.eval_max_qubits, keep_per_circuit=args.worst > 0
    )
    per = m.pop("per_circuit", [])
    print(
        f"checkpoint: {args.checkpoint}  params={count_params(model):,}  "
        f"trained steps={ck.get('progress', {}).get('global_step')}"
    )
    print(
        f"fresh circuits: qubits {gen.min_qubits}-{gen.max_qubits}, gates {gen.min_gates}-{gen.max_gates}, "
        f"structured fraction {gen.structured_fraction}"
    )
    print(json.dumps(m, indent=2))
    if args.worst and per:
        print(f"\nworst {args.worst} circuits (gate list; angles in units of pi):")
        for ri, tv in sorted(per, key=lambda x: -x[1])[: args.worst]:
            r = recs[ri]
            q = np.exp(model_log_probs_all(model, tok, r.ids, r.ang, r.n, device))
            q /= q.sum()
            print(f"TVD={tv:.4f}  {r.n} qubits: {describe_prefix(tok, r.ids, r.ang)}")
            for i in np.argsort(-r.probs)[:4]:
                print(
                    f"    {format(int(i), f'0{r.n}b')}: exact {r.probs[i]:.3f}  llm {q[i]:.3f}"
                )


def cmd_demo(args) -> None:
    device = args.device or default_device()
    sim = LLMQuantumSimulator.from_checkpoint(args.checkpoint, device)
    _, _, ck = load_checkpoint(args.checkpoint, "cpu")
    supported = probe_gates(verbose=False)
    pool: dict[int, list[str]] = {1: [], 2: [], 3: []}
    for g in supported:
        if g != "ID":
            pool[GATE_SPECS[g][0]].append(g)
    rng = np.random.default_rng(args.seed)
    n = args.qubits
    qc = random_circuit(n, args.gates, rng, pool)
    gate_cb = make_gate_streamer(args.stream_gates_every) if args.stream_gates else None
    p = teacher_probs(qc, n, None, ck["bit_order"])
    q = sim.distribution(qc, n)
    counts = sim.execute(
        qc,
        shots=args.shots,
        seed=args.seed,
        n_qubits=n,
        gate_cb=gate_cb,
        stream=True if args.stream_encoding else None,
        simplify=args.simplify,
        simplify_window=args.simplify_window,
    )
    ps = np.zeros(1 << n)
    for b, c in counts.items():
        ps[int(b, 2)] = c / args.shots
    print(f"random circuit: {n} qubits, {args.gates} gates")
    print(
        f"TVD(llm dist, exact)={0.5 * np.abs(p - q).sum():.4f}   "
        f"TVD(sampled {args.shots} shots, exact)={0.5 * np.abs(ps - p).sum():.4f}   "
        f"uniform baseline={0.5 * np.abs(p - 1 / p.size).sum():.4f}"
    )
    print("top outcomes (bitstring: exact / llm / sampled):")
    for i in np.argsort(-p)[:8]:
        print(f"  {format(int(i), f'0{n}b')}: {p[i]:.4f} / {q[i]:.4f} / {ps[i]:.4f}")


def cmd_qasm(args) -> None:
    qc, n = circuit_from_qasm(Path(args.file).read_text(encoding="utf-8"))
    n_gates = int(getattr(qc, "primitive_count", 0) or len(qc.instructions))
    definitions = getattr(qc, "gate_definitions", {})
    if args.parse_only:
        print(
            f"{n} qubits, {len(definitions)} custom gate definition(s), "
            f"{n_gates:,} primitive gate(s)"
        )
        if definitions:
            arities = sorted((len(g.qubits), name) for name, g in definitions.items())
            print(f"custom-gate arities: {arities[0][0]:,}..{arities[-1][0]:,}")
        return

    if getattr(args, "triple_exact", False):
        from .triple_exact import exact_amplitudes, exact_counts
        if args.triple_moments is not None or args.triple_sweeps is not None or args.temperature != 1.:
            raise SystemExit("--triple-exact requires temperature 1 and no other sampling mode")
        counts, plan = exact_counts(
            qc, n, args.shots, args.seed, return_plan=True,
            gate_cb=make_gate_streamer(args.stream_gates_every) if args.stream_gates else None)
        print(f"{n} qubits, {n_gates:,} gates, {args.shots} shots (Triple exact, circuit gates)")
        words = list(counts)[:args.top]
        for word in words:
            print(f"  {word}: {counts[word]} ({counts[word] / args.shots:.4f})")
        print("Exact amplitudes", flush=True)
        for word, amp in exact_amplitudes(plan, words).items():
            print(f"  {word}: {amp:.12g}   |amp|={abs(amp):.12g}   phase={np.angle(amp):.12g} rad")
        if args.compare:
            if n > 20:
                print("Skipping statevector comparison above 20 qubits")
            else:
                p = teacher_probs(qc, n)
                observed = np.zeros_like(p)
                for b, c in counts.items():
                    observed[int(b, 2)] = c / args.shots
                print(f"TVD(sampled, reference)={0.5 * np.abs(p - observed).sum():.4f}")
        return

    if not args.checkpoint:
        raise SystemExit("qasm: use --checkpoint, --triple-exact or --parse-only")

    device = args.device or default_device()
    sim = LLMQuantumSimulator.from_checkpoint(args.checkpoint, device)
    _, _, ck = load_checkpoint(args.checkpoint, "cpu")
    ta = ck.get("train_args", {})
    if n > ta.get("max_qubits", n) or n_gates > ta.get("max_gates", n_gates):
        print(
            f"warning: circuit ({n} qubits, {n_gates:,} gates) is outside the trained range "
            f"({ta.get('max_qubits')} qubits, {ta.get('max_gates')} gates); expect poor accuracy"
        )
    counts = sim.execute(
        qc,
        shots=args.shots,
        temperature=args.temperature,
        seed=args.seed,
        n_qubits=n,
        gate_cb=make_gate_streamer(args.stream_gates_every) if args.stream_gates else None,
        stream=True if args.stream_encoding else None,
        simplify=args.simplify,
        simplify_window=args.simplify_window,
        triple_moments=args.triple_moments,
        triple_sweeps=args.triple_sweeps,
    )
    label = ("LLM-sampled" if args.triple_moments is None else
             f"approximate Triple sampling, local order {args.triple_moments} if needed")
    if args.triple_sweeps is not None:
        label = f"Triple sign sampling, up to {args.triple_sweeps} sweeps if needed"
    print(f"{n} qubits, {n_gates:,} gates, {args.shots} shots ({label}):")
    for b, c in list(counts.items())[: args.top]:
        print(f"  {b}: {c} ({c / args.shots:.4f})")
    if args.compare:
        if n > 20:
            print(
                f"--compare needs an exact statevector; skipping for n={n} (MPS backend only)"
            )
            return
        p = teacher_probs(qc, n, None, ck["bit_order"])
        q = sim.distribution(qc, n)
        print(
            f"TVD(llm, exact)={0.5 * np.abs(p - q).sum():.4f}  (uniform baseline "
            f"{0.5 * np.abs(p - 1 / p.size).sum():.4f})"
        )
        print("top exact outcomes (bitstring: exact / llm):")
        for i in np.argsort(-p)[: args.top]:
            print(f"  {format(int(i), f'0{n}b')}: {p[i]:.4f} / {q[i]:.4f}")


def add_gen_args(ap: argparse.ArgumentParser, defaults: bool) -> None:
    d = (lambda v: v) if defaults else (lambda v: None)
    ap.add_argument("--min-qubits", type=int, default=d(2))
    ap.add_argument("--max-qubits", type=int, default=d(120))
    ap.add_argument("--min-gates", type=int, default=d(1))
    ap.add_argument("--max-gates", type=int, default=d(40))
    ap.add_argument(
        "--structured-fraction",
        type=float,
        default=d(0.4),
        help="share of structured circuits (GHZ, QFT, Grover, interference, pi/4-angle)",
    )


def add_gate_stream_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--stream-gates",
        action="store_true",
        help="print each gate to stderr as it is evolved",
    )
    ap.add_argument(
        "--stream-gates-every",
        type=int,
        default=1,
        help="with --stream-gates, print every Nth gate (default: 1)",
    )
    ap.add_argument(
        "--stream-encoding",
        action="store_true",
        help="encode/apply gates lazily instead of tokenizing the whole circuit first "
        "(auto-enabled for QASM imports)",
    )
    ap.add_argument(
        "--simplify-window",
        type=int,
        default=None,
        help="look-back gate window for streaming inverse-pair cancellation "
        f"(default {STREAM_SIMPLIFY_WINDOW}); 0 keeps the full prefix for exact simplification",
    )
    ap.add_argument(
        "--no-simplify",
        dest="simplify",
        action="store_false",
        help="disable inverse-pair cancellation during streaming",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="SMQ Quantum LLM simulator (v2)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train (and checkpoint) the LLM simulator")
    t.add_argument("--out-dir", default="runs/smq_llm")
    t.add_argument(
        "--resume", default=None, help="checkpoint path, or 'auto' for <out-dir>/last.pt"
    )
    t.add_argument("--device", choices=["cpu", "cuda"], default=None)
    t.add_argument("--seed", type=int, default=0)
    add_gen_args(t, True)
    t.add_argument("--train-circuits", type=int, default=5000)
    t.add_argument("--val-circuits", type=int, default=300)
    t.add_argument(
        "--corpus-cache",
        default=None,
        help="prefix; writes/reads <prefix>_train.pkl and _val.pkl",
    )
    t.add_argument("--teacher-bit-order", choices=["big", "little"], default="big")
    t.add_argument(
        "--exact-max-qubits",
        type=int,
        default=12,
        help="store the exact Born distribution only up to this n; above it, use MPS teacher samples",
    )
    t.add_argument(
        "--samples-per-circuit",
        type=int,
        default=16,
        help="teacher shots per circuit when n > --exact-max-qubits",
    )
    t.add_argument(
        "--extra-gates",
        nargs="*",
        default=None,
        help="additional gate names to put in the vocabulary",
    )
    t.add_argument("--tok-max-qubits", type=int, default=120)
    t.add_argument("--max-seq-len", type=int, default=1024)
    t.add_argument("--d-model", type=int, default=256)
    t.add_argument("--heads", type=int, default=8)
    t.add_argument("--layers", type=int, default=4)
    t.add_argument("--d-ff", type=int, default=0)
    t.add_argument("--dropout", type=float, default=0.0)
    t.add_argument("--angle-freqs", type=int, default=16)
    t.add_argument(
        "--step-loss-weight",
        type=float,
        default=2.0,
        help="weight for per-gate-step Bloch/phase trajectory MSE supervision",
    )
    t.add_argument(
        "--sv-dynamics-weight",
        type=float,
        default=0.0,
        help="additional weight for recurrent gate transitions learned from SV teacher trajectories",
    )
    t.add_argument(
        "--op-loss-weight",
        type=float,
        default=10.0,
        help="weight for gate-synthesizer unitary MSE (1q/2q operators)",
    )
    t.add_argument("--epochs", type=int, default=80)
    t.add_argument("--batch-size", type=int, default=32, help="circuits per step")
    t.add_argument("--outcomes-per-circuit", type=int, default=32)
    t.add_argument(
        "--outcome-mode", choices=["auto", "sample", "exact"], default="auto"
    )
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--min-lr-ratio", type=float, default=0.05)
    t.add_argument("--warmup-steps", type=int, default=200)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--eval-every", type=int, default=1, help="epochs between validations")
    t.add_argument("--eval-max-qubits", type=int, default=12)
    t.add_argument("--eval-max-circuits", type=int, default=300)
    t.add_argument(
        "--curriculum",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="ramp the maximum qubit count up over training (disable with --no-curriculum)",
    )
    t.add_argument(
        "--curriculum-frac",
        type=float,
        default=0.25,
        help="fraction of epochs over which the curriculum reaches --max-qubits",
    )
    t.add_argument(
        "--dump-worst",
        type=int,
        default=5,
        help="print the N worst validation circuits each eval (0=off)",
    )
    t.add_argument("--ckpt-every", type=int, default=1, help="epochs between last.pt saves")
    t.add_argument(
        "--ckpt-every-steps",
        type=int,
        default=0,
        help="also save last.pt every N steps (0=off)",
    )
    t.add_argument(
        "--snapshot-every",
        type=int,
        default=5,
        help="epochs between epoch_XXXX.pt (0=off)",
    )
    t.add_argument(
        "--keep-snapshots", type=int, default=3, help="rotating snapshots to keep (0=all)"
    )
    t.set_defaults(func=train)

    r = sub.add_parser(
        "refine",
        help="calibrate gates and fine-tune the SV mixer on CPU",
        description="Fit the one- and two-qubit gate bases, then train only the SV mixer "
        "on reference trajectories. Save a separate checkpoint without optimizer state.",
    )
    r.add_argument("--checkpoint", type=Path, required=True, help="source checkpoint")
    r.add_argument("--output", type=Path, required=True, help="new checkpoint path (must not exist)")
    r.add_argument("--no-calibrate", action="store_true", help="only train the SV mixer")
    r.add_argument(
        "--sv-steps", type=int, default=160, help="mixer updates (default 160, 0 for gates only)"
    )
    r.set_defaults(func=refine)

    e = sub.add_parser("eval", help="evaluate a checkpoint on fresh random circuits")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--circuits", type=int, default=200)
    e.add_argument("--seed", type=int, default=12345)
    e.add_argument("--device", choices=["cpu", "cuda"], default=None)
    e.add_argument("--eval-max-qubits", type=int, default=12)
    e.add_argument(
        "--worst",
        type=int,
        default=0,
        help="print the N worst circuits with their gates",
    )
    add_gen_args(e, False)
    e.set_defaults(func=cmd_eval)

    d = sub.add_parser("demo", help="compare exact vs LLM on one random circuit")
    d.add_argument("--checkpoint", required=True)
    d.add_argument("--qubits", type=int, default=4)
    d.add_argument("--gates", type=int, default=20)
    d.add_argument("--shots", type=int, default=4096)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--device", choices=["cpu", "cuda"], default=None)
    add_gate_stream_args(d)
    d.set_defaults(func=cmd_demo)

    q = sub.add_parser("qasm", help="execute an OpenQASM 2 or 3 file with the LLM simulator")
    q.add_argument("--checkpoint", default=None)
    q.add_argument("--file", required=True)
    q.add_argument(
        "--parse-only",
        action="store_true",
        help="parse/expand/validate the QASM without executing the learned model",
    )
    q.add_argument("--shots", type=int, default=4096)
    q.add_argument("--triple-exact", action="store_true",
                   help="draw directly from circuit unitaries at temperature 1, streaming wide sums")
    q.add_argument(
        "--triple-moments", type=int, default=None, metavar="ORDER",
        help="try global parity sampling, then local moments of this order (typically 4 or 5)",
    )
    q.add_argument(
        "--triple-sweeps", type=int, default=None, metavar="N",
        help="try one-pass sign sampling before local moments, with N approximate sweeps for wide boundaries",
    )
    q.add_argument("--temperature", type=float, default=1.0)
    q.add_argument("--seed", type=int, default=42)
    q.add_argument("--top", type=int, default=16)
    q.add_argument(
        "--compare",
        action="store_true",
        help="also run the exact teacher and report TVD",
    )
    q.add_argument("--device", choices=["cpu", "cuda"], default=None)
    add_gate_stream_args(q)
    q.set_defaults(func=cmd_qasm)

    g = sub.add_parser("gui", help="launch the Hue-160° OpenQASM & amplitude inspector GUI")
    g.add_argument("--checkpoint", default=None, help="optional path to .pt checkpoint")
    g.add_argument("--qasm", default=None, help="optional path to .qasm or .qasm3 file")

    def cmd_gui(args):
        from .gui import launch_gui

        launch_gui(checkpoint=args.checkpoint, qasm=args.qasm)

    g.set_defaults(func=cmd_gui)

    args = ap.parse_args()
    args.func(args)
