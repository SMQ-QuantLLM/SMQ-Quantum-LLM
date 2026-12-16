"""Trace oracle entry, suspension, the Wid jump and the actual endpoint read."""

import argparse
from inspect import GEN_CLOSED, GEN_SUSPENDED, getgeneratorstate
from pathlib import Path
import sys
import numpy as np

if not __package__:
    from _smq_bootstrap import local_package

    __package__ = local_package(__file__)

from . import wid_register as wid
from .wid_jump import WID_LEADERS, _Readout, _factor_program, _ranked_inverse, leader_factors
from .simulator import LLMQuantumSimulator


EXAMPLE = '''OPENQASM 2.0;
include "qelib1.inc";
qreg q[2]; creg c[2];
x q[0]; x q[1];
measure q -> c;
'''


INTERFERENCE = '''OPENQASM 2.0;
include "qelib1.inc";
qreg q[2]; creg c[2];
h q[0]; t q[0]; h q[0]; cx q[0],q[1];
measure q -> c;
'''


def _check_known(qasm, record, shots, seed, top):
    """Compare built-in circuits with closed forms independent of the packer."""
    if qasm == EXAMPLE:
        expected = {"11": 1+0j}
        words = () if record.top_only else ("11",) * shots
    elif qasm == INTERFERENCE:
        phase = (1+1j) / np.sqrt(2)
        expected = {"00": (1+phase)/2, "11": (1-phase)/2}
        draws = () if record.top_only else np.random.default_rng(seed % (1 << 64)).random(shots)
        words = tuple("00" if x < (2+np.sqrt(2))/4 else "11" for x in draws)
    else:
        return
    if record.top_only:
        # Compact output contains only sampled candidates, not a shot archive.
        if qasm == INTERFERENCE:
            draws = np.random.default_rng(seed % (1 << 64)).random(shots or 4096)
            seen = {"00" if x < (2+np.sqrt(2))/4 else "11" for x in draws}
        else:
            seen = set(expected)
    else:
        seen = set(words)
    ranked = sorted(seen, key=lambda w: (-abs(expected[w]), w))[:top]
    error = max((abs(record.amplitudes.get(w, 0j) - expected[w]) for w in ranked), default=0.)
    if record.top_only:
        print(f"Matching analytic ranking {list(record.amplitudes) == ranked}")
    else:
        print(f"Matching analytic shot sequence {record.shots == words}")
    print(f"Maximum analytic amplitude error {error:.3g}")
    if record.shots != words or list(record.amplitudes) != ranked or error > 1e-13:
        raise RuntimeError("Wid output disagrees with the analytic circuit result")


def probe(qasm, shots=4096, seed=42, top=16, *, compare=False, top_only=False):
    start = wid.encode_run(qasm, shots, seed, top, top_only=top_only)
    # Observe the actual simulator entry point without replacing any function.
    watched = {fn.__code__: fn.__name__ for fn in
               (wid.WidOracle.submit, wid.WidOracle.invoke, wid.WidOracle.evolve,
                wid.execute_run, wid.wid_jump, wid._inspect_position, wid._program,
                leader_factors, _factor_program, _Readout.strongest, wid._sample_ranked, wid._rank_outputs, wid._readout,
                wid._draw_digits, _ranked_inverse)}
    calls = dict.fromkeys(watched.values(), 0)
    trace = []
    terminal = invocation = None
    entered = set()
    suspended = []
    handoff = None
    distinct = 0

    def observe(frame, event, arg):
        nonlocal terminal, invocation, handoff, distinct
        name = watched.get(frame.f_code)
        if name is None:
            return
        if event == "call" and name == "_rank_outputs":
            distinct = len(frame.f_locals["candidates"])
        if event == "return" and name == "invoke" and arg is not None:
            handoff = arg
            trace.append("handoff")
        if event != "call":
            return
        if name == "invoke":
            # Profilers also report resumption during generator.close().
            if frame in entered:
                return
            entered.add(frame)
        calls[name] += 1
        if name != "_draw_digits":
            trace.append(name)
        if name == "wid_jump":
            invocation = frame.f_back.f_locals.get("invocation")
            if frame.f_locals["register"] != handoff or handoff == start:
                raise RuntimeError("Jump did not receive the oracle's transformed integer")
        if name == "_inspect_position":
            terminal = frame.f_locals["oracle"]
        if name in ("wid_jump", "_inspect_position"):
            suspended.append(invocation is not None and invocation.gi_frame in entered
                             and getgeneratorstate(invocation) == GEN_SUSPENDED)

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        position, record = LLMQuantumSimulator.wid_step(start)
    finally:
        sys.setprofile(previous)
    if (trace != ["submit", "invoke", "_program", "leader_factors", "_sample_ranked", "_rank_outputs",
                  "handoff", "wid_jump", "_inspect_position"]
            or not distinct
            or suspended != [True, True] or getgeneratorstate(invocation) != GEN_CLOSED):
        raise RuntimeError(f"Unexpected Wid sequence {trace}, suspension checks {suspended}")
    if (terminal is None or terminal.tick != -1 or terminal.register != position
            or terminal.at_tick(0).register != start):
        raise RuntimeError("The oracle clock did not round-trip to the submitted integer")
    print(f"Input bits {terminal.input_bits:,}   Virtual tick 2^{terminal.clock_bits:,} − 1")
    print(" → ".join(trace))
    print(f"Oracle invocations {calls['invoke']}   Jumps {calls['wid_jump']}   "
          f"Packed ranking scans {calls['strongest']}   Reference runs {calls['execute_run']}")
    print(f"Oracle handoff {handoff.bit_length():,} bits   Distinct sampled candidates {distinct:,}")
    print(f"Draws {shots or 4096:,}   Seed {seed}   Record bytes {(position.bit_length()+7)//8:,}")
    print(f"Oracle suspended during jump and read {all(suspended)}")
    print(f"Valid result record {record is not None}")
    if record is None:
        raise RuntimeError("No result in the terminal register")
    print(f"Approximate ranking or amplitudes {record.projected}")
    stored = wid.read_top(position, top)
    magnitudes = list(map(abs, stored.values()))
    if (list(stored.items()) != list(record.amplitudes.items()) or len(stored) > WID_LEADERS
            or magnitudes != sorted(magnitudes, reverse=True)):
        raise RuntimeError("The oracle did not store the probability ranking in order")
    print(f"Stored probability ranking verified ({len(stored)} rows)")
    if top_only:
        if (calls["_draw_digits"] or record.shots or record.counts
                or len(record.amplitudes) > min(top, WID_LEADERS)):
            raise RuntimeError("Expected bounded ranked output without archived shots")
        expected_bytes = 24 + len(record.amplitudes) * ((terminal.qubits + 7) // 8 + 16)
        if (position.bit_length() + 7) // 8 != expected_bytes or wid.read_top(position, top) != record.amplitudes:
            raise RuntimeError("Invalid compact ranked output")
        print(f"Ranked states {len(record.amplitudes):,}   Archived shots 0   Amplitudes {record.amplitudes}")
    else:
        print(f"First shot {record.shots[0]}   Amplitudes {record.amplitudes}")
    _check_known(qasm, record, shots, seed, top)
    if compare:
        print("Evaluating the separate reference…", flush=True)
        expected = terminal.evolve()
        result = wid.read_run(expected)
        if not top_only:
            print(f"Reference first shot {result.shots[0]}   Amplitudes {result.amplitudes}")
        if top_only:
            print(f"Matching ranked states {list(record.amplitudes) == list(result.amplitudes)}")
        else:
            print(f"Matching terminal address {expected % (1 << terminal.input_bits) == terminal.address}")
            print(f"Matching ordered shots {record.shots == result.shots}")
        print(f"Matching amplitudes {record.amplitudes == result.amplitudes}")
        print(f"Matching readout {record == result}")
        print(f"Matching full register {position == expected}")
        if not record.projected and (record != result or position != expected):
            raise RuntimeError("Wid jump and reference results differ")
    return position


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("circuit", type=Path, nargs="?", help="QASM file. Defaults to two X gates.")
    inputs.add_argument("--interference", action="store_true",
                        help="Check H, T, H and CX against their analytic complex amplitudes.")
    parser.add_argument("--shots", type=int, default=4096, help="Number of oracle draws.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top", type=int, default=16, help="Limit on returned candidates.")
    parser.add_argument("--top-only", action="store_true", help="Store the leaders without archiving the draws.")
    parser.add_argument("--compare", action="store_true",
                        help="After the jump, run the separate forward reference. Can be expensive.")
    args = parser.parse_args()
    qasm = args.circuit.read_text(encoding="utf-8") if args.circuit else (
        INTERFERENCE if args.interference else EXAMPLE)
    probe(qasm, args.shots, args.seed, args.top, compare=args.compare, top_only=args.top_only)


if __name__ == "__main__":
    main()
