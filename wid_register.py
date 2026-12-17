"""Wid clock positions and self-contained terminal circuit records."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from functools import cached_property, partial
from hashlib import sha256
from itertools import islice
import json
import os
import re
from math import fsum
from operator import index
import struct
from threading import Event
from zlib import crc32

import numpy as np

from .evaluation import _counts_from_bits
from .qasm import (QASMExpansionError, _LazyInstructions, _is_qasm3, _primitive_leaf_cost, _strip_qasm_comments,
                   circuit_from_qasm)
from .wid_field import advance
from .wid_precision import (PROMOTE, SCALE_BITS, WIDE_BYTES, Product, amplitudes,
                            coefficient_layout, decode_coefficients, encode_coefficients,
                            uniform_scale, wide)


_START = b"WID\x01"
_END = b"WID\x02"
_RANKED = b"WID\x04"  # qubits, count, ranked words, complex amplitudes
_PROJECTED_END = b"WID\x05"
_PROJECTED_RANKED = b"WID\x06"
_RANKED_SHOTS = b"WID\x07"
_PROJECTED_RANKED_SHOTS = b"WID\x08"
_HALF_RANKED = b"WID\x09"
_HALF_RANKED_SHOTS = b"WID\x0a"
_OVERLAP = b"WID\x0b"  # mask of |+> wires and a single complex overlap
_SELECTED = b"WID\x0c"  # exact amplitudes in request order, including zeros
_RANKINGS = (_RANKED, _PROJECTED_RANKED, _HALF_RANKED, _SELECTED)
_ARCHIVES = (_RANKED_SHOTS, _PROJECTED_RANKED_SHOTS, _HALF_RANKED_SHOTS)
_RECORDS = (_END, _PROJECTED_END, _OVERLAP) + _RANKINGS + _ARCHIVES
_LAYOUT = struct.Struct(">QQ")  # input byte length, qubits
_ARCHIVE_LAYOUT = struct.Struct(">QQQ")  # input byte length, qubits, ranked rows


@dataclass(frozen=True)
class WidResult:
    """Qubit zero comes first. Ranked records have empty shots and counts."""

    qasm: str
    seed: int
    top: int
    shots: tuple[str, ...]
    counts: dict[str, int]
    amplitudes: dict[str, complex | wide.mpc]
    projected: bool = False
    probable_half: bool = False
    overlap: tuple[str, wide.mpc] | None = None
    requested: bool = False

    @property
    def top_only(self):
        return not self.shots


@dataclass(frozen=True)
class _DirectProduct:
    factors: list[tuple[tuple[int, ...], object]]


@dataclass(frozen=True)
class _DirectRanking:
    """A sealed amplitude readout without a joint sampler."""
    register: int


def _qasm2_width(text):
    declarations = re.findall(r"\bqreg\s+[A-Za-z_]\w*\s*\[\s*(\d+)\s*\]\s*;", text)
    if not declarations or any(int(size) == 0 for size in declarations):
        raise ValueError("Expected positive qreg widths")
    return sum(map(int, declarations))


@dataclass(frozen=True)
class WidSnapshot:
    """Associate one saved integer with its request, including compact rankings."""

    request_key: bytes
    register: int

    @staticmethod
    def _key(request):
        return sha256(request.to_bytes((request.bit_length() + 7) // 8, "big")).digest()

    @classmethod
    def capture(cls, request, register):
        if _tag(request) != _START or _tag(register) not in _RECORDS:
            raise ValueError("Expected a Wid request and completed record")
        return cls(cls._key(request), register)

    def matches(self, request):
        return self.request_key == self._key(request)


def _pack(tag, data):
    return int.from_bytes(tag + struct.pack(">I", crc32(data)) + data, "big")


def _unpack(register, tag):
    register = index(register)
    if register <= 0:
        raise ValueError("Expected a positive Wid register")
    raw = register.to_bytes((register.bit_length() + 7) // 8, "big")
    data = memoryview(raw)[8:]
    if raw[:4] != tag or len(raw) < 9 or crc32(data) != int.from_bytes(raw[4:8], "big"):
        raise ValueError("Wrong Wid register type or corrupted data")
    return data if tag in _RECORDS else data.tobytes()


def _bitstrings(words, n=None):
    """Validate whole-register words, preserving first occurrence and leading zeros."""
    if isinstance(words, str):
        words = words.replace(",", " ").split()
    unique = {}
    for word in words:
        if not isinstance(word, str) or not re.fullmatch(r"[01]+", word):
            raise ValueError("Enter binary bitstrings using only 0 and 1, with q[0] first.")
        if n is None:
            n = len(word)
        if len(word) != n:
            raise ValueError(f"Expected {n} bits per state, received {len(word)}. Include every qubit.")
        unique[word] = None
    if not unique:
        raise ValueError("Enter at least one bitstring.")
    return list(unique)


def encode_run(qasm: str, shots: int = 1024, seed: int = 42, top: int = 16, *,
               top_only: bool = False, bitstrings=None) -> int:
    """Explicit bitstrings request coefficients only, in q[0]-first order."""
    if bitstrings is not None:
        if not isinstance(qasm, str) or not qasm.strip():
            raise ValueError("Expected OpenQASM text")
        words = _bitstrings(bitstrings)
        return _pack(_START, json.dumps([qasm, 0, 0, len(words), words], ensure_ascii=False).encode())
    shots, seed, top = map(index, (shots, seed, top))
    if not isinstance(qasm, str) or not qasm.strip() or (not top_only and shots < 1) or top < 1:
        raise ValueError("Expected OpenQASM text and positive shots and top")
    if shots < 0:
        raise ValueError("The number of draws cannot be negative")
    fields = [qasm, 0, seed, top, shots or 4096] if top_only else [qasm, shots, seed, top]
    data = json.dumps(fields, ensure_ascii=False).encode("utf-8")
    return _pack(_START, data)


def wid_jump(register: int, *, width=None, coupled=False, progress=None, with_address=False):
    """Step the low clock field once and expose the oracle's bounded payload."""
    register = index(register)
    if register <= 0:
        raise ValueError("Expected a positive Wid register")
    if width is None:
        width = (register.bit_length() + 7) & ~7
    if not coupled:
        return advance(width, register, -1)
    if register.bit_length() <= width:
        submitted = WidOracle.submit(register)
        if width != submitted.input_bits:
            raise ValueError("Invalid Wid request width")
        with submitted.terminal(progress=progress) as terminal:
            return (terminal.register, terminal.address) if with_address else terminal.register
    address = advance(width, register & ((1 << width) - 1), -1)
    tag = _tag(register)
    if tag in _RANKINGS or tag == _OVERLAP:
        # Ranked exports contain only the selected words and coefficients.
        position = register >> width
    elif tag in (_END, _PROJECTED_END) + _ARCHIVES:
        # Shot archives retain the clock as their trailing field.
        data = bytearray(register.to_bytes((register.bit_length() + 7) // 8, "big"))
        data[-(width // 8):] = address.to_bytes(width // 8, "big")
        struct.pack_into(">I", data, 4, crc32(memoryview(data)[8:]))
        position = int.from_bytes(data, "big")
    else:
        raise ValueError("Missing Wid oracle payload")
    return (position, address) if with_address else position


def _tag(register):
    if register <= 0:
        raise ValueError("Expected a positive Wid register")
    width = (register.bit_length() + 7) & ~7
    return (register >> max(0, width - 32)).to_bytes(4, "big")


@dataclass(frozen=True)
class WidOracle:
    """One integer moving on the oracle's virtual clock.

    Tick zero is the submitted request. Seeking changes the coordinate
    by a factor of 3**t modulo 2**input_bits. Evaluation is explicit.
    """

    register: int
    tick: int = 0
    _bits: int = 0
    _coordinate: int | None = None
    unavailable: str | None = None

    @classmethod
    def submit(cls, register: int):
        register = index(register)
        _unpack(register, _START)  # Validate the envelope without parsing the program.
        return cls(register)

    declare = submit

    @cached_property
    def _dimensions(self):
        from .wid_jump import WID_LEADERS

        source = self.at_tick(0).register
        qasm, shots, _, top, _, words = _request(source, with_words=True)
        if _is_qasm3(qasm):
            from .qasm3 import declared_qubits
            n = declared_qubits(qasm.removeprefix("\ufeff"))
        else:
            n = _qasm2_width(_strip_qasm_comments(qasm))
        # Coupled leaders can include a word even if a short run never draws it.
        slots = top if words else min(top, WID_LEADERS)
        if n < slots.bit_length():
            slots = 1 << n
        return n, shots, slots

    @property
    def qubits(self):
        return self._dimensions[0]

    @property
    def shots(self):
        return self._dimensions[1]

    @property
    def slots(self):
        return self._dimensions[2]

    @property
    def input_bits(self):
        return self._bits or ((self.register.bit_length() + 7) & ~7)

    @property
    def clock_bits(self):
        """The virtual period is 2**clock_bits for the odd request integer."""
        # The power of two dividing the register is invariant under a step.
        address = self.address
        octave = (address & -address).bit_length() - 1
        return self.input_bits - octave - 2

    @property
    def address(self):
        """Current coordinate of the submitted integer."""
        if self._coordinate is not None:
            return self._coordinate
        if self.register.bit_length() <= self.input_bits:
            return self.register
        return self.register & ((1 << self.input_bits) - 1)

    @property
    def width(self):
        """Maximum completed record width, independent of the workspace."""
        rows = (self.shots + self.slots) * ((self.qubits + 7) // 8)
        header = _ARCHIVE_LAYOUT.size if self.shots else _LAYOUT.size
        return (self.input_bits if self.shots else 0) + 8 * (8 + header + rows + WIDE_BYTES * self.slots)

    def evolve(self) -> int:
        """Forward reference, invoked only when explicitly requested."""
        return execute_run(self.at_tick(0).register, rank_shots=True)

    def invoke(self, *, progress=None, allow_estimates=False, start_clock=None,
               preview=None, publish=None, jump_only=False):
        """Run the oracle on the calling thread while the clock advances independently."""
        if self.tick:
            raise ValueError("Invoke the Wid oracle at tick zero")
        source = self.register
        # The clock needs only the submitted integer, even during parsing.
        clock = start_clock() if start_clock is not None else None
        from .wid_jump import (WID_LEADERS, WidJumpUnavailable, WidWorkspaceExceeded,
                               _stream_window, coupled_factors, leader_factors)

        circuit, n, shots, seed, top, budget, draws = _program(
            source, None, jump_only=jump_only, progress=progress, direct_top=True,
            allow_estimates=allow_estimates)
        if isinstance(circuit, _DirectRanking):
            value = circuit.register
            if publish is not None:
                publish(value)
            yield value if clock is not None else (value << self.input_bits) | source
            return
        local = isinstance(circuit, _DirectProduct)
        gates = () if local else _take_suffix(circuit)
        coupled = None
        early = None
        if local:
            factors = circuit.factors
            address = source if clock is None else clock.result
            if shots and preview is not None:
                preview(circuit, gates, n, top, budget, factors)
        # Packed digits and verified kickback amplitudes can be read before
        # sampling completes, including when estimates are disabled.
        elif clock is not None and (allow_estimates or jump_only):
            try:
                coupled = coupled_factors(circuit, _stream_window(budget), source, self.input_bits,
                                          seeded=bool(shots))
            except WidWorkspaceExceeded:
                pass  # The oracle can still evaluate independent wire groups.
            if preview is not None and (coupled is None or shots):
                early = preview(circuit, gates, n, top, budget, coupled)
        if not local and coupled is None:
            try:
                factors = leader_factors(circuit, budget=budget, seed=seed,
                                         allow_estimates=allow_estimates, progress=progress,
                                         rank_only=(allow_estimates or jump_only) and not shots,
                                         jump_only=jump_only)
            except WidJumpUnavailable:
                if not jump_only or clock is None:
                    raise
                # Preserve a completed independent ranking, if one exists.
                ranking = early.result() if early is not None else None
                yield ranking if ranking is not None else clock.result()
                return
            # Only the final archive needs the coordinate. Defer the lookup
            # until the amplitudes, shots and ranking have been computed.
            address = source if clock is None else clock.result
        elif coupled is not None:
            address, factors = coupled
        del circuit
        if coupled is not None and not shots:
            value = _readout(factors, gates, n, 0, 0, min(top, WID_LEADERS),
                             self.input_bits // 8, address)
        elif (local or coupled is not None or allow_estimates or (jump_only and not shots) or
              (not shots and any(group.phase_readout is not None or hasattr(group.basis, "leaders")
                                 for _, group in factors))):
            # A phase oracle or coherent block sweep can rank unseen words.
            value = _seeded_record(factors, gates, n, shots, seed, top, draws,
                                   self.input_bits // 8, address, packed_digits=coupled is not None,
                                   jump_only=jump_only)
        else:
            value = _sample_ranked(factors, gates, n, shots, seed, top, draws,
                                   self.input_bits // 8, address)
        if publish is not None:
            publish(value)
        del factors, gates, coupled
        if clock is not None:
            # The archive already contains the jumped address. A compact
            # export omits the clock entirely and has no request trailer.
            yield value
            return
        # A shot archive already has a source field. Only the ranked form
        # needs a temporary clock field, removed on export.
        yield value if shots else (value << self.input_bits) | source

    @contextmanager
    def terminal(self, *, progress=None, allow_estimates=False, on_jump=None, on_address=None,
                 on_preview=None, jump_only=False):
        """Publish the jump during evaluation, then receive the sealed result."""
        origin = self.at_tick(0) if self.tick else self
        width = origin.input_bits
        clock = None
        preview_task = None
        finished = Event()

        def jump():
            position = wid_jump(origin.register, width=width)
            # Inspect the endpoint immediately, independently of the oracle handoff.
            position, record = _inspect_position(position, origin, None)
            if on_address is not None:
                on_address(position)
            if not allow_estimates and on_jump is not None:
                on_jump(position, record)
            return position

        def launch():
            nonlocal clock
            clock = worker.submit(jump)
            return clock

        def read_early(circuit, gates, n, top, budget, coupled):
            from .wid_jump import WID_LEADERS, _stream_window, kickback_amplitudes

            if finished.is_set():
                return
            # The clock is already at the endpoint. Check the request before
            # using the parsed program shared with the running oracle.
            address = clock.result()
            if advance(width, address, 1) != origin.register:
                raise ValueError("Wid jump does not match the submitted request")
            if isinstance(circuit, _DirectProduct):
                record = _sparse_ranking(coupled, gates, n, top)
            elif coupled is not None:
                # Read the actual inverse digits while the oracle draws shots.
                coordinate, factors = coupled
                if coordinate != address:
                    raise ValueError("Coupled inverse landed at a different address")
                record = _readout(factors, gates, n, 0, 0, min(top, WID_LEADERS),
                                  width // 8, address)
            else:
                support = kickback_amplitudes(circuit, n, _stream_window(budget), finished)
                if support is None:
                    return
                bits, amps = support
                if gates:
                    amps *= _apply_suffix(bits, gates, with_phase=True)
                packed = np.packbits(bits, axis=1)
                rows = {int.from_bytes(w, "big"): complex(a) for w, a in zip(packed, amps)}
                words, values = _rank_outputs(rows, n, top)
                record = _ranked_record(n, words, values)
            if record is not None and not finished.is_set():
                on_preview(record, read_run(record))
                return record

        def preview(*args):
            nonlocal preview_task
            preview_task = worker.submit(read_early, *args)
            return preview_task

        def publish(record):
            # The terminal observer sees the sealed readout before invoke
            # hands it back. Ordered shots have been generated only once.
            finished.set()
            clock.result()
            on_jump(record, read_run(record))

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="wid-clock") as worker:
            with closing(origin.invoke(progress=progress, allow_estimates=allow_estimates,
                                       jump_only=jump_only,
                                       preview=preview if on_preview is not None else None,
                                       publish=publish if allow_estimates and on_jump is not None else None,
                                       start_clock=launch)) as invocation:
                reason = None
                try:
                    position = next(invocation)
                except QASMExpansionError as exc:
                    if not jump_only or clock is None:
                        raise
                    # The address has already been published. Keep the same
                    # coordinate without retaining the compiler's traceback.
                    position = clock.result()
                    reason = f"Wid could not evaluate this program directly. {exc}"
                finished.set()
                address = clock.result()
                if preview_task is not None:
                    preview_task.result()
                yield replace(origin, register=position, tick=-1, _bits=width, unavailable=reason,
                              _coordinate=address if _tag(position) in _RANKINGS + (_OVERLAP,) else None)

    def at_tick(self, tick: int, *, progress=None):
        """Seek by integer arithmetic alone. Use terminal() to evaluate a request."""
        tick = index(tick)
        # Treat the positive end of the cycle and -1 as the same position.
        if tick != -1 and tick.bit_length() >= self.clock_bits:
            tick %= 1 << self.clock_bits
            if tick + 1 == 1 << self.clock_bits:
                tick = -1
        delta = tick - self.tick
        if not delta:
            return self
        width = self.input_bits
        position = advance(width, self.address, delta)
        return replace(self, register=position, tick=tick, _bits=width, _coordinate=None, unavailable=None)

    def jump(self) -> int:
        """Seek without evaluation, retaining the payload of an already sealed endpoint."""
        return self.at_tick(-1).register

    def first_fields(self, position: int):
        """Read the leading ranked word and its complex slot from a Wid Step record."""
        rows, amplitudes = self.raw_fields(position)
        stride = (self.qubits + 7) // 8
        word = int.from_bytes(rows[:stride], "big") >> (stride * 8 - self.qubits)
        slot = len(amplitudes) // (len(rows) // stride) if _tag(position) in _RANKINGS + _ARCHIVES else 16
        return format(word, f"0{self.qubits}b"), bytes(amplitudes[:slot])

    def raw_fields(self, position: int, *, slots=None):
        """Inspect actual stored fields, without padding absent slots with zeros."""
        if _tag(position) in _ARCHIVES:
            size, n, count, ranked, amplitudes, rows, clock = _archive_fields(position)
            if (size * 8 != self.input_bits or n != self.qubits or count > self.slots
                    or (slots is not None and count != slots)
                    or len(rows) != self.shots * ((n + 7) // 8)
                    or clock != advance(self.input_bits, self.address, -1 - self.tick)):
                raise ValueError("Wid readout does not match the submitted integer")
            return ranked, amplitudes
        if _tag(position) in _RANKINGS:
            n, count, rows, amplitudes = _ranked_fields(position)
            if n != self.qubits or count > self.slots or (slots is not None and count != slots):
                raise ValueError("Unexpected Wid ranking dimensions")
            return rows, amplitudes
        if _tag(position) not in (_END, _PROJECTED_END):
            raise ValueError("No completed readout at this Wid position")
        data = _unpack(position, _tag(position))
        size = self.input_bits // 8
        start = _LAYOUT.size
        stride = (self.qubits + 7) // 8
        count, remainder = divmod(len(data) - size - start - self.shots * stride,
                                  16 if self.shots else 16 + stride)
        stop = start + (self.shots or count) * stride
        if (remainder or not 1 <= count <= self.slots
                or _LAYOUT.unpack_from(data) != (size, self.qubits)
                or int.from_bytes(data[-size:], "big") != advance(
                    self.input_bits, self.address, -1 - self.tick)):
            raise ValueError("Wid readout does not match the submitted integer")
        if slots is not None and index(slots) != count:
            raise ValueError("Invalid number of amplitude slots")
        return data[start:stop], data[stop:-size]


def read_position(register: int, *, on_raw=None, on_jump=None, on_address=None, on_preview=None,
                  progress=None, allow_estimates=False, evaluate=True, jump_only=False,
                  saved: WidSnapshot | None = None) -> tuple[int, WidResult | None]:
    """Read a record, or jump a request and optionally evaluate it."""
    register = index(register)
    tag = _tag(register)
    if tag in _RECORDS:
        return register, read_run(register)
    if tag == _START:
        submitted = WidOracle.submit(register)
        # The request's clock does not encode the estimates switch. An exact
        # execution must never substitute a previous projected result.
        if saved is not None and saved.matches(register):
            kind = _tag(saved.register)
            reusable = jump_only if kind == _OVERLAP else (
                allow_estimates or kind in (_END, _RANKED, _RANKED_SHOTS, _SELECTED))
            if not evaluate or reusable:
                return saved.register, read_run(saved.register)
        if not evaluate:
            endpoint = submitted.at_tick(-1)
            if on_address is not None:
                on_address(endpoint.register)
            return _inspect_position(endpoint.register, endpoint, on_raw)
        published = None

        def publish(value, result):
            nonlocal published
            if result is not None:
                # Share the immutable shot tuple while isolating callback edits.
                published = value, replace(result, counts=result.counts.copy(),
                                           amplitudes=result.amplitudes.copy())
            on_jump(value, result)

        with submitted.terminal(progress=progress, allow_estimates=allow_estimates,
                                jump_only=jump_only,
                                on_address=on_address, on_preview=on_preview,
                                on_jump=publish if on_jump is not None else None) as oracle:
            if published is not None and published[0] == oracle.register:
                return published
            return _inspect_position(oracle.register, oracle, on_raw)
    # Reopening a copied request endpoint must not move it a second time.
    width = (register.bit_length() + 7) & ~7
    source = advance(width, register, 1)
    if _tag(source) == _START:
        oracle = replace(WidOracle.submit(source), register=register, tick=-1, _bits=width)
        return _inspect_position(register, oracle, on_raw, saved=saved)
    return _inspect_position(wid_jump(register), None, on_raw)


def _inspect_position(endpoint, oracle, on_raw, *, saved=None, bitstrings=None):
    if saved is not None and _tag(endpoint) not in _RECORDS:
        source = advance((endpoint.bit_length() + 7) & ~7, endpoint, 1)
        if saved.matches(source):
            endpoint = saved.register
    if _tag(endpoint) in _RECORDS:
        if bitstrings is not None:
            endpoint = select_amplitudes(endpoint, bitstrings)
        return endpoint, read_run(endpoint)
    if on_raw is not None:
        on_raw(endpoint, oracle)
    return endpoint, None


# Exponents of exp(i*pi/4). A diagonal phase affects amplitudes only.
_PHASES = {"z": 4, "cz": 4, "s": 2, "sdg": -2, "t": 1, "tdg": -1}
_ANGLE_PHASES = {"p", "phase", "u1", "cp", "cphase", "cu1", "rz", "crz", "rzz"}
_PERMUTATIONS = {"x", "cx", "ccx", "swap", "cswap"}


def _is_identity(op):
    # Only literal zero rotations are safe to remove. A 2π spin rotation
    # may have a nontrivial global phase.
    return (op.name in ("id", "i") or
            (op.name in ("u", "u3", "u1", "rx", "ry", "rz", "p") and not any(op.params)))


def _take_suffix(circuit):
    """Keep native, reversible output gates out of the interference sum."""
    instructions = circuit.instructions
    ops = instructions._invocations
    cut = len(ops)
    cost = 0
    for op in reversed(ops):
        if op.name in instructions._registry:
            break  # A user macro can shadow a built-in gate name.
        if (op.name not in _PERMUTATIONS and op.name not in _PHASES
                and op.name not in _ANGLE_PHASES and not _is_identity(op)):
            break
        if len(set(op.qubits)) != len(op.qubits):
            raise ValueError(f"Repeated wire in {op.name}")
        if op.name in _ANGLE_PHASES and not np.isfinite(op.params[0]):
            raise ValueError(f"Invalid angle in {op.name}")
        cut -= 1
        cost += _primitive_leaf_cost(op.name, len(op.params))

    if cut == len(ops):
        return ()
    # This circuit was just parsed privately from the register. Keep the
    # prefix lazy, including any user-defined gates.
    circuit.primitive_count -= cost
    circuit.instructions = _LazyInstructions(ops[:cut], instructions._registry,
                                              circuit.primitive_count)
    return tuple(op for op in ops[cut:] if not _is_identity(op))


def _apply_suffix(bits, gates, *, backward=False, with_phase=False, extended=False):
    """Update the current batch of output bits in place.

    Reverse mode recovers predecessors and the *forward* phase for the
    requested words. Each permutation here is its own inverse.
    """
    wires = bits.T
    phase = np.zeros(len(bits), dtype=np.int8) if backward or with_phase else None
    angles = None
    for op in reversed(gates) if backward else gates:
        name, qs = op.name, op.qubits
        if name in _PHASES:
            if phase is not None:
                selected = wires[qs[0]] & wires[qs[-1]]
                phase += selected.view(np.int8) * _PHASES[name]
        elif name in _ANGLE_PHASES:
            if phase is not None:
                if angles is None:
                    angles = np.zeros(len(bits))
                a, b = wires[qs[0]], wires[qs[-1]]
                if name == "rz":
                    scale = a - .5
                elif name == "crz":
                    scale = a * (b - .5)
                elif name == "rzz":
                    scale = (a ^ b) - .5
                else:
                    scale = a & b
                angles += op.params[0] * scale
        elif name in ("swap", "cswap"):
            a, b = qs[-2:]
            changed = wires[a] ^ wires[b]
            if name == "cswap":
                changed &= wires[qs[0]]
            wires[a] ^= changed
            wires[b] ^= changed
        elif name == "ccx":
            wires[qs[2]] ^= wires[qs[0]] & wires[qs[1]]
        elif name == "cx":
            wires[qs[1]] ^= wires[qs[0]]
        else:
            wires[qs[0]] ^= 1
    if phase is not None:
        if extended:
            h = uniform_scale(1)
            roots = np.array([wide.mpc(1), wide.mpc(h, h), wide.mpc(0, 1), wide.mpc(-h, h),
                              wide.mpc(-1), wide.mpc(-h, -h), wide.mpc(0, -1), wide.mpc(h, -h)])
            result = roots[phase % 8]
            if angles is not None:
                result *= np.array([wide.expj(float(angle)) for angle in angles])
            return result
        radians = (.25 * np.pi) * (phase % 8)
        if angles is not None:
            radians += angles
        return np.exp(1j * radians)


def workspace_default():
    """Workspace for packing transitions. Reopening a completed record needs none."""
    return os.environ.get("SMQ_WID_MB", os.environ.get("SMQ_TENSOR_MB", "10240"))


def _stream_source(qasm, workspace_mib, progress, *, lookup=False):
    size = int(workspace_default()) if workspace_mib is None else index(workspace_mib)
    if size < 1:
        raise ValueError("Wid Step workspace must be a positive number of MiB")
    text = qasm.removeprefix("\ufeff")
    if _is_qasm3(text):
        from .qasm3 import needs_gate_stream
        if needs_gate_stream(text, size):
            direct = _direct_product(text, size, False, progress=progress, lookup=lookup)
            if direct is None:
                direct = _oversized_readout(text, size, progress, lookup=lookup)
            if direct is not None:
                n, factors = direct
                return _DirectProduct(factors), n, (), size << 20
    circuit, n = circuit_from_qasm(qasm, workspace_mib=size)
    if circuit.qasm_mid_measurement:
        raise ValueError("Wid Step requires terminal measurements")
    return circuit, n, _take_suffix(circuit), size << 20


def iter_shots(qasm, shots, seed, *, workspace_mib=None, progress=None):
    """Use the exact oracle's draw order without constructing a shot archive."""
    from .wid_jump import leader_factors

    shots, seed = index(shots), index(seed)
    if shots < 0:
        raise ValueError("Wid shots must be nonnegative")
    if not shots:
        return
    circuit, n, gates, budget = _stream_source(qasm, workspace_mib, progress)
    factors = (circuit.factors if isinstance(circuit, _DirectProduct) else
               leader_factors(circuit, budget=budget, seed=seed, progress=progress))
    del circuit
    for bits, amps in _draw_batches(factors, gates, n, seed, shots):
        for row, amp in zip(bits, amps):
            yield (row + 48).tobytes().decode("ascii"), amp


@dataclass
class _ComponentDigits:
    """Restartable component iterator for the lazy product traversal."""
    width: int
    state: object
    uniform_h = False

    def items(self):
        if hasattr(self.state, "_blocks"):
            yield from self.state.items()
        elif hasattr(self.state, "coefficients"):
            from .wid_jump import _bits_for_words
            for word in range(1 << self.width):
                amp, = self.state.coefficients(_bits_for_words([word], self.width))
                if amp:
                    yield word, amp
        else:
            entries = self.state.items() if isinstance(self.state, dict) else enumerate(self.state)
            yield from ((word, amp) for word, amp in entries if amp)


def iter_amplitudes(qasm, *, workspace_mib=None, progress=None):
    """Yield nonzero full words from lazy inverse digits in component order."""
    from .wid_jump import _bits_for_words, _digit_factors, _iter_products, _stream_window

    circuit, n, gates, budget = _stream_source(qasm, workspace_mib, progress, lookup=True)
    window = _stream_window(budget)
    if isinstance(circuit, _DirectProduct):
        factors = [(wires, _ComponentDigits(len(wires), state)) for wires, state in circuit.factors]
        if not factors:
            yield "0"*n, 1.+0j
            return
    else:
        factors = _digit_factors(circuit, window, progress)
    del circuit
    stream = _iter_products(factors, n)
    if not gates:
        for word, value in stream:
            yield format(word, f"0{n}b"), value
        return

    # Return the first word immediately. Amortize subsequent reversible gates
    # over small batches without asking for every remaining coefficient.
    batch = 1
    limit = min(1024, max(1, window // (8*n + 512)))
    while chunk := list(islice(stream, batch)):
        words, values = zip(*chunk)
        bits = _bits_for_words(words, n)
        amps = amplitudes(values)
        amps *= _apply_suffix(bits, gates, with_phase=True, extended=amps.dtype == object)
        for row, amp in zip(bits, amps):
            yield (row + 48).tobytes().decode("ascii"), amp
        batch = min(limit, 2 * batch)


def _draw_digits(readout, bits, wires, uniforms):
    """Sweep the integer against sorted draws instead of building a CDF table."""
    if readout.total is None:
        readout.total = fsum(abs(amp)**2 for _, amp in readout.items())
        if not np.isfinite(readout.total) or not np.isclose(readout.total, 1., rtol=1e-9, atol=0):
            raise FloatingPointError(f"Wid Step probability sum is {readout.total}")
    order = uniforms.argsort()
    thresholds = uniforms[order] * readout.total
    first = 0
    mass = correction = 0.
    for word, amp in readout.items():
        # Compensate roundoff when a large number of small intervals meet.
        weight = abs(amp)**2 - correction
        new_mass = mass + weight
        correction = (new_mass - mass) - weight
        mass = new_mass
        if thresholds[first] >= mass:
            continue
        end = int(np.searchsorted(thresholds, mass, side="left"))
        row = np.frombuffer(format(word, f"0{len(wires)}b").encode("ascii"), np.uint8) - 48
        bits[np.ix_(order[first:end], wires)] = row
        if end == len(order):
            return
        first = end
    # A final threshold can round up to the total probability.
    row = np.frombuffer(format(word, f"0{len(wires)}b").encode("ascii"), np.uint8) - 48
    bits[np.ix_(order[first:], wires)] = row


def _request(register, *, with_words=False):
    qasm, shots, seed, top, *extra = json.loads(_unpack(register, _START))
    words = None
    if len(extra) == 1 and isinstance(extra[0], list):
        words = _bitstrings(extra.pop())
        if shots or top != len(words):
            raise ValueError("Invalid Wid amplitude request")
    # Older top-only inputs did not include a search budget.
    draws = extra[0] if extra else shots or 4096
    if (not isinstance(qasm, str) or any(type(x) is not int for x in (shots, seed, top, draws))
            or shots < 0 or top < 1 or draws < 1 or len(extra) > 1 or (shots and extra)):
        raise ValueError("Invalid Wid request")
    fields = qasm, shots, seed, top, draws
    return fields + (words,) if with_words else fields


def _direct_product(text, workspace_mib, rank_only, *, lookup=False, progress=None):
    """Read compact loop components or walk a chain twice from its source."""
    from .wid_jump import _OracleGroup, _WORKING_TERMS, _ROW_BYTES, WID_LEADERS, _local_unitary
    from .wid_chain import chain_readout

    if _is_qasm3(text):
        from .qasm3 import declared_qubits, iter_chain_gates, local_loop_product

        product = local_loop_product(text, workspace_mib, preserve_range=lookup)
        if product is not None:
            n, groups = product
            if lookup:
                return n, list(groups.items())
            return n, [(wires, _OracleGroup.from_state(state))
                       for wires, state in sorted(groups.items())]
        n = declared_qubits(text)
        if not rank_only:
            from .qasm3 import needs_gate_stream, wid_gates
            from .wid_frame import stream_state
            from .wid_jump import _stream_window

            # The call list may be huge even when the complete state is
            # small. Reserve space for the wire words and CDF for shots.
            window = _stream_window(workspace_mib << 20)
            if window >> n >= (56 if lookup else 192 + n) and needs_gate_stream(text, workspace_mib):
                state = stream_state(n, wid_gates(text, workspace_mib), progress)
                readout = state if lookup else _OracleGroup.from_state(state)
                return n, [(tuple(range(n)), readout)]
        operations = partial(iter_chain_gates, text, workspace_mib)
    else:
        from .qasm import iter_flat_gates

        text = _strip_qasm_comments(text)
        if "{" in text or not re.search(r"\b(?:cz|cp|cu1|rzz)\b", text, re.I):
            return None
        n = _qasm2_width(text)
        operations = partial(iter_flat_gates, text)
    if n < _WORKING_TERMS.bit_length():
        return None
    budget = min(_ROW_BYTES, (workspace_mib << 20) // 3)
    chain = chain_readout(n, operations, budget, _local_unitary, WID_LEADERS if rank_only else 0)
    if chain is not None:
        if lookup:
            return n, [(tuple(range(n)), chain)]
        return n, [(tuple(range(n)), _OracleGroup.from_chain(chain))]
    return None


def _coefficients(bits, factors, gates):
    """Read the specified output words, undoing the suffix on a private batch."""
    count, n = bits.shape
    phases = _apply_suffix(bits, gates, backward=True, extended=n >= 2*SCALE_BITS) if gates else None
    product = Product(count, n)
    unused = np.ones(n, dtype=bool)
    for wires, readout in factors:
        if not wires:
            continue
        unused[list(wires)] = False
        local = bits[:, wires]
        if hasattr(readout, "coefficients"):
            values = readout.coefficients(local)
        else:
            padding = -len(wires) % 8
            codes = [int.from_bytes(row, "big") >> padding for row in np.packbits(local, axis=1)]
            # Several global words can share the very same local coefficient.
            table = {i: readout[i] for i in dict.fromkeys(codes)}
            values = [table[i] for i in codes]
        product.multiply(values, readout if hasattr(readout, "uniform_h") else None)
    amps = product.result()
    # Unused wires are still |0>, even when a suffix later permutes them.
    amps[bits[:, unused].any(axis=1)] = 0
    return amps * phases if phases is not None else amps


def _oversized_readout(text, size_mib, progress, *, estimates=False, lookup=False):
    """Last chance for a static program that cannot use the list compiler."""
    from .qasm3 import declared_qubits, oversized_program, wid_gates
    from .wid_frame import stream_sparse
    from .wid_jump import _OracleGroup, _stream_window
    from .wid_leaders import streamed_paths

    if not oversized_program(text, size_mib):
        return None
    n = declared_qubits(text)
    operations = partial(wid_gates, text, size_mib)
    state = stream_sparse(n, operations(), _stream_window(size_mib << 20), progress)
    if state is not None:
        if lookup:
            return n, [(tuple(range(n)), Counter(state))]
        keys = sorted(state)
        group = _OracleGroup.from_stream(None)
        group._distribution(keys, n, np.array([state[k] for k in keys]))
    elif estimates:
        population = streamed_paths(n, operations, progress, fallback=True)
        group = _OracleGroup.from_stream(population, projected=True)
    else:
        from .wid_interference import _ReplayRows
        blocks = _ReplayRows(n, operations, size_mib << 20, progress)
        if lookup:
            return n, [(tuple(range(n)), blocks)]
        group = _OracleGroup.from_stream(blocks)
    return n, [(tuple(range(n)), group)]


def _requested_record(qasm, words, source, workspace_mib, jump_only, progress):
    """Read coefficients directly, never through sampled or top-k candidates."""
    from .wid_jump import _stream_window, _check, coupled_factors

    text = qasm.removeprefix("\ufeff")
    if _is_qasm3(text):
        from .qasm3 import declared_qubits
        n = declared_qubits(text)
    else:
        n = _qasm2_width(_strip_qasm_comments(text))
    _bitstrings(words, n)
    budget = workspace_mib << 20
    _check(len(words) * ((n + 7)//8 + WIDE_BYTES), budget)
    direct = _direct_product(text, workspace_mib, False, lookup=True, progress=progress)
    if direct is None and _is_qasm3(text):
        direct = _oversized_readout(text, workspace_mib, progress, lookup=True)
    gates = ()
    if direct is not None:
        n, factors = direct
    else:
        circuit, n = circuit_from_qasm(text, workspace_mib=workspace_mib, fold_repeats=jump_only)
        if circuit.qasm_mid_measurement:
            raise ValueError("Wid Step requires terminal measurements")
        gates = _take_suffix(circuit)

        def report(code, width, visits):
            progress("coefficients", 0, len(words), 0, len(words))

        # The ranked inverse exposes random-access digits. Do not call its
        # strongest() method, which would search unrelated output words.
        _, factors = coupled_factors(circuit, _stream_window(budget), source,
                                     (source.bit_length()+7) & ~7, ranked=True,
                                     progress=report if progress else None)
    packed, values = bytearray(), []
    batch = min(_draw_batch(n), max(1, budget // (8*n + 512)))
    for start in range(0, len(words), batch):
        if progress:
            progress("coefficients", start, len(words), start, len(words))
        chunk = words[start:start+batch]
        bits = np.frombuffer("".join(chunk).encode("ascii"), np.uint8).reshape(-1, n) - 48
        packed.extend(np.packbits(bits, axis=1).tobytes())
        values.extend(_coefficients(bits, factors, gates))
    return _ranked_record(n, bytes(packed), amplitudes(values), requested=True)


def _source_top(text, size_mib, top, jump_only, progress, *, estimate=None, general=False):
    from .wid_jump import _WORKING_TERMS, WID_LEADERS, _stream_window
    from .wid_leaders import macro_reader, source_leaders, streamed_paths

    indexed = _is_qasm3(text)
    if indexed:
        from .qasm3 import declared_qubits, indexed_gates, wid_gates
        n = declared_qubits(text)
        operations = partial(indexed_gates, text, size_mib)
        if operations() is None:
            if not general:
                return None
            operations = partial(wid_gates, text, size_mib)
        elif general and estimate is None:
            return None  # The indexed stream already tried exact ranking.
    else:
        from .qasm import gate_reader
        text = _strip_qasm_comments(text)
        n = _qasm2_width(text)
        operations = gate_reader(text, macro_reader)
    # Leave small, draw-based requests on their existing seeded path.
    if not (jump_only or indexed or "{" in text) and n < _WORKING_TERMS.bit_length():
        return None
    result = source_leaders(n, operations, min(top, WID_LEADERS),
                            _stream_window(size_mib << 20), progress,
                            allow_ties=jump_only or indexed or "{" in text)
    if result is None and estimate is not None and n * (1024 + n) <= (size_mib << 20):
        population = streamed_paths(n, operations, progress)
        if population is not None:
            seed, draws = estimate
            rng = np.random.default_rng(seed % (1 << 64))
            record = _path_ranking(rng, tuple(range(n)), population, (), n, top, draws)
            return _DirectRanking(record), n
    if result is None:
        return None
    bits, values = result
    packed = np.packbits(bits, axis=1).tobytes()
    return _DirectRanking(_ranked_record(n, packed, values)), n


def _program(register, workspace_mib, *, jump_only=False, progress=None, direct_top=False,
             allow_estimates=False):
    qasm, shots, seed, top, draws, words = _request(register, with_words=True)
    size_mib = int(workspace_default()) if workspace_mib is None else index(workspace_mib)
    if size_mib < 1:
        raise ValueError("Wid Step workspace must be a positive number of MiB")
    if words:
        record = _requested_record(qasm, words, register, size_mib, jump_only, progress)
        return _DirectRanking(record), len(words[0]), 0, seed, top, size_mib << 20, draws
    text = qasm.removeprefix("\ufeff")
    compact = direct_top and not shots
    if compact:
        estimate = (seed, draws) if jump_only and allow_estimates else None
        ranked = _source_top(text, size_mib, top, jump_only, progress, estimate=estimate)
        if ranked is not None:
            record, n = ranked
            return record, n, 0, seed, top, size_mib << 20, draws
    stream = False
    if direct_top and _is_qasm3(text):
        from .qasm3 import needs_gate_stream
        stream = needs_gate_stream(text, size_mib)
    if jump_only or stream or (compact and _is_qasm3(text)):
        product = _direct_product(text, size_mib, not shots, progress=progress)
        if product is not None:
            n, factors = product
            return _DirectProduct(factors), n, shots, seed, top, size_mib << 20, draws
        if jump_only and _is_qasm3(text):
            from .qasm3 import WorkOverlap, symmetric_peaks
            from .wid_jump import WID_LEADERS, _WORKING_TERMS

            peaks = symmetric_peaks(text, size_mib, min(top, WID_LEADERS), allow_overlap=True)
            if isinstance(peaks, WorkOverlap):
                record = _overlap_record(peaks.ket, peaks.value)
                return _DirectRanking(record), len(peaks.ket), 0, seed, top, size_mib << 20, draws
            if peaks is not None:
                n, words, coefficients, width = peaks
                # Preserve the regular shot sampler when its complete input
                # support fits. A peak by itself cannot supply shot counts.
                if not shots or width >= _WORKING_TERMS.bit_length():
                    record = _ranked_record(n, words, coefficients)
                    return _DirectRanking(record), n, 0, seed, top, size_mib << 20, draws
        if compact and stream:
            ranked = _source_top(text, size_mib, top, jump_only, progress, general=True,
                                 estimate=(seed, draws) if allow_estimates else None)
            if ranked is not None:
                record, n = ranked
                return record, n, 0, seed, top, size_mib << 20, draws
        if stream:
            result = _oversized_readout(text, size_mib, progress, estimates=allow_estimates)
            if result is not None:
                n, factors = result
                return _DirectProduct(factors), n, shots, seed, top, size_mib << 20, draws
    circuit, n = circuit_from_qasm(qasm, workspace_mib=size_mib, fold_repeats=jump_only)
    if circuit.qasm_mid_measurement:
        raise ValueError("Wid Step requires terminal measurements")
    return circuit, n, shots, seed, top, size_mib << 20, draws


def execute_run(register: int, *, workspace_mib=None, progress_cb=None, sample_progress_cb=None,
                gate_cb=None, counts_cb=None, rank_shots=False) -> int:
    """Explicit reference with a separate circuit inverse and address step."""
    register = index(register)
    if _tag(register) in _RECORDS:
        _unpack(register, _tag(register))
        return register
    from .wid_jump import jump_factors

    circuit, n, shots, seed, top, budget, draws = _program(register, workspace_mib)
    if isinstance(circuit, _DirectRanking):
        return circuit.register
    gate_count = circuit.primitive_count
    gates = _take_suffix(circuit)
    factors = jump_factors(circuit, budget, progress_cb, gate_cb, ranked=shots == 0 or rank_shots)
    del circuit
    size = (register.bit_length() + 7) // 8
    address = advance(8 * size, register, -1)
    if rank_shots:
        return _sample_ranked(factors, gates, n, shots, seed, top, draws, size, address, reference=True)
    return _readout(factors, gates, n, shots, seed, top, size, address,
                    gate_count, sample_progress_cb, counts_cb)


def _rank_outputs(candidates, n, limit):
    """Choose the strongest distinct words from sparse or sampled outputs."""
    from .wid_jump import WID_LEADERS, _select_leaders

    # Preserve the original Born amplitudes, even when the winning rows
    # account for only a tiny fraction of the full distribution.
    rows = [(-abs(amp), word, amp) for word, amp in candidates.items()]
    if not rows:
        raise FloatingPointError("Wid drew no nonzero outputs")
    best = _select_leaders(rows, min(limit, WID_LEADERS))
    stride = (n + 7) // 8
    words = b"".join(word.to_bytes(stride, "big") for _, word, _ in best)
    return words, amplitudes([amp for _, _, amp in best])


def _probable_half_cutoff(bits, magnitudes):
    """Estimate the median over basis words from probability-weighted draws.

    For X drawn with probability p, E[1{p(X) >= t} / (2**n * p(X))]
    counts the fraction of all words above t, for t > 0. Scaling amplitudes
    before squaring keeps the estimate usable beyond 1024 wires.
    """
    n = bits.shape[1]
    extended = magnitudes.dtype == object
    finite = (all(wide.isfinite(x) for x in magnitudes) if extended
              else np.isfinite(magnitudes).all())
    if not finite or not np.any(magnitudes):
        raise FloatingPointError("Cannot estimate the Wid probability cutoff from these amplitudes.")
    # If the pilot covers the entire basis, each distinct word has one vote.
    if n < len(magnitudes).bit_length():
        _, first = np.unique(np.packbits(bits, axis=1), axis=0, return_index=True)
        if len(first) == 1 << n:
            middle = len(first) // 2
            return np.partition(magnitudes[first], middle)[middle]
    ordered = np.sort(magnitudes)[::-1]
    if extended:
        total = wide.zero
        unit = wide.ldexp(1, -n)
        for magnitude in ordered:
            if not magnitude:
                break
            total += unit / (magnitude * magnitude)
            if total >= len(ordered) / 2:
                return magnitude
        return wide.zero
    with np.errstate(divide="ignore", over="ignore"):
        weights = (1. / np.ldexp(ordered, n // 2))**2
    if n % 2:
        weights *= .5
    rank = np.searchsorted(np.cumsum(weights), len(ordered) / 2)
    # Sparse output can have fewer than half the basis words populated.
    return ordered[rank] if rank < len(ordered) else 0.


def _sparse_products(factors, n, top):
    """Combine independent, fully evolved groups without a joint state table."""
    from .wid_jump import WID_LEADERS, _bits_for_words, _select_leaders

    limit = min(top, WID_LEADERS)
    best = [(-1., 0, 1.+0j)]
    uniform_bits = 0
    for wires, group in factors:
        local = []
        uniform = n >= 2 * SCALE_BITS and group.uniform_h
        uniform_bits += uniform
        for i in np.argsort(-np.abs(group.amplitudes), kind="stable")[:limit]:
            word = sum(1 << (n - 1 - q) for q, bit in zip(wires, group.words[i]) if bit)
            local.append((word, 1. if uniform else group.amplitudes[i]))
        # A discarded prefix has at least 'limit' stronger or equally strong
        # alternatives for every continuation. The suffix only permutes and
        # phases words, so no discarded term can interfere with a winner.
        if any(0 < abs(a) < PROMOTE for _, _, a in best) or any(0 < abs(b) < PROMOTE for _, b in local):
            local = [(y, wide.mpc(b)) for y, b in local]
        best = _select_leaders(((-abs(z), x | y, z) for _, x, a in best
                                for y, b in local for z in (a*b,)), limit)
    bits = _bits_for_words([word for _, word, _ in best], n)
    values = amplitudes([amp for _, _, amp in best])
    return bits, values * uniform_scale(uniform_bits) if uniform_bits else values


def _sparse_ranking(factors, gates, n, top):
    """Rank complete local supports or proven local leaders before readout."""
    from .wid_jump import WID_LEADERS

    if any(group.projected or (group.basis is not None and
                               not hasattr(group.basis, "leaders") and
                               getattr(group.basis, "ranked", None) is None)
           for _, group in factors):
        return None
    for _, group in factors:
        if hasattr(group.basis, "leaders") and not hasattr(group, "words"):
            group.words, group.amplitudes = group.basis.leaders(min(top, WID_LEADERS))
    count = 1
    for _, group in factors:
        count *= len(group.words)
        if count > _draw_batch(n):
            bits, amps = _sparse_products(factors, n, top)
            break
    else:
        # Keep all ties until the final readout when the product fits.
        index = np.arange(count)
        bits = np.zeros((count, n), np.uint8)
        product = Product(count, n)
        for wires, group in factors:
            index, local = np.divmod(index, len(group.words))
            bits[:, wires] = group.words[local]
            product.multiply(group.amplitudes[local], group)
        amps = product.result()

    if gates:
        amps *= _apply_suffix(bits, gates, with_phase=True, extended=amps.dtype == object)
    candidates = {int.from_bytes(row, "big"): amp
                  for row, amp in zip(np.packbits(bits, axis=1), amps)}
    words, values = _rank_outputs(candidates, n, top)
    return _ranked_record(n, words, values)


def _path_ranking(rng, wires, basis, gates, n, top, draws):
    """Keep only distinct winners of the bounded conditional path searches."""
    from .wid_jump import WID_LEADERS

    limit = min(top, WID_LEADERS)
    batch = _draw_batch(n)
    candidates = {}
    for start in range(0, draws, batch):
        uniforms = rng.random(min(batch, max(256, draws-start)))
        for local, amps in basis.candidate_blocks(rng, uniforms, limit):
            bits = np.zeros((len(local), n), np.uint8)
            bits[:, wires] = local
            if gates:
                amps *= _apply_suffix(bits, gates, with_phase=True, extended=amps.dtype == object)
            for row, amp in zip(np.packbits(bits, axis=1), amps):
                candidates[int.from_bytes(row, "big")] = amp
            if len(candidates) > limit:
                ranked = sorted(candidates, key=lambda w: abs(candidates[w]), reverse=True)
                candidates = {word: candidates[word] for word in ranked[:limit]}
    words, values = _rank_outputs(candidates, n, limit)
    return _ranked_record(n, words, values, projected=True)


def _seeded_record(factors, gates, n, shots, seed, top, draws, size, address, *, packed_digits,
                   jump_only=False):
    """Reconstruct the oracle record from packed digits or bounded group distributions."""
    from .wid_jump import _bits_for_words, _draw_indices, _PathPopulation

    if not shots and not packed_digits:
        ranking = _sparse_ranking(factors, gates, n, top)
        if ranking is not None:
            return ranking

    # Equal programs share digits, but every group has its own RNG column.
    tables = {}
    if packed_digits:
        for wires, digits in factors:
            if wires and digits not in tables:
                keys, values = zip(*digits.items())
                amps = amplitudes(values)
                tables[digits] = (_bits_for_words(keys, len(wires)), amps,
                                  np.cumsum(np.abs(amps)**2, dtype=float))

    rng = np.random.default_rng(seed % (1 << 64))
    projected = not packed_digits and any(group.projected for _, group in factors)
    probable_half = projected and any(isinstance(group.basis, _PathPopulation) for _, group in factors)
    if jump_only and not shots and probable_half and len(factors) == 1:
        wires, group = factors[0]
        return _path_ranking(rng, wires, group.basis, gates, n, top, draws)
    cutoff = None
    archive = bytearray()
    candidates = {}
    stride = (n + 7) // 8
    # Conditional groups consume extra random numbers between batches.
    # Match the oracle's boundaries and reuse the same population throughout.
    batch = _draw_batch(n, packed_digits)
    remaining = draws
    while remaining:
        rows = min(batch, max(256, remaining) if probable_half else remaining)
        uniforms = rng.random((rows, len(factors)))
        bits = np.zeros((rows, n), np.uint8)
        product = Product(rows, n)
        for j, (wires, group) in enumerate(factors):
            if not wires:
                continue
            if packed_digits:
                words, coefficients, cdf = tables[group]
                chosen = _draw_indices(cdf, uniforms[:, j])
                bits[:, wires] = words[chosen]
                product.multiply(coefficients[chosen], group)
            else:
                local, values = group.draw(rng, uniforms[:, j])
                bits[:, wires] = local
                product.multiply(values, group)
        amps = product.result()
        if gates:
            amps *= _apply_suffix(bits, gates, with_phase=True, extended=amps.dtype == object)
        if probable_half:
            # Condition the joint word, once, after all groups interfere. The
            # proposals already carry Born weights. Keep ties and draw fresh
            # proposals to replace rejections without cloning the winners.
            magnitudes = np.abs(amps)
            if cutoff is None:
                cutoff = _probable_half_cutoff(bits, magnitudes)
                # A phase-only suffix can move ties by a few ulps.
                cutoff *= 1 - 16 * np.finfo(float).eps
            keep = np.flatnonzero(magnitudes >= cutoff)[:remaining]
            if not len(keep):
                continue
            bits, amps = bits[keep], amps[keep]
        remaining -= len(amps)
        packed = np.packbits(bits, axis=1)
        if shots:
            archive.extend(memoryview(packed).cast("B"))
        # Keep every shot in order. Only distinct final words need ranking.
        _, first = np.unique(packed if stride == 1 else packed.view(f"V{stride}"), return_index=True)
        for i in first:
            candidates.setdefault(int.from_bytes(packed[i], "big"), amps[i])
    return _finish_ranked(candidates, archive, n, top, size, address,
                          projected=projected, probable_half=probable_half)


def _draw_batch(n, packed_digits=False):
    return min(65536 if packed_digits else 4096, max(1, (1 << 22) // max(n, 1)))


def _draw_batches(factors, gates, n, seed, draws, *, reference=False):
    """Generate joint draws in bounded batches, applying the full output suffix."""
    rng = np.random.default_rng(seed % (1 << 64))
    batch = _draw_batch(n)
    for start in range(0, draws, batch):
        rows = min(batch, draws - start)
        bits = np.zeros((rows, n), np.uint8)
        product = Product(rows, n)
        uniforms = rng.random((rows, len(factors)))
        for j, (wires, group) in enumerate(factors):
            if not wires:
                continue
            if reference:
                _draw_digits(group, bits, wires, uniforms[:, j])
                packed = np.packbits(bits[:, wires], axis=1)
                product.multiply([group[int.from_bytes(w, "big") >> (-len(wires) % 8)] for w in packed], group)
            else:
                local, values = group.draw(rng, uniforms[:, j])
                bits[:, wires] = local
                product.multiply(values, group)
        amps = product.result()
        if gates:
            amps *= _apply_suffix(bits, gates, with_phase=True, extended=amps.dtype == object)
        yield bits, amps


def _sample_ranked(factors, gates, n, shots, seed, top, draws, size, address, *, reference=False):
    """Draw from the joint output distribution, then rank complete bitstrings."""
    projected = not reference and any(group.projected for _, group in factors)
    archive = bytearray()
    candidates = {}
    for bits, amps in _draw_batches(factors, gates, n, seed, draws, reference=reference):
        packed = np.packbits(bits, axis=1)
        if shots:
            archive.extend(packed.tobytes())
        for row, amp in zip(packed, amps):
            candidates.setdefault(int.from_bytes(row, "big"), amp)
    return _finish_ranked(candidates, archive, n, top, size, address, projected=projected)


def _finish_ranked(candidates, archive, n, top, size, address, *, projected, probable_half=False):
    words, amps = _rank_outputs(candidates, n, top)
    # Only final serialization needs the clock. Even a very short run
    # must publish its early position before handing off the answers.
    if callable(address):
        address = address()
    if not archive:
        return _ranked_record(n, words, amps, projected=projected, probable_half=probable_half)
    return _archive_record(n, size, words, amps, archive, address, projected, probable_half)


def _archive_record(n, size, words, amps, archive, address, projected, probable_half=False):
    field, values = encode_coefficients(amps)
    payload = _ARCHIVE_LAYOUT.pack(size, n, field) + words + values
    tag = _PROJECTED_RANKED_SHOTS if projected else _RANKED_SHOTS
    return _pack(_HALF_RANKED_SHOTS if probable_half else tag,
                 payload + archive + address.to_bytes(size, "big"))


def _readout(factors, gates, n, shots, seed, top, size, address,
             gate_count=0, sample_progress_cb=None, counts_cb=None, *, projected=False):
    """Read probability leaders directly or generate the requested seeded shots."""
    if shots == 0:
        from .wid_jump import strongest_products
        ranked = strongest_products(factors, n, top)
        if not ranked:
            raise FloatingPointError("The Wid register contains no nonzero amplitudes")
        # A reversible suffix bijectively maps words and preserves all magnitudes.
        # Transform only the winners and keep their original (unnormalized) phases.
        stride = (n + 7) // 8
        packed = b"".join(word.to_bytes(stride, "big") for word, _ in ranked)
        rows = np.unpackbits(np.frombuffer(packed, np.uint8).reshape(-1, stride), axis=1)[:, -n:]
        amps = amplitudes([amp for _, amp in ranked])
        if gates:
            amps *= _apply_suffix(rows, gates, with_phase=True, extended=amps.dtype == object)
        return _ranked_record(n, np.packbits(rows, axis=1, bitorder="big").tobytes(), amps, projected=projected)

    data = bytearray(8 + _LAYOUT.size)
    rng = np.random.default_rng(seed % (1 << 64))
    observed = Counter()
    if sample_progress_cb:
        sample_progress_cb(0, shots)
    # Preserve shot-major seeded draws while bounding the random buffer.
    batch = min(1024, max(1, 65536 // len(factors)))
    for start in range(0, shots, batch):
        rows = min(batch, shots - start)
        bits = np.zeros((rows, n), np.uint8)
        uniforms = rng.random((rows, len(factors)))
        for j, (wires, readout) in enumerate(factors):
            if wires:
                _draw_digits(readout, bits, wires, uniforms[:, j])
        del uniforms
        if gates:
            _apply_suffix(bits, gates)
        observed.update(_counts_from_bits(bits))
        data.extend(memoryview(np.packbits(bits, axis=1, bitorder="big")).cast("B"))
        del bits
        if sample_progress_cb:
            sample_progress_cb(start + rows, shots)
    counts = dict(sorted(observed.items(), key=lambda item: (-item[1], item[0])))
    del observed
    if counts_cb is not None:
        counts_cb(n, gate_count, counts)
    words = list(islice(counts, min(top, len(counts))))
    source = np.frombuffer("".join(words).encode("ascii"), np.uint8).reshape(-1, n) - 48
    amps = _coefficients(source, factors, gates)
    if amps.dtype == object:
        ranked = b"".join((int(w, 2) << (-n % 8)).to_bytes((n+7)//8, "big") for w in words)
        return _archive_record(n, size, ranked, amps, data[8 + _LAYOUT.size:], address, projected)
    data.extend(amps.astype(">c16").tobytes())
    return _seal(data, size, n, address, projected=projected)


def _seal(data, size, n, address, *, projected=False):
    _LAYOUT.pack_into(data, 8, size, n)
    data.extend(address.to_bytes(size, "big"))
    data[:4] = _PROJECTED_END if projected else _END
    struct.pack_into(">I", data, 4, crc32(memoryview(data)[8:]))
    return int.from_bytes(data, "big")


def _overlap_record(ket, value):
    """Use a distinct record type so a plus sign can never be read as a one."""
    mask = np.packbits([q == "+" for q in ket]).tobytes()
    field, data = encode_coefficients([value])
    return _pack(_OVERLAP, _LAYOUT.pack(len(ket), field) + mask + data)


def _ranked_record(n, packed_rows, amps, *, projected=False, probable_half=False, requested=False):
    """Seal only the selected words and their complex coefficients, in rank order."""
    count = len(amps)
    if not count or len(packed_rows) != count * ((n + 7) // 8):
        raise ValueError("Invalid number of ranked states")
    field, values = encode_coefficients(amps)
    data = _LAYOUT.pack(n, field) + packed_rows + values
    if requested:
        return _pack(_SELECTED, data)
    tag = _PROJECTED_RANKED if projected else _RANKED
    return _pack(_HALF_RANKED if probable_half else tag, data)


def _archive_fields(register):
    """The oracle stores the ranking first, then ordered shots and the input clock."""
    data = _unpack(register, _tag(register))
    if len(data) < _ARCHIVE_LAYOUT.size:
        raise ValueError("Truncated Wid shot archive")
    size, n, field = _ARCHIVE_LAYOUT.unpack_from(data)
    count, slot = coefficient_layout(field)
    stride = (n + 7) // 8
    start = _ARCHIVE_LAYOUT.size
    stop = start + count * stride
    end = stop + count * slot
    if (not size or not n or not count or end + size >= len(data)
            or (len(data) - size - end) % stride):
        raise ValueError("Invalid Wid shot archive dimensions")
    return (size, n, count, data[start:stop], data[stop:end], data[end:-size],
            int.from_bytes(data[-size:], "big"))


def _ranked_fields(register):
    tag = _tag(index(register))
    if tag in _ARCHIVES:
        return _archive_fields(register)[1:5]
    if tag not in _RANKINGS:
        raise ValueError("Expected a ranked Wid record")
    data = _unpack(register, tag)
    if len(data) < _LAYOUT.size:
        raise ValueError("Truncated Wid ranking")
    n, field = _LAYOUT.unpack_from(data)
    count, slot = coefficient_layout(field)
    stop = _LAYOUT.size + count * ((n + 7) // 8)
    if not n or not count or stop + count * slot != len(data):
        raise ValueError("Invalid Wid ranking dimensions")
    return n, count, data[_LAYOUT.size:stop], data[stop:]


def read_top(register, limit=16):
    """Read the leading entries as stored. No circuit, sorting or sampling."""
    return _decode_ranking(*_ranked_fields(register), limit)


def select_amplitudes(register, bitstrings):
    """Copy explicitly stored coefficients to a new record in the requested order."""
    tag = _tag(index(register))
    if tag in (_RANKED, _RANKED_SHOTS, _SELECTED):
        # Modern archives store the coefficients separately from the shots.
        stored = read_top(register, limit=None)
    elif tag == _END:
        stored = read_run(register).amplitudes
    elif tag in _RECORDS:
        raise ValueError("This record contains estimates or an overlap. Supply the circuit for exact amplitudes.")
    else:
        raise ValueError("Expected a completed Wid record")
    n = len(next(iter(stored)))
    words = _bitstrings(bitstrings, n)
    for word in words:
        if word not in stored:
            raise ValueError(f"Amplitude for {word} is absent from this record. Supply the original circuit.")
    packed = b"".join((int(w, 2) << (-n % 8)).to_bytes((n+7)//8, "big") for w in words)
    values = amplitudes([stored[w] for w in words])
    return _ranked_record(n, packed, values, requested=True)


def _decode_ranking(n, count, rows, amplitudes, limit=None):
    k = count if limit is None else min(count, index(limit))
    if k < 1:
        raise ValueError("Top states must be positive")
    stride = (n + 7) // 8
    result = {}
    for i, amp in enumerate(decode_coefficients(amplitudes, count, k)):
        word = int.from_bytes(rows[i*stride:(i+1)*stride], "big") >> (8*stride - n)
        result[format(word, f"0{n}b")] = amp
    if len(result) != k:
        raise ValueError("Duplicate Wid ranked states")
    return result


def read_run(register: int) -> WidResult:
    """Recover a completed run without a circuit, checkpoint, RNG or simulation."""
    tag = _tag(index(register))
    if tag == _OVERLAP:
        data = _unpack(register, tag)
        if len(data) < _LAYOUT.size:
            raise ValueError("Truncated Wid overlap")
        n, field = _LAYOUT.unpack_from(data)
        count, slot = coefficient_layout(field)
        end = _LAYOUT.size + (n + 7) // 8
        if not n or count != 1 or len(data) != end + slot:
            raise ValueError("Invalid Wid overlap dimensions")
        mask = np.unpackbits(np.frombuffer(data[_LAYOUT.size:end], dtype=np.uint8), count=n)
        ket = "".join("+" if q else "0" for q in mask)
        value, = decode_coefficients(data[end:], 1, 1)
        return WidResult("", 0, 1, (), {}, {}, overlap=(ket, value))
    if tag in _RANKINGS:
        amplitudes = read_top(register, limit=None)
        return WidResult("", 0, len(amplitudes), (), {}, amplitudes,
                         tag in (_PROJECTED_RANKED, _HALF_RANKED), tag == _HALF_RANKED,
                         requested=tag == _SELECTED)
    if tag in _ARCHIVES:
        size, n, count, ranked, values, packed, clock = _archive_fields(register)
        start = advance(8 * size, clock, 1)
        qasm, shots, seed, top = json.loads(_unpack(start, _START))
        stride = (n + 7) // 8
        if (not isinstance(qasm, str) or any(type(x) is not int for x in (shots, seed, top))
                or len(packed) != shots * stride or count > top):
            raise ValueError("Invalid Wid shot archive parameters")
        padding = 8 * stride - n
        if stride == 1:
            # Decode each possible byte once, even for millions of shots.
            codes = np.frombuffer(packed, np.uint8) >> padding
            labels = np.array([format(i, f"0{n}b") for i in range(1 << n)], dtype=object)
            words = tuple(labels[codes])
            hist = np.bincount(codes)
            counts = {labels[i]: int(hist[i]) for i in hist.nonzero()[0]}
        else:
            words = tuple(format(int.from_bytes(packed[i:i+stride], "big") >> padding,
                                 f"0{n}b") for i in range(0, len(packed), stride))
            counts = Counter(words)
        counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
        amps = _decode_ranking(n, count, ranked, values)
        return WidResult(qasm, seed, top, words, counts, amps, tag != _RANKED_SHOTS, tag == _HALF_RANKED_SHOTS)
    if tag not in (_END, _PROJECTED_END):
        raise ValueError("Expected a completed Wid record")
    data = _unpack(register, tag)
    if len(data) < _LAYOUT.size:
        raise ValueError("Truncated Wid result")
    size, n = _LAYOUT.unpack_from(data)
    if not 0 < size < len(data) - _LAYOUT.size or not n:
        raise ValueError("Invalid Wid result dimensions")
    start = advance(8 * size, int.from_bytes(data[-size:], "big"), 1)
    qasm, shots, seed, top = json.loads(_unpack(start, _START))
    if (not isinstance(qasm, str) or not qasm.strip()
            or any(type(x) is not int for x in (shots, seed, top)) or shots < 0 or top < 1):
        raise ValueError("Invalid Wid result parameters")
    stride = (n + 7) // 8
    rows = shots
    if shots == 0:
        rows, remainder = divmod(len(data) - size - _LAYOUT.size, stride + 16)
        if remainder or not 1 <= rows <= top:
            raise ValueError("Invalid Wid ranked record")
    stop = _LAYOUT.size + rows * stride
    if stop > len(data) - size:
        raise ValueError("Truncated Wid shots")
    padding = stride * 8 - n
    fmt = f"0{n}b"
    words = tuple(format(int.from_bytes(data[i:i+stride], "big") >> padding, fmt)
                  for i in range(_LAYOUT.size, stop, stride))
    if shots:
        counts = dict(sorted(Counter(words).items(), key=lambda item: (-item[1], item[0])))
        ranked = list(islice(counts, min(top, len(counts))))
    else:
        if len(set(words)) != rows:
            raise ValueError("Duplicate Wid ranked states")
        counts, ranked, words = {}, words, ()
    if stop + 16 * len(ranked) != len(data) - size:
        raise ValueError("Invalid Wid amplitude data")
    values = np.frombuffer(data, ">c16", count=len(ranked), offset=stop)
    return WidResult(qasm, seed, top, words, counts, dict(zip(ranked, values.tolist())),
                     tag == _PROJECTED_END)
