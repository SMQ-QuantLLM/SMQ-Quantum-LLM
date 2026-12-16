"""Wid clock positions and self-contained terminal circuit records."""

from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import islice
import json
import os
import re
from math import fsum
from operator import index
import struct
from zlib import crc32

import numpy as np

from .evaluation import _counts_from_bits
from .qasm import _LazyInstructions, _primitive_leaf_cost, _strip_qasm_comments, circuit_from_qasm
from .wid_field import advance


_START = b"WID\x01"
_END = b"WID\x02"
_RANKED = b"WID\x04"  # qubits, count, ranked words, complex amplitudes
_PROJECTED_END = b"WID\x05"
_PROJECTED_RANKED = b"WID\x06"
_RANKED_SHOTS = b"WID\x07"
_PROJECTED_RANKED_SHOTS = b"WID\x08"
_RANKINGS = (_RANKED, _PROJECTED_RANKED)
_ARCHIVES = (_RANKED_SHOTS, _PROJECTED_RANKED_SHOTS)
_RECORDS = (_END, _PROJECTED_END) + _RANKINGS + _ARCHIVES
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
    amplitudes: dict[str, complex]
    projected: bool = False

    @property
    def top_only(self):
        return not self.shots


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


def encode_run(qasm: str, shots: int = 1024, seed: int = 42, top: int = 16, *,
               top_only: bool = False) -> int:
    """Encode a shot request, or use a zero-shot record for direct probability ranking."""
    shots, seed, top = map(index, (shots, seed, top))
    if top_only:
        shots, seed = 0, 0
    if not isinstance(qasm, str) or not qasm.strip() or (not top_only and shots < 1) or top < 1:
        raise ValueError("Expected OpenQASM text and positive shots and top")
    data = json.dumps([qasm, shots, seed, top], ensure_ascii=False).encode("utf-8")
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
    if tag in _RANKINGS:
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

    @classmethod
    def submit(cls, register: int):
        register = index(register)
        _unpack(register, _START)  # Validate the envelope without parsing the program.
        return cls(register)

    declare = submit

    @cached_property
    def _dimensions(self):
        source = self.at_tick(0).register
        qasm, shots, _, top = json.loads(_unpack(source, _START))
        if (not isinstance(qasm, str) or type(shots) is not int or type(top) is not int
                or shots < 0 or top < 1):
            raise ValueError("Invalid Wid request")
        declarations = re.findall(
            r"\bqreg\s+[A-Za-z_]\w*\s*\[\s*(\d+)\s*\]\s*;", _strip_qasm_comments(qasm))
        n = sum(map(int, declarations))
        if not n or any(int(size) == 0 for size in declarations):
            raise ValueError("Expected positive qreg widths")
        # The probability ranking is independent of the number of draws.
        slots = top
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
        return self.register & ((1 << self.input_bits) - 1)

    @property
    def width(self):
        """Maximum completed record width, independent of the workspace."""
        rows = (self.shots + self.slots) * ((self.qubits + 7) // 8)
        header = _ARCHIVE_LAYOUT.size if self.shots else _LAYOUT.size
        return (self.input_bits if self.shots else 0) + 8 * (8 + header + rows + 16 * self.slots)

    def evolve(self) -> int:
        """Forward reference, invoked only when explicitly requested."""
        return execute_run(self.at_tick(0).register, rank_shots=True)

    def invoke(self, *, progress=None):
        """Rank final probabilities before any draws and hand off one integer."""
        from .wid_jump import WID_LEADERS, leader_factors

        if self.tick:
            raise ValueError("Invoke the Wid oracle at tick zero")
        source = self.register
        circuit, n, shots, seed, top, _ = _program(source, None)
        gates = _take_suffix(circuit)
        factors = leader_factors(circuit)
        del circuit
        limit = min(top, WID_LEADERS)
        ranking = _rank_outputs(factors, gates, n, limit)
        projected = any(view.projected for _, view in factors)
        value = _readout(factors, gates, n, shots, seed, limit, self.input_bits // 8,
                         source, projected=projected, ranking=ranking)
        del factors, gates, ranking
        # A shot archive already has a source field. Only the ranked form
        # needs a temporary clock field, removed on export.
        yield value if shots else (value << self.input_bits) | source

    @contextmanager
    def terminal(self, *, progress=None):
        """Keep the oracle suspended after its bounded update through readout."""
        origin = self.at_tick(0) if self.tick else self
        with closing(origin.invoke(progress=progress)) as invocation:
            operand = next(invocation)
            position, address = wid_jump(operand, width=origin.input_bits, coupled=True,
                                         with_address=True)
            yield replace(origin, register=position, tick=-1, _bits=origin.input_bits,
                          _coordinate=address if _tag(position) in _RANKINGS else None)

    def at_tick(self, tick: int, *, progress=None):
        """Seek directly in virtual time. No intervening ticks are dispatched."""
        tick = index(tick)
        # Treat the positive end of the cycle and -1 as the same position.
        if tick != -1 and tick.bit_length() >= self.clock_bits:
            tick %= 1 << self.clock_bits
            if tick + 1 == 1 << self.clock_bits:
                tick = -1
        delta = tick - self.tick
        if not delta:
            return self
        if tick == -1:
            with self.terminal(progress=progress) as endpoint:
                return endpoint
        width = self.input_bits
        position = advance(width, self.address, delta)
        return replace(self, register=position, tick=tick, _bits=width, _coordinate=None)

    def jump(self) -> int:
        """Integer-only interface to the oracle clock."""
        return self.at_tick(-1).register

    def first_fields(self, position: int):
        """Read the first row and first complex slot without unpacking the array."""
        rows, amplitudes = self.raw_fields(position)
        stride = (self.qubits + 7) // 8
        word = int.from_bytes(rows[:stride], "big") >> (stride * 8 - self.qubits)
        return format(word, f"0{self.qubits}b"), bytes(amplitudes[:16])

    def raw_fields(self, position: int, *, slots=None):
        """Inspect actual stored fields, without padding absent slots with zeros."""
        if _tag(position) in _ARCHIVES:
            size, n, count, _, amplitudes, rows, clock = _archive_fields(position)
            if (size * 8 != self.input_bits or n != self.qubits or count > self.slots
                    or (slots is not None and count != slots)
                    or len(rows) != self.shots * ((n + 7) // 8)
                    or clock != advance(self.input_bits, self.address, -1 - self.tick)):
                raise ValueError("Wid readout does not match the submitted integer")
            return rows, amplitudes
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


def read_position(register: int, *, on_raw=None, progress=None) -> tuple[int, WidResult | None]:
    """Submit, receive the oracle update, step back once and inspect its record."""
    register = index(register)
    tag = _tag(register)
    if tag in _RECORDS:
        return register, read_run(register)
    if tag == _START:
        submitted = WidOracle.submit(register)
        with submitted.terminal(progress=progress) as oracle:
            return _inspect_position(oracle.register, oracle, on_raw)
    # Reopening a copied request endpoint must not move it a second time.
    width = (register.bit_length() + 7) & ~7
    source = advance(width, register, 1)
    if _tag(source) == _START:
        oracle = replace(WidOracle.submit(source), register=register, tick=-1, _bits=width)
        return _inspect_position(register, oracle, on_raw)
    return _inspect_position(wid_jump(register), None, on_raw)


def _inspect_position(endpoint, oracle, on_raw):
    if _tag(endpoint) in _RECORDS:
        return endpoint, read_run(endpoint)
    if on_raw is not None:
        on_raw(endpoint, oracle)
    return endpoint, None


# Exponents of exp(i*pi/4). A diagonal phase affects amplitudes only.
_PHASES = {"z": 4, "cz": 4, "s": 2, "sdg": -2, "t": 1, "tdg": -1}
_PERMUTATIONS = {"x", "cx", "ccx", "swap", "cswap"}


def _take_suffix(circuit):
    """Keep native, reversible output gates out of the interference sum."""
    instructions = circuit.instructions
    ops = instructions._invocations
    cut = len(ops)
    cost = 0
    for op in reversed(ops):
        if op.name in instructions._registry:
            break  # A user macro can shadow a built-in gate name.
        if op.name not in _PERMUTATIONS and op.name not in _PHASES:
            break
        if len(set(op.qubits)) != len(op.qubits):
            raise ValueError(f"Repeated wire in {op.name}")
        cut -= 1
        cost += _primitive_leaf_cost(op.name, len(op.params))

    if cut == len(ops):
        return ()
    # This circuit was just parsed privately from the register. Keep the
    # prefix lazy, including any user-defined gates.
    circuit.primitive_count -= cost
    circuit.instructions = _LazyInstructions(ops[:cut], instructions._registry,
                                              circuit.primitive_count)
    return ops[cut:]


def _apply_suffix(bits, gates, *, backward=False):
    """Update the current batch of output bits in place.

    Reverse mode recovers predecessors and the *forward* phase for the
    requested words. Each permutation here is its own inverse.
    """
    wires = bits.T
    phase = np.zeros(len(bits), dtype=np.int8) if backward else None
    for op in reversed(gates) if backward else gates:
        name, qs = op.name, op.qubits
        if name in _PHASES:
            if backward:
                selected = wires[qs[0]] & wires[qs[-1]]
                phase += selected.view(np.int8) * _PHASES[name]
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
    return phase


def workspace_default():
    """Workspace for packing transitions. Reopening a completed record needs none."""
    return os.environ.get("SMQ_WID_MB", os.environ.get("SMQ_TENSOR_MB", "10240"))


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


def _program(register, workspace_mib):
    qasm, shots, seed, top = json.loads(_unpack(register, _START))
    circuit, n = circuit_from_qasm(qasm)
    if circuit.qasm_mid_measurement:
        raise ValueError("Wid Step requires terminal measurements")
    size_mib = int(workspace_default()) if workspace_mib is None else index(workspace_mib)
    if size_mib < 1:
        raise ValueError("Wid Step workspace must be a positive number of MiB")
    return circuit, n, shots, seed, top, size_mib << 20


def execute_run(register: int, *, workspace_mib=None, progress_cb=None, sample_progress_cb=None,
                gate_cb=None, counts_cb=None, rank_shots=False) -> int:
    """Explicit reference with a separate circuit inverse and address step."""
    register = index(register)
    if _tag(register) in _RECORDS:
        _unpack(register, _tag(register))
        return register
    from .wid_jump import WID_LEADERS, jump_factors

    circuit, n, shots, seed, top, budget = _program(register, workspace_mib)
    gate_count = circuit.primitive_count
    gates = _take_suffix(circuit)
    factors = jump_factors(circuit, budget, progress_cb, gate_cb, ranked=shots == 0 or rank_shots)
    del circuit
    size = (register.bit_length() + 7) // 8
    address = advance(8 * size, register, -1)
    ranking = _rank_outputs(factors, gates, n, min(top, WID_LEADERS)) if rank_shots else None
    return _readout(factors, gates, n, shots, seed, top, size, address,
                    gate_count, sample_progress_cb, counts_cb, ranking=ranking)


def _rank_outputs(factors, gates, n, limit):
    """Return the strongest final words and complex amplitudes in probability order."""
    from .wid_jump import strongest_products

    ranked = strongest_products(factors, n, limit)
    if not ranked:
        raise FloatingPointError("The Wid register contains no nonzero amplitudes")
    # Reversible output gates are a bijection and preserve every probability.
    stride = (n + 7) // 8
    packed = b"".join(word.to_bytes(stride, "big") for word, _ in ranked)
    rows = np.unpackbits(np.frombuffer(packed, np.uint8).reshape(-1, stride), axis=1)[:, -n:]
    amps = np.asarray([amp for _, amp in ranked], dtype=">c16")
    if gates:
        _apply_suffix(rows, gates)
        phases = _apply_suffix(rows.copy(), gates, backward=True)
        amps *= np.exp((0.25j * np.pi) * (phases % 8))
    # Sorting magnitudes also orders probabilities without underflow from
    # squaring a very small amplitude. Preserve the tie order of the merge.
    order = sorted(range(len(amps)), key=lambda i: -abs(complex(amps[i])))
    return np.packbits(rows[order], axis=1, bitorder="big").tobytes(), amps[order]


def _readout(factors, gates, n, shots, seed, top, size, address,
             gate_count=0, sample_progress_cb=None, counts_cb=None, *, projected=False, ranking=None):
    """Store the oracle ranking as supplied. The explicit reference retains its shot format."""
    if shots == 0:
        words, amps = ranking if ranking is not None else _rank_outputs(factors, gates, n, top)
        return _ranked_record(n, words, amps, projected=projected)

    if ranking is not None:
        words, amps = ranking
        data = bytearray(8)
        data.extend(_ARCHIVE_LAYOUT.pack(size, n, len(amps)))
        data.extend(words)
        data.extend(amps.tobytes())
    else:
        data = bytearray(8 + _LAYOUT.size)
    rng = np.random.default_rng(seed % (1 << 64))
    observed = Counter() if ranking is None or counts_cb is not None else None
    if sample_progress_cb:
        sample_progress_cb(0, shots)
    # Preserve shot-major seeded draws while bounding the random buffer.
    batch = min(1024, max(1, 65536 // len(factors)))
    for start in range(0, shots, batch):
        rows = min(batch, shots - start)
        bits = np.zeros((rows, n), np.uint8)
        uniforms = rng.random((rows, len(factors)))
        for j, (wires, readout) in enumerate(factors):
            if getattr(readout, "basis", None) is not None:
                bits[:, wires] = readout.basis.draw(rng, uniforms[:, j])
            elif wires:
                _draw_digits(readout, bits, wires, uniforms[:, j])
        del uniforms
        if gates:
            _apply_suffix(bits, gates)
        if observed is not None:
            observed.update(_counts_from_bits(bits))
        data.extend(memoryview(np.packbits(bits, axis=1, bitorder="big")).cast("B"))
        del bits
        if sample_progress_cb:
            sample_progress_cb(start + rows, shots)
    if ranking is not None:
        if counts_cb is not None:
            counts_cb(n, gate_count, dict(observed.most_common()))
        data.extend(address.to_bytes(size, "big"))
        data[:4] = _PROJECTED_RANKED_SHOTS if projected else _RANKED_SHOTS
        struct.pack_into(">I", data, 4, crc32(memoryview(data)[8:]))
        return int.from_bytes(data, "big")
    counts = dict(sorted(observed.items(), key=lambda item: (-item[1], item[0])))
    del observed
    if counts_cb is not None:
        counts_cb(n, gate_count, counts)
    words = list(islice(counts, min(top, len(counts))))
    source = np.frombuffer("".join(words).encode("ascii"), np.uint8).reshape(-1, n) - 48
    phases = None
    if gates:
        phases = _apply_suffix(source, gates, backward=True)
    amps = np.ones(len(words), dtype=">c16")
    for wires, readout in factors:
        if wires:
            indices = [int.from_bytes(row, "big") for row in
                       np.packbits(source[:, wires], axis=1, bitorder="big")]
            padding = -len(wires) % 8
            amps *= np.asarray([readout[i >> padding] for i in indices])
    if phases is not None:
        amps *= np.exp((0.25j * np.pi) * (phases % 8))
    del factors, readout
    data.extend(amps.tobytes())
    return _seal(data, size, n, address, projected=projected)


def _seal(data, size, n, address, *, projected=False):
    _LAYOUT.pack_into(data, 8, size, n)
    data.extend(address.to_bytes(size, "big"))
    data[:4] = _PROJECTED_END if projected else _END
    struct.pack_into(">I", data, 4, crc32(memoryview(data)[8:]))
    return int.from_bytes(data, "big")


def _ranked_record(n, packed_rows, amps, *, projected=False):
    """Seal only the selected words and their complex coefficients, in rank order."""
    count = len(amps)
    if not count or len(packed_rows) != count * ((n + 7) // 8):
        raise ValueError("Invalid number of ranked states")
    data = _LAYOUT.pack(n, count) + packed_rows + np.asarray(amps, dtype=">c16").tobytes()
    return _pack(_PROJECTED_RANKED if projected else _RANKED, data)


def _archive_fields(register):
    """The oracle stores the ranking first, then ordered shots and the input clock."""
    data = _unpack(register, _tag(register))
    if len(data) < _ARCHIVE_LAYOUT.size:
        raise ValueError("Truncated Wid shot archive")
    size, n, count = _ARCHIVE_LAYOUT.unpack_from(data)
    stride = (n + 7) // 8
    start = _ARCHIVE_LAYOUT.size
    stop = start + count * stride
    end = stop + count * 16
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
    n, count = _LAYOUT.unpack_from(data)
    stop = _LAYOUT.size + count * ((n + 7) // 8)
    if not n or not count or stop + count * 16 != len(data):
        raise ValueError("Invalid Wid ranking dimensions")
    return n, count, data[_LAYOUT.size:stop], data[stop:]


def read_top(register, limit=16):
    """Read the leading entries as stored. No circuit, sorting or sampling."""
    return _decode_ranking(*_ranked_fields(register), limit)


def _decode_ranking(n, count, rows, amplitudes, limit=None):
    k = count if limit is None else min(count, index(limit))
    if k < 1:
        raise ValueError("Top states must be positive")
    stride = (n + 7) // 8
    result = {}
    for i, amp in enumerate(np.frombuffer(amplitudes, ">c16", count=k)):
        word = int.from_bytes(rows[i*stride:(i+1)*stride], "big") >> (8*stride - n)
        result[format(word, f"0{n}b")] = complex(amp)
    if len(result) != k:
        raise ValueError("Duplicate Wid ranked states")
    return result


def read_run(register: int) -> WidResult:
    """Recover a completed run without a circuit, checkpoint, RNG or simulation."""
    tag = _tag(index(register))
    if tag in _RANKINGS:
        amplitudes = read_top(register, limit=None)
        return WidResult("", 0, len(amplitudes), (), {}, amplitudes, tag == _PROJECTED_RANKED)
    if tag in _ARCHIVES:
        size, n, count, ranked, values, packed, clock = _archive_fields(register)
        start = advance(8 * size, clock, 1)
        qasm, shots, seed, top = json.loads(_unpack(start, _START))
        stride = (n + 7) // 8
        if (not isinstance(qasm, str) or any(type(x) is not int for x in (shots, seed, top))
                or len(packed) != shots * stride or count > top):
            raise ValueError("Invalid Wid shot archive parameters")
        words = tuple(format(int.from_bytes(packed[i:i+stride], "big") >> (8*stride - n),
                             f"0{n}b") for i in range(0, len(packed), stride))
        counts = dict(sorted(Counter(words).items(), key=lambda item: (-item[1], item[0])))
        amps = _decode_ranking(n, count, ranked, values)
        return WidResult(qasm, seed, top, words, counts, amps, tag == _PROJECTED_RANKED_SHOTS)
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
