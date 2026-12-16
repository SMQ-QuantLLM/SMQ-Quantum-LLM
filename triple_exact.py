"""Direct Born sampling of unitary circuits with Triple's vertex signs.

A sample of a circuit prefix is a proposal, never a measurement of the
evolving state. A gate preserves the marginal on wires it leaves unchanged.
Keep those bits and redraw the changed bits from the complex prefix, including
*all* predecessors of the changed signs. Only one ket is needed.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import islice
import math
import os
import random
import warnings

import numpy as np

from .evaluation import _counts_from_bits
from .gates import count_gate_ops, gate_1q, gate_2q, iter_gate_ops
from .qasm import _LazyInstructions
from .tensor_register import TensorBudgetExceeded
from .triple_frontier import frontier_readout
from .triple_moments import echo_readout
from .vertex_field import VertexField, _SlicedSweep, _Sweep, _TooWide, _min_degree
from .wid_field import address, shared_amplitudes

_BASIS = np.eye(2, dtype=complex)
_FREE = np.ones((1, 2), complex)


def _unitaries(circuit, n, progress_cb, gate_cb):
    """Use the declared unitaries. A learned norm error can bias a marginal."""
    @lru_cache(maxsize=128)
    def matrix(name, params, arity):
        if arity == 1:
            return gate_1q(name, params)
        return gate_2q(name, params).reshape(4, 4)

    total = count_gate_ops(circuit)
    for step, (name, qs, params) in enumerate(iter_gate_ops(circuit, n), 1):
        if len(qs) not in (1, 2) or len(set(qs)) != len(qs) or not np.isfinite(params).all():
            raise ValueError(f"Invalid unitary gate {name} on wires {qs}")
        yield qs[0], qs[1] if len(qs) == 2 else -1, matrix(name, params, len(qs))
        if gate_cb:
            gate_cb(step, total, name, qs, params)
        if progress_cb and (step == total or step % 256 == 0):
            progress_cb(step, total)


def _p0(spinor):
    mass = abs(spinor)**2
    total = mass.sum(axis=-1)
    if np.any(~np.isfinite(total) | (total <= 0)):
        raise FloatingPointError("Invalid Triple spinor norm")
    return mass[..., 0] / total


def _controlled(field, available):
    """Measure unchanged controls first when the remaining targets separate.

    Conditioning a phase edge or controlled rotation on a measured endpoint
    gives a one-wire unitary. All edges incident on a target contribute to
    its spinor in circuit order, even when its degree exceeds the moment order.
    """
    n = field.n
    # Retain references into the packed field. No expanded pair matrices.
    space = available - (64 * n + 8 * field.size + 32 * len(field.fields))
    if space < 16 * n + 512:
        return None
    fixed = {q for q, r in enumerate(field.rotations)
             if field.outputs[q] == q and np.count_nonzero(r) == 2}
    if not fixed:
        return None
    inputs = {}
    phases = []
    wires = list(range(n))
    operations = {q: [] for q in range(n) if q not in fixed}
    for labels, weight in field.fields:
        if len(labels) == 1:
            q = wires[labels[0]]
            if q not in inputs:
                inputs[q] = weight
            elif q in fixed:
                phases.append((labels, weight))
            else:
                operations[q].append((None, weight))
        elif len(labels) == 2 and labels[0] == len(wires):
            q = wires[labels[1]]
            wires.append(q)
            operations[q].append((None, weight))
        else:
            a, b = labels[-2:]
            if a in fixed and b in fixed:
                phases.append((labels, weight))
                continue
            if a not in fixed and b not in fixed:
                return None
            control, target = (a, b) if a in fixed else (b, a)
            q = wires[target]
            if len(labels) == 3:
                wires.append(q)
            # After indexing the control, the remaining weight is either
            # the target diagonal or its full (output, input) matrix.
            op = np.moveaxis(weight, labels.index(control), 0)
            operations[q].append((control, op))
    return _ControlledReadout(field, inputs, sorted(fixed), operations, phases, space)


class _ControlledReadout:
    def __init__(self, field, inputs, controls, operations, phases, available):
        self.n = field.n
        self.inputs = inputs
        self.controls = controls
        self.operations = operations
        self.phases = phases
        self.rotations = field.rotations
        self.draw_batch = available // (16 * self.n + 512)

    def _spinors(self, bits):
        for q in self.controls:
            yield q, self.rotations[q] @ self.inputs[q]
        for q, ops in self.operations.items():
            state = self.inputs[q]
            for control, op in ops:
                diagonal = op.ndim == (1 if control is None else 2)
                if control is not None:
                    op = op[bits[:, control] ^ (self.rotations[control, 0, 0] == 0)]
                state = state * op if diagonal else np.einsum("...ij,...j->...i", op, state)
            yield q, state @ self.rotations[q].T

    def _probabilities(self, bits):
        for q, state in self._spinors(bits):
            yield q, _p0(state)

    def amplitudes(self, bits):
        values = np.ones(len(bits), complex)
        rows = np.arange(len(bits))
        for q, state in self._spinors(bits):
            values *= np.broadcast_to(state, (len(bits), 2))[rows, bits[:, q]]
        # These diagonal factors disappear from the Born probabilities.
        # Evaluate them on the controls before their final readout flips.
        for labels, weight in self.phases:
            values *= weight[tuple(bits[:, q] ^ (self.rotations[q, 0, 0] == 0) for q in labels)]
        return values

    def draw(self, count, rng):
        bits = np.empty((count, self.n), np.uint8)
        for q, p0 in self._probabilities(bits):
            bits[:, q] = rng.random(count) >= p0
        return bits


def _refine_order(field, available):
    """Try to keep a wide multi-input gate schedule in one sweep.

    Score sign insertions using bit sets alone. The local random generator
    changes only planning order, never the circuit or the sampling RNG.
    """
    count = field.size
    width = (available // 96).bit_length() - 1
    if width < 2:
        return None
    labels = np.random.default_rng(1).permutation(count).tolist()
    inverse = np.argsort(labels).tolist()
    scopes = [s for s, _ in field.fields]
    initial = _min_degree([tuple(labels[i] for i in s) for s in scopes],
                          count, width + 2, fill=True)
    if not initial:
        return None
    graph = [0] * count
    for scope in scopes:
        mask = sum(1 << v for v in scope)
        for v in scope:
            graph[v] |= mask

    def cost(order):
        links = graph.copy()
        work = 0
        for v in order:
            remaining = neighbors = links[v] ^ (1 << v)
            work += 1 << neighbors.bit_count()
            while remaining:
                bit = remaining & -remaining
                j = bit.bit_length() - 1
                links[j] = (links[j] ^ (1 << v)) | neighbors
                remaining -= bit
        return work

    best = [inverse[i] for i in initial]
    lowest = cost(best)
    rng = random.Random(15)
    # Bound planning effort independently of the number of assignments.
    rounds = min(4000, 1_500_000 // count)
    for _ in range(4):
        order, current = best, lowest
        for step in range(rounds):
            trial = order.copy()
            trial.insert(rng.randrange(count), trial.pop(rng.randrange(count)))
            price = cost(trial)
            temperature = .09 * (1 - step / rounds)**2 + .00003
            if price < current or price < current * (1 - math.log1p(-rng.random()) * temperature):
                order, current = trial, price
            if price < lowest:
                best, lowest = trial, price
    return best


class _GateReadout:
    """Activate the prefix in one reusable sign schedule, slicing as needed."""

    def __init__(self, field, available, *, sliced=False, slice_progress=None):
        self.n = n = field.n
        self.outputs = field.outputs
        self.rotations = field.rotations
        self.initial = np.empty((n, 2), complex)
        constants, probes = [], [(i,) for i in range(field.size)]
        self.steps = []
        wires = list(range(n))
        ready = set()
        for labels, weight in field.fields:
            if len(labels) == 1 and labels[0] < n and labels[0] not in ready:
                q = labels[0]
                ready.add(q)
                self.initial[q] = weight
                constants.append((labels, weight))
                continue

            # VertexField packs newly created signs first, then input signs.
            start = len(wires)
            old = []
            for sign in labels:
                if sign != len(wires):
                    break
                previous = field.retired[sign - n]
                wires.append(wires[previous])
                old.append(previous)
            inputs = tuple(wires[x] for x in labels[len(old):])
            targets = tuple(wires[start:])
            matrix = weight.reshape(1 << len(old), -1)
            perm = None
            if old and np.all(np.count_nonzero(matrix, axis=0) == 1):
                perm = np.argmax(abs(matrix), axis=0)
            self.steps.append((len(probes), weight[None], start, old, inputs, targets, perm))
            probes.append(labels)
        if len(ready) != n or len(wires) != field.size:
            raise ValueError("Incomplete Triple vertex field")

        self.mixers = [q for q, r in enumerate(self.rotations) if np.count_nonzero(r) != 2]
        self.flips = [q for q, r in enumerate(self.rotations)
                      if np.count_nonzero(r) == 2 and r[0, 0] == 0]
        self.sweep = None
        self._saved = None
        self._sampled = None
        self.draw_batch = available // (32 * n + 512)
        if not self.mixers and all(not old or perm is not None
                                   for _, _, _, old, _, _, perm in self.steps):
            return
        order = field.retired + field.outputs
        if not sliced:
            self.sweep = _Sweep(field.size, constants, probes, order, available)
        else:
            refined = _refine_order(field, available)
            if refined:
                try:
                    self.sweep = _Sweep(field.size, constants, probes, order, available, refined)
                except _TooWide:
                    pass
            if self.sweep is None:
                self.sweep = _SlicedSweep(field.size, constants, probes, order, available, 1,
                                          basis_probes=True, progress=slice_progress)
        self.draw_batch = min(self.draw_batch, self.sweep.batch)
        # A batch sharing a Wid residue can use a single open-output sum.
        # The active reader and its static tables still own their workspace.
        self._wid_field = field
        inner = getattr(self.sweep, "inner", self.sweep)
        self._wid_space = available - getattr(inner, "static_bytes", 0)

    @staticmethod
    def _absolute_scale(reader, scale):
        # The incremental log norm has accumulated differences from previous
        # queries. Sum the current factors in the same order as a fresh read.
        if isinstance(reader.sweep, _Sweep):
            scale.fill(reader.sweep.offset)
            for i in sorted(reader.scales):
                scale += reader.scales[i]
        return scale

    @staticmethod
    def _probabilities(reader, changes, alternatives):
        # Sum every slice coherently for each candidate. The common scale
        # cancels only after the complete complex amplitudes are available.
        logs = []
        capture = getattr(reader, "final_pair", None)
        for trial in alternatives:
            changes.update(trial)
            scale, z = reader.update(changes.items())
            changes.clear()
            if capture is not None:
                capture.append((_GateReadout._absolute_scale(reader, scale.copy()), z))
            with np.errstate(divide="ignore"):
                logs.append(scale + np.log(abs(z)))
        logs = np.stack(logs, axis=1)
        peak = logs.max(axis=1, keepdims=True)
        if not np.isfinite(peak).all():
            raise FloatingPointError("Invalid Triple conditional amplitude")
        mass = np.exp(2 * (logs - peak))
        return mass / mass.sum(axis=1, keepdims=True)

    def _draw_gate(self, reader, changes, alternatives, rng):
        cumulative = self._probabilities(reader, changes, alternatives).cumsum(axis=1)
        u = rng.random((len(cumulative), 1))
        return (u >= cumulative[:, :-1] / cumulative[:, -1:]).sum(axis=1)

    def amplitudes(self, bits):
        if self.sweep is None:
            return self._reversible_amplitudes(bits)
        if self._saved is not None and len(bits) == 1:
            reader, pending = self._saved
            # The final draw already activated the circuit. Only update
            # changed endpoint probes, retaining all shared partial sums.
            for q, sign in enumerate(self.outputs):
                row = self.rotations[q, bits[:, q]]
                if not np.array_equal(reader.data[self.sweep.base + sign], row):
                    pending[sign] = row
                else:
                    pending.pop(sign, None)
            scale, phase = reader.update(pending.items())
            pending.clear()
            return phase * np.exp(self._absolute_scale(reader, scale))
        self._saved = None
        # Evaluate the complete ket with just the requested outputs pinned.
        # Every intermediate probe is free, including previously drawn bits.
        probes = {}
        for idx, weight, _, retired, *_ in self.steps:
            probes[idx] = weight
            for sign in retired:
                probes[sign] = _FREE
        for q, sign in enumerate(self.outputs):
            probes[sign] = self.rotations[q, bits[:, q]]
        scale, phase = self.sweep.reader(len(bits)).update(probes.items())
        return phase * np.exp(scale)

    def _reversible_amplitudes(self, bits):
        # One predecessor per output word. Undo permutations in reverse
        # order, multiplying the original forward matrix entries.
        word = bits.copy()
        word[:, self.flips] ^= 1
        values = np.ones(len(bits), complex)
        for q, op in enumerate(self.rotations):
            values *= op[bits[:, q], word[:, q]]
        for _, weight, _, _, inputs, targets, perm in reversed(self.steps):
            dest = 0
            if len(targets) == 2:
                a, b = targets
                dest = 2 * word[:, a] + word[:, b]
                src = perm.argsort()[dest]
                word[:, a], word[:, b] = src >> 1, src & 1
            else:
                src = word[:, inputs[0]]
                if len(inputs) == 2:
                    src = 2 * src + word[:, inputs[1]]
                if targets:
                    # A one-bit permutation is its own inverse for each
                    # fixed value of the other input.
                    q, = targets
                    dest = word[:, q].copy()
                    flip = dest ^ perm[src]
                    src = src ^ (flip << (len(inputs) - 1 - inputs.index(q)))
                    word[:, q] ^= flip.astype(np.uint8)
            values *= weight.reshape(1 << len(targets), -1)[dest, src]
        for q, state in enumerate(self.initial):
            values *= state[word[:, q]]
        return values

    def draw(self, count, rng):
        bits = (rng.random((count, self.n)) >= _p0(self.initial)).astype(np.uint8)
        self._saved = None
        pending = {}
        if self.sweep is not None:
            reader = self.sweep.reader(count)
            # Future gates contribute one. Pin their unused signs to zero.
            pending = {q: _BASIS[bits[:, q]] for q in range(self.n)}
            for idx, weight, start, old, *_ in self.steps:
                pending[idx] = np.ones_like(weight)
                for q in range(start, start + len(old)):
                    pending[q] = _BASIS[:1]

        for idx, weight, start, old, inputs, targets, perm in self.steps:
            if self.sweep is not None:
                pending[idx] = weight
            if not old:
                continue
            # Release every retired sign, including deterministic predecessors.
            # Earlier sampled values must never collapse later interference.
            if self.sweep is not None:
                for sign in old:
                    pending[sign] = _FREE
            if perm is not None:
                source = bits[:, inputs[0]]
                if len(inputs) == 2:
                    source = 2 * source + bits[:, inputs[1]]
                choice = perm[source]
            else:
                alternatives = ({start + i: _BASIS[[bit]] for i, bit in enumerate(row)}
                                for row in np.ndindex((2,) * len(old)))
                choice = self._draw_gate(reader, pending, alternatives, rng)
            for i, q in enumerate(targets):
                bits[:, q] = (choice >> (len(old) - 1 - i)) & 1
                if self.sweep is not None:
                    pending[start + i] = _BASIS[bits[:, q]]

        for q in self.mixers:
            sign = self.outputs[q]
            r = self.rotations[q]
            if self._sampled is not None and q == self.mixers[-1]:
                reader.final_pair = []
            bits[:, q] = self._draw_gate(reader, pending, ({sign: row[None]} for row in r), rng)
            pending[sign] = r[bits[:, q]]
        if self.mixers and self._sampled is not None:
            # The final conditional already contains both absolute amplitudes.
            # Monomial readouts affect phase even when the draw is deterministic.
            values = np.empty(count, complex)
            for bit, (scale, z) in enumerate(reader.final_pair):
                take = bits[:, self.mixers[-1]] == bit
                values[take] = z[take] * np.exp(scale[take])
            for q, op in enumerate(self.rotations):
                if q not in self.mixers:
                    x = bits[:, q]
                    values *= op[x ^ int(q in self.flips), x]
        bits[:, self.flips] ^= 1
        if self.mixers and self._sampled is not None:
            for word, value in zip(bits + 48, values):
                self._sampled[word.tobytes().decode("ascii")] = complex(value)
        if count == 1 and isinstance(self.sweep, _Sweep):
            self._saved = reader, pending
        return bits


class _StreamedGates:
    """Stream even the gate factors when the vertex field itself cannot stay resident.

    A sign number selects the nonzero transition of each mixer. Replaying
    the input in order needs one current word and at most four sums. This is
    the low-memory limit of prefix sampling and can be very slow.
    """

    draw_batch = 1

    def __init__(self, circuit, n, progress):
        self.circuit, self.n, self.progress = circuit, n, progress
        warnings.warn("Triple is streaming the input gates and sign assignments. "
                      "Readout may take exponential time.", RuntimeWarning, stacklevel=3)

    def _gates(self):
        for a, b, matrix in _unitaries(self.circuit, self.n, None, None):
            op = matrix.numpy()
            width = (int(np.count_nonzero(op, axis=0).max()) - 1).bit_length()
            yield a, b, op, width

    @staticmethod
    def _index(word, a, b):
        x = (word >> a) & 1
        return x if b < 0 else 2 * x + ((word >> b) & 1)

    @staticmethod
    def _replace(word, a, b, x):
        if b >= 0:
            word = (word & ~(1 << b)) | ((x & 1) << b)
            x >>= 1
        return (word & ~(1 << a)) | (x << a)

    def _prefix(self, stop, signs, a, b, sampled):
        total = np.zeros(2 if b < 0 else 4, complex)
        scale = -np.inf
        outside = self._replace(sampled, a, b, 0)
        for assignment in range(1 << signs):
            if self.progress:
                self.progress(assignment + 1, signs)
            word, phase, level = 0, 1., 0.
            for i, j, op, width in islice(self._gates(), stop):
                column = op[:, self._index(word, i, j)]
                rows = np.flatnonzero(column)
                index = assignment & ((1 << width) - 1)
                if index >= len(rows):
                    break
                assignment >>= width
                dest = int(rows[index])
                weight = column[dest]
                level += np.log(abs(weight))
                phase *= weight / abs(weight)
                word = self._replace(word, i, j, dest)
            else:
                if self._replace(word, a, b, 0) == outside:
                    peak = max(scale, level)
                    total *= np.exp(scale - peak)
                    total[self._index(word, a, b)] += phase * np.exp(level - peak)
                    scale = peak
        return total, scale

    def amplitudes(self, bits):
        stop = signs = 0
        for _, _, _, width in self._gates():
            stop += 1
            signs += width
        values = np.empty(len(bits), complex)
        for i, row in enumerate(bits):
            word = sum(int(bit) << q for q, bit in enumerate(row))
            pair, scale = self._prefix(stop, signs, 0, -1, word)
            values[i] = pair[word & 1] * np.exp(scale)
        return values

    def draw(self, count, rng):
        word = signs = 0
        for step, (a, b, op, width) in enumerate(self._gates()):
            if width:
                prefix, _ = self._prefix(step, signs, a, b, word)
                values = op @ prefix
                mass = abs(values)**2
                if not np.isfinite(mass).all() or not mass.sum():
                    raise FloatingPointError("Invalid streamed Triple conditional amplitude")
                dest = int(rng.choice(len(mass), p=mass / mass.sum()))
                signs += width
            else:
                dest = int(np.argmax(abs(op[:, self._index(word, a, b)])))
            word = self._replace(word, a, b, dest)
        return np.fromiter(((word >> q) & 1 for q in range(self.n)), np.uint8)[None]


def _prepare(circuit, n, budget, progress_cb, gate_cb, slice_progress):
    # The QASM parser records terminal measurements separately. Native
    # circuits can also include resets and classical conditions.
    instructions = circuit.instructions
    measured = False
    if isinstance(instructions, _LazyInstructions):
        instructions = instructions._appended
    for ins in instructions:
        if ins.kind == "measure":
            measured = True
        elif ins.kind != "barrier" and (measured or ins.kind not in ("gate_1q", "gate_2q")
                                        or ins.condition is not None):
            raise ValueError("Exact Triple sampling requires unitary gates and terminal measurements")
    if getattr(circuit, "qasm_mid_measurement", False):
        raise ValueError("Exact Triple sampling requires terminal measurements")
    if 104 * n + 32 * n + 512 > budget:
        return _StreamedGates(circuit, n, slice_progress)
    try:
        field = VertexField(n, _unitaries(circuit, n, progress_cb, gate_cb), budget - 32 * n - 512)
    except TensorBudgetExceeded:
        return _StreamedGates(circuit, n, slice_progress)
    available = budget - field.nbytes
    short = echo_readout(field, available, keep_phase=True) or _controlled(field, available)
    return short if short is not None else field


def _readout(prepared, budget, slice_progress):
    if not isinstance(prepared, VertexField):
        return prepared
    field = prepared
    available = budget - field.nbytes
    # Equal phase neighborhoods can replace a binary table by counts
    # even when the original table would fit in memory.
    frontier = None
    if not field.retired:
        frontier = frontier_readout(field, available, slice_progress)
        if frontier and any(region.classes is not None for region in frontier.components):
            return frontier
    try:
        return _GateReadout(field, available)
    except _TooWide:
        pass
    # Pin known outputs before resorting to a global set of streamed signs.
    if field.retired:
        frontier = frontier_readout(field, available, slice_progress)
    return frontier or _GateReadout(field, available, sliced=True, slice_progress=slice_progress)


def exact_readout(circuit, n, budget, progress_cb=None, gate_cb=None, slice_progress=None):
    prepared = _prepare(circuit, n, budget, progress_cb, gate_cb, slice_progress)
    return _readout(prepared, budget, slice_progress)


def exact_circuit_amplitudes(circuit, n, budget, words):
    """Try the known outputs before planning a general-purpose sampling sweep."""
    if not len(words):
        return {}
    prepared = _prepare(circuit, n, budget, None, None, None)
    if isinstance(prepared, VertexField) and len(words) > 1:
        block = shared_amplitudes(prepared, words, budget - prepared.nbytes, sliced=False)
        if block is not None:
            return block
        return _evaluate_words(_readout(prepared, budget, None), words)
    return exact_amplitudes(_readout(prepared, budget, None), words)


def exact_amplitudes(plan, words):
    """Absolute amplitudes in circuit phase convention, with qubit zero first."""
    sampled = getattr(plan, "_sampled", None)
    if sampled and all(w in sampled for w in words):
        return {w: sampled[w] for w in words}
    field = getattr(plan, "_wid_field", None)
    if field is not None and len(words) and plan._saved is None:
        shared = shared_amplitudes(field, words, plan._wid_space,
                                   sliced=isinstance(plan.sweep, _SlicedSweep))
        if shared is not None:
            return shared
    return _evaluate_words(plan, words)


def _evaluate_words(plan, words):
    result = {}
    batch = min(1024, plan.draw_batch)
    for start in range(0, len(words), batch):
        group = words[start:start + batch]
        if any(len(w) != plan.n or set(w) - {"0", "1"} for w in group):
            raise ValueError(f"Expected exactly {plan.n} binary digits per bitstring")
        bits = np.frombuffer("".join(group).encode("ascii"), np.uint8).reshape(-1, plan.n) - 48
        values = plan.amplitudes(bits)
        if not np.isfinite(values).all():
            raise FloatingPointError("Invalid exact Triple amplitude")
        result.update(zip(group, values.tolist(), strict=True))
    return result


def exact_wid_amplitudes(plan, positions):
    """Absolute complex amplitudes keyed by (octave, side, step)."""
    keys = [tuple(p) for p in positions]
    words = [format(address(plan.n, *key), f"0{plan.n}b") for key in keys]
    values = exact_amplitudes(plan, words)
    return {key: values[word] for key, word in zip(keys, words)}


def exact_counts(circuit, n, shots, seed, *, temperature=1., progress_cb=None,
                 gate_cb=None, sample_progress_cb=None, slice_progress=None, return_plan=False):
    if temperature != 1.:
        raise ValueError("Exact Triple sampling requires temperature 1")
    budget = int(os.environ.get("SMQ_TENSOR_MB", "5120")) << 20
    if n < 1 or shots < 1:
        raise ValueError("Exact Triple sampling requires at least one wire and one shot")
    plan = exact_readout(circuit, n, budget, progress_cb, gate_cb, slice_progress)
    if return_plan and isinstance(plan, _GateReadout):
        plan._sampled = {}
    rng = np.random.default_rng(int(seed) % (1 << 64))
    batch = min(1024, plan.draw_batch)
    counts = Counter()
    if sample_progress_cb:
        sample_progress_cb(0, shots)
    if hasattr(plan, "draw"):
        chunks = (plan.draw(min(batch, shots - i), rng) for i in range(0, shots, batch))
    else:
        chunks = (x.numpy() for x in plan.draw_batches(shots, batch, rng, "cpu"))
    done = 0
    for bits in chunks:
        counts.update(_counts_from_bits(bits))
        done += len(bits)
        if sample_progress_cb:
            sample_progress_cb(done, shots)
    result = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return (result, plan) if return_plan else result
