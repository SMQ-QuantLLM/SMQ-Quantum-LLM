"""Global parity readout for Triple's opt-in approximate shot sampler.

Write the circuit as C times a sequence of Pauli rotations. Keep C by
tracking C† X_i C and C† Z_i C. A Pauli is i**r X**x Z**z with two integer
bit masks. Products of measured axes can be diagonal even when individual
axes are not. Keep their signed parity equations through local readout.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import atan2, expm1, fsum, log1p, pi, remainder, sin, sqrt
import os

import numpy as np

from .tetrahedron import TetrahedralMap


_H = np.array([[1., 1.], [1., -1.]]) / sqrt(2)
_CX = np.eye(4)[[0, 1, 3, 2]]
_CZ = np.diag([1., 1., 1., -1.])
_MAX_LOG_ERROR = log1p(1e-2)


class _Unsupported(ValueError):
    """The local moment sampler must handle this field."""


@dataclass
class ParityReadout:
    """Only the measurement probabilities are meaningful in this basis."""

    geometry: TetrahedralMap
    readout_batch: int

    @property
    def nbytes(self):
        return self.geometry.nbytes

    def conditionals(self, bits):
        yield from self.geometry.conditionals(bits)


def _phase(value):
    """Angles in half turns. Preserve arbitrary diagonal phase angles."""
    return atan2(value.imag, value.real) / pi


def _diagonal(t):
    return np.diag([1., np.exp(1j * pi * t)])


def _decode(op, *, expand=False):
    """Fit a unitary to a learned matrix and price the discarded residual."""
    if not np.isfinite(op).all():
        raise _Unsupported("Nonfinite operator")
    if len(op) == 4:
        target, gate = max(((_CX, "CX"), (_CZ, "CZ")), key=lambda p: abs(np.vdot(p[0], op)))
        steps = [(gate, 0)]
    elif abs(op[0, 1]) < abs(op[0, 0]) * .5:
        angle = _phase(op[1, 1] * op[0, 0].conjugate())
        target = _diagonal(angle)
        steps = [("D", angle)]
    else:
        # A balanced one-wire mixer is diagonal × Hadamard × diagonal.
        # Absorb quarter-turn Clifford factors directly into the frame.
        def side(entry):
            angle = _phase(entry * op[0, 0].conjugate())
            k = round(2 * angle)
            if abs(angle - k / 2) < 1e-6:
                return k / 2, ("S", k)
            return angle, ("D", angle)

        a, after = side(op[1, 0])
        b, before = side(op[0, 1])
        target = _diagonal(a) @ _H @ _diagonal(b)
        steps = [before, ("H", 0), after]

    scale = np.vdot(target, op) / len(op)
    if expand and np.linalg.norm(op - scale * target) > 1e-5 * abs(scale):
        # The amplitude frame can carry several elementary operations per
        # prediction. Check the whole reconstructed matrix, including phase.
        if len(op) == 2:
            v = 2 * atan2(abs(op[1, 0]), abs(op[0, 0])) / pi
            u = _phase(op[1, 0]) - _phase(op[0, 0]) + .5
            w = _phase(op[0, 1]) - _phase(op[0, 0]) + .5
            target = _diagonal(u) @ _H @ _diagonal(v) @ _H @ _diagonal(w)
            steps = [("D", w), ("H", 0), ("D", v), ("H", 0), ("D", u)]
        elif abs(op[1, 2]) > abs(op[1, 1]):
            target = np.eye(4)[[0, 2, 1, 3]]
            steps = [("CX", 0), ("CX_REVERSE", 0), ("CX", 0)]
        else:
            # Express the four diagonal entries using a, b, and a XOR b.
            b, a, both = (_phase(x * op[0, 0].conjugate()) for x in op.diagonal()[1:])
            cross = (a + b - both) / 2
            target = np.diag(np.exp(1j * pi * np.array([0., b, a, both])))
            steps = [("D", a - cross), ("D_SECOND", b - cross),
                     ("CX", 0), ("D_SECOND", cross), ("CX", 0)]
        scale = np.vdot(target, op) / len(op)
    if not scale or not np.isfinite(scale):
        raise _Unsupported("No supported unitary close to this operator")
    error = float(np.linalg.norm(op / scale - target, 2))
    if not np.isfinite(error) or error > 1e-5:
        raise _Unsupported("Learned operator outside the supported unitary family")
    return steps, error, complex(scale / abs(scale))


def _mul(p, q):
    x, z, r = p
    a, b, s = q
    return x ^ a, z ^ b, (r + s + 2 * (z & a).bit_count()) % 4


def _commute(left, right):
    return all(((x & b).bit_count() + (a & z).bit_count()) % 2 == 0
               for (x, z, _), _ in left for (a, b, _), _ in right)


def _rotate(n, wiring, operators, *, frame=None, expand=False):
    rules = [_decode(op, expand=expand) for op in operators]
    xs = [(1 << i, 0, 0) for i in range(n)]
    zs = [(0, 1 << i, 0) for i in range(n)]
    clock = [0] * n
    layers = defaultdict(list)
    log_error = 0.
    phase = 1.
    clifford = []
    for first, second, index in wiring:
        steps, error, scalar = rules[index]
        if frame is not None:
            phase *= scalar
        # After removing the common scalar, the product differs from the
        # fitted unitary by at most prod(1 + ||E_i||) - 1 in operator norm.
        log_error += log1p(error)
        if log_error > _MAX_LOG_ERROR:
            raise _Unsupported("Cumulative operator error bound exceeds 0.01")
        for gate, power in steps:
            a, b = first, second
            if gate in ("CX_REVERSE", "D_SECOND"):
                a, b = second, first
                gate = "CX" if gate == "CX_REVERSE" else "D"
            if frame is not None:
                if gate == "D":
                    # diag(1, exp(i t)) = exp(i t/2) exp(-i t Z/2).
                    phase *= np.exp(.5j * pi * power)
                elif gate != "S" or power:
                    clifford.append((gate, a, power if gate == "S" else b))
            if gate in ("CX", "CZ"):
                clock[a] = clock[b] = max(clock[a], clock[b]) + 1
                if gate == "CZ":
                    xs[a] = _mul(xs[a], zs[b])
                    xs[b] = _mul(xs[b], zs[a])
                else:
                    xs[a] = _mul(xs[a], xs[b])
                    zs[b] = _mul(zs[b], zs[a])
            elif gate == "H":
                clock[a] += 1
                xs[a], zs[a] = zs[a], xs[a]
            elif gate == "S":
                x, z, r = _mul(xs[a], zs[a]) if power & 1 else xs[a]
                xs[a] = x, z, (r - power) % 4
            else:
                layers[clock[a]].append((zs[a], power))

    # The clocks preserve the order on each physical wire. Equal-clock
    # phases commute. Merge adjacent layers only after a symplectic check.
    packets = []
    packet_x = packet_z = 0
    for level in sorted(layers):
        layer = layers[level]
        # Disjoint X/Z supports commute immediately, including long runs
        # of pure X or pure Z rotations. Only overlaps need pairwise checks.
        layer_x = layer_z = 0
        for (x, z, _), _ in layer:
            layer_x |= x
            layer_z |= z
        overlaps = (packet_x & layer_z) | (packet_z & layer_x)
        if packets and (not overlaps or _commute(packets[-1], layer)):
            packets[-1].extend(layer)
            packet_x |= layer_x
            packet_z |= layer_z
        else:
            packets.append(layer)
            packet_x, packet_z = layer_x, layer_z
    if frame is not None:
        frame.update(xs=xs, gates=clifford, phase=phase / abs(phase))
    return zs, packets, expm1(log_error)


def _pivots(masks):
    basis = {}
    for mask in masks:
        while mask:
            pivot = mask.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = mask
                break
            mask ^= basis[pivot]
    return basis


def _equations(zs, word, unresolved=()):
    """Find signed products of output axes with a known eigenvalue.

    A product must have zero X mask. Its Z mask must also be orthogonal
    to every unresolved flip, so the eigenvalue on 'word' survives every
    remaining rotation. Eliminate both conditions together to keep products
    of checks that survive even when the individual checks do not.

    Each result maps its latest output wire to earlier wires XOR a constant
    in bit n. Keep the Pauli phase during elimination to recover the sign.
    """
    n = len(zs)
    directions = _pivots(unresolved).values()
    if len(directions) == n:
        return {}
    pivots, rows = {}, {}
    for i, axis in enumerate(zs):
        x, z, _ = axis
        key = x | sum(((z & d).bit_count() & 1) << (n + j)
                      for j, d in enumerate(directions))
        mask = 1 << i
        while key:
            pivot = key.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = key, mask, axis
                break
            other, wires, pauli = pivots[pivot]
            key ^= other
            mask ^= wires
            axis = _mul(axis, pauli)
        else:
            _, z, phase = axis
            if phase & 1:
                raise ArithmeticError("Non-Hermitian product of measurement axes")
            sign = (phase >> 1) ^ ((z & word).bit_count() & 1)
            rows[i] = (mask ^ (1 << i)) | (sign << n)
    return rows


def constraint_bytes(rows):
    """Logical storage for each pivot index and its packed signed mask."""
    return sum(8 + (mask.bit_length() + 7) // 8 for mask in rows.values())


def _affine_support(zs, word):
    """A basis word measured in a Clifford frame is uniform on an affine space."""
    n = len(zs)
    rows = _equations(zs, word)

    def solve(bits):
        for pivot, parents in rows.items():
            if (parents & bits).bit_count() & 1:
                bits |= 1 << pivot
        return bits & ((1 << n) - 1)

    # Enable the sign bit only for the offset. Each homogeneous solution
    # supplies one independent fair source for the measurement map.
    return solve(1 << n), [(solve(1 << i), .5) for i in range(n) if i not in rows]


def _surviving_checks(zs, word, remaining, later):
    """Retain proven support constraints when probabilities need local moments."""
    directions = [x for x, _ in remaining]
    for packet in later:
        for (x, _, _), angle in packet:
            # Even on a superposition, a full Pauli flip translates the
            # entire support. A fractional rotation can populate both sides.
            if abs(angle) == 1:
                word ^= x
            elif x and angle:
                directions.append(x)
    return _equations(zs, word, directions)


def _signed_groups(packet, word):
    """Merge identical bit flips *with sign* before reducing angles.

    Two commuting Paulis with the same X mask differ by a signed Z product.
    Its eigenvalue on the incoming word is unchanged by the whole packet.
    """
    reference, angles = {}, defaultdict(list)
    for (x, z, r), angle in packet:
        if not x:
            angles[0].append(-angle if (r // 2 + (z & word).bit_count()) & 1 else angle)
            continue
        sign = (r + 2 * (z & word).bit_count()) % 4
        difference = (sign - reference.setdefault(x, sign)) % 4
        if difference & 1:
            raise ArithmeticError("Noncommuting flips in a phase layer")
        angles[x].append(-angle if difference else angle)
    return {x: fsum(values) for x, values in angles.items()}


def _combine(packet, word):
    # A common phase has no effect on measurement.
    return {x: remainder(angle, 2.) for x, angle in _signed_groups(packet, word).items() if x}


def _measurement(n, bias, flips):
    """Map independent biased flips to a Triple measurement plan only."""
    basis = _pivots(mask for mask, _ in flips)
    if len(basis) != len(flips):
        raise _Unsupported("Dependent flips require a coherent sum")
    # Extend the independent masks with fixed-zero coordinates so Triple
    # can invert its square GF(2) map. These coordinates add no randomness.
    columns = flips + [(1 << i, 0.) for i in range(n) if i not in basis]
    source = np.array([[sqrt(1 - p), sqrt(p)] for _, p in columns])
    geometry = TetrahedralMap(n, source)
    geometry.axes = [((bias >> i) & 1) * geometry.sign for i in range(n)]
    for j, (mask, _) in enumerate(columns):
        while mask:
            bit = mask & -mask
            geometry.axes[bit.bit_length() - 1] |= 1 << j
            mask ^= bit
    geometry.finish()
    if geometry.plan is None:
        raise _Unsupported("Measurement requires a joint biased parity table")
    return geometry


def compile_readout(n, wiring, operators, *, available=None, recombine=None):
    """Accept only interned matrices and their wire indices, never a target."""
    if available is None:
        available = int(os.environ.get("SMQ_TENSOR_MB", "5120")) << 20
    try:
        # Use the same unitary decompositions as the amplitude reader, including
        # non-balanced mixers and controlled phases. Keep the operator error test.
        zs, packets, delta = _rotate(n, wiring, operators, expand=True)
    except _Unsupported as exc:
        return None, {"reason": str(exc)}
    return _compile_frame(n, zs, packets, delta, available, recombine=recombine)


def _compile_frame(n, zs, packets, delta, available, *, recombine=None):
    widths = [(x | z).bit_count() for p in packets for (x, z, _), _ in p]
    info = dict(rotations=len(widths), largest_support=max(widths, default=0),
                support_over_five=sum(w > 5 for w in widths), commuting_packets=len(packets),
                flip_rank=len(_pivots(x for p in packets for (x, _, _), _ in p)),
                relative_operator_error_bound=delta, coherent_flips=0, flips_over_five=0)
    word, wide_word, remaining = 0, 0, []

    def interference(reason):
        # Restart at the first unresolved packet. The independent-flip
        # shortcut discards relative phases which paired histories need.
        from .triple_interference import interference_readout

        constraints = _surviving_checks(zs, word, remaining, packets[layer:])
        info["parity_checks"] = len(constraints)
        if constraints:
            info["constraints"] = constraints
        view = interference_readout(zs, packets[layer - 1:], incoming, constraints,
                                     available - constraint_bytes(constraints), info, recombine=recombine)
        if view is None:
            info["reason"] = reason + ". Paired parity sum exceeds the workspace"
            if "peak_amplitude_rank" in info:
                info["reason"] += (f". Coherent amplitude groups also exceed the workspace "
                                   f"(largest group has {info['peak_amplitude_rank']} independent flips)")
        return view, info

    for layer, packet in enumerate(packets, 1):
        incoming = word
        for x, angle in _combine(packet, word).items():
            if abs(angle) == 1:
                word ^= x
                info["coherent_flips"] += 1
                if x.bit_count() > 5:
                    wide_word ^= x
                    info["flips_over_five"] += 1
            elif angle:
                remaining.append((x, angle))
        if remaining and layer < len(packets):
            info.update(stopped_at_packet=layer, unresolved_rotations=len(remaining))
            return interference("Nontrivial rotations remain before a noncommuting packet")

    def measure(x):
        return sum(((x & z).bit_count() % 2) << i for i, (_, z, _) in enumerate(zs))

    # Linear contribution of the resolved wide flips, with all signs as
    # evaluated in the full calculation. This is not a second circuit.
    info["wide_flip_output_weight"] = measure(wide_word).bit_count()
    if any(x for x, _, _ in zs):
        bias, flips = _affine_support(zs, word)
    else:
        bias = measure(word) ^ sum((r >> 1) << i for i, (_, _, r) in enumerate(zs))
        flips = []
    info["free_frame_bits"] = len(flips)
    if len(remaining) + len(flips) > n:
        return interference("Dependent flips require a coherent sum")
    # A flip translates the affine space by its Z syndrome. Independence
    # modulo the fair directions ensures distinct paths cannot interfere.
    for x, angle in remaining:
        mask = measure(x)
        angle = abs(angle)
        if angle > .5:
            bias ^= mask
            angle = 1 - angle
        prob = .5 if angle == .5 else sin(pi * angle / 2)**2
        flips.append((mask, prob))
    try:
        view = _measurement(n, bias, flips)
    except _Unsupported as exc:
        return interference(str(exc))
    info.update(independent_flips=len(flips), parity_checks=n - len(flips),
                mode=f"{bias:0{n}b}"[::-1],
                mode_probability=float(np.prod([1 - p for _, p in flips])),
                all_z=(-1)**bias.bit_count() * float(np.prod(
                    [1 - 2*p for mask, p in flips if mask.bit_count() % 2])))
    return view, info


def stream_workspace(n, stream):
    """Conservative numeric workspace estimate for the global parity plan."""
    # Two n-bit masks per rotation, at most two rotations per primitive.
    # Reserve the Clifford frame, pivot tables, inverse map and one shot.
    mask = (n + 8) // 8
    gates = len(stream.wiring) // 3
    return n * (10 * mask + 256) + 2 * gates * (2 * mask + 32)


def _paired_measurement(n, stream, available):
    """Recover product probabilities when all internal CZ signs close in pairs."""
    from .triple_blocks import _project_pairs
    from .triple_correction import _sign_ops, _split_output

    # The first closable pair must be consecutive on both wires. Skip the
    # expanded fit for forward circuits that never revisit such a pair.
    last = [-1] * n
    for i in range(0, len(stream.wiring), 3):
        a, b = stream.wiring[i:i + 2]
        if b < 0:
            continue
        if last[a] == b and last[b] == a:
            break
        last[a], last[b] = b, a
    else:
        return None

    fitted = _sign_ops(None, n, stream, available)
    if fitted is None:
        return None
    ops, error, _, _ = fitted
    # Output CZs and the global phase cannot change measurement probabilities.
    internal, _, _ = _split_output(ops)
    paired = _project_pairs(n, internal)
    if paired is None:
        return None
    remaining, _, pairs, bound = paired
    if any(b >= 0 for _, b, _ in remaining) or error + bound > expm1(_MAX_LOG_ERROR):
        return None

    # Each remaining matrix acts on |0>. Retain both outcomes, including
    # biased superpositions. The amplitude reader keeps the original stream.
    source = np.empty((n, 2))
    for q, _, matrix in remaining:
        source[q] = abs(matrix[:, 0])
    source /= np.linalg.norm(source, axis=1, keepdims=True)
    geometry = TetrahedralMap(n, source)
    geometry.finish()
    return geometry, dict(projected_cz_pairs=pairs, largest_support=1,
                          relative_operator_error_bound=error + bound)


def stream_readout(n, stream, available, *, correction=None):
    """Build a shot plan from the reserved gate stream."""
    def recombine(space, info, constraints):
        from .triple_householder import householder_readout
        return householder_readout(n, stream, space, info, constraints, correction)

    wires = iter(stream.wiring)
    geometry, info = compile_readout(
        n, zip(wires, wires, wires, strict=True), (op.numpy() for op in stream.operators),
        available=available, recombine=recombine,
    )
    if geometry is None and not info.get("constraints"):
        paired = _paired_measurement(n, stream, available)
        if paired is not None:
            geometry, info = paired
    if not isinstance(geometry, TetrahedralMap):
        return geometry, info
    # The neural sampler expands each prefix dependency to a wire index.
    indices = sum((axis & (geometry.sign - 1)).bit_count() for axis, _ in geometry.plan)
    remaining = available - geometry.nbytes - 8 * indices
    if remaining < 128 * n:
        # Local sampling reads the packed equations directly. It does not
        # need to expand the full plan to lists of prefix indices.
        rows = {i: axis for i, (axis, p) in enumerate(geometry.plan) if p == 0}
        if constraint_bytes(rows) + 128 * n > available:
            rows = {}
        info.update(reason="Global parity readout exceeds the workspace",
                    constraints=rows, parity_checks=len(rows))
        return None, info
    return ParityReadout(geometry, remaining // (128 * n)), info
