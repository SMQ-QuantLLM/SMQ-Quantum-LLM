"""Wid coordinates for exact, qubit-zero-first amplitude queries.

P = 2**octave * 65535**side * 3**step (mod 2**width).
A field gives the position. The circuit supplies its complex coefficient.
"""

from operator import index

import numpy as np

from .vertex_field import _min_degree, _reduce, _schedule


def address(width, octave, side, step):
    """Return the register position for a canonical Wid triple."""
    width, octave, side, step = map(index, (width, octave, side, step))
    if width < 1 or not 0 <= octave <= width:
        raise ValueError("Invalid width or octave")
    m = width - octave
    if not 0 <= side < (2 if m >= 2 else 1) or not 0 <= step < 1 << max(0, m - 2):
        raise ValueError("Noncanonical side or step")
    mod = 1 << m
    return ((65535**side * pow(3, step, mod)) % mod) << octave


def coordinates(width, position):
    """Invert one position in O(width) modular operations, including zero."""
    width, position = index(width), index(position)
    if width < 1 or not 0 <= position < 1 << width:
        raise ValueError("Position outside the register")
    if position == 0:
        return width, 0, 0
    octave = (position & -position).bit_length() - 1
    odd = position >> octave
    m = width - octave
    if m <= 2:
        return octave, odd >> 1, 0

    # Powers of three end in 001 or 011. Multiplying by 65535 gives 111 or 101.
    side = (odd >> 2) & 1
    mask = (1 << m) - 1
    value = 65535 if side else 1
    step = ((odd ^ value) >> 1) & 1
    value = value * 3**step & mask
    power = 3
    for j in range(1, m - 2):
        # 3**(2**j) == 1 + 2**(j+2) modulo 2**(j+3), for j >= 1.
        power = power * power & mask
        if (value ^ odd) & (1 << (j + 2)):
            step |= 1 << j
            value = value * power & mask
    return octave, side, step


def advance(width, position, steps=1):
    """Jump by signed Wid steps on an integer register, without walking its orbit."""
    width, position, steps = map(index, (width, position, steps))
    if width < 1 or position < 0 or position.bit_length() > width:
        raise ValueError("Position outside the register")
    if position == 0 or steps == 0:
        return position

    if steps == -1:
        # The final position is the unique y in [0, 2**width) satisfying
        # 3*y = position + carry*2**width. No orbit or period is needed.
        carry = (position if width & 1 else -position) % 3
        return (position + (carry << width)) // 3
    if steps == 1:
        value = 3 * position
        return value - ((value >> width) << width)

    # The order of 3 is 1 modulo 2, 2 modulo 4 and 2**(m-2) for m >= 3.
    # Use the shorter signed distance, including for a jump to the last step.
    m = width - ((position & -position).bit_length() - 1)
    period = 1 << (m - 2 if m >= 3 else m - 1)
    steps %= period
    if steps > period // 2:
        steps -= period
    modulus = 1 << width
    return position * pow(3, steps, modulus) % modulus


def orbit(width, origin, high_bits):
    """Yield all positions sharing the origin's low width-high_bits bits.

    Adding 2**(width-octave-high_bits-2) to step cycles through all high
    bit patterns when at least three bits of the odd part stay fixed.
    """
    width, high_bits = index(width), index(high_bits)
    octave, side, step = map(index, origin)
    address(width, octave, side, step)
    power = max(0, width - octave - 2)
    if not 0 <= high_bits <= max(0, power - 1):
        raise ValueError("Orbit must preserve the three low bits of the odd part")
    mask = (1 << power) - 1
    stride = 1 << (power - high_bits)
    return ((octave, side, (step + j * stride) & mask) for j in range(1 << high_bits))


def _pin(field, suffix):
    """Substitute only signs fixed by a single nonzero readout entry."""
    high = field.n - len(suffix)
    fixed = {}
    terms = list(field.fields)
    for sign, op, bit in zip(field.outputs[high:], field.rotations[high:], suffix):
        row = op[int(bit)]
        support = np.flatnonzero(row)
        if len(support) == 1:
            v = int(support[0])
            fixed[sign] = v
            if row[v] != 1:
                terms.append(((), row[v]))
        else:
            terms.append(((sign,), row))

    ids = {v: i for i, v in enumerate(v for v in range(field.size) if v not in fixed)}
    if fixed:
        terms = [(tuple(ids[s] for s in scope if s not in fixed),
                  data[tuple(fixed.get(s, slice(None)) for s in scope)])
                 for scope, data in terms]
    head = tuple(ids[s] for s in field.outputs[:high])
    order = [ids[s] for s in field.retired + field.outputs if s not in fixed]
    return terms, head, order


def _block(field, suffix, available):
    """Sum internal signs once, leaving the upper output axes open."""
    available -= 512 * (field.size + len(field.fields))
    width = (max(0, available) // 96).bit_length() - 1
    high = field.n - len(suffix)
    if width < max(1, high):
        return None
    terms, head, temporal = _pin(field, suffix)
    if not temporal:
        return None
    # An all-ones scope keeps the open axes together at the end of the
    # schedule. It contributes no numerical factor and is never allocated.
    scopes = [s for s, _ in terms]
    if head:
        scopes.append(head)
    free = set(head)
    count = len(temporal)
    best = None
    for order in (temporal, _min_degree(scopes, count, width),
                  _min_degree(scopes, count, width, fill=True)):
        if order is None:
            continue
        order = [s for s in order if s not in free] + list(head)
        trial = _schedule(scopes, order, width)
        if trial is None:
            continue
        work, peak = trial[:2]
        if 16 * work + 80 * peak <= available and (best is None or trial[:2] < best[:2]):
            best = trial
    if best is None:
        return None

    _, _, code, permutations = best
    data = [weight.transpose(axes)[None] for (_, weight), axes in zip(terms, permutations)]
    if head:
        data.append(None)
    phase, level = 1.+0j, 0.
    cut = count - high
    for inputs in code[:cut]:
        value, shift = _reduce(inputs, data)
        level += shift[0]
        if value.size == 1:
            phase *= value.item()
        data.append(value)

    # Combine remaining factors without summing over any requested output.
    out = np.ones((2,) * high, complex)
    for j, inputs in enumerate(code[cut:]):
        for i, shape in inputs:
            if i < len(data) and i != len(terms):
                out *= data[i].reshape((1,) * j + shape)
    for q, op in enumerate(field.rotations[:high]):
        out = np.moveaxis(np.tensordot(op, out, axes=(1, q)), 0, q)
    return out.ravel() * phase * np.exp(level)


def shared_amplitudes(field, words, available, *, sliced):
    """Recognize a Wid block directly from the requested basis strings."""
    high = len(words).bit_length() - 1
    if high < 1 and not sliced:
        return None
    if high >= field.n:
        return None
    suffix = words[0][high:]
    if any(not w.endswith(suffix) for w in words):
        return None
    if any(len(w) != field.n or set(w) - {"0", "1"} for w in words):
        raise ValueError(f"Expected exactly {field.n} binary digits per bitstring")
    if not high and all(np.count_nonzero(r) > 2 for r in field.rotations):
        return None
    values = _block(field, suffix, available)
    if values is None or not np.isfinite(values).all():
        return None
    return {w: complex(values[int(w[:high] or '0', 2)]) for w in words}
