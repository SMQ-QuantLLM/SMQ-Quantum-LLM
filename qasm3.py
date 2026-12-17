"""Compile static OpenQASM 3.0 into the engine's existing gate stream."""

from __future__ import annotations

import math
import operator
from copy import deepcopy
from functools import lru_cache

try:
    from openqasm3 import ast as ast3
    from openqasm3.parser import QASM3ParsingError, parse
except ImportError as exc:
    raise ValueError("OpenQASM 3 requires openqasm3[parser]. Install the project requirements.") from exc

from .gates import GATE_SPECS
from .qasm import (BodyStmt, GateDef, _TopInvocation, _assemble, _primitive_leaf_cost,
                   _qasm_gate, _validate_gate_registry)


_CONSTANTS = {"pi": math.pi, "π": math.pi, "tau": math.tau, "τ": math.tau,
              "euler": math.e, "ℇ": math.e}
_BINARY = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
           "**": operator.pow, "%": operator.mod, "<<": operator.lshift, ">>": operator.rshift,
           "&": operator.and_, "|": operator.or_, "^": operator.xor}
_FUNCTIONS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "sqrt": math.sqrt,
              "ln": math.log, "exp": math.exp, "arcsin": math.asin, "arccos": math.acos,
              "arctan": math.atan, "ceil": math.ceil, "floor": math.floor}
_INVERSE = {"s": "sdg", "t": "tdg", "sx": "sxdg"}
_INVERSE.update({v: k for k, v in _INVERSE.items()})
_CONTROL = {"x": "cx", "y": "cy", "z": "cz", "h": "ch", "p": "cp", "rx": "crx",
            "ry": "cry", "rz": "crz", "cx": "ccx", "swap": "cswap", "gphase": "p", "u": "cu"}


def _error(node, message):
    raise ValueError(f"OpenQASM 3 line {node.span.start_line}: {message}")


def _integer(value):
    if type(value) is not int:
        raise ValueError(f"expected an integer, got {value!r}")
    return value


def _negative(x):
    return f"-({x})" if isinstance(x, str) else -x


def _inverse(name, args):
    if name in _INVERSE:
        return _INVERSE[name], args
    if name in {"id", "x", "y", "z", "h", "cx", "cy", "cz", "ch", "swap", "ccx", "cswap"}:
        return name, args
    if name in {"p", "rx", "ry", "rz", "cp", "crx", "cry", "crz", "rxx", "ryy", "rzz", "gphase"}:
        return name, (_negative(args[0]),)
    if name in ("u", "cu"):
        return name, tuple(_negative(args[i]) for i in ((0, 2, 1) if name == "u" else (0, 2, 1, 3)))
    raise ValueError(f"unsupported inverse of {name!r}")


class _Compiler:
    def __init__(self):
        self.qregs, self.cregs = {}, {}
        self.wires, self.bits = {}, {}
        self.constants = dict(_CONSTANTS)
        self.registry = {}
        self.calls = []
        self.measurements = []
        self.n = self.c = 0

    def value(self, expr, env):
        # Resolve only the expression nodes allowed in a static circuit. Gate
        # formal parameters remain symbolic for the lazy macro expander.
        if isinstance(expr, (ast3.IntegerLiteral, ast3.FloatLiteral)):
            return expr.value
        if isinstance(expr, ast3.Identifier):
            if expr.name not in env:
                _error(expr, f"unknown or runtime value {expr.name!r}")
            return env[expr.name]
        if isinstance(expr, ast3.SizeOf) and expr.index is None:
            return len(self.resolve(expr.target, self.wires, env))
        if isinstance(expr, ast3.UnaryExpression) and expr.op.name == "-":
            return _negative(self.value(expr.expression, env))
        if isinstance(expr, ast3.BinaryExpression) and expr.op.name in _BINARY:
            left, right = self.value(expr.lhs, env), self.value(expr.rhs, env)
            op = expr.op.name
            if isinstance(left, str) or isinstance(right, str):
                if op not in ("+", "-", "*", "/", "**"):
                    _error(expr, "unsupported operator in a gate parameter")
                return f"({left}){op}({right})"
            if op == "/" and type(left) is type(right) is int:
                return (abs(left) // abs(right)) * (-1 if (left < 0) != (right < 0) else 1)
            return _BINARY[op](left, right)
        if isinstance(expr, ast3.FunctionCall) and expr.name.name in _FUNCTIONS and len(expr.arguments) == 1:
            name = expr.name.name
            arg = self.value(expr.arguments[0], env)
            return f"{name}({arg})" if isinstance(arg, str) else _FUNCTIONS[name](arg)
        _error(expr, f"unsupported static expression {type(expr).__name__}")

    def indices(self, expr, env, width=None):
        if isinstance(expr, ast3.DiscreteSet):
            return tuple(_integer(self.value(i, env)) for i in expr.values)
        if not isinstance(expr, ast3.RangeDefinition):
            _error(expr, "expected a static range or index set")
        step = 1 if expr.step is None else _integer(self.value(expr.step, env))
        if not step:
            _error(expr, "zero range step")
        if width is None and (expr.start is None or expr.end is None):
            _error(expr, "for loops need finite bounds")
        first = (0 if step > 0 else width-1) if expr.start is None else _integer(self.value(expr.start, env))
        last = (width-1 if step > 0 else 0) if expr.end is None else _integer(self.value(expr.end, env))
        return range(first, last + (1 if step > 0 else -1), step)

    def resolve(self, ref, registers, env):
        if isinstance(ref, ast3.Concatenation):
            return tuple(self.resolve(ref.lhs, registers, env)) + tuple(self.resolve(ref.rhs, registers, env))
        if isinstance(ref, ast3.Identifier):
            if ref.name not in registers:
                _error(ref, f"unknown register {ref.name!r}")
            return registers[ref.name]
        if isinstance(ref, ast3.IndexedIdentifier) and len(ref.indices) == 1:
            base, index = ref.name, ref.indices[0]
        elif isinstance(ref, ast3.IndexExpression):
            base, index = ref.collection, ref.index
        else:
            _error(ref, "expected a register or a one-dimensional index")
        wires = self.resolve(base, registers, env)
        if isinstance(index, list):
            if len(index) != 1:
                _error(ref, "expected one register index")
            index = index[0]
        if isinstance(index, (ast3.RangeDefinition, ast3.DiscreteSet)):
            ids = self.indices(index, env, len(wires))
        else:
            ids = (_integer(self.value(index, env)),)
        if not ids or any(i < 0 or i >= len(wires) for i in ids):
            _error(ref, "empty slice or register index out of range")
        return tuple(wires[i] for i in ids)

    def declare(self, name, node):
        if name in self.constants or name in self.wires or name in self.bits or name in self.registry:
            _error(node, f"duplicate declaration {name!r}")

    def measure(self, source, target, env):
        wires = self.resolve(source, self.wires, env)
        bits = self.resolve(target, self.bits, env) if target is not None else [None] * len(wires)
        if len(wires) != len(bits):
            _error(source, "mismatched measurement widths")
        self.measurements.extend(zip(wires, bits))

    def gates(self, node, env, formal=None):
        if isinstance(node, ast3.QuantumPhase):
            name, args = "gphase", (self.value(node.argument, env),)
        elif isinstance(node, ast3.QuantumGate) and node.duration is None:
            name = node.name.name
            args = tuple(self.value(a, env) for a in node.arguments)
        else:
            _error(node, "expected an untimed gate call")
        if name in self.registry:
            definition = self.registry[name]
            arity = definition.arity
            if node.modifiers or len(args) != len(definition.params):
                _error(node, f"invalid arguments or unsupported modifier for gate {name!r}")
        elif name == "gphase":
            arity = 0
        elif name == "cu":
            if len(args) != 4:
                _error(node, "cu expects four angles")
            arity = 2
        else:
            name = {"phase": "p", "cphase": "cp", "U": "u", "CX": "cx"}.get(name, name)
            canonical, _ = _qasm_gate(name, [0.] * len(args))
            arity = GATE_SPECS[canonical][0]

        repeats = 1
        controls = []
        for mod in node.modifiers:
            kind = mod.modifier.name
            arg = 1 if mod.argument is None else _integer(self.value(mod.argument, env))
            if kind in ("ctrl", "negctrl"):
                if arg < 1 or arg > len(node.qubits):
                    _error(mod, "invalid control count")
                controls.extend([kind == "negctrl"] * arg)
            elif kind == "inv":
                repeats *= -1
            elif kind == "pow":
                repeats *= arg
            else:
                _error(mod, f"unsupported modifier {kind!r}")
        if repeats < 0:
            name, args = _inverse(name, args)
        if len(node.qubits) != arity + len(controls):
            _error(node, f"gate {name!r} expects {arity + len(controls)} operands")
        for _ in controls:
            if name in ("s", "sdg", "t", "tdg"):
                args = ({"s": math.pi/2, "sdg": -math.pi/2, "t": math.pi/4, "tdg": -math.pi/4}[name],)
                name = "p"
            if name not in _CONTROL:
                _error(node, f"unsupported controlled gate {name!r}")
            if name == "u":
                args += (0.,)
            name = _CONTROL[name]

        if formal is None:
            columns = [self.resolve(q, self.wires, env) for q in node.qubits]
        else:
            if any(not isinstance(q, ast3.Identifier) or q.name not in formal for q in node.qubits):
                _error(node, "gate body must use its formal qubits")
            columns = [(q.name,) for q in node.qubits]
        count = max(map(len, columns), default=1)
        if any(len(col) not in (1, count) for col in columns):
            _error(node, "mismatched register widths")
        for row in range(count):
            qs = tuple(col[0 if len(col) == 1 else row] for col in columns)
            if len(set(qs)) != len(qs):
                _error(node, "repeated qubit in gate")
            if not repeats:
                continue
            negative = [q for q, flip in zip(qs, controls) if flip]
            for q in negative:
                yield "x", (), (q,)
            for _ in range(abs(repeats)):
                if name == "cu" and name not in self.registry:
                    # U = P(phi) RY(theta) P(lambda). Its controlled global
                    # phase becomes a relative phase on the control wire.
                    theta, phi, lam, gamma = args
                    if gamma:
                        yield "p", (gamma,), (qs[0],)
                    yield "cp", (lam,), qs
                    yield "cry", (theta,), qs
                    yield "cp", (phi,), qs
                elif name == "gphase":
                    # X P(a) X P(a) = exp(ia) I on any existing wire.
                    wire = formal[0] if formal else 0
                    for g in ("p", "x", "p", "x"):
                        yield g, args if g == "p" else (), (wire,)
                else:
                    yield name, args, qs
            for q in reversed(negative):
                yield "x", (), (q,)

    def define_gate(self, node):
        name = node.name.name
        self.declare(name, node)
        params = tuple(x.name for x in node.arguments)
        wires = tuple(x.name for x in node.qubits)
        if len(set(params + wires)) != len(params + wires):
            _error(node, "duplicate gate parameter")
        env = dict(self.constants)
        env.update({k: k for k in params})
        body = []
        for item in node.body:
            if isinstance(item, ast3.QuantumBarrier):
                continue
            for g, args, ids in self.gates(item, env, wires):
                body.append(BodyStmt(g, tuple(map(str, args)), ids))
        self.registry[name] = GateDef(name, params, wires, tuple(body),
                                      (node.span.start_line, node.span.start_column),
                                      {q: i for i, q in enumerate(wires)},
                                      {p: i for i, p in enumerate(params)})

    def statements(self, block, env, *, local=False):
        for node in block:
            if isinstance(node, ast3.Include) and not local:
                if node.filename not in ("stdgates.inc", "qelib1.inc"):
                    _error(node, f"unsupported include {node.filename!r}")
            elif isinstance(node, ast3.QubitDeclaration) and not local:
                name = node.qubit.name
                self.declare(name, node)
                size = 1 if node.size is None else _integer(self.value(node.size, env))
                if size <= 0:
                    _error(node, "expected a positive qubit width")
                self.qregs[name] = self.n, size
                self.wires[name] = range(self.n, self.n + size)
                self.n += size
            elif isinstance(node, (ast3.ClassicalDeclaration, ast3.IODeclaration)) and not local:
                if not isinstance(node.type, ast3.BitType) or (
                        isinstance(node, ast3.IODeclaration) and node.io_identifier.name != "output"):
                    _error(node, "only bit declarations and bit outputs are supported")
                name = node.identifier.name
                self.declare(name, node)
                size = 1 if node.type.size is None else _integer(self.value(node.type.size, env))
                if size <= 0:
                    _error(node, "expected a positive bit width")
                self.cregs[name] = self.c, size
                self.bits[name] = range(self.c, self.c + size)
                self.c += size
                init = getattr(node, "init_expression", None)
                if isinstance(init, ast3.QuantumMeasurement):
                    self.measure(init.qubit, node.identifier, env)
                elif init is not None:
                    _error(node, "unsupported classical bit initializer")
            elif isinstance(node, ast3.ConstantDeclaration) and not local:
                name = node.identifier.name
                self.declare(name, node)
                if not isinstance(node.type, (ast3.IntType, ast3.UintType, ast3.FloatType, ast3.AngleType)):
                    _error(node, "expected a numeric constant")
                value = self.value(node.init_expression, env)
                if isinstance(node.type, (ast3.IntType, ast3.UintType)):
                    value = _integer(value)
                    if isinstance(node.type, ast3.UintType) and value < 0:
                        _error(node, "negative unsigned constant")
                else:
                    value = float(value)
                env[name] = value
            elif isinstance(node, ast3.AliasStatement) and not local:
                self.declare(node.target.name, node)
                self.wires[node.target.name] = self.resolve(node.value, self.wires, env)
            elif isinstance(node, ast3.QuantumGateDefinition) and not local:
                self.define_gate(node)
            elif isinstance(node, ast3.ForInLoop):
                for i in self.indices(node.set_declaration, env):
                    self.statements(node.block, {**env, node.identifier.name: i}, local=True)
            elif isinstance(node, ast3.QuantumBarrier):
                for ref in node.qubits:
                    self.resolve(ref, self.wires, env)
            elif isinstance(node, ast3.QuantumMeasurementStatement):
                self.measure(node.measure.qubit, node.target, env)
            elif isinstance(node, (ast3.QuantumGate, ast3.QuantumPhase)):
                if self.measurements:
                    _error(node, "only terminal measurements are supported")
                for g, args, qs in self.gates(node, env):
                    if not all(math.isfinite(a) for a in args):
                        _error(node, "non-finite gate parameter")
                    self.calls.append(_TopInvocation(g, tuple(map(float, args)), qs,
                                                     (node.span.start_line, node.span.start_column)))
            else:
                _error(node, f"unsupported {type(node).__name__} in a static circuit")


@lru_cache(maxsize=1)
def _compile(text):
    """Share the last gate stream between Studio preview, Wid and its clock."""
    try:
        program = parse(text)
    except QASM3ParsingError as exc:
        # Some ANTLR errors have no message, but retain the offending token.
        errors = getattr(exc.__cause__, "args", ())
        token = getattr(errors[0], "offendingToken", None) if errors else None
        if token is not None:
            detail = f"line {token.line}, column {token.column + 1} near {token.text!r}"
            if token.text == "OPENQASM":
                detail += ". Found a second program header. Run one program at a time."
        else:
            detail = str(exc)
        raise ValueError(f"Invalid OpenQASM 3 syntax {detail}".rstrip()) from exc
    if program.version not in ("3", "3.0"):
        raise ValueError(f"Unsupported OpenQASM version {program.version}")
    compiler = _Compiler()
    try:
        compiler.statements(program.statements, compiler.constants)
    except ArithmeticError as exc:
        raise ValueError(f"Invalid arithmetic in OpenQASM 3 expression ({exc})") from exc
    if not compiler.n:
        raise ValueError("No qubits declared in OpenQASM 3 program")
    registry = compiler.registry
    costs = _validate_gate_registry(registry)
    total = sum(costs[op.name] if op.name in costs else _primitive_leaf_cost(op.name, len(op.params))
                for op in compiler.calls)
    return (tuple(compiler.calls), registry, total, compiler.qregs, compiler.cregs,
            tuple(compiler.measurements))


def parse_static(text):
    # Every caller owns its mutable circuit, registry and appended instructions.
    calls, registry, total, qregs, cregs, measurements = _compile(text)
    qc, n = _assemble(calls, deepcopy(registry), total, qregs.copy(), cregs.copy(), False, "3.0")
    qc.qasm_measurements = measurements
    return qc, n
