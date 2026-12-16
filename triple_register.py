"""Triple inference register for learned one- and two-wire operators."""

from __future__ import annotations

import os
import warnings
import torch

from . import triple_parity
from .tensor_register import TensorBudgetExceeded, TensorRegister
from .tetrahedron import GateStream, TetrahedralMap


class TripleRegister(TensorRegister):
    """Keep the learned field separate from the optional fitted readouts."""

    def __init__(self, order, device):
        self.order = list(order)
        self.n = len(order)
        self.device = device
        self.budget = int(os.environ.get("SMQ_TENSOR_MB", "5120")) << 20
        self.storage = 0
        self.pair_updates = 0
        self.geometry = None
        self._moments = None
        self._echo = None
        self._parity = None
        self._separator = None
        self._standard = None
        self._constraints = {}
        self.parity_info = None
        self._readout_stream = None
        self._amp_stream = None
        self._amplitudes = None
        self._neural_plan = None
        self._direct_field = False
        self._stream = GateStream()

    def apply(self, qubits, u1, u2, *, last):
        def ops(pred, d):
            re, im = pred[0].detach().to("cpu", torch.float64).chunk(2, -1)
            return torch.complex(re, im).reshape(-1, d, d)

        one, two = ops(u1, 2), ops(u2, 4)
        for k, (a, b) in enumerate(qubits[0].detach().cpu().tolist()):
            if a < 0:
                continue
            if b < 0 or a == b:
                self._stream.append(a, -1, one[k])
            else:
                self._stream.append(a, b, two[k])
                self.pair_updates += 1
        self._check_workspace(self._stream.nbytes)

    def finish(self, *, direct_only=False):
        if self.geometry is not None:
            return
        geometry = self._stream.compile(self.n, self.budget, direct_only=direct_only)
        if geometry is None:
            # No direct amplitude map. Keep the predicted gates for readout.
            self.storage = self._stream.nbytes
            return
        self._check_workspace(self._stream.nbytes + geometry.nbytes)
        self.storage = geometry.nbytes
        self.geometry = geometry
        # A vertex field folds adjacent local gates into its tensors. Keep
        # the interned primitives for one lazy readout attempt on such fields.
        if not direct_only and geometry.plan is None and getattr(geometry, "parities", None) is None:
            available = self.budget - self.storage - self._stream.nbytes
            if triple_parity.stream_workspace(self.n, self._stream) <= available:
                self._readout_stream = self._stream
                self.storage += self._stream.nbytes
            else:
                self.parity_info = {"reason": "Global parity masks exceed the workspace"}
        self._stream = None

    @property
    def predicted_stream(self):
        """The original neural gates, if retained before or after sampling."""
        return self._stream or self._amp_stream or self._readout_stream

    @property
    def readout_batch(self):
        if self.geometry.plan is None:
            if self._standard is None and self.predicted_stream is not None:
                if hasattr(self._parity, "raw_crossings"):
                    self._standard = self._parity
                else:
                    from .triple_householder import raw_columns
                    self._standard = raw_columns(self.geometry, self.predicted_stream,
                                                 self.budget - self.storage)
                    if self._standard is not None:
                        self.storage += self._standard.nbytes
            if self._standard is not None:
                return self._standard.readout_batch
            return self.geometry.readout_batch
        return max(1, (self.budget - self.storage) // (128 * self.n))

    def sampling_view(self, moment_order=None, *, coherent=False, correction=None, sign_sampler=None,
                      direct=False):
        """Try global readout before either local moments or a full sign sum."""
        if moment_order is None and not coherent:
            return self
        if moment_order is not None and moment_order < 2:
            raise ValueError("The Triple moment order must be at least two")
        field = self.geometry
        if isinstance(field, TetrahedralMap):
            if field.plan is not None or field.parities is not None:
                return self
            # An unbounded parity elimination would delegate to this field.
            field = field.joint
        # A reversible echo can draw in its intermediate basis at unit
        # temperature. Other temperatures need the original wire prefixes.
        if (direct and moment_order is not None and sign_sampler is None
                and self._parity is None and not self._constraints):
            from .triple_moments import echo_readout
            if self._echo is None:
                self._echo = echo_readout(field, self.budget - self.storage,
                                          stream=self.predicted_stream)
                if self._echo is not None:
                    self.storage += self._echo.nbytes
            if self._echo is not None:
                return self._echo
        elif self._echo is not None:
            self.storage -= self._echo.nbytes
            self._echo = None
        if self._readout_stream is not None:
            # A previous amplitude query must not reduce the shot workspace.
            if self._standard is not None:
                self.storage -= self._standard.nbytes
                self._standard = None
            if self._amplitudes is not None:
                self.storage -= self._amplitudes.nbytes
                self._amplitudes = None
            self._parity, self.parity_info = triple_parity.stream_readout(
                self.n, self._readout_stream, self.budget - self.storage, correction=correction
            )
            # A failed unitary fit can still be read directly from the raw
            # learned matrices. Never discard recovered support equations.
            if (self._parity is None and "rotations" not in self.parity_info
                    and not self.parity_info.get("constraints")):
                from .triple_householder import raw_columns
                view = raw_columns(self.geometry, self._readout_stream, self.budget - self.storage)
                if view is not None:
                    self._parity = view
                    self.parity_info = dict(raw_operators=True, largest_support=0,
                                            relative_operator_error_bound=0.,
                                            householder_crossings=view.raw_crossings,
                                            householder_columns=view.left.shape[1])
            # Keep the operators for readers without complex phases.
            self._amp_stream = self._readout_stream
            self._readout_stream = None
            self._constraints = self.parity_info.pop("constraints", {})
            self.storage += triple_parity.constraint_bytes(self._constraints)
            if self._parity is not None:
                self.storage += self._parity.nbytes
        if self._parity is not None:
            error = self.parity_info["relative_operator_error_bound"]
            if "householder_columns" in self.parity_info:
                if self.parity_info.get("raw_operators"):
                    return self._parity
                warnings.warn(
                    "Triple Householder QR recombination retains both crossing phases. "
                    f"Estimated relative operator error bound for fitted gates {error:.3g}.",
                    RuntimeWarning, stacklevel=3,
                )
                return self._parity
            method = ("coherent parity readout" if "interference_directions" in self.parity_info
                      else "global parity readout")
            warnings.warn(
                f"Approximate Triple sampling with {method}. "
                f"Estimated relative operator error bound {error:.3g} before neural readout. "
                "Full-distribution fidelity is unknown.",
                RuntimeWarning, stacklevel=3,
            )
            return self._parity

        # A global parity group can be too wide even when very few field
        # signs connect two groups of outputs. Only direct Born draws may
        # change wire order. Tempered decoding needs the original prefixes.
        if direct and "peak_amplitude_rank" in self.parity_info:
            if self._separator is None:
                from .triple_separator import shared_sign_readout
                self._separator = shared_sign_readout(field, self._constraints, self.budget - self.storage)
                if self._separator is not None:
                    self.storage += self._separator.nbytes
            if self._separator is not None:
                return self._separator

        reason = self.parity_info["reason"]
        if coherent:
            # The direct Triple field streams sign assignments if its paired
            # tables do not fit. Never use an earlier cached moment view here.
            warnings.warn(
                f"{reason}. Using Triple's full sign sum for sampling. "
                "Streaming sign assignments can take exponential time.",
                RuntimeWarning, stacklevel=3,
            )
            return self

        if sign_sampler is not None:
            view = sign_sampler(self)
            if view is not None:
                return view
            reason = f"{reason}. No compatible sign sampler fits the workspace and parity checks"

        from .triple_moments import TripleMoments

        if self._constraints:
            count = len(self._constraints)
            parity_note = (f"Retained {count} global parity check{'s' if count != 1 else ''}. "
                           "Estimated relative operator error bound "
                           f"{self.parity_info['relative_operator_error_bound']:.3g} before neural readout.")
        else:
            parity_note = "No global parity checks retained."
        warnings.warn(
            f"Approximate Triple sampling with order {moment_order} moments. "
            f"{reason}. {parity_note} "
            "Correlations outside the retained neighborhoods are approximated. "
            "Full-distribution fidelity is unknown.",
            RuntimeWarning, stacklevel=3,
        )
        if self._moments is None or self._moments.order != moment_order:
            self._moments = TripleMoments(field, moment_order, constraints=self._constraints)
        return self._moments

    def neural_amplitude_plan(self, max_bond, *, correction=None):
        """Reuse a completed complex readout or build a Triple parity plan."""
        from .triple_amplitudes import AmplitudePlan, AmplitudesUnavailable, compile_amplitudes

        if self._separator is not None:
            return self._separator
        if max_bond is not None and getattr(self._parity, "columns", None) is not None:
            return self._parity
        if self._neural_plan is not None and self._neural_plan[0] == max_bond:
            return self._neural_plan[1]
        if isinstance(self._amplitudes, AmplitudePlan):
            return self._amplitudes
        stream = self.predicted_stream
        if stream is None:
            raise AmplitudesUnavailable("Triple has no retained gate stream for this amplitude query.")
        self._neural_plan = None
        plan = compile_amplitudes(self.n, stream, self.budget - self.storage,
                                  neural=True, max_bond=max_bond, correction=correction)
        # Only standalone amplitude registers own a separate plan. Studio
        # must leave the sampler's workspace and complete sums untouched.
        # Sign responses can depend on the current correction weights.
        if self.geometry is None and not hasattr(plan, "sign_width"):
            self._neural_plan = max_bond, plan
        return plan

    def triple_log_amplitudes(self, bits):
        """Bounded complex readout, independent of the sampled probabilities."""
        if self._separator is not None:
            return self._separator.log_amplitudes(bits)
        if getattr(self._parity, "columns", None) is not None:
            return self._parity.log_amplitudes(bits)
        if isinstance(self.geometry, TetrahedralMap):
            return self.log_amplitudes(bits)
        from .triple_amplitudes import AmplitudePlan, AmplitudesUnavailable, UnsupportedFit, compile_amplitudes

        if self._amplitudes is None and not self._direct_field:
            stream = self._readout_stream or self._amp_stream
            if stream is None:
                raise AmplitudesUnavailable(self.parity_info["reason"])
            try:
                plan = compile_amplitudes(self.n, stream, self.budget - self.storage)
            except UnsupportedFit:
                self._direct_field = True
            else:
                self._amplitudes = plan
                self.storage += plan.nbytes
                warnings.warn(
                    "Triple amplitudes use fitted operators. "
                    f"Estimated relative operator error bound {plan.error:.3g}.",
                    RuntimeWarning, stacklevel=3,
                )
            # Only this plan also serves neural queries. Preserve the learned
            # gates for the parity reader after other forms of readout.
            if self._amp_stream is not None and isinstance(self._amplitudes, AmplitudePlan):
                self.storage -= stream.nbytes
                self._amp_stream = None
        if self._direct_field:
            try:
                return self.geometry.log_amplitudes(bits, workspace=self.budget - self.storage)
            except TensorBudgetExceeded as exc:
                raise AmplitudesUnavailable(str(exc)) from exc
        return self._amplitudes.log_amplitudes(bits)

    def log_amplitudes(self, bits):
        if self._standard is not None:
            return self._standard.log_amplitudes(bits)
        if not isinstance(self.geometry, TetrahedralMap):
            return self.geometry.log_amplitudes(bits)
        size = self.n * 64 + 64
        self._check_workspace(size)
        batch = (self.budget - self.storage) // size
        mag, phase = zip(*(self.geometry.log_amplitudes(rows) for rows in bits.split(batch)))
        return torch.cat(mag), torch.cat(phase)

    def conditionals(self, bits):
        self._check_workspace(64 * (self.n + len(bits)))
        if self._standard is None:
            yield from self.geometry.conditionals(bits)
        else:
            # Match the probability floor in VertexField.conditionals before
            # passing these values to the Standard neural decoder.
            for logp in self._standard.conditionals(bits):
                yield logp.exp().clamp_min(1e-12).log().log_softmax(dim=-1)

    def observables(self):
        return (self._standard or self.geometry).observables(self.device)
