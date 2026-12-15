"""Optional CPU refinement of an existing checkpoint using the reference simulator.

SMQ_REFINE_MODE selects "gates", "readout", "both" (default) or "precision".
Precision fits a sparse gate basis, trains gate transitions with the SV mixer
and calibrates the readout and observable heads on reference states.
Use --sv-steps 0 to skip mixer training. --no-calibrate skips both calibrations.
"""

from __future__ import annotations

import os
import tempfile
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch

from SMQLLM.checkpoint import load_checkpoint, save_checkpoint
from SMQLLM.corpus import _bits_of, make_batch, random_circuit, record_from_circuit, structured_circuit
from SMQLLM.evaluation import _state_from_tokenized
from SMQLLM.gates import GATE_SPECS, probe_gates
from SMQLLM.model import register_states
from SMQLLM.teacher import (
    _bloch_and_zz_from_psi, sample_teacher_gate_ops, teacher_amplitudes, teacher_probs,
)
from SMQLLM.training import _reference_states, _sv_distance, sv_dynamics_loss, sv_rollout


@torch.no_grad()
def _calibrate(model, tok, *, damp_angles=True):
    """Fit the residual of each learned operator in its existing angle basis."""
    # Let the Fourier basis carry the angular dependence. Keep token inputs intact.
    if damp_angles:
        for net in (model.neural_u1, model.neural_u2):
            net[0].weight[:, -model.b_ang:].mul_(0.01)
    data = sample_teacher_gate_ops(tok, np.random.default_rng(8888), reps_per_gate=256)
    ids, angles = data["op_gids"], data["op_params"]
    _, single, pair = model.synthesize_gates(ids, angles)
    features = model.angle_features(angles).double()
    for gid in ids.unique():
        rows = ids == gid
        if data["op_is_2q"][rows][0]:
            basis, prediction = model.u2_basis, pair
        else:
            basis, prediction = model.u1_basis, single
        residual = data["op_u_tgt"][rows, :prediction.size(-1)] - prediction[rows]
        correction = torch.linalg.lstsq(
            features[rows], residual.double(), rcond=1e-5, driver="gelsd"
        ).solution
        basis.weight[gid].add_(correction.flatten().float())


@torch.no_grad()
def _precision_gates(model, tok, previous_factor):
    """Refit identifiable Fourier coefficients directly to reference operators."""
    data = sample_teacher_gate_ops(tok, np.random.default_rng(8888), reps_per_gate=512)
    ids, angles = data["op_gids"], data["op_params"]
    features = model.angle_features(angles)
    constant = torch.nonzero((features == 1).all(0))[0].item()
    inputs = torch.cat([model.ln_g(model.tok_emb(ids)), features], dim=-1)
    # Preserve the token-dependent offsets. Scale only the nonlinear angle
    # inputs, once, so a repeated refinement does not compound attenuation.
    factor = 1e-6
    for pair, basis, net in ((False, model.u1_basis, model.neural_u1),
                             (True, model.u2_basis, model.neural_u2)):
        net[0].weight[:, -model.b_ang:].mul_(factor / previous_factor)
        offset = 0.1 * net(inputs)
        for gid in ids[data["op_is_2q"] == pair].unique():
            rows = ids == gid
            a = features[rows].double()
            y = data["op_u_tgt"][rows, :offset.size(-1)].double()
            # Unused angles give many redundant constant columns. Keep one
            # intercept and remove coefficients below the float32 fit noise.
            active = a.amax(0) - a.amin(0) > 1e-6
            active[constant] = True
            coef = torch.zeros(a.size(1), y.size(1), dtype=torch.float64)
            coef[active] = torch.linalg.lstsq(a[:, active], y, rcond=1e-5, driver="gelsd").solution
            coef[coef.abs() < 1e-6] = 0
            coef[constant] -= offset[rows].double().mean(0)
            basis.weight[gid].copy_(coef.flatten())
    return factor


@torch.no_grad()
def _gate_rmse(model, tok):
    check = sample_teacher_gate_ops(tok, np.random.default_rng(3457), reps_per_gate=128)
    _, single, pair = model.synthesize_gates(check["op_gids"], check["op_params"])
    two, target = check["op_is_2q"], check["op_u_tgt"]
    return [
        (pred[rows] - target[rows, :pred.size(-1)]).square().mean().sqrt().item()
        for pred, rows in ((single, ~two), (pair, two))
    ]


@torch.no_grad()
def _readout_examples(model, tok, pool, bit_order, seed, seen, count=256, obs=None):
    """Collect exact outcome probabilities and the two readout heads' log odds."""
    rng = np.random.default_rng(seed)
    upper = min(tok.max_qubits, 6)
    rows = []
    heads = {}

    def capture(module, inputs, output):
        heads[module] = output[..., 1] - output[..., 0]

    # Capture both unscaled contributions in one pass through the normal decoder.
    with (model.readout_head.register_forward_hook(capture),
          model.readout_mlp.register_forward_hook(capture)):
        for _ in range(20 * count):
            n = int(rng.integers(min(2, upper), upper + 1))
            qc = structured_circuit(n, 24, rng, pool) if rng.random() < 0.5 else None
            if qc is None:
                qc = random_circuit(n, int(rng.integers(1, 25)), rng, pool)
            _, ids, qs, angles = tok.tokenize_circuit(qc, n, simplify=True)
            key = (n, ids.tobytes(), qs.tobytes(), angles.tobytes())
            if not len(ids) or key in seen:
                continue
            seen.add(key)
            bits = torch.from_numpy(_bits_of(np.arange(1 << n), n))
            state = _state_from_tokenized(model, n, ids, qs, angles, "cpu")
            if obs is None:
                target = torch.from_numpy(teacher_probs(qc, n, bit_order=bit_order))
            else:
                ref = teacher_amplitudes(qc, n, canonical_phase=False)
                h, psi, w, env, _ = state
                local = model._branch_bloch_4(psi, w, right_envs=env)
                hidden = model.obs_head[:-1](torch.cat([h, local], dim=-1))[0]
                baseline = torch.cat([local, torch.zeros_like(local)], dim=-1)[0]
                obs.append((hidden, baseline, torch.from_numpy(_bloch_and_zz_from_psi(ref, n))))
                if bit_order == "little":
                    ref = ref.reshape([2] * n).T.reshape(-1)
                target = torch.from_numpy(np.abs(ref) ** 2)
            # Each register calls the shared heads. Save its outputs before
            # processing the next register, restoring the global wire order.
            base = torch.empty(bits.shape, dtype=torch.float64)
            features = torch.empty((*bits.shape, 2), dtype=torch.float64)
            for wires, part in register_states(state):
                branch, _ = model._compute_branch_logp_and_neural(part, bits[:, wires])
                base[:, wires] = (branch[..., 1] - branch[..., 0]).double()
                features[:, wires, 0] = heads[model.readout_head].double()
                features[:, wires, 1] = heads[model.readout_mlp].double()
            rows.append((base, features, bits, target))
            if len(rows) == count:
                return rows
    raise ValueError(f"Could only generate {len(rows)} distinct readout circuits")


def _readout_tvd(rows, scales):
    """Mean total variation distance over complete measurement distributions."""
    scores = []
    for base, features, bits, target in rows:
        logits = base + features @ scales
        probs = torch.sigmoid((2 * bits - 1) * logits).prod(dim=1)
        scores.append(0.5 * (probs - target).abs().sum())
    return torch.stack(scores).mean().item()


@torch.no_grad()
def _fit_observables(model, train, check):
    """Fit the existing observable output layer, validating each of its eight rows."""
    layer = model.obs_head[-1]
    initial = torch.cat([layer.weight, layer.bias[:, None]], dim=1).T.double()

    def design(rows):
        h, base, target = (torch.cat(parts).double() for parts in zip(*rows))
        x = torch.cat([h, torch.ones_like(h[:, :1])], dim=1)
        return x * model.obs_residual_scale.tanh().double(), base, target

    x, base, target = design(train)
    vx, vb, vt = design(check)
    coef = initial.clone()
    before = ((vb + vx @ coef).clamp(-1, 1) - vt).square().mean(0)
    best = before.clone()
    # Ridge regression around the current weights. Compare with the original
    # predictor on disjoint circuits after the same clipping used in the GUI.
    gram = x.T @ x
    rhs = x.T @ (target - base - x @ initial)
    for penalty in (1e-4, 1e-2, 1.0):
        fit = initial + torch.linalg.solve(gram + penalty * torch.eye(len(gram)), rhs)
        error = ((vb + vx @ fit).clamp(-1, 1) - vt).square().mean(0)
        take = error < best
        coef[:, take] = fit[:, take]
        best[take] = error[take]
    layer.weight.copy_(coef[:-1].T)
    layer.bias.copy_(coef[-1])
    print(f"Observable RMSE  {before.mean().sqrt():.6g} -> {best.mean().sqrt():.6g}", flush=True)
    return dict(obs_rmse_before=before.sqrt().tolist(), obs_rmse_after=best.sqrt().tolist())


@torch.no_grad()
def _calibrate_readout(model, tok, pool, bit_order, *, precision=False):
    """Fit two readout gains and optionally calibrate observables on the same states."""
    seen = set()
    obs_train, obs_check = ([], []) if precision else (None, None)
    train = _readout_examples(model, tok, pool, bit_order, 12974, seen, obs=obs_train)
    check = _readout_examples(model, tok, pool, bit_order, 12556, seen, obs=obs_check)
    base = torch.cat([b.flatten() for b, _, _, _ in train])
    x = torch.cat([f.reshape(-1, 2) for _, f, _, _ in train])
    y = torch.cat([bits.flatten() for _, _, bits, _ in train])
    weights = torch.cat([p[:, None].expand_as(b).flatten() for b, _, _, p in train])
    if precision:
        # Avoid fitting a systematic per-bit bias to a few circuits with large
        # truncation errors. Use inverse baseline TVD with a floor for near-exact states.
        error = torch.tensor([_readout_tvd([row], torch.zeros(2, dtype=torch.float64))
                              for row in train], dtype=weights.dtype)
        sizes = torch.tensor([row[0].numel() for row in train])
        weights /= error.clamp_min(1e-4).repeat_interleave(sizes)
    params = (model.causal_readout_scale, model.neural_readout_scale)
    scales = torch.stack(params).double().tanh()
    before = _readout_tvd(check, scales)
    # Newton updates on the two effective gains. A zero head can make the
    # Hessian singular, so solve for the minimum-norm step.
    for _ in range(16):
        p = torch.sigmoid(base + x @ scales)
        grad = x.T @ (weights * (p - y))
        hessian = (x.T * (weights * p * (1 - p))) @ x
        step = torch.linalg.lstsq(hessian, grad, driver="gelsd").solution
        scales = (scales - step).clamp(-0.999, 0.999)
        if step.norm() < 1e-10:
            break
    after = _readout_tvd(check, scales)
    if after < before:
        for param, value in zip(params, scales.atanh()):
            param.copy_(value)
    else:
        print("Readout validation did not improve. Keeping the original scales.")
        after = before
    print(f"Readout TVD ({len(check)} validation circuits)  {before:.6g} -> {after:.6g}",
          flush=True)
    info = _fit_observables(model, obs_train, obs_check) if precision else {}
    return dict(**info, readout_train_circuits=len(train), readout_validation_circuits=len(check),
                readout_tvd_before=before, readout_tvd_after=after,
                readout_scales=[p.item() for p in params])


def _records(tok, pool, rng, count):
    """Reproduce the mixed circuit exercise without changing the checkpoint vocabulary."""
    records = []
    upper = min(tok.max_qubits, 6)
    for i in range(count):
        n = int(rng.integers(min(2, upper), upper + 1))
        gates = int(rng.integers(1, 25))
        qc = structured_circuit(n, 24, rng, pool) if rng.random() < 0.5 else None
        if qc is None:
            qc = random_circuit(n, gates, rng, pool)
        # One reference shot satisfies make_batch. Only the complete trajectory supervises SV.
        records.append(record_from_circuit(
            tok, qc, n, exact_max_qubits=0, samples_per_circuit=1, seed=i
        ))
    return records


@torch.no_grad()
def _sv_fidelity(model, tok, records):
    """Mean normalized final-state overlap squared at the default rollout bond dimension."""
    by_width = defaultdict(list)
    for record in records:
        by_width[record.n].append(record)
    scores = []
    rng = np.random.default_rng(0)
    for width, rows in by_width.items():
        batch = make_batch(rows, tok, 1, "auto", rng, "cpu")
        rollout = sv_rollout(
            model, batch["gate_ids"], batch["qubits"], batch["params"],
            batch["step_mask"], batch["n_vec"], width
        )
        # Masked steps leave shorter circuits at their final state.
        sites = deque(rollout, maxlen=1).pop()
        targets = [_reference_states(record, tok)[-1] for record in rows]
        scores.append((-_sv_distance(sites.to(torch.complex128), targets)).exp())
    return torch.cat(scores).mean().item()


def _train_mixer(model, tok, pool, steps, *, validation=None):
    precision = validation is not None
    torch.manual_seed(1738 if precision else 1127)
    rng = np.random.default_rng(18510 if precision else 1127)
    model.requires_grad_(False)
    mixer = model.step_mixer_2q
    mixer.requires_grad_(True)
    params = list(mixer.parameters())
    best_step = 0
    if precision:
        # Train the recurrent update against the same complete SV trajectory.
        # Keep calibrated operators, the decoder and all other heads frozen.
        modules = {"mat_1q", "mat_2q", "op_1q", "op_2q", "ln_h", "gate_enc", "ket0_state"}
        transition = [p.requires_grad_(True) for name, p in model.named_parameters()
                      if name.split(".")[0] in modules]
        opt = torch.optim.AdamW([{"params": params, "lr": 2e-3},
                                 {"params": transition, "lr": 1e-3}], weight_decay=1e-3)
        params = params + transition
        best = _sv_fidelity(model, tok, validation)
        saved = [p.detach().clone() for p in params]
    else:
        opt = torch.optim.AdamW(params, lr=1e-3)
    mixer.train()
    records = _records(tok, pool, rng, 640 if precision else 320)
    batch_size = 16
    for step in range(steps):
        start = (step * batch_size) % len(records)
        if start == 0:
            order = rng.permutation(len(records))
        rows = [records[i] for i in order[start:start + batch_size]]
        batch = make_batch(rows, tok, 1, "auto", rng, "cpu")
        opt.zero_grad(set_to_none=True)
        loss = sv_dynamics_loss(model, batch, rows, tok)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if precision and ((step + 1) % 80 == 0 or step + 1 == steps):
            model.eval()
            score = _sv_fidelity(model, tok, validation)
            if score > best:
                best, best_step = score, step + 1
                saved = [p.detach().clone() for p in params]
            print(f"SV step {step + 1}/{steps}  fidelity {score:.4%}  best {best:.4%}",
                  flush=True)
            mixer.train()
    if precision:
        with torch.no_grad():
            for param, value in zip(params, saved):
                param.copy_(value)
    model.eval()
    return best_step if precision else steps


def refine(args) -> None:
    if args.sv_steps < 0 or (args.no_calibrate and args.sv_steps == 0):
        raise SystemExit("Use nonnegative --sv-steps and enable at least one refinement stage.")
    mode = os.environ.get("SMQ_REFINE_MODE", "both").strip().lower()
    if mode not in ("both", "gates", "readout", "precision"):
        raise SystemExit("SMQ_REFINE_MODE must be both, gates, readout or precision.")
    precision = not args.no_calibrate and mode == "precision"
    gates = not args.no_calibrate and mode != "readout"
    readout = not args.no_calibrate and mode != "gates"
    out = Path(args.output)
    if out.exists() or out.is_symlink():
        raise SystemExit(f"Refusing to overwrite {out}. Choose a new --output path.")

    torch.set_num_threads(1)
    model, tok, ck = load_checkpoint(args.checkpoint, "cpu")
    previous = ck.get("progress", {}).get("refinement", {})
    info = {"calibrated": gates, "sv_steps": args.sv_steps, "precision": precision,
            "angles_damped": previous.get("angles_damped", False)}
    info["angle_factor"] = previous.get("angle_factor", 0.01 if info["angles_damped"] else 1.0)
    if args.sv_steps or readout:
        pool = {1: [], 2: [], 3: []}
        for name in probe_gates(verbose=False):
            if name != "ID":
                pool[GATE_SPECS[name][0]].append(name)
    if args.sv_steps:
        check = _records(tok, pool, np.random.default_rng(1128), 320)
        info["sv_validation_circuits"] = len(check)
        info["sv_fidelity_before"] = _sv_fidelity(model, tok, check)
    if gates:
        before = _gate_rmse(model, tok)
        # Use the regular calibrated embeddings for the recurrent updates.
        # Apply the final sparse fit after selecting the best SV weights.
        if not precision or args.sv_steps:
            _calibrate(model, tok, damp_angles=not info["angles_damped"])
            if not info["angles_damped"]:
                info["angle_factor"] = 0.01
        info["angles_damped"] = True
    if args.sv_steps:
        info["sv_selected_step"] = _train_mixer(
            model, tok, pool, args.sv_steps, validation=check if precision else None
        )
    if gates:
        if precision:
            info["angle_factor"] = _precision_gates(model, tok, info["angle_factor"])
        after = _gate_rmse(model, tok)
        info.update(gate_rmse_before=before, gate_rmse_after=after)
        print(f"Gate RMSE  1q {before[0]:.6g} -> {after[0]:.6g}  "
              f"2q {before[1]:.6g} -> {after[1]:.6g}", flush=True)
    if args.sv_steps:
        info["sv_fidelity_after"] = _sv_fidelity(model, tok, check)
        print(f"SV fidelity ({len(check)} validation circuits)  "
              f"{info['sv_fidelity_before']:.4%} -> {info['sv_fidelity_after']:.4%}")
    if readout:
        info.update(_calibrate_readout(model, tok, pool, ck["bit_order"], precision=precision))

    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite model parameters after refinement")
    # Keep the source training position, but discard stale optimizer state and best score.
    progress = {k: v for k, v in ck.get("progress", {}).items()
                if k in ("epoch", "batch", "global_step")}
    progress["refinement"] = info
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "refined.pt"
        save_checkpoint(
            path, model, tok, ck["bit_order"], progress=progress,
            train_args=ck.get("train_args"), history=ck.get("history")
        )
        os.link(path, out)  # Publish atomically only if the destination is still unused.
    print(f"Saved refined checkpoint to {out}")
