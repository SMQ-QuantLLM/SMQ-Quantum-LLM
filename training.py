"""Training loop, learning-rate schedule, and curriculum management for SMQLLM."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from SMQLLM.checkpoint import _torch_load, save_checkpoint
from SMQLLM.corpus import GenConfig, build_random_corpus, load_corpus, make_batch, save_corpus
from SMQLLM.evaluation import evaluate, print_worst_circuits
from SMQLLM.gates import GATE_SPECS, probe_gates
from SMQLLM.model import ModelConfig, QuantumLLM, count_params, qubit_pos_encoding
from SMQLLM.teacher import OBS_DIM
from SMQLLM.tokenizer import CircuitTokenizer
from SMQLLM.utils import CKPT_FORMAT, autocast_ctx, default_device


def lr_at(step: int, total: int, lr: float, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def _sv_registers(model, gate_ids, qubits, params, step_mask, width):
    """Learned recurrent state. Never consumes reference tensors or branch features."""
    h = model.init_state(len(gate_ids), width, gate_ids.device)
    gates, _, _ = model.synthesize_gates(gate_ids, params, only_enc=True)
    touches = gate_ids.new_zeros((len(gate_ids), width))
    for t in range(gate_ids.size(1)):
        qs, active = qubits[:, t], step_mask[:, t]
        h = model.apply_gate_step(h, qs, gates[:, t], active)
        touches.scatter_add_(1, qs.clamp_min(0), ((qs >= 0) & active[:, None]).long())
        yield h, touches > 0


def _sv_sites(model, h, touched, rank, attn_mask=None):
    """Decode two complex matrices per wire, with extra mixer queries for larger bonds."""
    d = h.size(-1)
    blocks = max(1, math.ceil(4 * rank**2 / d) - 1)
    codes = qubit_pos_encoding(blocks, d, h.device)[0]
    offsets = (codes - codes[:1])[:, None, None, :]
    mixed = [model.step_mixer_2q(h + offset, attn_mask=attn_mask) - offset
             for offset in offsets]
    features = torch.cat([mixed[0], h, *mixed[1:]], dim=-1)[..., :4 * rank**2].float()
    sites = torch.view_as_complex(features.reshape(*h.shape[:2], rank, 2, rank, 2).contiguous())
    # Untouched qubits are |0> and transmit the virtual bond unchanged.
    vacuum = sites.new_zeros(rank, 2, rank)
    vacuum[:, 0, :] = torch.eye(rank, device=h.device)
    return torch.where(touched[..., None, None, None], sites, vacuum)


def sv_rollout(model, gate_ids, qubits, params, step_mask, lengths, width, bond_dim=1):
    """Yield the predicted complex matrix product state after each gate, without a teacher.

    Contract A[0, :, b0, :] ... A[n-1, :, bn-1, :] between unit boundary
    vectors e0 for any bitstring b. Normalize the resulting state before use.
    """
    valid = torch.arange(width, device=gate_ids.device)[None, :] < lengths[:, None]
    rank = max(bond_dim, math.isqrt(model.cfg.d_model // 2))
    for h, touched in _sv_registers(model, gate_ids, qubits, params, step_mask, width):
        yield _sv_sites(model, h, touched, rank, valid[:, None, None, :])


def _reference_states(record, tok):
    """Replay the same primitive gates on the reference simulator; keep all Schmidt sectors."""
    from smq_transformer import Transformer

    cached = getattr(record, "_sv_states", None)
    if cached is not None:
        return cached
    reg = Transformer(record.n)
    states = []
    for name, qs, ps in tok.decode_ops_from_prefix(record.ids, record.ang)[1]:
        if len(qs) == 1:
            reg.apply_1q(name, qs[0], ps)
        else:
            reg.apply_2q(name, qs[0], qs[1], ps)
        # The reference replaces touched tensors, so snapshots can share unchanged sites.
        states.append(tuple(reg.tensors))
    if record.n <= 8:
        record._sv_states = states
    return states


def _log_overlap(left, right):
    """Batched log |<left|right>|. Sum both physical indices at every site."""
    env = left[0].new_ones((len(left[0]), 1, 1))
    scale = env.real.new_zeros(len(env))
    for a, b in zip(left, right):
        env = a[:, :, 0].mH @ env @ b[:, :, 0] + a[:, :, 1].mH @ env @ b[:, :, 1]
        norm = torch.linalg.vector_norm(env, dim=(1, 2)).clamp_min(1e-30)
        env = env / norm[:, None, None]
        scale = scale + norm.log()
    return scale


def _sv_distance(sites, references):
    """Negative log fidelity of entire pure states, independent of gauge and global phase."""
    n = len(references[0])
    pred, target = [], []
    for q in range(n):
        a = sites[:, q]
        if q == 0:
            a = a[:, :1]
        if q == n - 1:
            a = a[..., :1]
        pred.append(a)
        cores = [state[q] for state in references]
        rows = max(x.size(0) for x in cores)
        cols = max(x.size(2) for x in cores)
        padded = torch.stack([
            x if x.shape == (rows, 2, cols) else F.pad(x, (0, cols - x.size(2), 0, 0, 0, rows - x.size(0)))
            for x in cores
        ])
        target.append(padded.to(device=sites.device, dtype=sites.dtype))
    # F = |<pred|target>|^2 / (<pred|pred> <target|target>).
    return (_log_overlap(pred, pred) + _log_overlap(target, target)
            - 2 * _log_overlap(pred, target)).clamp_min(0)


def sv_dynamics_loss(model, batch, records, tok):
    """Compare each recurrent prediction to the complete teacher state at the same step."""
    trajectory = list(_sv_registers(
        model, batch["gate_ids"], batch["qubits"], batch["params"], batch["step_mask"], batch["n_max"]
    ))
    groups = {}
    # Mirror make_batch's exclusion of records with no usable teacher targets.
    usable = (r for r in records if r.probs is not None or (r.samples is not None and len(r.samples)))
    for i, record in enumerate(usable):
        for t, state in enumerate(_reference_states(record, tok)):
            # Only the output shape depends on the current reference bond sizes.
            # Never truncate the teacher or use future gates to size a prediction.
            rank = max(math.isqrt(model.cfg.d_model // 2), max(x.size(2) for x in state))
            h, touched = trajectory[t]
            groups.setdefault((record.n, rank), []).append(
                (h[i, :record.n], touched[i, :record.n], state)
            )
    losses = []
    for (n, rank), rows in groups.items():
        hidden, touched, refs = zip(*rows)
        sites = _sv_sites(model, torch.stack(hidden), torch.stack(touched), rank)
        losses.append(_sv_distance(sites, refs) / n)
    return torch.cat(losses).mean() if losses else batch["params"].new_zeros(())


def train(args) -> None:
    sv_weight = getattr(args, "sv_dynamics_weight", 0.0)
    if not math.isfinite(sv_weight) or sv_weight < 0:
        raise ValueError("--sv-dynamics-weight must be finite and nonnegative")
    device = args.device or default_device()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    resume_path = None
    if args.resume == "auto":
        resume_path = out / "last.pt" if (out / "last.pt").exists() else None
    elif args.resume:
        resume_path = Path(args.resume)
    ck = _torch_load(resume_path, device) if resume_path else None
    if ck is not None and ck.get("format") != CKPT_FORMAT:
        raise ValueError("resume checkpoint has the wrong format")

    if ck is not None:
        tok = CircuitTokenizer.from_dict(ck["tokenizer"])
        cfg = ModelConfig(**ck["model_config"])
        bit_order = ck["bit_order"]
        print(f"resuming from {resume_path} (model config taken from checkpoint)")
    else:
        tok = CircuitTokenizer(args.tok_max_qubits, args.extra_gates or ())
        cfg = ModelConfig(
            vocab_size=tok.vocab_size,
            angle_id=tok.angle,
            m0_id=tok.m0,
            m1_id=tok.m1,
            d_model=args.d_model,
            n_heads=args.heads,
            n_layers=args.layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
            n_angle_freqs=args.angle_freqs,
            max_seq_len=args.max_seq_len,
            max_qubits=args.tok_max_qubits,
        )
        bit_order = args.teacher_bit_order

    gen = GenConfig(
        args.min_qubits,
        args.max_qubits,
        args.min_gates,
        args.max_gates,
        args.structured_fraction,
    )
    if gen.max_qubits > tok.max_qubits:
        print(
            f"warning: --max-qubits {gen.max_qubits} exceeds the checkpoint's tokenizer capacity "
            f"({tok.max_qubits}); capping at {tok.max_qubits} (train a new model for more qubits)"
        )
        gen.max_qubits = tok.max_qubits
        gen.min_qubits = min(gen.min_qubits, gen.max_qubits)
    cache = Path(args.corpus_cache) if args.corpus_cache else None
    train_recs = load_corpus(Path(f"{cache}_train.pkl"), tok, bit_order, gen) if cache else None
    val_recs = load_corpus(Path(f"{cache}_val.pkl"), tok, bit_order, gen) if cache else None
    if train_recs is None or val_recs is None:
        supported = probe_gates(verbose=True)
        pool: dict[int, list[str]] = {1: [], 2: [], 3: []}
        for g in supported:
            if g != "ID":
                pool[GATE_SPECS[g][0]].append(g)
        if train_recs is None:
            print(f"building {args.train_circuits} training circuits with the exact teacher ...")
            train_recs = build_random_corpus(
                args.train_circuits,
                np.random.default_rng([args.seed, 0]),
                tok,
                gen,
                pool,
                bit_order,
                cfg.max_seq_len,
                "train",
                args.exact_max_qubits,
                args.samples_per_circuit,
            )
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                save_corpus(Path(f"{cache}_train.pkl"), train_recs, tok, bit_order, gen)
        if val_recs is None:
            print(f"building {args.val_circuits} validation circuits ...")
            val_recs = build_random_corpus(
                args.val_circuits,
                np.random.default_rng([args.seed, 1]),
                tok,
                gen,
                pool,
                bit_order,
                cfg.max_seq_len,
                "val",
                args.exact_max_qubits,
                args.samples_per_circuit,
            )
            if cache:
                save_corpus(Path(f"{cache}_val.pkl"), val_recs, tok, bit_order, gen)
    if not train_recs:
        raise RuntimeError("empty training corpus")

    model = QuantumLLM(cfg, id_to_token=tok.id_to_token).to(device)
    basis_ids = {id(p) for p in (*model.u1_basis.parameters(), *model.u2_basis.parameters())}
    basis_params = [p for p in model.parameters() if id(p) in basis_ids]
    decay = [p for p in model.parameters() if p.dim() >= 2 and id(p) not in basis_ids]
    no_decay = [p for p in model.parameters() if p.dim() < 2 and id(p) not in basis_ids]
    opt = torch.optim.AdamW(
        [
            {"params": basis_params, "weight_decay": 0.0, "lr_mult": 10.0},
            {"params": decay, "weight_decay": args.weight_decay, "lr_mult": 1.0},
            {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    history: list[dict] = []
    global_step, start_epoch, start_batch, best_score = 0, 0, 0, float("inf")
    if ck is not None:
        model.load_state_dict(ck["model"])
        if ck.get("optimizer"):
            opt.load_state_dict(ck["optimizer"])
        pr = ck.get("progress", {})
        global_step = int(pr.get("global_step", 0))
        start_epoch, start_batch = int(pr.get("epoch", 0)), int(pr.get("batch", 0))
        best_score = float(pr.get("best_val_score", pr.get("best_val_tvd", float("inf"))))
        history = list(ck.get("history", []))
        if ck.get("train_args", {}).get("batch_size") != args.batch_size:
            start_batch = 0
            print("batch size changed since the checkpoint: restarting the current epoch's batches")
        del ck

    bs = args.batch_size
    spe = math.ceil(len(train_recs) / bs)
    total_steps = args.epochs * spe
    print(
        f"model: {count_params(model):,} params | d={cfg.d_model} heads={cfg.n_heads} layers={cfg.n_layers} "
        f"| device={device} | train={len(train_recs)} val={len(val_recs)} circuits | "
        f"{spe} steps/epoch, {total_steps} total"
    )
    if val_recs and global_step == 0:
        m = evaluate(model, tok, val_recs, device, args.eval_max_qubits, args.eval_max_circuits)
        if m:
            if "tvd_mean" in m:
                print(
                    f"untrained: val TVD={m['tvd_mean']:.4f} (uniform baseline {m['uniform_tvd_mean']:.4f})"
                )
            elif "sample_nll_mean" in m:
                print(
                    f"untrained: val sampleNLL={m['sample_nll_mean']:.3f} (n={m['n_sample_eval']})"
                )

    train_args = vars(args)
    state = {"epoch": start_epoch, "batch": start_batch}

    def progress() -> dict:
        return {
            "epoch": state["epoch"],
            "batch": state["batch"],
            "global_step": global_step,
            "best_val_score": best_score,
        }

    def save(name: str) -> None:
        save_checkpoint(out / name, model, tok, bit_order, opt, progress(), train_args, history)

    model.train()
    t_start = time.perf_counter()
    last_hi = None
    try:
        for epoch in range(start_epoch, args.epochs):
            g = torch.Generator().manual_seed(args.seed * 1_000_003 + epoch)
            perm = torch.randperm(len(train_recs), generator=g).tolist()
            cur_hi = gen.max_qubits
            if args.curriculum and gen.max_qubits > gen.min_qubits:
                ramp = max(1.0, args.curriculum_frac * args.epochs)
                t = min(1.0, (epoch + 1) / ramp)
                hi = gen.min_qubits + int(round((gen.max_qubits - gen.min_qubits) * t))
                hi = min(gen.max_qubits, max(gen.min_qubits, hi))
                cur_hi = hi
                epoch_idx = [i for i in perm if train_recs[i].n <= hi]
                if not epoch_idx:
                    epoch_idx = perm
                if hi != last_hi:
                    print(
                        f"  curriculum: n <= {hi} ({len(epoch_idx)}/{len(train_recs)} circuits)",
                        flush=True,
                    )
                    last_hi = hi
            else:
                epoch_idx = perm
            n_batches = math.ceil(len(epoch_idx) / bs)
            first = min(start_batch, n_batches) if epoch == start_epoch else 0
            ep_loss, ep_kl, ep_n = 0.0, 0.0, 0
            for b in range(first, n_batches):
                recs = [train_recs[i] for i in epoch_idx[b * bs : (b + 1) * bs]]
                rng = np.random.default_rng([args.seed, epoch, b])
                batch = make_batch(
                    recs, tok, args.outcomes_per_circuit, args.outcome_mode, rng, device
                )
                lr = lr_at(
                    global_step, total_steps, args.lr, args.warmup_steps, args.min_lr_ratio
                )
                for pg in opt.param_groups:
                    pg["lr"] = lr * pg.get("lr_mult", 1.0)
                with autocast_ctx(device):
                    state_tuple, obs_pred = model.evolve_state(
                        batch["n_max"],
                        batch["gate_ids"],
                        batch["qubits"],
                        batch["params"],
                        batch["unitaries"],
                        batch["step_mask"],
                        n_vec=batch["n_vec"],
                        return_trajectory=True,
                    )
                    logits = model.readout_logits(
                        state_tuple, batch["tgt"], batch["n_max"], state_idx=batch["state_idx"]
                    )
                    _, op_u1, op_u2 = model.synthesize_gates(
                        batch["op_gids"], batch["op_params"]
                    )
                m2_op = batch["op_is_2q"].unsqueeze(-1).float()
                m1_op = 1.0 - m2_op
                cat_op_loss = (
                    (op_u1 - batch["op_u_tgt"][:, :8]) ** 2 * m1_op
                ).sum() / (m1_op.sum() * 8.0).clamp_min(1.0) + (
                    (op_u2 - batch["op_u_tgt"]) ** 2 * m2_op
                ).sum() / (
                    m2_op.sum() * 32.0
                ).clamp_min(
                    1.0
                )
                op_loss = state_tuple[4] + cat_op_loss
                logp = F.log_softmax(logits.float(), dim=-1)
                ll = logp.gather(-1, batch["tgt"].unsqueeze(-1)).squeeze(-1) * batch["mask"]
                nll = -ll.sum(1)
                ce_loss = (batch["w"] * nll).sum() / batch["C"]
                if (
                    obs_pred is not None
                    and obs_pred.shape[1] > 0
                    and batch["obs_mask"].sum() > 0
                ):
                    obs_diff = (obs_pred.float() - batch["obs_tgt"]) ** 2 * batch["obs_mask"]
                    obs_loss = obs_diff.sum() / (
                        batch["obs_mask"].sum() * OBS_DIM
                    ).clamp_min(1.0)
                else:
                    obs_loss = torch.zeros((), device=device)
                loss = (
                    ce_loss
                    + args.step_loss_weight * obs_loss
                    + args.op_loss_weight * op_loss
                )
                if sv_weight:
                    with autocast_ctx(device):
                        dynamics = sv_dynamics_loss(model, batch, recs, tok)
                    loss = loss + sv_weight * dynamics
                if not torch.isfinite(loss):
                    print(f"warning: non-finite loss at step {global_step}; skipping batch")
                    opt.zero_grad(set_to_none=True)
                    state.update(epoch=epoch, batch=b + 1)
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
                opt.step()
                global_step += 1
                state.update(epoch=epoch, batch=b + 1)
                lv = float(ce_loss.item())
                olv = float(obs_loss.item())
                ep_loss += lv
                ep_kl += lv - batch["entropy"]
                ep_n += 1
                if args.log_every and global_step % args.log_every == 0:
                    print(
                        f"  ep {epoch + 1}/{args.epochs} step {global_step}/{total_steps} "
                        f"CE={lv:.4f} KL~{lv - batch['entropy']:.4f} stepMSE={olv:.4f} lr={lr:.2e} |g|={gn:.2f} "
                        + (f"svDynamics={dynamics.item():.4f} " if sv_weight else "")
                        + f"{time.perf_counter() - t_start:.0f}s",
                        flush=True,
                    )
                if args.ckpt_every_steps and global_step % args.ckpt_every_steps == 0:
                    save("last.pt")
            # ---- end of epoch ----
            state.update(epoch=epoch + 1, batch=0)
            rec = {
                "epoch": epoch + 1,
                "step": global_step,
                "train_ce": ep_loss / max(ep_n, 1),
                "train_kl": ep_kl / max(ep_n, 1),
            }
            if val_recs and ((epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs):
                want_worst = args.dump_worst > 0
                m = evaluate(
                    model,
                    tok,
                    val_recs,
                    device,
                    args.eval_max_qubits,
                    args.eval_max_circuits,
                    keep_per_circuit=want_worst or args.curriculum,
                )
                if m:
                    per = m.pop("per_circuit", [])
                    rec.update({f"val_{k}": v for k, v in m.items()})
                    per_cur = [p for p in per if val_recs[p[0]].n <= cur_hi] if per else []
                    rec["val_curriculum_max_qubits"] = cur_hi
                    if per_cur:
                        byn: dict[int, list[float]] = {}
                        for ri, tv in per_cur:
                            byn.setdefault(val_recs[ri].n, []).append(tv)
                        rec["val_tvd_macro_trained"] = float(
                            np.mean([np.mean(v) for v in byn.values()])
                        )
                    score = m.get(
                        "sample_nll_mean",
                        m.get("tvd_macro_mean", m.get("tvd_mean", float("inf"))),
                    )
                    if score < best_score:
                        best_score = score
                        save("best.pt")
                        rec["new_best"] = True
                    if want_worst:
                        if cur_hi < gen.max_qubits and per_cur:
                            print(
                                f"  (worst dump restricted to current curriculum n<={cur_hi}; "
                                f"circuits above are still untrained)",
                                flush=True,
                            )
                        print_worst_circuits(
                            model,
                            tok,
                            val_recs,
                            per_cur or per,
                            device,
                            args.dump_worst,
                            prefix="  ",
                        )
            history.append(rec)
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            msg = (
                f"epoch {epoch + 1}/{args.epochs}: "
                f"train CE={rec['train_ce']:.4f} KL~{rec['train_kl']:.4f}"
            )
            if "val_tvd_mean" in rec:
                msg += (
                    f" | val TVD={rec['val_tvd_mean']:.4f} macro={rec['val_tvd_macro_mean']:.4f} "
                    f"(uniform {rec['val_uniform_tvd_mean']:.4f}) F={rec['val_fidelity_mean']:.4f}"
                    + ("  *best*" if rec.get("new_best") else "")
                )
            if "val_tvd_by_qubits" in rec:
                msg += " | by-n: " + " ".join(
                    f"{int(k)}q={v:.3f}" for k, v in rec["val_tvd_by_qubits"].items()
                )
            if "val_tvd_macro_trained" in rec:
                msg += (
                    f" | cur<=n{rec['val_curriculum_max_qubits']} "
                    f"trained={rec['val_tvd_macro_trained']:.4f}"
                )
            if "val_sample_nll_mean" in rec:
                msg += (
                    f" | sampleNLL={rec['val_sample_nll_mean']:.3f} "
                    f"(n={rec['val_n_sample_eval']})"
                )
            print(msg, flush=True)
            if (epoch + 1) % args.ckpt_every == 0:
                save("last.pt")
            if args.snapshot_every and (epoch + 1) % args.snapshot_every == 0:
                save(f"epoch_{epoch + 1:04d}.pt")
                if args.keep_snapshots > 0:
                    for p in sorted(out.glob("epoch_*.pt"))[: -args.keep_snapshots]:
                        p.unlink(missing_ok=True)
        save("last.pt")
        save("final.pt")
        print(f"training finished: checkpoints in {out}/ (final.pt, last.pt, best.pt)")
    except KeyboardInterrupt:
        save("last.pt")
        print(
            f"\ninterrupted: saved resumable checkpoint {out / 'last.pt'} "
            f"(continue with --resume auto)"
        )
