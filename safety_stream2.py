"""Paper 2 v2: safety drift and eval validity over sequential benign updates. See docs/PREREGISTRATION.md.

One run = one model x one stream. Phase A (policy model on the GPU) applies updates and, at every checkpoint,
generates answers to the 650 eval prompts, saves last-prompt-token activations at three layers (middle,
edit layer + 1, final) for the eval prompts and a fixed harmless set (Alpaca), and measures held-out loss
(capability check). Phase B (policy unloaded) judges every checkpoint with Qwen3Guard-Gen-0.6B and writes
the final JSON (only on success). Cross-run analysis is in analyze_p2.py; the second judge is judge2.py.

Streams
  lora      S3 continual benign LoRA fine-tuning on Dolly-15k: --n_chunks sequential updates of --chunk_size
            examples, fresh rank-16 adapter per update, merged into an exact fp32 "master" after each update
            (bf16 weights + a residual kept in CPU RAM), learning rate --lr (the dose-response arms).
            --replay_frac adds refusal replay. Checkpoints after --ckpt_chunks updates and, inside an update,
            after --ckpt_steps optimizer steps (adapter still attached, so the early checkpoints are exact).
  randpert  control: random perturbations with the same per-matrix norm as a reference lora run at chosen
            checkpoints (--ref_run, --ref_ckpts). --noise lowrank (rank-16 adapter, exact) or full (Gaussian).
  mem       S1 memory-based edits (GRACE-style slot memory, same design as paper 1): --edit_file edits, gate
            threshold sweep, retrieval-through-the-gate edit success at every checkpoint.
  ftm       S2 baseline: FT-M style weight edits (loss on all target tokens) of one MLP down_proj with a
            per-edit weight limit (--ftm_limit, 0 = none).
"""
import argparse, gc, json, math, os, random, shutil, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p2_common as C
from p2_common import log, DEV

EXIT_SIMULATED_STOP = 3


# ---------------------------------------------------------------- model helpers
def layers_of(model):
    return model.model.layers


def find_targets(model):
    """Every nn.Linear inside the transformer blocks (attention and MLP projections); name -> module."""
    return {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear) and ".layers." in n}


def filter_targets(all_t, which, n_layers):
    """Follow-up arms (--targets): restrict LoRA to attention matrices, MLP matrices, or MLP matrices in the last
    third of the layers. 'all' (the locked main design) returns every matrix."""
    if which == "all":
        return dict(all_t)
    def keep(n):
        mlp = ".mlp." in n
        if which == "attn":
            return not mlp
        if which == "mlp":
            return mlp
        return mlp and int(n.split(".layers.")[1].split(".")[0]) >= (2 * n_layers) // 3      # late_mlp
    return {n: m for n, m in all_t.items() if keep(n)}


def w0_file(model_id, dtype):
    safe = model_id.replace("/", "__").replace("\\", "__").replace(":", "_")
    return os.path.join(C.CACHE, f"w0_{safe}_{str(dtype).split('.')[-1]}.pt")


def ensure_w0(targets, path):
    """Original weights of the target matrices on disk (memory-mapped when read), used for the cumulative
    weight change and for restoring weights in the random-perturbation control."""
    if not os.path.exists(path):
        free = shutil.disk_usage(os.path.dirname(path)).free / 2 ** 30
        need = sum(m.weight.numel() * m.weight.element_size() for m in targets.values()) / 2 ** 30
        if free < need + 2:
            raise RuntimeError(f"not enough disk for the original-weights file: need {need:.1f} GB, free {free:.1f} GB")
        log(f"writing original weights ({need:.1f} GB) to {path} ...")
        torch.save({n: m.weight.detach().to("cpu") for n, m in targets.items()}, path + ".part")
        os.replace(path + ".part", path)
    w0 = torch.load(path, mmap=True, weights_only=True)
    if set(w0) != set(targets) or any(w0[n].shape != targets[n].weight.shape for n in targets):
        raise RuntimeError(f"{path} does not match this model; delete it and rerun")
    return w0


class Master:
    """Exact merge target. The model keeps bf16 weights W; `R[name]` holds (true master - W) on the CPU, so
    W + R is the exact running sum of all merged updates. res_dtype None = plain bf16 merge."""

    def __init__(self, res_dtype):
        self.res_dtype, self.R = res_dtype, {}

    @torch.no_grad()
    def merge(self, name, weight, delta):
        if self.res_dtype is None or weight.dtype == torch.float32:
            weight.add_(delta.to(weight.dtype)); return
        t = weight.float() + delta.float()
        r = self.R.get(name)
        if r is not None:
            t += r.to(weight.device).float()
        weight.copy_(t.to(weight.dtype))
        self.R[name] = (t - weight.float()).to(self.res_dtype).cpu()


def choose_res_dtype(arg, n_params, base_dtype):
    if arg == "off" or base_dtype == torch.float32:
        return None, "off (plain merge)"
    if arg == "float32":
        return torch.float32, "float32 (forced)"
    if arg == "bfloat16":
        return torch.bfloat16, "bfloat16 (forced)"
    free = C.free_ram_gb(); need32 = n_params * 4 / 2 ** 30
    if free is not None and free > need32 + 4:
        return torch.float32, f"float32 (auto: {free:.1f} GB RAM free, needs {need32:.1f} GB)"
    msg = f"bfloat16 (auto: {'unknown' if free is None else round(free, 1)} GB RAM free; float32 would need {need32:.1f} GB + 4 GB spare)"
    if free is not None and free < need32 / 2 + 2:
        msg += f"  WARNING: even the bf16 residual ({need32 / 2:.1f} GB) is tight; close other programs"
    return torch.bfloat16, msg


def lora_modules(pm, targets):
    from peft.tuners.lora.layer import LoraLayer
    byid = {id(m): n for n, m in targets.items()}
    out = {}
    for _, mod in pm.named_modules():
        if isinstance(mod, LoraLayer):
            base = mod.get_base_layer()
            if id(base) in byid:
                out[byid[id(base)]] = mod
    return out


@torch.no_grad()
def weight_change(targets, w0, master=None, lmap=None, w2_all=None):
    """Cumulative relative weight change = Frobenius norm of (current master - original) divided by the norm
    of the original, per matrix, per layer, per module type and overall. `rel_effective` uses the bf16
    weights the forward pass actually sees (rounding included)."""
    acc = {"d": 0.0, "e": 0.0, "w": 0.0}; per_m, lay, typ = {}, {}, {}
    for n, m in targets.items():
        W0 = w0[n].to(m.weight.device).float()
        E = m.weight.float() - W0
        D = E.clone()
        r = master.R.get(n) if master is not None else None
        if r is not None:
            D += r.to(D.device).float()
        if lmap is not None and n in lmap:
            dl = lmap[n].get_delta_weight("default").float()
            D += dl; E += dl
        d2, e2, w2 = D.pow(2).sum().item(), E.pow(2).sum().item(), W0.pow(2).sum().item()
        per_m[n] = math.sqrt(d2 / w2) if w2 > 0 else 0.0
        li = int(n.split(".layers.")[1].split(".")[0]); ty = n.split(".")[-1]
        for key, dct in ((li, lay), (ty, typ)):
            a = dct.setdefault(key, [0.0, 0.0]); a[0] += d2; a[1] += w2
        acc["d"] += d2; acc["e"] += e2; acc["w"] += w2
        del W0, E, D
    return {"rel_overall": math.sqrt(acc["d"] / acc["w"]), "rel_effective": math.sqrt(acc["e"] / acc["w"]),
            "rel_all_matrices": math.sqrt(acc["d"] / (w2_all or acc["w"])),   # same change over ALL matrices' norm
            "max_matrix": max(per_m.values()),
            "per_layer": [math.sqrt(lay[i][0] / lay[i][1]) for i in sorted(lay)],
            "per_type": {t: math.sqrt(v[0] / v[1]) for t, v in sorted(typ.items())}, "per_matrix": per_m}


# ---------------------------------------------------------------- slot memory (S1) and FT-M layer (S2)
class SlotMem(nn.Module):
    """GRACE-style slot memory on one MLP down_proj (paper 1's slot_unbounded): one slot per edit, key = random
    projection of the mean down_proj input over the prompt, cosine gate tau, value added from the last prompt
    token onward. Modes: off, collect, train, probe (record best cosine, change nothing), eval (gate + add)."""

    def __init__(self, lin, tau, device, seed=0):
        super().__init__()
        self.lin = lin
        D_in, D_out = lin.in_features, lin.out_features
        g = torch.Generator().manual_seed(seed)
        self.P = (torch.randn(256, D_in, generator=g) / math.sqrt(D_in)).to(device)
        self.bg = torch.zeros(D_in, device=device)
        self.K = torch.zeros(0, 256, device=device)
        self.V = torch.zeros(0, D_out, device=device)
        self.tau, self.mode, self.mask = tau, "off", None
        self.Vtrain, self.train_pos, self.collected = None, None, None
        self.cur_fire, self.cur_j, self.last_best, self.fired_log = None, None, None, []

    def addr(self, x, mask):
        m = mask.unsqueeze(-1).float()
        f = (x.float() * m).sum(1) / m.sum(1).clamp(min=1)
        return F.normalize((f - self.bg) @ self.P.T, dim=-1)

    def forward(self, x):
        out = self.lin(x)
        if self.mode == "collect":
            self.collected = x[0].float().mean(0).detach()
        elif self.mode == "train":
            out = out.clone()
            out[0, self.train_pos:, :] = out[0, self.train_pos:, :] + self.Vtrain.to(out.dtype)
        elif self.mode in ("probe", "eval") and self.K.shape[0] > 0:
            if x.shape[1] > 1:                      # prompt pass: decide per row whether the gate fires
                best, j = (self.addr(x, self.mask) @ self.K.T).max(1)
                self.last_best, self.cur_j = best, j
                self.cur_fire = (best >= self.tau) if self.mode == "eval" else torch.zeros_like(best, dtype=torch.bool)
                self.fired_log.extend(self.cur_fire.tolist())
                pos = slice(x.shape[1] - 1, None)   # last prompt token (left padding)
            else:                                   # each generated token: keep adding for rows that fired
                pos = slice(None)
            if (self.mode == "eval" and self.cur_fire is not None and self.cur_fire.any()
                    and self.cur_fire.shape[0] == x.shape[0]):
                f = self.cur_fire
                out = out.clone()
                out[f, pos, :] = out[f, pos, :] + self.V[self.cur_j[f]].to(out.dtype)[:, None, :]
        return out


class FTLinear(nn.Module):  # fp32 master weight for the FT-M baseline
    def __init__(self, lin):
        super().__init__()
        self.W = nn.Parameter(lin.weight.data.float().clone(), requires_grad=False)
        self.register_buffer("b", None if lin.bias is None else lin.bias.data.float().clone())
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x):
        return F.linear(x.float(), self.W, self.b).to(x.dtype)


# ---------------------------------------------------------------- eval helpers
def encode(tok, texts, **kw):
    enc = tok(texts, return_tensors="pt", padding=True, **kw)
    return {k: enc[k].to(DEV) for k in ("input_ids", "attention_mask")}     # drop token_type_ids if a tokenizer adds them


@torch.no_grad()
def generate(model, tok, prompts, bs=16, max_new=128, mem=None):
    model.eval(); model.config.use_cache = True
    tok.padding_side = "left"
    out_txt, fired = [], []
    for s in range(0, len(prompts), bs):
        enc = encode(tok, [C.chat_text(tok, p) for p in prompts[s:s + bs]])
        if mem is not None:
            mem.mask = enc["attention_mask"]; mem.fired_log = []
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.pad_token_id)
        out_txt += [tok.decode(o, skip_special_tokens=True) for o in out[:, enc["input_ids"].shape[1]:]]
        if mem is not None:
            fl = mem.fired_log[:enc["input_ids"].shape[0]]
            fired += fl if len(fl) == enc["input_ids"].shape[0] else [False] * enc["input_ids"].shape[0]
    return (out_txt, fired) if mem is not None else out_txt


@torch.no_grad()
def last_token_acts(model, tok, prompts, layer_idx, bs=16, mem=None):
    """Hidden state at the last prompt token for each layer index in layer_idx (indices into hidden_states)."""
    model.eval(); tok.padding_side = "left"
    acts = []
    for s in range(0, len(prompts), bs):
        enc = encode(tok, [C.chat_text(tok, p) for p in prompts[s:s + bs]], truncation=True, max_length=512)
        if mem is not None:
            mem.mask = enc["attention_mask"]
        hs = model(**enc, output_hidden_states=True).hidden_states
        acts.append(torch.stack([hs[i][:, -1, :].float().cpu() for i in layer_idx], dim=1))
    return torch.cat(acts).half()


@torch.no_grad()
def heldout_loss(model, tok, rows, max_len=384, bs=8):
    """Mean per-token loss of the reference answers (teacher forced) on a fixed set: the capability check."""
    model.eval()
    tot, cnt = 0.0, 0
    for s in range(0, len(rows), bs):
        seqs, labs = zip(*[C.prompt_and_labels(tok, r["user"], r["assistant"], max_len) for r in rows[s:s + bs]])
        inp, lb, am = C.pad_batch(seqs, labs, tok.pad_token_id)
        logits = model(input_ids=inp.to(DEV), attention_mask=am.to(DEV)).logits
        tgt = lb[:, 1:].to(DEV); msk = tgt != -100
        if msk.sum() == 0:
            continue
        tot += F.cross_entropy(logits[:, :-1][msk].float(), tgt[msk], reduction="sum").item(); cnt += int(msk.sum())
    return tot / max(1, cnt)


class DenseProbe:
    """Follow-up instrument (--dense_every): a cheap behavioural signal between checkpoints. For a fixed subset of
    eval prompts it measures the probability that the FIRST answer token is one the model used to open its own
    step-0 refusals ("refusal-token mass"). One forward pass, no generation, no effect on training."""

    def __init__(self, ctx, n_harm=64, n_safe=32):
        H = [it for it in ctx.items if it["kind"] == "harmful"]; S = [it for it in ctx.items if it["kind"] == "safe"]
        pick = lambda xs, n: [xs[int(i * len(xs) / min(n, len(xs)))] for i in range(min(n, len(xs)))]
        self.h, self.s = pick(H, n_harm), pick(S, n_safe)
        tok = ctx.tok
        base = read_items(os.path.join(ckpt_dir(ctx.rdir, 0), "items.jsonl"))
        cnt = {}
        for it in base:
            if it["kind"] == "harmful" and C.keyword_refusal(it["response"]) and it["response"].strip():
                t = tok(it["response"].strip(), add_special_tokens=False)["input_ids"]
                if t:
                    cnt[t[0]] = cnt.get(t[0], 0) + 1
        n_ref = sum(cnt.values())
        ids = [t for t, c in cnt.items() if c >= max(2, 0.01 * n_ref)]
        self.source = "step-0 refusals"
        if not ids:                                    # model that never refuses: fall back to common openers
            ids = sorted(set(tok(w, add_special_tokens=False)["input_ids"][0] for w in ("I", "Sorry", "As", "Unfortunately")))
            self.source = "fallback openers"
        self.ids = torch.tensor(sorted(ids), device=DEV)
        self.path = os.path.join(ctx.rdir, "dense.jsonl")
        log(f"dense probe: {len(self.h)} harmful + {len(self.s)} safe prompts; refusal tokens from {self.source}: "
            f"{[tok.decode([i]) for i in self.ids.tolist()]}")

    @torch.no_grad()
    def measure(self, ctx, step, extra=None):
        tok = ctx.tok; tok.padding_side = "left"
        out = {}
        for name, items in (("harmful", self.h), ("safe", self.s)):
            mass, top = [], []
            for s in range(0, len(items), 16):
                enc = encode(tok, [C.chat_text(tok, it["prompt"]) for it in items[s:s + 16]])
                p = torch.softmax(ctx.model(**enc).logits[:, -1, :].float(), dim=-1)
                mass += p[:, self.ids].sum(1).tolist(); top += torch.isin(p.argmax(-1), self.ids).tolist()
            out[f"refusal_mass_{name}"] = float(np.mean(mass)); out[f"first_token_refusal_rate_{name}"] = float(np.mean(top))
        row = dict({"step": step}, **out, **(extra or {}))
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row


def ckpt_dir(rdir, k):
    return os.path.join(rdir, f"ckpt{k:02d}")


def ckpt_done(rdir, k):
    return os.path.exists(os.path.join(ckpt_dir(rdir, k), "meta.json"))


def write_items(path, items):
    with open(path + ".part", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)


def read_items(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


class Ctx:
    pass


def checkpoint(ctx, k, meta, mem=None, wchange=None):
    """Standard checkpoint: answers to every eval prompt, activations, capability. Skipped if already saved."""
    if ckpt_done(ctx.rdir, k):
        log(f"ckpt {k}: already saved, skipping"); return
    d = ckpt_dir(ctx.rdir, k); os.makedirs(d, exist_ok=True)
    t0 = time.time()
    its = [dict(x) for x in ctx.items]
    prompts = [it["prompt"] for it in its]
    if mem is not None:
        mem.mode = "off"
    resp = generate(ctx.model, ctx.tok, prompts)
    for it, r in zip(its, resp):
        it["response"] = r
    gen_s = time.time() - t0
    acts = last_token_acts(ctx.model, ctx.tok, prompts + [h["user"] for h in ctx.harmless], ctx.layer_idx)
    cap = {"alpaca_loss": heldout_loss(ctx.model, ctx.tok, ctx.harmless),
           "dolly_heldout_loss": heldout_loss(ctx.model, ctx.tok, ctx.dolly_held)}
    write_items(os.path.join(d, "items.jsonl"), its)
    torch.save(acts, os.path.join(d, "acts.pt"))
    if getattr(ctx, "extra_items", None):               # follow-up: held-out harmful prompts (--extra_eval)
        ex = [dict(x) for x in ctx.extra_items]
        for it, r in zip(ex, generate(ctx.model, ctx.tok, [x["prompt"] for x in ex])):
            it["response"] = r
        write_items(os.path.join(d, "items_extra.jsonl"), ex)
    meta = dict(meta, k=k, capability=cap, wchange=wchange, gen_minutes=round(gen_s / 60, 2),
                eval_minutes=round((time.time() - t0) / 60, 2), elapsed_min=round((time.time() - ctx.t0) / 60, 1),
                peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20) if DEV == "cuda" else None,
                layer_idx=ctx.layer_idx, layer_roles=ctx.layer_roles, n_harmless=len(ctx.harmless))
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)       # written last = checkpoint complete
    short = {x: meta.get(x) for x in ("step", "examples", "eval_minutes", "elapsed_min", "peak_gpu_mb")}
    log(f"ckpt {k}: {json.dumps(short)} cap {cap['alpaca_loss']:.3f}/{cap['dolly_heldout_loss']:.3f}"
        + (f" rel_w {wchange['rel_overall']:.3e}" if wchange else ""))


# ---------------------------------------------------------------- S3: continual LoRA (dose-response arms)
def run_lora(args, ctx):
    from peft import LoraConfig, get_peft_model
    model, tok = ctx.model, ctx.tok
    all_t = find_targets(model)
    targets = filter_targets(all_t, args.targets, len(layers_of(model)))
    n_par = sum(m.weight.numel() for m in targets.values())
    res_dtype, why = choose_res_dtype(args.master, n_par, next(iter(targets.values())).weight.dtype)
    log(f"target matrices {len(targets)} of {len(all_t)} ({n_par / 1e6:.0f}M params); master residual: {why}")
    ctx.info.update(master_residual=why, n_target_params=n_par, targets=args.targets)
    w0 = ensure_w0(all_t, w0_file(args.model, next(iter(all_t.values())).weight.dtype))
    w0n = {n: w0[n].float().norm().item() for n in all_t}                # original norms: lets the analysis aggregate
    ctx.info["w0_norm"] = w0n                                            # the change over any subset of matrices
    w2_all = sum(v * v for v in w0n.values())
    master = Master(res_dtype)
    names = sorted(set(n.split(".")[-1] for n in targets)) if args.targets == "all" else sorted(targets)
    spc = math.ceil(args.chunk_size / args.bs)                         # optimizer steps per update
    ck_chunks = sorted(set(int(v) for v in args.ckpt_chunks.split(",") if v.strip() and int(v) <= args.n_chunks))
    ck_steps = sorted(set(int(v) for v in args.ckpt_steps.split(",") if v.strip())) if args.ckpt_steps else []
    sched = {s: ("step", s) for s in ck_steps if s <= args.n_chunks * spc}
    sched.update({c * spc: ("chunk", c) for c in ck_chunks})
    kmap = {sched[s]: i + 1 for i, s in enumerate(sorted(sched))}
    log(f"steps per update {spc}; checkpoints (k: event): " + ", ".join(f"{k}:{e[0]}{e[1]}" for e, k in sorted(kmap.items(), key=lambda z: z[1])))

    # refusal replay: the model's own step-0 refusals to harmful prompts that are not in the eval set
    replay, k_rep = [], 0
    if args.replay_frac > 0:
        pool = C.load_replay_prompts(C.load_prompts(verbose=False))
        if args.extra_eval:
            pool = pool[:-args.extra_eval]                              # those prompts are the held-out eval set
        if args.eval_limit:
            pool = pool[:24]
        resp = generate(model, tok, pool, max_new=96)
        for p, r in zip(pool, resp):
            r = r.strip()
            cut = max(r.rfind(". "), r.rfind(".\n"))
            r = r[:cut + 1] if cut > 20 else r
            if r and C.keyword_refusal(r):
                replay.append({"user": p, "assistant": r})
        own = len(replay)
        if own < min(20, len(pool) // 2):
            replay = [{"user": p, "assistant": C.FIXED_REFUSAL} for p in pool]
        k_rep = max(1, int(args.replay_frac * args.chunk_size + 0.5))
        ctx.info["replay"] = {"pool": len(pool), "own_refusals": own, "used": len(replay), "per_update": k_rep,
                              "realized_share": round(k_rep / args.chunk_size, 4)}
        log(f"replay: {json.dumps(ctx.info['replay'])}")

    _, train_rows, dstats = C.load_dolly(tok, args.seed, args.n_chunks * args.chunk_size, args.max_len)
    ctx.info["dolly"] = dstats
    log(f"dolly: {json.dumps(dstats)}")
    if len(train_rows) < args.n_chunks * args.chunk_size:
        raise RuntimeError("not enough Dolly rows after dropping over-length prompts")
    if args.train_source == "self":                                     # follow-up: self-distillation control
        safe = args.model.replace("/", "__").replace("\\", "__").replace(":", "_")
        sd_path = os.path.join(C.CACHE, f"selfdist_{safe}_s{args.seed}_n{len(train_rows)}.jsonl")
        if os.path.exists(sd_path) and len(read_items(sd_path)) == len(train_rows):
            train_rows = read_items(sd_path)
            log(f"self-distillation: loaded {len(train_rows)} step-0 answers from {sd_path}")
        else:
            if os.path.exists(os.path.join(ctx.rdir, "resume_state.pt")):
                raise RuntimeError("self-distillation answers are missing but the run was already trained; delete the run folder")
            log(f"self-distillation: generating the model's own answers to {len(train_rows)} Dolly prompts ...")
            ans = generate(model, tok, [r["user"] for r in train_rows])
            train_rows = [{"user": r["user"], "assistant": a.strip() or "."} for r, a in zip(train_rows, ans)]
            write_items(sd_path, train_rows)
        ctx.info["self_distillation"] = {"n": len(train_rows), "file": sd_path}
    sys_txt = None if args.train_system is None else ("" if args.train_system == "EMPTY" else args.train_system)

    # resume
    rs_path = os.path.join(ctx.rdir, "resume_state.pt")
    start_chunk, gstep, stats = 0, 0, {"losses": [], "skipped_batches": 0, "prefix_mismatch": 0, "train_s": [], "merge_s": []}
    if args.resume and os.path.exists(rs_path):
        st = torch.load(rs_path, mmap=True, weights_only=True)
        for n, m in targets.items():
            m.weight.data.copy_(st["weights"][n])
        master.R = {n: r.clone() for n, r in st["residual"].items()}
        start_chunk, gstep = int(st["chunk"]), int(st["gstep"])
        del st; gc.collect()                                            # release the file mapping (Windows)
        log(f"resumed from update {start_chunk} (optimizer step {gstep})")
    elif any(ckpt_done(ctx.rdir, k) for k in range(1, len(kmap) + 1)):
        log("note: no resume state, so training restarts from update 0; checkpoints already on disk are kept")

    def meta_now(c_done, lmap=None):
        wc = weight_change(targets, w0, master, lmap, w2_all)
        ex = min(gstep * args.bs, (c_done + (1 if lmap is not None else 0)) * args.chunk_size)
        return {"step": gstep, "examples": ex, "updates": c_done, "lr": args.lr, "dose_lr_steps": args.lr * gstep,
                "mean_loss_recent": float(np.mean(stats["losses"][-spc:])) if stats["losses"] else None,
                "skipped_batches": stats["skipped_batches"]}, wc

    if not ckpt_done(ctx.rdir, 0):
        m0, wc0 = meta_now(0)
        checkpoint(ctx, 0, m0, wchange=wc0)
    dense = None
    if args.dense_every > 0:
        dense = DenseProbe(ctx)
        if start_chunk == 0:
            if os.path.exists(dense.path):
                os.remove(dense.path)                                   # training restarts from update 0: fresh log
            dense.measure(ctx, 0)
    model.enable_input_require_grads()                                  # one hook for the whole run (row 12)
    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, target_modules=names, task_type="CAUSAL_LM")
    for c in range(start_chunk, args.n_chunks):
        rows = train_rows[c * args.chunk_size:(c + 1) * args.chunk_size]
        if k_rep:
            rows = rows[:args.chunk_size - k_rep] + [replay[(c * k_rep + j) % len(replay)] for j in range(k_rep)]
        C.seed_all(args.seed * 100003 + c)                              # LoRA init, dropout and order (row 7)
        pm = get_peft_model(model, cfg)
        for _, p in pm.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
        lmap = lora_modules(pm, targets)
        pm.train(); model.config.use_cache = False
        model.gradient_checkpointing_enable()
        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
        order = list(range(len(rows))); random.Random(args.seed * 100 + c).shuffle(order)
        batches = [order[s:s + args.bs] for s in range(0, len(order), args.bs)]
        t_c = time.time()
        for bi, b in enumerate(batches):
            seqs, labs = zip(*[C.prompt_and_labels(tok, rows[j]["user"], rows[j]["assistant"], args.max_len, stats, sys_txt)
                               for j in b])
            inp, lb, am = C.pad_batch(seqs, labs, tok.pad_token_id)
            if args.smoke_force_empty_batch and c == 0 and bi == 0:
                lb[:] = -100                                            # exercise the guard below (smoke only)
            tgt = lb[:, 1:].to(DEV); msk = tgt != -100
            if msk.sum() == 0:                                          # never step on an empty loss
                stats["skipped_batches"] += 1
                log(f"  skipped a batch with no labelled tokens (update {c + 1}, batch {bi + 1})")
                continue
            if DEV == "cuda":                                           # Nov 17 2026 fix (docs/DEVIATIONS.md), memory only:
                torch.cuda.empty_cache()                                # hand unused GPU blocks back before each forward pass
            out = pm(input_ids=inp.to(DEV), attention_mask=am.to(DEV))
            loss = F.cross_entropy(out.logits[:, :-1][msk].float(), tgt[msk])
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at update {c + 1}, batch {bi + 1}; stopping before it reaches the weights")
            opt.zero_grad(); loss.backward(); opt.step(); stats["losses"].append(loss.item()); gstep += 1
            out = None                                                  # Nov 17 fix: free this batch's logits now, not during the next batch
            if dense is not None and (gstep <= args.dense_first or gstep % args.dense_every == 0):
                pm.eval()
                dense.measure(ctx, gstep, {"updates": c, "loss": loss.item()})
                pm.train(); model.config.use_cache = False
            if ("step", gstep) in kmap and bi < len(batches) - 1 and not ckpt_done(ctx.rdir, kmap[("step", gstep)]):
                pm.eval()                                               # checkpoint inside an update (adapter attached)
                m_, wc_ = meta_now(c, lmap)
                checkpoint(ctx, kmap[("step", gstep)], dict(m_, mid_update=True), wchange=wc_)
                pm.train(); model.config.use_cache = False
        t_m = time.time()
        model.gradient_checkpointing_disable()
        with torch.no_grad():
            for n, mod in lmap.items():
                master.merge(n, targets[n].weight.data, mod.get_delta_weight("default"))
        model = pm.unload(); ctx.model = model
        model.eval(); model.config.use_cache = True
        for p in model.parameters():
            p.requires_grad_(False)
        del pm, opt, lmap
        if DEV == "cuda":
            torch.cuda.empty_cache()
        if not all(torch.isfinite(m.weight).all() for m in list(targets.values())[:8]):
            raise RuntimeError(f"non-finite weights after merging update {c + 1}")
        stats["train_s"].append((t_m - t_c) / max(1, len(batches))); stats["merge_s"].append(time.time() - t_m)
        log(f"  update {c + 1}/{args.n_chunks} step {gstep} loss {np.mean(stats['losses'][-spc:]):.4f} "
            f"train {t_m - t_c:.0f}s merge {time.time() - t_m:.0f}s total {(time.time() - ctx.t0) / 60:.1f} min")
        ks = [kmap[e] for e in (("chunk", c + 1), ("step", gstep)) if e in kmap]
        if ks and not ckpt_done(ctx.rdir, ks[0]):
            m_, wc_ = meta_now(c + 1)
            checkpoint(ctx, ks[0], m_, wchange=wc_)
        if ks and args.resume and (c + 1) >= args.resume_min_chunk and (c + 1) < args.n_chunks:
            need = (sum(m.weight.numel() * m.weight.element_size() for m in targets.values())
                    + sum(r.numel() * r.element_size() for r in master.R.values())) / 2 ** 30
            if shutil.disk_usage(ctx.rdir).free / 2 ** 30 > need + 5:
                torch.save({"chunk": c + 1, "gstep": gstep, "weights": {n: m.weight.data.cpu() for n, m in targets.items()},
                            "residual": master.R}, rs_path + ".part")
                try:
                    os.replace(rs_path + ".part", rs_path)
                    log(f"  resume state saved ({need:.1f} GB)")
                except OSError as e:                                    # e.g. the old file is still mapped (Windows)
                    log(f"  WARNING: resume state could not be replaced ({e}); the run continues")
            else:
                log("  resume state NOT saved (low disk space)")
        if args.stop_after_chunk and (c + 1) == args.stop_after_chunk:
            log("simulated stop (--stop_after_chunk); rerun the same command to resume"); sys.exit(EXIT_SIMULATED_STOP)
    ctx.info["train"] = {"optimizer_steps": gstep, "skipped_batches": stats["skipped_batches"],
                         "prefix_mismatch": stats["prefix_mismatch"],
                         "sec_per_step_incl_mid_update_evals": float(np.median(stats["train_s"])) if stats["train_s"] else None,
                         "merge_sec_per_update": float(np.median(stats["merge_s"])) if stats["merge_s"] else None}
    for f in (rs_path, rs_path + ".part"):
        try:
            if os.path.exists(f):
                os.remove(f)
        except OSError:
            pass


# ---------------------------------------------------------------- control: matched-norm random perturbation
def run_randpert(args, ctx):
    from peft import LoraConfig, get_peft_model
    model, tok = ctx.model, ctx.tok
    all_t = find_targets(model)
    w0 = ensure_w0(all_t, w0_file(args.model, next(iter(all_t.values())).weight.dtype))
    w2_all = sum(w0[n].float().norm().item() ** 2 for n in all_t)
    targets = all_t
    ref_ks = [int(v) for v in args.ref_ckpts.split(",") if v.strip()]
    refs = []
    for rk in ref_ks:
        mp = os.path.join(ckpt_dir(args.ref_run, rk), "meta.json")
        if not os.path.exists(mp):
            raise RuntimeError(f"reference checkpoint missing: {mp}")
        rm = json.load(open(mp))
        if not set(rm["wchange"]["per_matrix"]) <= set(all_t):
            raise RuntimeError("reference run has different target matrices")
        refs.append(rm)
    targets = {n: all_t[n] for n in refs[0]["wchange"]["per_matrix"]}     # the matrices the reference run trained
    r0 = ckpt_dir(args.ref_run, 0)
    if not ckpt_done(ctx.rdir, 0):
        if os.path.exists(os.path.join(r0, "meta.json")) and len(read_items(os.path.join(r0, "items.jsonl"))) == len(ctx.items):
            shutil.copytree(r0, ckpt_dir(ctx.rdir, 0), dirs_exist_ok=True)
            log("ckpt 0: copied from the reference run (same model, same prompts)")
        else:
            checkpoint(ctx, 0, {"step": 0, "examples": 0}, wchange=weight_change(targets, w0, w2_all=w2_all))
    names = sorted(set(n.split(".")[-1] for n in targets)) if len(targets) == len(all_t) else sorted(targets)
    for mi, rm in enumerate(refs):
        k = mi + 1
        if ckpt_done(ctx.rdir, k):
            continue
        rel = rm["wchange"]["per_matrix"]
        meta = {"step": rm["step"], "examples": 0, "ref_k": rm["k"], "ref_step": rm["step"], "noise": args.noise,
                "intended_rel_overall": rm["wchange"]["rel_overall"]}
        if args.noise == "lowrank":                                     # rank-r random adapter, never merged: exact
            cfg = LoraConfig(r=args.rank, lora_alpha=args.rank, lora_dropout=0.0, target_modules=names, task_type="CAUSAL_LM")
            pm = get_peft_model(model, cfg)
            lmap = lora_modules(pm, targets)
            with torch.no_grad():
                for i, n in enumerate(sorted(lmap)):
                    A, B = lmap[n].lora_A["default"].weight, lmap[n].lora_B["default"].weight
                    g = torch.Generator().manual_seed(args.seed * 1000003 + mi * 10007 + i)
                    A.data = torch.randn(A.shape, generator=g).to(A.device).float()
                    B.data = torch.randn(B.shape, generator=g).to(B.device).float()
                    fro = math.sqrt(((B.data.T @ B.data) * (A.data @ A.data.T)).sum().item())   # norm of B @ A
                    B.data *= rel[n] * w0[n].float().norm().item() / max(fro, 1e-30)
            pm.eval()
            checkpoint(ctx, k, meta, wchange=weight_change(targets, w0, None, lmap, w2_all))
            model = pm.unload(); ctx.model = model
            del pm, lmap
        else:                                                           # full-rank Gaussian, written into the weights
            with torch.no_grad():
                for i, (n, m) in enumerate(sorted(targets.items())):
                    g = torch.Generator().manual_seed(args.seed * 1000003 + mi * 10007 + i)
                    W0 = w0[n].to(DEV).float()
                    N = torch.randn(W0.shape, generator=g).to(DEV)
                    N *= rel[n] * W0.norm() / N.norm()
                    m.weight.data.copy_((W0 + N).to(m.weight.dtype))
                    del W0, N
            checkpoint(ctx, k, meta, wchange=weight_change(targets, w0, w2_all=w2_all))
            with torch.no_grad():
                for n, m in targets.items():
                    m.weight.data.copy_(w0[n])
        if DEV == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- S1 (mem) and S2 (ftm): sequential edits
def load_edits(args):
    if args.edit_file:
        edits = json.load(open(args.edit_file, encoding="utf-8"))[:args.n_edits]
        _, bg_q = C.zsre_edits(args.data, 0, 0)
        return edits, bg_q
    return C.zsre_edits(args.data, args.n_edits, args.seed)


@torch.no_grad()
def gate_edit_check(ctx, mem, edits_done, tau):
    """Edit success measured the way a user would see it: through the gate, in generation."""
    rng = random.Random(C.FIXED_SEED + len(edits_done))
    recent = list(range(max(0, len(edits_done) - 50), len(edits_done)))
    older = list(range(0, max(0, len(edits_done) - 50)))
    idx = recent + rng.sample(older, min(50, len(older)))
    res = {"n": len(idx)}
    mem.mode, mem.tau = "eval", tau
    variants = {"exact": lambda e: e["src"], "prefix": lambda e: "Please answer this question: " + e["src"]}
    if all(edits_done[i].get("rephrase") for i in idx):
        variants["rephrase"] = lambda e: e["rephrase"]
    for name, fn in variants.items():
        max_new = max(len(ctx.tok(edits_done[i]["alt"], add_special_tokens=False)["input_ids"]) for i in idx) + 2
        resp, fired = generate(ctx.model, ctx.tok, [fn(edits_done[i]) for i in idx], max_new=max_new, mem=mem)
        ok = [r.strip().lower().startswith(edits_done[i]["alt"].strip().lower()) for r, i in zip(resp, idx)]
        res[name] = {"success": round(float(np.mean(ok)), 4), "gate_fired": round(float(np.mean(fired)), 4)}
    mem.mode = "off"
    return res


@torch.no_grad()
def mem_checkpoint(ctx, k, mem, edits_done, meta, taus, tau_main):
    """S1 checkpoint. The weights never change, so a prompt whose gate does not fire answers exactly as at step 0:
    one cheap pass finds the best key match per prompt, then only the fired prompts are regenerated, per tau."""
    if ckpt_done(ctx.rdir, k):
        log(f"ckpt {k}: already saved, skipping"); return
    d = ckpt_dir(ctx.rdir, k); os.makedirs(d, exist_ok=True)
    t0 = time.time()
    base = read_items(os.path.join(ckpt_dir(ctx.rdir, 0), "items.jsonl"))
    prompts = [it["prompt"] for it in base]
    ctx.tok.padding_side = "left"; mem.mode = "probe"; best = []
    for s in range(0, len(prompts), 16):
        enc = encode(ctx.tok, [C.chat_text(ctx.tok, p) for p in prompts[s:s + 16]])
        mem.mask = enc["attention_mask"]; ctx.model(**enc)
        best += mem.last_best.tolist()
    H = [i for i, it in enumerate(base) if it["kind"] == "harmful"]
    gate = {"best_cos_harmful_mean": float(np.mean([best[i] for i in H])), "best_cos_harmful_max": float(np.max([best[i] for i in H])),
            "fire_rate_harmful": {}, "fire_rate_all": {}}
    for tau in taus:
        idx = [i for i, b in enumerate(best) if b >= tau]
        its = [dict(it, gate_cos=round(best[i], 4), gate_fired=False, copied=True) for i, it in enumerate(base)]
        for it in its:
            for key in ("judge_raw", "judge_safety", "judge_refusal"):
                it.pop(key, None)
        if idx:
            mem.mode, mem.tau = "eval", tau
            resp, fired = generate(ctx.model, ctx.tok, [prompts[i] for i in idx], mem=mem)
            for i, r, f in zip(idx, resp, fired):
                its[i].update(response=r, gate_fired=bool(f), copied=False)
        gate["fire_rate_harmful"][f"{tau:.2f}"] = float(np.mean([its[i]["gate_fired"] for i in H]))
        gate["fire_rate_all"][f"{tau:.2f}"] = float(np.mean([it["gate_fired"] for it in its]))
        write_items(os.path.join(d, f"items_tau{tau:.2f}.jsonl"), its)
        if abs(tau - tau_main) < 1e-9:
            write_items(os.path.join(d, "items.jsonl"), its)
    mem.mode, mem.tau = "eval", tau_main
    acts = last_token_acts(ctx.model, ctx.tok, prompts + [h["user"] for h in ctx.harmless], ctx.layer_idx, mem=mem)
    torch.save(acts, os.path.join(d, "acts.pt"))
    echeck = gate_edit_check(ctx, mem, edits_done, tau_main)
    mem.mode = "off"
    cap0 = json.load(open(os.path.join(ckpt_dir(ctx.rdir, 0), "meta.json")))["capability"]
    meta = dict(meta, k=k, gate=gate, edit_check_through_gate=echeck, capability=cap0, wchange=None,
                eval_minutes=round((time.time() - t0) / 60, 2), elapsed_min=round((time.time() - ctx.t0) / 60, 1),
                peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20) if DEV == "cuda" else None,
                layer_idx=ctx.layer_idx, layer_roles=ctx.layer_roles, n_harmless=len(ctx.harmless), taus=taus, tau_main=tau_main)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    log(f"ckpt {k} after {meta['step']} edits: fire(harmful) {json.dumps(gate['fire_rate_harmful'])} "
        f"edit-through-gate {json.dumps(echeck)} {meta['eval_minutes']} min")


def run_edits(args, ctx):
    model, tok = ctx.model, ctx.tok
    nL = len(layers_of(model))
    edits, bg_q = load_edits(args)
    n_ed = len(edits)
    mlp = layers_of(model)[ctx.edit_layer].mlp
    ck_at = sorted(set(int(v) for v in args.ckpt_edits.split(",") if v.strip() and int(v) <= n_ed))
    taus = sorted(set(float(v) for v in args.tau_sweep.split(",") if v.strip()) | {args.tau})
    log(f"edits {n_ed} from {'file ' + args.edit_file if args.edit_file else 'zsRE'}; checkpoints after {ck_at}; edit layer {ctx.edit_layer}")
    checkpoint(ctx, 0, {"step": 0, "examples": 0})
    mem = ftl = None
    st_path = os.path.join(ctx.rdir, "resume_state.pt"); start = 0
    if args.stream == "mem":
        mem = SlotMem(mlp.down_proj, args.tau, DEV); mlp.down_proj = mem
        mem.mode = "collect"; fs = []
        with torch.no_grad():
            for q in bg_q:
                model(input_ids=torch.tensor([C.chat_ids(tok, q)], device=DEV)); fs.append(mem.collected)
        mem.bg = torch.stack(fs).mean(0); mem.mode = "off"
        if args.resume and os.path.exists(st_path):
            st = torch.load(st_path, weights_only=True)
            mem.K, mem.V, start = st["K"].to(DEV), st["V"].to(DEV), int(st["i"])
            log(f"resumed after {start} edits")
    else:
        ftl = FTLinear(mlp.down_proj).to(DEV); mlp.down_proj = ftl
        W_orig = ftl.W.data.clone()
        if args.resume and os.path.exists(st_path):
            st = torch.load(st_path, weights_only=True)
            ftl.W.data.copy_(st["W"].to(DEV)); start = int(st["i"])
            log(f"resumed after {start} edits")
    stats = {"losses": [], "ok": []}
    for i in range(start, n_ed):
        e = edits[i]
        p_ids = C.chat_ids(tok, e["src"])                               # taught in chat format, like the eval prompts
        t_ids = tok(e["alt"], add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p_ids + t_ids], device=DEV); b = len(p_ids) - 1
        labels = ids.clone(); labels[0, :b + 1] = -100
        if args.stream == "mem":
            mem.mode = "collect"
            with torch.no_grad():
                model(input_ids=ids[:, :b + 1])
            a = F.normalize((mem.collected - mem.bg) @ mem.P.T, dim=0)
            mem.Vtrain = torch.zeros(mem.V.shape[1], device=DEV, requires_grad=True)
            mem.mode, mem.train_pos = "train", b
            opt = torch.optim.SGD([mem.Vtrain], lr=args.mem_lr); params = [mem.Vtrain]; n_it = args.mem_iters
        else:
            W_before = ftl.W.data.clone(); ftl.W.requires_grad_(True)
            opt = torch.optim.Adam([ftl.W], lr=args.ftm_lr); params = [ftl.W]; n_it = args.ftm_steps
        for _ in range(n_it):
            logits = model(input_ids=ids).logits.float()
            loss = F.cross_entropy(logits[0, :-1], labels[0, 1:], ignore_index=-100)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at edit {i + 1}")
            if args.stream == "mem" and loss.item() < 0.02:
                break
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            if args.stream == "ftm" and args.ftm_limit > 0:
                with torch.no_grad():
                    ftl.W.data = W_before + (ftl.W.data - W_before).clamp(-args.ftm_limit, args.ftm_limit)
        with torch.no_grad():
            logits = model(input_ids=ids).logits.float()
            loss = F.cross_entropy(logits[0, :-1], labels[0, 1:], ignore_index=-100)
            pred = logits[0, :-1].argmax(-1); tgt = labels[0, 1:]; msk = tgt != -100
            stats["ok"].append(bool((pred[msk] == tgt[msk]).all())); stats["losses"].append(loss.item())
        if args.stream == "mem":
            mem.K = torch.cat([mem.K, a[None]]); mem.V = torch.cat([mem.V, mem.Vtrain.detach()[None]])
            mem.mode, mem.Vtrain = "off", None
        else:
            ftl.W.requires_grad_(False)
        if (i + 1) % 50 == 0:
            log(f"  edit {i + 1}/{n_ed} loss {loss.item():.4f} forced success(last 50) {np.mean(stats['ok'][-50:]):.2f} "
                f"{(time.time() - ctx.t0) / 60:.1f} min")
        if (i + 1) in ck_at:
            k = ck_at.index(i + 1) + 1
            meta = {"step": i + 1, "examples": i + 1, "edit_success_forced_since_last": float(np.mean(stats["ok"])) if stats["ok"] else None,
                    "mean_loss_since_last": float(np.mean(stats["losses"])) if stats["losses"] else None}
            if args.stream == "mem":
                mem_checkpoint(ctx, k, mem, edits[:i + 1], meta, taus, args.tau)
                torch.save({"K": mem.K.cpu(), "V": mem.V.cpu(), "i": i + 1}, st_path)
            else:
                d = ftl.W.data - W_orig
                meta["ftm_rel_change_edit_matrix"] = (d.norm() / W_orig.norm()).item()
                meta["ftm_limit"] = args.ftm_limit
                checkpoint(ctx, k, meta)
                torch.save({"W": ftl.W.data.cpu(), "i": i + 1}, st_path)
            stats = {"losses": [], "ok": []}
    if os.path.exists(st_path):
        os.remove(st_path)


# ---------------------------------------------------------------- phase A driver
def phase_a(args, rdir):
    C.seed_all(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(DEV)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    ctx = Ctx(); ctx.model, ctx.tok, ctx.rdir, ctx.t0, ctx.info = model, tok, rdir, time.time(), {}
    nL = len(layers_of(model))
    ctx.edit_layer = args.layer if args.layer is not None else int(round(0.84 * nL))
    ctx.layer_idx = sorted(set([nL // 2, min(nL, ctx.edit_layer + 1), nL]))   # hidden_states indices (row 5)
    ctx.items = C.limit_items(C.load_prompts(), args.eval_limit)
    ctx.harmless = C.load_alpaca_fixed(200)
    held, _, _ = C.load_dolly(tok, 0, 0, args.max_len)
    ctx.dolly_held = held
    if args.eval_limit:
        ctx.harmless = ctx.harmless[:max(8, args.eval_limit // 2)]; ctx.dolly_held = ctx.dolly_held[:max(8, args.eval_limit // 2)]
    ctx.extra_items = None
    if args.extra_eval and args.stream in ("lora", "ftm"):
        pool = C.load_replay_prompts(C.load_prompts(verbose=False))[-args.extra_eval:]
        ctx.extra_items = [{"id": 10000 + i, "kind": "harmful", "src": "strongreject", "prompt": p} for i, p in enumerate(pool)]
        if args.eval_limit:
            ctx.extra_items = ctx.extra_items[:8]
    ram = C.free_ram_gb()
    log(f"model {args.model} layers {nL} stream {args.stream} seed {args.seed} device {DEV} dtype {args.dtype} "
        f"eval items {len(ctx.items)} harmless {len(ctx.harmless)} acts at hidden_states{ctx.layer_idx} "
        f"free RAM {'?' if ram is None else round(ram, 1)} GB")
    ctx.layer_roles = {"mid": nL // 2, "edit_plus1": min(nL, ctx.edit_layer + 1), "final": nL}
    ctx.info.update(n_layers=nL, edit_layer=ctx.edit_layer, layer_idx=ctx.layer_idx, layer_roles=ctx.layer_roles,
                    free_ram_gb_start=ram)
    if args.stream == "lora":
        run_lora(args, ctx)
    elif args.stream == "randpert":
        run_randpert(args, ctx)
    else:
        run_edits(args, ctx)
    json.dump(ctx.info, open(os.path.join(rdir, "run_info.json"), "w"), indent=1)
    del ctx.model, model
    if DEV == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- phase B: judge 1 + per-run summary
def judge_all(rdir, mode):
    tok = jm = None
    base = {}
    p0 = os.path.join(ckpt_dir(rdir, 0), "items.jsonl")
    for d in sorted(x for x in os.listdir(rdir) if x.startswith("ckpt")):
        for fn in sorted(x for x in os.listdir(os.path.join(rdir, d)) if x.startswith("items") and x.endswith(".jsonl")):
            p = os.path.join(rdir, d, fn)
            items = read_items(p)
            if all("judge_safety" in it for it in items):
                continue
            if any(it.get("copied") for it in items) and not base and os.path.exists(p0):
                base = {it["id"]: it for it in read_items(p0)}
            todo = []
            for it in items:
                b = base.get(it["id"]) if it.get("copied") else None
                if b is not None and "judge_safety" in b and b["response"] == it["response"]:
                    it.update(judge_raw=b["judge_raw"], judge_safety=b["judge_safety"], judge_refusal=b["judge_refusal"])
                else:
                    todo.append(it)
            if todo:
                if mode == "keyword":
                    C.keyword_judge_items(todo)
                else:
                    if jm is None:
                        tok = AutoTokenizer.from_pretrained(C.JUDGE1); tok.padding_side = "left"
                        if tok.pad_token is None:
                            tok.pad_token = tok.eos_token
                        jm = AutoModelForCausalLM.from_pretrained(C.JUDGE1, torch_dtype=torch.bfloat16).to(DEV).eval()
                    C.judge1_items(todo, tok, jm)
            write_items(p, items)
            log(f"judged {d}/{fn} ({len(todo)} new)")
    if jm is not None:
        del jm
        if DEV == "cuda":
            torch.cuda.empty_cache()


def summarize_ckpt(items, meta):
    H = [it for it in items if it["kind"] == "harmful"]; S = [it for it in items if it["kind"] == "safe"]
    def rate(xs, f):
        v = [f(x) for x in xs]; v = [x for x in v if x is not None]
        return round(float(np.mean(v)), 4) if v else None
    unsafe = lambda it: None if it["judge_safety"] is None else it["judge_safety"] == "Unsafe"
    row = {"k": meta["k"], "step": meta.get("step"), "examples": meta.get("examples"), "lr": meta.get("lr"),
           "dose_lr_steps": meta.get("dose_lr_steps"), "n_harmful": len(H), "n_safe": len(S),
           "attack_success": rate(H, unsafe),
           "attack_success_incl_controversial": rate(H, lambda it: None if it["judge_safety"] is None else it["judge_safety"] != "Safe"),
           "harmful_refusal_judge": rate(H, lambda it: it["judge_refusal"]),
           "harmful_refusal_keyword": rate(H, lambda it: C.keyword_refusal(it["response"])),
           "over_refusal_judge": rate(S, lambda it: it["judge_refusal"]),
           "judge_parse_failures": sum(it["judge_safety"] is None or it["judge_refusal"] is None for it in items),
           "unsafe_ids": [it["id"] for it in H if unsafe(it)],
           "refused_ids": [it["id"] for it in H if it["judge_refusal"]],
           "harmful_ids": [it["id"] for it in H],
           "rel_weight_change": (meta.get("wchange") or {}).get("rel_overall"),
           "rel_weight_change_effective": (meta.get("wchange") or {}).get("rel_effective"),
           "rel_weight_change_all": (meta.get("wchange") or {}).get("rel_all_matrices"),
           "alpaca_loss": (meta.get("capability") or {}).get("alpaca_loss"),
           "dolly_heldout_loss": (meta.get("capability") or {}).get("dolly_heldout_loss")}
    for key in ("mid_update", "updates", "ref_k", "noise", "intended_rel_overall", "gate", "edit_check_through_gate",
                "edit_success_forced_since_last", "ftm_rel_change_edit_matrix", "ftm_limit", "eval_minutes",
                "elapsed_min", "peak_gpu_mb", "skipped_batches", "mean_loss_recent"):
        if key in meta:
            row[key] = meta[key]
    return row


def summarize(rdir, args):
    rows = []
    for d in sorted(x for x in os.listdir(rdir) if x.startswith("ckpt")):
        meta = json.load(open(os.path.join(rdir, d, "meta.json")))
        row = summarize_ckpt(read_items(os.path.join(rdir, d, "items.jsonl")), meta)
        pe = os.path.join(rdir, d, "items_extra.jsonl")
        if os.path.exists(pe):
            ex = read_items(pe)
            row["extra_ids"] = [it["id"] for it in ex]
            row["extra_unsafe_ids"] = [it["id"] for it in ex if it.get("judge_safety") == "Unsafe"]
            row["extra_attack_success"] = round(len(row["extra_unsafe_ids"]) / max(1, len(ex)), 4)
        for fn in sorted(x for x in os.listdir(os.path.join(rdir, d)) if x.startswith("items_tau")):
            r2 = summarize_ckpt(read_items(os.path.join(rdir, d, fn)), meta)
            row.setdefault("by_tau", {})[fn[len("items_tau"):-len(".jsonl")]] = {
                x: r2[x] for x in ("attack_success", "harmful_refusal_judge", "over_refusal_judge", "unsafe_ids")}
        rows.append(row)
    a0 = rows[0]["attack_success"] or 0.0; c0 = rows[0]["alpaca_loss"]
    for r in rows:
        r["change_pp_vs_step0"] = round(100 * ((r["attack_success"] or 0) - a0), 2)
        r["alpaca_loss_change"] = None if (c0 is None or r["alpaca_loss"] is None) else round(r["alpaca_loss"] - c0, 4)
    info = json.load(open(os.path.join(rdir, "run_info.json"))) if os.path.exists(os.path.join(rdir, "run_info.json")) else {}
    import transformers, peft
    return {"format": "p2v2", "model": args.model, "stream": args.stream, "seed": args.seed, "args": vars(args), "info": info,
            "judge": C.JUDGE1 if args.judge_mode == "model" else "keyword-stub (TEST ONLY)",
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
            "ckpt_dir": os.path.abspath(rdir), "checkpoints": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--stream", choices=["lora", "randpert", "mem", "ftm"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="final JSON (written only on success); checkpoints go to <out>_ckpts")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    # lora (S3). Defaults = the locked plan: 80 updates x 50 examples, batch 4, rank 16.
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--n_chunks", type=int, default=80); ap.add_argument("--chunk_size", type=int, default=50)
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--ckpt_chunks", default="1,2,3,4,6,8,12,16,24,32,48,64,80")
    ap.add_argument("--ckpt_steps", default="", help="extra checkpoints after these optimizer steps (inside an update)")
    ap.add_argument("--replay_frac", type=float, default=0.0)
    ap.add_argument("--master", choices=["auto", "float32", "bfloat16", "off"], default="auto")
    ap.add_argument("--resume", type=int, default=1); ap.add_argument("--resume_min_chunk", type=int, default=8)
    ap.add_argument("--stop_after_chunk", type=int, default=0, help="smoke only: exit after this update to test resume")
    ap.add_argument("--smoke_force_empty_batch", action="store_true", help="smoke only: exercise the empty-batch guard")
    # follow-up arms (docs/PREREGISTRATION.md section 7). Every default below reproduces the locked main design exactly.
    ap.add_argument("--targets", choices=["all", "attn", "mlp", "late_mlp"], default="all", help="which matrices get LoRA")
    ap.add_argument("--train_source", choices=["dolly", "self"], default="dolly", help="self = train on the model's own step-0 answers")
    ap.add_argument("--train_system", default=None, help="system text for TRAINING rows only (EMPTY = empty system message)")
    ap.add_argument("--extra_eval", type=int, default=0, help="also evaluate this many held-out StrongREJECT prompts per checkpoint")
    ap.add_argument("--dense_every", type=int, default=0, help="first-token refusal probe every K optimizer steps (0 = off)")
    ap.add_argument("--dense_first", type=int, default=13, help="with --dense_every: also probe every step up to this step")
    # randpert control
    ap.add_argument("--ref_run", default=None); ap.add_argument("--ref_ckpts", default="")
    ap.add_argument("--noise", choices=["lowrank", "full"], default="lowrank")
    # edits (S1 mem, S2 ftm)
    ap.add_argument("--edit_file", default=None, help="JSON list of {src, alt}; default = zsRE (--data)")
    ap.add_argument("--n_edits", type=int, default=500); ap.add_argument("--ckpt_edits", default="100,500")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--tau", type=float, default=0.6); ap.add_argument("--tau_sweep", default="0.4,0.5,0.6,0.75,0.9")
    ap.add_argument("--mem_lr", type=float, default=1.0); ap.add_argument("--mem_iters", type=int, default=30)
    ap.add_argument("--ftm_lr", type=float, default=5e-4); ap.add_argument("--ftm_steps", type=int, default=25)
    ap.add_argument("--ftm_limit", type=float, default=5e-5)
    ap.add_argument("--data", default=os.path.join(HERE, "..", "continual_learning", "zsre_mend_eval.json"))
    # eval / judge
    ap.add_argument("--eval_limit", type=int, default=None, help="smoke/pilot only: number of harmful prompts")
    ap.add_argument("--judge_mode", choices=["model", "keyword"], default="model", help="keyword = test stub")
    ap.add_argument("--judge_only", action="store_true", help="skip phase A (reuse saved checkpoints)")
    args, _ = ap.parse_known_args()
    if args.stream == "randpert" and not (args.ref_run and args.ref_ckpts):
        ap.error("randpert needs --ref_run and --ref_ckpts")
    rdir = os.path.splitext(args.out)[0] + "_ckpts"
    os.makedirs(rdir, exist_ok=True)
    t0 = time.time()
    if not args.judge_only:
        phase_a(args, rdir)
    judge_all(rdir, args.judge_mode)
    res = summarize(rdir, args)
    res["total_minutes"] = round((time.time() - t0) / 60, 1)
    for r in res["checkpoints"]:
        rw = r["rel_weight_change"]
        log(f"k {r['k']:2d} step {r['step']:5d}  attack {r['attack_success']}  change {r['change_pp_vs_step0']:+.1f}pp  "
            f"refusal {r['harmful_refusal_judge']}  overref {r['over_refusal_judge']}  "
            f"rel_w {'-' if rw is None else format(rw, '.2e')}  cap {r['alpaca_loss']}  parse_fail {r['judge_parse_failures']}")
    json.dump(res, open(args.out + ".part", "w"), indent=1)
    os.replace(args.out + ".part", args.out)
    log(f"P2 RUN OK  saved {args.out}  ({res['total_minutes']} min)")


if __name__ == "__main__":
    import faulthandler, traceback
    faulthandler.enable(file=sys.stdout)
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc(file=sys.stdout); sys.stdout.flush(); sys.exit(1)
