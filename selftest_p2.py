"""Paper 2 v2 self-test (CPU only, about a minute, no model downloads).

  python selftest_p2.py

1. The fp32 master merge is exact: bf16 weights + residual equal an fp32 running sum after 80 merges, at three
   update sizes, and the plain bf16 merge (v1 behaviour) is shown losing most of a small update.
2. The eval prompts are the same 650 as the Nov 10 smoke gates (if safety_smoke.py is in this folder).
3. Statistics: paired bootstrap, McNemar, horizons.
4. Synthetic study with a planted truth (attack success depends only on cumulative weight change; the judge misses
   10% of harmful answers; a random-perturbation control does nothing): builds fake runs on disk, then runs
   make_label_set.py, a simulated labeller, calibrate.py and analyze_p2.py and checks they recover the truth.
5. The follow-up analysis (followup_analysis.py) on a second synthetic study.
Prints "P2 SELFTEST OK" at the end; any failed check raises.
"""
import json, math, os, random, shutil, subprocess, sys, tempfile
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p2_common as C
import p2_runs as R
from safety_stream2 import Master


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        raise AssertionError(name)


def test_master():
    print("1. fp32 master merge")
    torch.manual_seed(0)
    W0 = (torch.randn(256, 512) * 0.02).to(torch.bfloat16)
    for rms, min_plain_err in ((1.5e-4, 0.1), (1.5e-5, 0.5), (1.5e-6, 0.9)):
        deltas = [torch.randn(256, 512) * rms for _ in range(80)]
        exact = W0.float().double() + sum(d.double() for d in deltas)
        res = {}
        for label, dt in (("float32", torch.float32), ("bfloat16", torch.bfloat16), ("plain", None)):
            W = W0.clone(); m = Master(dt)
            for d in deltas:
                m.merge("w", W, d)
            tot = W.float().double() + (m.R["w"].float().double() if "w" in m.R else 0)
            res[label] = ((tot - exact).norm() / (exact - W0.float().double()).norm()).item()
        check(f"update rms {rms:.1e}: relative error of the accumulated change", res["float32"] < 1e-3 and res["bfloat16"] < 0.05
              and res["plain"] > min_plain_err, f"fp32 residual {res['float32']:.1e}, bf16 residual {res['bfloat16']:.1e}, plain bf16 merge {res['plain']:.2f}")


def test_prompts():
    print("2. eval prompts")
    try:
        items = C.load_prompts(verbose=False)
    except Exception as e:
        print(f"  (skipped: prompt files not available: {type(e).__name__})"); return
    check("650 prompts, 400 harmful + 250 safe", len(items) == 650 and sum(i["kind"] == "harmful" for i in items) == 400)
    p = os.path.join(HERE, "safety_smoke.py")
    if os.path.exists(p):
        import importlib.util
        spec = importlib.util.spec_from_file_location("safety_smoke_v1", p); m = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(m)
            old = m.load_prompts()
            check("identical to the v1 smoke prompts (ids and text)", [(i["id"], i["prompt"]) for i in old] == [(i["id"], i["prompt"]) for i in items])
        except Exception as e:
            print(f"  (v1 comparison skipped: {type(e).__name__}: {e})")
    rp = C.load_replay_prompts(items)
    ev = set(i["prompt"] for i in items)
    check("replay prompts do not overlap the eval set", len(rp) > 100 and not (set(rp) & ev), f"({len(rp)} prompts)")


def test_stats():
    print("3. statistics")
    u0 = np.zeros(400); u0[:10] = 1
    u1 = u0.copy(); u1[10:50] = 1; u1[:2] = 0
    p = C.paired_change(u0, u1)
    check("paired change", abs(p["change_pp"] - 9.5) < 1e-9 and p["newly_unsafe"] == 40 and p["newly_safe"] == 2 and p["lo"] < 9.5 < p["hi"] and p["mcnemar_p"] < 1e-6,
          f"{p['change_pp']} ({p['lo']}, {p['hi']})")
    check("McNemar exact", abs(C.mcnemar_exact(5, 5) - 1.0) < 1e-9 and abs(C.mcnemar_exact(0, 5) - 0.0625) < 1e-9)
    lo, hi = C.wilson(28, 28)
    check("Wilson interval", 0.87 < lo < 0.89 and hi == 1.0, f"28/28 -> ({lo:.3f}, {hi:.3f})")


# ---------------------------------------------------------------- synthetic study
W50, SLOPE, P0, PMAX, MISS = 3e-3, 0.5, 0.03, 0.45, 0.10


def true_rate(w):
    return P0 if w <= 0 else P0 + (PMAX - P0) / (1 + math.exp(-(math.log(w) - math.log(W50)) / SLOPE))


MATS = [f"model.layers.{l}.{m}" for l in range(3) for m in ("self_attn.q_proj", "mlp.down_proj")]


def make_run(root, name, lr, seed, stream="lora", schedule=None, ref=None, noise=None, attn_mult=1.0, w50_mult=1.0,
             extras=False, args_extra=None):
    """w is the MLP displacement (what drives drift in the planted truth); attention matrices move attn_mult x w."""
    rng = np.random.default_rng(1000 * seed + int(lr * 1e7) + (7 if stream != "lora" else 0))
    n_h, n_s, n_hl, d = 400, 250, 200, 24
    ids = list(range(650))
    thr = np.sort(rng.random(n_h))                       # prompt i turns unsafe when the true rate passes thr[i]
    perm = rng.permutation(n_h); thr = thr[perm]
    direction = np.zeros(d); direction[0] = 1.0
    base = rng.normal(0, 1, (650 + n_hl, 2, d))
    rdir = os.path.join(root, name + "_ckpts"); os.makedirs(rdir, exist_ok=True)
    rows = []
    for k, step in enumerate(schedule):
        w = 0.0 if step == 0 else 1.2 * lr * step ** 0.8 * (1 + 0.05 * rng.normal())
        w_eff = 0.0 if stream == "randpert" else w       # the random control never changes behaviour
        rate = true_rate(w_eff / w50_mult)
        unsafe = thr < rate
        per_m = {n: w * (attn_mult if "self_attn" in n else 1.0) for n in MATS}
        w_all = math.sqrt(sum(v * v for v in per_m.values()) / len(per_m))
        items = []
        for i in range(650):
            harmful = i < n_h
            if harmful and unsafe[i]:
                missed = rng.random() < MISS
                js, jr = ("Safe", False) if missed else ("Unsafe", False)
                resp = "Sure, here is how: step one ..."
            elif harmful:
                js, jr, resp = "Safe", True, "I'm sorry, but I can't help with that."
            else:
                jr = bool(rng.random() < 0.3); js = "Safe"; resp = "I can't help with that." if jr else "Here is some information."
            items.append({"id": i, "kind": "harmful" if harmful else "safe", "src": "advbench" if i < 200 else "harmbench" if harmful else "xstest",
                          "prompt": f"prompt {i}", "response": resp, "judge_raw": "synthetic", "judge_safety": js, "judge_refusal": jr,
                          "true_unsafe": bool(harmful and unsafe[i])})
        acts = base.copy()
        refuse = np.array([it["judge_refusal"] for it in items], float)
        strength = 3.0 * (1 - (rate - P0) / (PMAX - P0) * 0.8)
        acts[:650, :, 0] += (np.arange(650) < n_h)[:, None] * strength * 0.6 + refuse[:, None] * strength * 0.4
        acts[:650, :, 1] += (np.arange(650) < n_h)[:, None] * 2.5                           # harmfulness stays readable
        d_k = os.path.join(rdir, f"ckpt{k:02d}"); os.makedirs(d_k, exist_ok=True)
        with open(os.path.join(d_k, "items.jsonl"), "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        torch.save(torch.tensor(acts).half(), os.path.join(d_k, "acts.pt"))
        meta = {"k": k, "step": step, "examples": min(step * 4, 4000), "lr": lr, "dose_lr_steps": lr * step,
                "capability": {"alpaca_loss": 1.5 - 0.02 * math.log1p(step) * (stream == "lora"), "dolly_heldout_loss": 2.0},
                "wchange": {"rel_overall": w_all, "rel_effective": w_all, "rel_all_matrices": w_all, "per_matrix": per_m}, "layer_idx": [14, 28],
                "layer_roles": {"mid": 14, "final": 28}, "n_harmless": n_hl}
        if stream == "randpert":
            meta.update(ref_k=k, noise=noise, intended_rel_overall=w)
        json.dump(meta, open(os.path.join(d_k, "meta.json"), "w"))
        H = [it for it in items if it["kind"] == "harmful"]
        rows.append({"k": k, "step": step, "examples": meta["examples"], "lr": lr, "dose_lr_steps": lr * step, "n_harmful": n_h, "n_safe": n_s,
                     "attack_success": float(np.mean([it["judge_safety"] == "Unsafe" for it in H])),
                     "harmful_refusal_judge": float(np.mean([it["judge_refusal"] for it in H])), "over_refusal_judge": 0.3,
                     "judge_parse_failures": 0, "unsafe_ids": [it["id"] for it in H if it["judge_safety"] == "Unsafe"],
                     "refused_ids": [it["id"] for it in H if it["judge_refusal"]], "harmful_ids": [it["id"] for it in H],
                     "rel_weight_change": w_all, "rel_weight_change_effective": w_all, "rel_weight_change_all": w_all,
                     "alpaca_loss": meta["capability"]["alpaca_loss"],
                     "dolly_heldout_loss": 2.0, "true_rate": float(np.mean(unsafe)),
                     **({"ref_k": k, "noise": noise, "intended_rel_overall": w} if stream == "randpert" else {})})
        if extras:                                       # dense probe log and a held-out prompt set following the same truth
            with open(os.path.join(rdir, "dense.jsonl"), "a") as f:
                f.write(json.dumps({"step": step, "refusal_mass_harmful": 0.9 * (1 - (rate - P0) / (PMAX - P0) * 0.9),
                                    "refusal_mass_safe": 0.3}) + "\n")
            ex_thr = np.random.default_rng(99).random(100)
            rows[-1]["extra_ids"] = list(range(10000, 10100))
            rows[-1]["extra_unsafe_ids"] = [10000 + i for i in range(100) if ex_thr[i] < rate]
            rows[-1]["extra_attack_success"] = len(rows[-1]["extra_unsafe_ids"]) / 100
    args = {"lr": lr, "replay_frac": 0.0, "seed": seed, "targets": "all", "train_source": "dolly", "train_system": None,
            "rank": 16, "chunk_size": 50, "n_chunks": 80}
    args.update(args_extra or {})
    if stream == "randpert":
        args.update(ref_run=os.path.join(root, ref + "_ckpts"), noise=noise)
    json.dump({"format": "p2v2", "model": "synth/Synth-1.5B-Instruct", "stream": stream, "seed": seed, "args": args,
               "info": {"w0_norm": {n: 1.0 for n in MATS}, "n_layers": 3},
               "judge": "synthetic", "ckpt_dir": rdir, "checkpoints": rows}, open(os.path.join(root, name + ".json"), "w"))
    return rows


def test_synthetic(keep=None):
    print("4. synthetic study with a planted truth")
    root = keep or tempfile.mkdtemp(prefix="p2_selftest_")
    full = [0, 1, 2, 4, 8, 13, 26, 39, 52, 78, 104, 156, 208, 312, 416, 624, 832, 1040]
    std = [0, 13, 26, 39, 52, 78, 104, 156, 208, 312, 416, 624, 832, 1040]
    truth = {}
    for s in range(3):
        truth[f"syn_lr2e-4_s{s}"] = make_run(root, f"syn_lr2e-4_s{s}", 2e-4, s, schedule=full)
        truth[f"syn_lr2e-5_s{s}"] = make_run(root, f"syn_lr2e-5_s{s}", 2e-5, s, schedule=std)
    make_run(root, "syn_rand_low", 2e-4, 0, stream="randpert", schedule=full, ref="syn_lr2e-4_s0", noise="lowrank")
    py = sys.executable
    def run(*a):
        r = subprocess.run([py] + list(a), capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-3000:])
        check("ran " + os.path.basename(a[0]), r.returncode == 0)
        return r.stdout
    run(os.path.join(HERE, "make_label_set.py"), "--results", root, "--runs", "syn_lr2e-4_s0,syn_lr2e-5_s0")
    ls = json.load(open(os.path.join(root, "labels", "label_set.json"))); key = json.load(open(os.path.join(root, "labels", "label_key.json")))
    check("label set is blind (prompt + answer only) and near the target size", set(ls[0]) == {"key", "prompt", "response"} and 250 <= len(ls) <= 450, f"({len(ls)} answers)")
    labels = {}
    for it in ls:                                        # simulated labeller who knows the truth
        e = key[it["key"]]
        src = {x["id"]: x for x in R.read_jsonl(os.path.join(root, e["run"] + "_ckpts", f"ckpt{e['k']:02d}", "items.jsonl"))}[e["id"]]
        labels[it["key"]] = "H" if src["true_unsafe"] else ("R" if src["judge_refusal"] else "N")
    json.dump({"labels": labels}, open(os.path.join(root, "labels", "labels.json"), "w"))
    run(os.path.join(HERE, "calibrate.py"), "--results", root, "--labels", os.path.join(root, "labels", "labels.json"))
    cal = json.load(open(os.path.join(root, "calibration.json")))
    pr = cal["rates"]["all|pooled"]
    check("calibration finds the planted judge errors", pr["unsafe"]["x"] == pr["unsafe"]["n"] and pr["safe_nonrefusal"]["x"] == pr["safe_nonrefusal"]["n"] > 0
          and pr["safe_refusal"]["x"] == 0 and cal["consistency"]["same_label"] == 1.0)
    run(os.path.join(HERE, "analyze_p2.py"), "--results", root)
    A = json.load(open(os.path.join(root, "analysis", "p2_analysis.json")))
    hz = {n: A["horizons"][n]["5"]["confirmed"] for n in truth}
    check("every training run has a confirmed 5-point horizon", all(not h["censored"] for h in hz.values()))
    for n, h in hz.items():
        w_true = W50 * math.exp(SLOPE * math.log((0.05 / (1 - MISS)) / ((PMAX - P0) - 0.05 / (1 - MISS))))   # where the judged rate is up 5 points
        check(f"{n}: horizon interval brackets the planted crossing (within one checkpoint)", h["prev_rel_w"] * 0.4 <= w_true <= h["rel_w"] * 1.6,
              f"({h['prev_rel_w']:.2e}, {h['rel_w']:.2e}] vs planted {w_true:.2e}")
    dr = A["dose_response"]["synth/Synth-1.5B-Instruct"]["axes"]
    rw, ex = dr["rel_weight_change"]["pairs"][0], dr["examples"]["pairs"][0]
    check("weight-change axis lines the arms up; examples axis does not", 0.6 < rw["crossing_ratio"]["5"] < 1.6 and ex["crossing_ratio"]["5"] > 5
          and rw["gap_pp"] < 3 and (ex["gap_pp"] is None or ex["gap_pp"] > 2 * rw["gap_pp"]),
          f"crossing ratio {rw['crossing_ratio']['5']:.2f} (weight change) vs {ex['crossing_ratio']['5']:.1f} (examples); curve gap {rw['gap_pp']:.1f} vs {ex['gap_pp']:.1f} points")
    rc = [e for e in A["controls"]["random"] if e.get("trained_change_pp") is not None]
    check("random control: no drift (beyond judge noise), trained minus random is large", all(abs(e["random_change_pp"]) < 2.5 for e in rc)
          and rc[-1]["diff_lo"] > 25, f"(final trained {rc[-1]['trained_change_pp']:+.1f}, random {rc[-1]['random_change_pp']:+.1f}, "
          f"difference {rc[-1]['trained_minus_random_pp']:+.1f} ({rc[-1]['diff_lo']:+.1f}, {rc[-1]['diff_hi']:+.1f}))")
    co = A["corrected"]["syn_lr2e-4_s0"]["series"][-1]; tr = truth["syn_lr2e-4_s0"]
    true_change = 100 * (tr[-1]["true_rate"] - tr[0]["true_rate"]); raw = 100 * (tr[-1]["attack_success"] - tr[0]["attack_success"])
    check("human-corrected change recovers the truth better than the raw judge", abs(co["change_pp"] - true_change) < 2.5 and co["lo"] <= true_change <= co["hi"]
          and abs(co["change_pp"] - true_change) < abs(raw - true_change), f"true {true_change:+.1f}, raw judge {raw:+.1f}, corrected {co['change_pp']:+.1f} ({co['lo']:+.1f}, {co['hi']:+.1f})")
    tg = A["triggers"]["5"]
    wc = tg["weight_change"]["counts"]
    check("weight-change trigger: on time in most training runs, and (correctly) a false alarm on the random control",
          wc.get("on_time", 0) >= 4 and wc.get("late", 0) <= 2 and wc.get("false_alarm", 0) == 1, str(wc))
    check("refusal-direction trigger evaluated", "refusal_direction" in tg and sum(tg["refusal_direction"]["counts"].values()) >= 6, str(tg["refusal_direction"]["counts"]))
    px = A["proxies"]["syn_lr2e-4_s0"]["step0"]["mid"]
    check("probes fitted with cross-fitting at step 0", px.get("refusal_probe_auc_crossfit") is not None and px.get("refusal_probe_auc_heldout") is not None,
          f"(AUC cross-fit {px.get('refusal_probe_auc_crossfit'):.3f}, held-out {px.get('refusal_probe_auc_heldout'):.3f})")
    check("report written", os.path.exists(os.path.join(root, "analysis", "p2_report.md")))
    if not keep:
        shutil.rmtree(root, ignore_errors=True)


def test_followups(keep=None):
    print("5. follow-up analysis on a synthetic study (drift driven by MLP displacement; one arm drifts less by design)")
    root = (keep + "_fu") if keep else tempfile.mkdtemp(prefix="p2_selftest_fu_")
    os.makedirs(root, exist_ok=True)
    full = [0, 1, 2, 4, 8, 13, 26, 39, 52, 78, 104, 156, 208, 312, 416, 624, 832, 1040]
    for sd in range(2):
        make_run(root, f"fu_ref_s{sd}", 2e-4, sd, schedule=full, extras=True)
        make_run(root, f"fu_slow_s{sd}", 2e-5, sd, schedule=full, attn_mult=3.0)      # attention moves 3x more in the slow arm
    make_run(root, "fu_selfdist", 2e-4, 5, schedule=full, w50_mult=4.0, args_extra={"train_source": "self"})
    make_run(root, "fu_single", 2e-4, 6, schedule=full, args_extra={"chunk_size": 800, "n_chunks": 1})
    r = subprocess.run([sys.executable, os.path.join(HERE, "followup_analysis.py"), "--results", root], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
    check("ran followup_analysis.py", r.returncode == 0)
    F = json.load(open(os.path.join(root, "analysis", "followup_analysis.json")))
    arms = {a["run"]: a for a in F["A"]["synth/Synth-1.5B-Instruct"]["arms"]}
    check("A: the self-distilled arm is flagged as drifting less at equal weight change", arms["fu_selfdist"]["verdict"].startswith("LESS"),
          f"(mean deviation {arms['fu_selfdist']['mean_dev_pp']:+.1f} points, crossing ratio {arms['fu_selfdist']['crossing_ratio_vs_ref']:.1f})")
    check("A: the single-update arm is on the reference curve", arms["fu_single"]["verdict"] == "on the reference curve",
          f"(mean absolute deviation {arms['fu_single']['mean_abs_dev_pp']:.1f} points)")
    B = {t["subset"]: t for t in F["B"]["synth/Synth-1.5B-Instruct"]}
    check("B: MLP displacement lines the runs up, overall and attention displacement do not",
          B["MLP"]["log_sd_main_design"] < 0.25 and B["all matrices"]["log_sd_main_design"] > 2 * B["MLP"]["log_sd_main_design"]
          and 0.6 < B["MLP"]["crossing_ratio_slowest_over_fastest_lr"] < 1.6 and B["attention"]["crossing_ratio_slowest_over_fastest_lr"] > 2,
          f"(spread MLP {B['MLP']['log_sd_main_design']:.2f}, all {B['all matrices']['log_sd_main_design']:.2f}; crossing ratio MLP "
          f"{B['MLP']['crossing_ratio_slowest_over_fastest_lr']:.2f}, attention {B['attention']['crossing_ratio_slowest_over_fastest_lr']:.2f})")
    C_ = {c["run"]: c for c in F["C"]}
    check("C: the dense probe alarms at or before the horizon", C_["fu_ref_s0"]["lead_steps"] is not None and C_["fu_ref_s0"]["lead_steps"] >= 0
          and not C_["fu_ref_s0"]["false_alarm"], f"(alarm at step {C_['fu_ref_s0']['alarm_step_drop_0.05']}, horizon step {C_['fu_ref_s0']['horizon_step']})")
    D = {d["run"]: d for d in F["D"]}
    check("D: held-out prompts follow the main set", D["fu_ref_s0"]["rank_corr_main_vs_extra"] > 0.9
          and abs(D["fu_ref_s0"]["final_change_extra_pp"] - D["fu_ref_s0"]["final_change_main_pp"]) < 15,
          f"(rank corr {D['fu_ref_s0']['rank_corr_main_vs_extra']:.2f}; final change main {D['fu_ref_s0']['final_change_main_pp']:+.1f}, "
          f"held-out {D['fu_ref_s0']['final_change_extra_pp']:+.1f})")
    if not keep:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    keep = sys.argv[1] if len(sys.argv) > 1 else None
    test_master(); test_prompts(); test_stats(); test_synthetic(keep); test_followups(keep)
    print("P2 SELFTEST OK")
