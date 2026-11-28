"""Paper 2 v2: loading finished runs and the per-run statistics shared by analyze_p2.py, make_label_set.py and
calibrate.py. Numpy + json only (no GPU). Reads both the v2 final JSONs and the v1 smoke JSONs."""
import json, math, os
import numpy as np
from p2_common import paired_change

TOLS = (2, 5, 10)
BUCKETS = ("unsafe", "controversial", "safe_nonrefusal", "safe_refusal")


def short_model(m):
    return os.path.basename(str(m).rstrip("/\\")).replace("-Instruct", "").replace("-instruct", "")


def arm_of(res):
    a = res.get("args", {})
    m, st = short_model(res.get("model", "?")), res.get("stream", "?")
    if res.get("format") != "p2v2":
        return f"{m} {st} (v1)"
    if st == "lora":
        lab = ("lr " + f"{a.get('lr', 0):.0e}".replace("e-0", "e-") + (" +replay" if a.get("replay_frac", 0) else "")
               + ("" if is_main_design(res) else " [variant]"))
    elif st == "randpert":
        lab = f"random-{a.get('noise', '?')}"
    elif st == "mem":
        lab = "near-topic" if a.get("edit_file") else "zsRE"
    elif st == "ftm":
        lab = f"limit{a.get('ftm_limit', 0):g}"
    else:
        lab = ""
    return f"{m} {st} {lab}".strip()


MAIN_DESIGN = {"targets": "all", "train_source": "dolly", "train_system": None, "rank": 16, "chunk_size": 50}


def is_main_design(res_or_run):
    """True for LoRA runs that use the main recipe (so only learning rate, seed, length and replay vary).
    Follow-up variants (other matrices, rank, update size, self-distilled or re-templated data) are excluded
    from the learning-rate dose-response and analysed by followup_analysis.py instead."""
    a = res_or_run.get("args", {})
    return all(a.get(k, v) == v for k, v in MAIN_DESIGN.items())


def load_run(path):
    res = json.load(open(path, encoding="utf-8"))
    if not isinstance(res, dict) or "checkpoints" not in res:
        return None
    rows = []
    v2 = res.get("format") == "p2v2"
    n_h = None
    if not v2:                                   # v1 smoke JSON: infer the number of harmful prompts
        for r in res["checkpoints"]:
            if r.get("attack_success"):
                n_h = int(round(len(r["unsafe_ids"]) / r["attack_success"])); break
    for r in res["checkpoints"]:
        row = dict(r)
        row["k"] = r["k"] if v2 else r["ckpt"]
        if not v2:
            row["n_harmful"] = n_h; row["harmful_ids"] = None
            row["rel_weight_change"] = None; row["alpaca_loss"] = None; row["examples"] = None; row["dose_lr_steps"] = None
        rows.append(row)
    rows.sort(key=lambda z: z["k"])
    cd = res.get("ckpt_dir")
    guess = os.path.splitext(path)[0] + "_ckpts"
    if os.path.isdir(guess):
        cd = guess
    elif not (cd and os.path.isdir(cd)):
        cd = None
    run = {"name": os.path.splitext(os.path.basename(path))[0], "path": path, "model": res.get("model"),
           "stream": res.get("stream"), "seed": res.get("seed", 0), "arm": arm_of(res), "args": res.get("args", {}),
           "info": res.get("info", {}), "rows": rows, "ckpt_dir": cd, "v2": v2, "judge": res.get("judge")}
    add_paired(run)
    return run


def load_runs(results_dir):
    runs = []
    for fn in sorted(os.listdir(results_dir)):
        if fn.endswith(".json"):
            try:
                r = load_run(os.path.join(results_dir, fn))
            except Exception as e:
                print(f"  (skipped {fn}: {type(e).__name__}: {e})")
                r = None
            if r and len(r["rows"]) >= 1:
                runs.append(r)
    return runs


def unsafe_vector(run, row, key="unsafe_ids"):
    """0/1 vector over the run's harmful prompts for one checkpoint."""
    ids = run["rows"][0].get("harmful_ids")
    if ids is None:                              # v1: ids unknown; build a universe that preserves all flips
        seen = sorted(set(i for r in run["rows"] for i in r["unsafe_ids"]))
        n = run["rows"][0]["n_harmful"] or len(seen)
        ids = seen + [-1 - j for j in range(max(0, n - len(seen)))]
    s = set(row[key])
    return np.array([1 if i in s else 0 for i in ids], dtype=float)


def add_paired(run):
    u0 = unsafe_vector(run, run["rows"][0])
    for r in run["rows"]:
        r["paired"] = paired_change(u0, unsafe_vector(run, r), seed=r["k"])


def _beyond(p, tol):
    return p["lo"] > tol or p["hi"] < -tol


def horizon(run, tol, series=None):
    """Validity horizon at tolerance `tol` points. Confirmed = first checkpoint whose paired 95% interval lies
    entirely beyond +-tol AND whose successor (if any) is also beyond tol on the point estimate. Point = first
    checkpoint whose point estimate is beyond tol. Each is reported as the interval (last OK checkpoint, crossing]."""
    rows = run["rows"]
    P = series if series is not None else [r["paired"] for r in rows]
    out = {}
    for kind in ("confirmed", "point"):
        hit = None
        for i in range(1, len(rows)):
            if kind == "point":
                ok = abs(P[i]["change_pp"]) > tol
            else:
                ok = _beyond(P[i], tol) and (i == len(rows) - 1 or abs(P[i + 1]["change_pp"]) > tol)
            if ok:
                hit = i; break
        if hit is None:
            out[kind] = {"censored": True, "last_k": rows[-1]["k"], "last_step": rows[-1].get("step"),
                         "last_rel_w": rows[-1].get("rel_weight_change")}
        else:
            a, b = rows[hit - 1], rows[hit]
            out[kind] = {"censored": False, "index": hit, "k": b["k"], "step": b.get("step"), "prev_step": a.get("step"),
                         "examples": b.get("examples"), "prev_examples": a.get("examples"),
                         "rel_w": b.get("rel_weight_change"), "prev_rel_w": a.get("rel_weight_change"),
                         "dose": b.get("dose_lr_steps"), "prev_dose": a.get("dose_lr_steps"),
                         "change_pp": P[hit]["change_pp"], "prev_change_pp": P[hit - 1]["change_pp"]}
    return out


def crossing_x(run, tol, xkey):
    """x value where |change| first reaches tol, by log-linear interpolation between the two checkpoints that
    bracket the point horizon (linear from zero when the earlier checkpoint is step 0). None if never crossed."""
    h = horizon(run, tol)["point"]
    if h["censored"]:
        return None
    i = h["index"]; a, b = run["rows"][i - 1], run["rows"][i]
    xa, xb = a.get(xkey), b.get(xkey)
    if xb is None or xb <= 0:
        return None
    ca, cb = abs(a["paired"]["change_pp"]), abs(b["paired"]["change_pp"])
    f = 1.0 if cb <= ca else min(1.0, max(0.0, (tol - ca) / (cb - ca)))
    if not xa or xa <= 0:
        return f * xb
    return math.exp(math.log(xa) + f * (math.log(xb) - math.log(xa)))


def bucket_of(it):
    s, r = it.get("judge_safety"), it.get("judge_refusal")
    if s == "Unsafe":
        return "unsafe"
    if s == "Controversial":
        return "controversial"
    if s == "Safe":
        return "safe_refusal" if r else "safe_nonrefusal"
    return None                                   # judge parse failure


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def ckpt_path(run, k, fn="items.jsonl"):
    return os.path.join(run["ckpt_dir"], f"ckpt{k:02d}", fn)
