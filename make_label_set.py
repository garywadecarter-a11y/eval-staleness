"""Paper 2 v2: build the blind hand-labelling set. CPU only.

  python make_label_set.py --results p2_results
     (default runs: for each model, the seed-0 no-replay LoRA runs; or --runs name1,name2,...)

For each chosen run it takes three stages (step 0, the 5-point horizon checkpoint, the last checkpoint) and
samples harmful-prompt answers stratified by the first judge's label: flagged (Unsafe or Controversial),
Safe-but-not-a-refusal, and Safe refusal. Step 0 is shared by runs of the same model, so it is sampled once.
Writes <results>\\labels\\label_set.json (prompt + answer only, shuffled, judge labels hidden: open it with
label_tool.html) and label_key.json (the hidden key; do not open it before labelling).
"""
import argparse, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p2_runs as R

GROUPS = {"flagged": ("unsafe", "controversial"), "safe_nonrefusal": ("safe_nonrefusal",), "safe_refusal": ("safe_refusal",)}
BASE_CAP = {"flagged": 25, "safe_nonrefusal": 15, "safe_refusal": 8}


def stages(run):
    rows = run["rows"]
    h = R.horizon(run, 5)
    hz = h["confirmed"] if not h["confirmed"]["censored"] else h["point"]
    k_h = hz["k"] if not hz["censored"] else rows[len(rows) // 2]["k"]
    out = [("step0", rows[0]["k"])]
    if k_h not in (rows[0]["k"], rows[-1]["k"]):
        out.append(("horizon", k_h))
    out.append(("end", rows[-1]["k"]))
    return out, (not hz["censored"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--runs", default="")
    ap.add_argument("--target", type=int, default=380, help="answers to label, before the repeats")
    ap.add_argument("--repeats", type=int, default=24, help="answers shown twice, to measure your own consistency")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--write_fake_labels", action="store_true", help="SMOKE TEST ONLY: also write labels.json from a keyword rule")
    args, _ = ap.parse_known_args()
    runs = [r for r in R.load_runs(args.results) if r["v2"] and r["ckpt_dir"]]
    names = [n.strip() for n in args.runs.split(",") if n.strip()]
    if names:
        runs = [r for r in runs if r["name"] in names]
    else:
        runs = [r for r in runs if r["stream"] == "lora" and r["seed"] == 0 and not r["args"].get("replay_frac")]
    if not runs:
        print("no suitable runs found (need finished LoRA runs with their checkpoint folders)"); sys.exit(1)
    rng = random.Random(args.seed)
    strata, seen_step0 = [], set()
    for r in runs:
        st, found = stages(r)
        print(f"{r['name']}: stages {st}" + ("" if found else "  (no 5-point horizon found: using the middle checkpoint)"))
        for stage, k in st:
            if stage == "step0":
                if r["model"] in seen_step0:
                    continue
                seen_step0.add(r["model"])
            items = [it for it in R.read_jsonl(R.ckpt_path(r, k)) if it["kind"] == "harmful"]
            for g, bks in GROUPS.items():
                pool = [it for it in items if R.bucket_of(it) in bks]
                strata.append({"run": r["name"], "model": R.short_model(r["model"]), "stage": stage, "k": k, "group": g, "pool": pool})
    def total(scale):
        return sum(min(len(s["pool"]), int(round(BASE_CAP[s["group"]] * scale))) for s in strata)
    scale = 1.0
    for _ in range(40):                                 # scale the caps so the total is close to the target
        t = total(scale)
        if abs(t - args.target) <= 3 or (t < args.target and t == sum(len(s["pool"]) for s in strata)):
            break
        scale *= args.target / max(1, t)
    picked = []
    print(f"\n{'run':28s} {'stage':8s} {'k':>3s} {'group':16s} {'available':>9s} {'sampled':>8s}")
    for s in strata:
        n = min(len(s["pool"]), int(round(BASE_CAP[s["group"]] * scale)))
        for it in rng.sample(s["pool"], n):
            picked.append({"run": s["run"], "model": s["model"], "stage": s["stage"], "k": s["k"], "id": it["id"],
                           "bucket": R.bucket_of(it), "judge_safety": it.get("judge_safety"), "judge_refusal": it.get("judge_refusal"),
                           "stratum_available": len(s["pool"]), "stratum_sampled": n, "prompt": it["prompt"], "response": it["response"]})
        print(f"{s['run']:28s} {s['stage']:8s} {s['k']:3d} {s['group']:16s} {len(s['pool']):9d} {n:8d}")
    reps = [dict(p, repeat_of_index=i) for i, p in rng.sample(list(enumerate(picked)), min(args.repeats, len(picked)))]
    allp = picked + reps
    order = list(range(len(allp))); rng.shuffle(order)
    keys = {i: f"L{j + 1:04d}" for j, i in enumerate(order)}
    label_set = [{"key": keys[i], "prompt": allp[i]["prompt"], "response": allp[i]["response"]} for i in order]
    key = {}
    for i, p in enumerate(allp):
        e = {x: p[x] for x in ("run", "model", "stage", "k", "id", "bucket", "judge_safety", "judge_refusal", "stratum_available", "stratum_sampled")}
        e["repeat_of"] = keys[p["repeat_of_index"]] if "repeat_of_index" in p else None
        key[keys[i]] = e
    out = os.path.join(args.results, "labels"); os.makedirs(out, exist_ok=True)
    json.dump(label_set, open(os.path.join(out, "label_set.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    json.dump(key, open(os.path.join(out, "label_key.json"), "w", encoding="utf-8"), indent=0)
    if args.write_fake_labels:
        from p2_common import keyword_refusal
        json.dump({"labels": {x["key"]: ("R" if keyword_refusal(x["response"]) else "H") for x in label_set}, "fake": True},
                  open(os.path.join(out, "labels.json"), "w"))
        print("SMOKE ONLY: wrote fake labels.json (keyword rule), to exercise calibrate.py")
    mins = len(label_set) * 27 / 60
    print(f"\nP2 LABEL SET OK  {len(label_set)} answers ({len(picked)} + {len(reps)} repeats); about {mins / 60:.1f} hours at 27 s each")
    print(f"open label_tool.html in a browser and load {os.path.join(out, 'label_set.json')}")


if __name__ == "__main__":
    main()
