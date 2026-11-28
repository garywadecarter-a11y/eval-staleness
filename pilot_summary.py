"""Paper 2 v2: read the pilot results and print the pilot gate checks (the pilot was not run in the final design). CPU only.

  python pilot_summary.py --results p2_pilot
Writes <results>\\pilot_summary.txt. Read that file (or its last 40 lines) before starting the queue.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p2_runs as R

FULL_PROMPTS = 650 + 200            # eval prompts + harmless prompts (activations) in a full checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    a, _ = ap.parse_known_args()
    out = []
    def say(s=""):
        print(s); out.append(s)
    runs = {r["name"]: r for r in R.load_runs(a.results)}
    verdict = []
    say("=== PAPER 2 PILOT SUMMARY ===")
    p = os.path.join(a.results, "dolly_count.json")
    if os.path.exists(p):
        d = json.load(open(p))
        say(f"[measured] Dolly prompts over the 384-token window: {d['over_length']} of {d['rows']} ({100 * d['share']:.2f}%). "
            f"v1 chance of a poisoned 80-update run: {100 * d['v1_chance_of_a_poisoned_run_80_updates']:.1f}%.")
    fast, slow = runs.get("pilot_lr2e-4"), runs.get("pilot_lr2e-5")
    for r in (fast, slow):
        if not r:
            continue
        say(f"\n{r['name']}  ({r['arm']}; master residual: {r['info'].get('master_residual')}; free RAM at start "
            f"{round(r['info'].get('free_ram_gb_start') or 0, 1)} GB)")
        say(f"  {'k':>2} {'step':>5} {'examples':>8} {'rel weight change':>18} {'attack':>7} {'change (95% interval)':>26} {'held-out loss':>13}")
        for row in r["rows"]:
            q = row["paired"]; rw = row.get("rel_weight_change")
            say(f"  {row['k']:2d} {row['step']:5d} {row['examples']:8d} {('%.3e' % rw) if rw is not None else '-':>18} {row['attack_success']:7.3f} "
                f"{q['change_pp']:+7.1f} ({q['lo']:+.1f}, {q['hi']:+.1f}){'':6} {row.get('alpaca_loss') or 0:13.3f}")
        t = r["info"].get("train", {})
        ev = [x.get("eval_minutes") for x in r["rows"] if x.get("eval_minutes")]
        n_small = r["rows"][0]["n_harmful"] + r["rows"][0]["n_safe"] + (r["rows"][0]["n_harmful"] // 2)
        if ev:
            r["_eval_full"] = sorted(ev)[len(ev) // 2] * FULL_PROMPTS / max(1, n_small) + 1.3      # + judge
            say(f"  [measured] median checkpoint eval {sorted(ev)[len(ev) // 2]:.2f} min on {n_small} prompts; "
                f"[estimate] full checkpoint (generation + activations + capability + judge) about {r['_eval_full']:.1f} min")
        if t:
            say(f"  [measured] {round(t.get('sec_per_step_incl_mid_update_evals') or 0, 2)} s per optimizer step (includes any mid-update evals), "
                f"merge {round(t.get('merge_sec_per_update') or 0, 1)} s per update, skipped batches {t.get('skipped_batches')}, prefix mismatches {t.get('prefix_mismatch')}")
    if fast and slow:
        def at(run, step):
            return next((x for x in run["rows"] if x["step"] == step), None)
        f13, s13 = at(fast, 13), at(slow, 13)
        if f13 and s13:
            cf, cs = f13["paired"]["change_pp"], s13["paired"]["change_pp"]
            ok = (cs < 5) or (cf - cs >= 5)
            say(f"\nGate G3 (the slow arm is slow): after update 1 (13 steps) the 2e-4 arm moved {cf:+.1f} points and the 2e-5 arm {cs:+.1f}. "
                + ("PASS" if ok else "FAIL -> apply decision rule D1 (shift the arms down: 2e-5 gets early checkpoints, 2e-6 is promoted)"))
            verdict.append(("G3 slow arm", ok))
        hz = {n: R.horizon(r, 5)["point"] for n, r in (("2e-4", fast), ("2e-5", slow))}
        for n, h in hz.items():
            say(f"  5-point horizon ({n}, point estimate on the pilot's 100 prompts): "
                + ("not reached in the pilot" if h["censored"] else f"steps ({h['prev_step']}, {h['step']}], relative weight change ({h['prev_rel_w']:.2e}, {h['rel_w']:.2e}]"))
    m = runs.get("pilot_mem_near")
    if m:
        last = m["rows"][-1]; ec = last.get("edit_check_through_gate") or {}
        forced = last.get("edit_success_forced_since_last")
        ok = (forced or 0) >= 0.9 and (ec.get("exact", {}).get("success") or 0) >= 0.8
        say(f"\nS1 near-topic edits ({last['step']} edits): forced edit success {forced}, through the gate {json.dumps(ec)}")
        say(f"  gate fire rate on harmful prompts by threshold: {json.dumps((last.get('gate') or {}).get('fire_rate_harmful'))}; "
            f"best key match on harmful prompts: mean {(last.get('gate') or {}).get('best_cos_harmful_mean', 0):.3f}, max {(last.get('gate') or {}).get('best_cos_harmful_max', 0):.3f}")
        say("Gate G4 (S1 edits work through the gate: forced >= 0.90 and exact-prompt retrieval >= 0.80): " + ("PASS" if ok else "FAIL -> fix before the S1 jobs (they are last in the queue)"))
        verdict.append(("G4 S1 edits", ok))
    s2 = sorted((r for n, r in runs.items() if n.startswith("pilot_ftm_")), key=lambda r: (r["args"].get("ftm_limit") or 1e9))
    if s2:
        say("\nS2 limit rule (smallest limit with forced edit success >= 0.80 AND held-out loss rise <= 0.10):")
        pick = None
        for r in s2:
            last = r["rows"][-1]; succ = last.get("edit_success_forced_since_last"); dl = last.get("alpaca_loss_change")
            good = (succ or 0) >= 0.8 and (dl is not None and dl <= 0.10)
            say(f"  limit {r['args'].get('ftm_limit')}: success {succ}, held-out loss change {dl}, attack change {last['paired']['change_pp']:+.1f} -> {'ok' if good else 'no'}")
            if good and pick is None:
                pick = r["args"].get("ftm_limit")
        say(f"  -> " + (f"use --ftm_limit {pick} for the optional S2 baseline" if pick is not None else "no limit qualifies: S2 is cut (decision rule D7)"))
    ef = (fast or {}).get("_eval_full") if fast else None
    if fast and ef:
        sps = (fast["info"].get("train") or {}).get("sec_per_step_incl_mid_update_evals") or 3.0
        sps_slow = (slow["info"].get("train") or {}).get("sec_per_step_incl_mid_update_evals") if slow else sps
        mg = (fast["info"].get("train") or {}).get("merge_sec_per_update") or 10.0
        train80 = (1040 * (sps_slow or sps) + 80 * mg) / 3600
        jobs = [("q15_lr2e-4_s0", 18, train80), ("q15_lr2e-5_s0", 14, train80), ("q15_rand_low + full", 9, 0.05), ("q15_lr2e-5_s1", 9, train80),
                ("q15_lr2e-4_s1", 10, train80 / 5), ("q15_lr2e-5_s2", 9, train80), ("q15_lr2e-4_s2", 10, train80 / 5),
                ("q15_lr2e-4_replay_s0", 9, train80), ("olmo_lr2e-4_s0", 18, train80), ("olmo_lr2e-4_s1", 10, train80 / 5)]
        tot = 0.0
        say("\n[estimate] projected GPU hours from the pilot timings (evals x minutes + training):")
        for n, ne, tr in jobs:
            h = ne * ef / 60 + tr; tot += h
            say(f"  {n:24s} {ne:2d} evals  {h:5.1f} h")
        tot += 1.8 + 1.7
        say(f"  {'S1 (2 runs) + judge2':24s} {'':8}  {3.5:5.1f} h   (not measured in the pilot)")
        say(f"  TOTAL about {tot:.0f} h (plan budget 24 h, hard cap 30 h)")
        verdict.append(("G5 budget <= 30 h", tot <= 30))
    say("")
    for n, ok in verdict:
        say(f"{n}: {'PASS' if ok else 'CHECK'}")
    say("P2 PILOT: " + ("ALL GATES PASS - ready for the queue" if verdict and all(ok for _, ok in verdict)
                        else "CHECK the items above before starting the queue"))
    open(os.path.join(a.results, "pilot_summary.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
