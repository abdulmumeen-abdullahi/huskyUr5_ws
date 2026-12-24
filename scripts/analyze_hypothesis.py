"""Post-hoc summary, paired hypothesis test, and safety sweep for supervisor trials.

Reads aggregated evaluation results from `eval_all_runs.csv` and per-run 50 Hz
`supervisor.csv` logs under `ROOT`
(`~/Projects/huskyUr5_ws/src/experiment_results/supervisor_eval`), printing
three plain-text comparison tables across `PROFILES` (`constant`, `jitter`,
`burst`) and `POLICIES` (`no_sync`, `periodic_sync`, `send_on_delta`,
`uncertainty_aware`).

Analyses:
    1. Main Summary Table:
       Mean +/- SD (`np.std`, population SD / `ddof=0`) across available seeds
       for each `(profile, policy)` combination over `sync_count`, `rmse_ee_m`,
       `min_true_clearance_m`, `halt_time_s`, and `task_completion_time_s`.
    2. Paired Seed-by-Seed Comparison:
       Evaluates `uncertainty_aware` (UA) minus each baseline (`no_sync`,
       `periodic_sync`, `send_on_delta`) per profile across seeds `'1'`, `'2'`,
       and `'3'`. Reports win count (`dRMSE < 0`), mean `dRMSE` (negative = UA
       lower), percentage change relative to the baseline mean `rmse_ee_m`
       across all rows of that `(profile, baseline)`, and mean `dSyncs`.
    3. Offline Safety-Envelope Sensitivity Sweep:
       Auto-detects clearance columns in `<ROOT>/*/supervisor.csv` (checking
       `true_clearance_m`/`d_true`/`min_true_clearance_m` and
       `est_clearance_m`/`d_est`/`est_clear_m`; `r_3sigma_m`/`ee_r3s`/`r3s_m`/
       `uncertainty_r3s` is also resolved but not subtracted). Totals
       `unrecognized/true` violation steps across runs for raw clearance
       thresholds `THRESHOLDS = [0.05, 0.12, 0.15, 0.18, 0.22]` m
       (`true < d_safe` vs. `true < d_safe and est >= d_safe`).

Inputs:
    `<ROOT>/eval_all_runs.csv`: requires columns `profile`, `policy`, `seed`,
        `run`, `sync_count`, `rmse_ee_m`, `min_true_clearance_m`, `halt_time_s`,
        and `task_completion_time_s`.
"""

import csv
import glob
import json
import os
import numpy as np

ROOT = os.path.expanduser('~/Projects/huskyUr5_ws/src/experiment_results/supervisor_eval')
ALL_CSV = os.path.join(ROOT, 'eval_all_runs.csv')

rows = list(csv.DictReader(open(ALL_CSV)))
print(f"Loaded {len(rows)} trials from {ALL_CSV}\n")

PROFILES = ['constant', 'jitter', 'burst']
POLICIES = ['no_sync', 'periodic_sync', 'send_on_delta', 'uncertainty_aware']

# 1. Main Summary Table (Mean +/- SD across seeds)
print("=" * 108)
print(f"{'Profile':10s} | {'Policy':18s} | {'Syncs':>11s} | {'EE RMSE (m)':>15s} | {'MinClr (m)':>13s} | {'Halt (s)':>11s} | {'Time (s)':>13s}")
print("=" * 108)
for prof in PROFILES:
    for pol in POLICIES:
        sub = [r for r in rows if r['profile'] == prof and r['policy'] == pol]
        if not sub:
            continue
        syncs = np.array([float(r['sync_count']) for r in sub])
        rmse = np.array([float(r['rmse_ee_m']) for r in sub])
        mclr = np.array([float(r['min_true_clearance_m']) for r in sub])
        halt = np.array([float(r['halt_time_s']) for r in sub])
        time_s = np.array([float(r['task_completion_time_s']) for r in sub])
        print(
            f"{prof:10s} | {pol:18s} | "
            f"{syncs.mean():5.1f}+/-{syncs.std():4.1f} | "
            f"{rmse.mean():.4f}+/-{rmse.std():.4f} | "
            f"{mclr.mean():.4f}+/-{mclr.std():.3f} | "
            f"{halt.mean():5.2f}+/-{halt.std():4.2f} | "
            f"{time_s.mean():6.2f}+/-{time_s.std():4.2f}"
        )
    print("-" * 108)

# 2. Paired Seed-by-Seed Hypothesis Test (uncertainty_aware vs baselines)
print("\nPAIRED SEED-BY-SEED COMPARISON (Delta RMSE = UA - Baseline; negative = UA better)")
print("-" * 92)
for prof in PROFILES:
    for base_pol in ['no_sync', 'periodic_sync', 'send_on_delta']:
        deltas = []
        sync_diffs = []
        wins = 0
        for seed in ['1', '2', '3']:
            ua = [r for r in rows if r['profile'] == prof and r['policy'] == 'uncertainty_aware' and r['seed'] == seed]
            bs = [r for r in rows if r['profile'] == prof and r['policy'] == base_pol and r['seed'] == seed]
            if ua and bs:
                d = float(ua[0]['rmse_ee_m']) - float(bs[0]['rmse_ee_m'])
                sd = float(ua[0]['sync_count']) - float(bs[0]['sync_count'])
                deltas.append(d)
                sync_diffs.append(sd)
                if d < 0:
                    wins += 1
        if deltas:
            arr = np.array(deltas)
            s_arr = np.array(sync_diffs)
            pct = 100.0 * arr.mean() / np.mean([float(r['rmse_ee_m']) for r in rows if r['profile'] == prof and r['policy'] == base_pol])
            print(
                f"{prof:10s} | UA vs {base_pol:14s} | Wins: {wins}/{len(deltas)} | "
                f"Mean dRMSE: {arr.mean():+.4f}m ({pct:+6.1f}%) | Mean dSyncs: {s_arr.mean():+5.1f}"
            )

# 3. Offline Safety-Envelope Sensitivity Sweep from 50 Hz supervisor.csv logs
sup_files = sorted(glob.glob(os.path.join(ROOT, '*', 'supervisor.csv')))
if sup_files:
    sample_cols = list(csv.DictReader(open(sup_files[0])).fieldnames)
    print(f"\nDetected supervisor.csv columns: {sample_cols}")
    true_col = next((c for c in ['true_clearance_m', 'd_true', 'min_true_clearance_m'] if c in sample_cols), None)
    est_col = next((c for c in ['est_clearance_m', 'd_est', 'est_clear_m'] if c in sample_cols), None)
    r3_col = next((c for c in ['r_3sigma_m', 'ee_r3s', 'r3s_m', 'uncertainty_r3s'] if c in sample_cols), None)

    if true_col and est_col:
        THRESHOLDS = [0.05, 0.12, 0.15, 0.18, 0.22]
        print("\nOFFLINE SAFETY-ENVELOPE VIOLATION SWEEP (Total Unrecognized Violation Steps across 3 seeds)")
        print("=" * 96)
        hdr = f"{'Profile':10s} | {'Policy':18s} | " + " | ".join([f"d_safe={t:.2f}m" for t in THRESHOLDS])
        print(hdr)
        print("=" * 96)
        for prof in PROFILES:
            for pol in POLICIES:
                unrec_counts = {t: 0 for t in THRESHOLDS}
                true_counts = {t: 0 for t in THRESHOLDS}
                for r in rows:
                    if r['profile'] != prof or r['policy'] != pol:
                        continue
                    csv_p = os.path.join(ROOT, r['run'], 'supervisor.csv')
                    if not os.path.exists(csv_p):
                        continue
                    with open(csv_p) as f:
                        for row in csv.DictReader(f):
                            dt = float(row[true_col])
                            de = float(row[est_col])
                            for t in THRESHOLDS:
                                if dt < t:
                                    true_counts[t] += 1
                                    if de >= t:
                                        unrec_counts[t] += 1
                vals = " | ".join([f"{unrec_counts[t]:4d}/{true_counts[t]:4d} " for t in THRESHOLDS])
                print(f"{prof:10s} | {pol:18s} | {vals}")
            print("-" * 96)
