"""Run the matched-budget supervisor evaluation grid and aggregate results.

Generates per-`(profile, seed)` YAML configs from `base_estimation.yaml`,
executes `husky_ur5_estimation/base_experiment.launch.py` across delay
profiles, synchronization policies, and seeds (skipping completed runs), trims
baseline UKF CSVs after each trial, and writes per-run and aggregated CSVs
under `<SRC_DIR>/experiment_results/supervisor_eval`.

Experiment Grid:
    - `PROFILES`:
        - `constant`: `delay_mean=0.3`, `delay_std=0.0`
        - `jitter`: `delay_mean=0.3`, `delay_std=0.15`
        - `burst`: `delay_mean=0.1`, `delay_std=0.0`,
          `burst_period=20.0`, `burst_duration=5.0`
    - `POLICIES`: `uncertainty_aware` (run first), `periodic_sync`,
      `send_on_delta`, `no_sync`.
    - `SEEDS`: `[1, 2, 3]`.
    - Shared overrides written to `/tmp/grid_<profile>_s<seed>.yaml`:
      `degraded_zone=[6.5, 13.0, -24.0, 4.0]`, `zone_sigma_gain=4.0`,
      `out_dir=OUT_ROOT`, `run_name=''`, and `duration_s=345.0`.

Helpers & Execution:
    - `get_matched_budgets(prof_name, seed)`: Matches baseline bandwidth to
      the latest `uncertainty_aware` run's `supervisor_summary.json` and
      `timeseries.csv` (`est_x`, `est_y`): sets
      `periodic_s = round(task_completion_time_s / n_sync, 2)` and
      `sod_delta = round(max(path_len / n_sync, 0.15), 2)` with
      `n_sync = max(sync_count, 1)` (fallback: `5.5` s, `1.25` m).
    - Skips any `(policy, profile, seed)` whose glob already contains
      `supervisor_summary.json`; runs missing trials via `ros2 launch` with
      `check=False`.
    - `trim_ukf_baselines()`: Truncates `mm_results/UKF_pred_results.csv` and
      `mm_results/UKF_nis_results.csv` to their first 232 lines after each
      launch to drop newly appended rows.

Outputs (under `OUT_ROOT`, written when at least one run is found):
    - `eval_all_runs.csv`: Per-run table parsed from each
      `supervisor_summary.json` and sibling `meta.json` (14 columns: `run`,
      `policy`, `profile`, `seed`, `periodic_sync_s`, `sod_delta_m`,
      `sync_count`, `rmse_ee_m`, `min_true_clearance_m`,
      `true_violation_steps`, `unrecognized_violation_steps`,
      `unrecognized_violation_rate`, `halt_time_s`, `task_completion_time_s`).
    - `eval_summary_by_policy_profile.csv`: Per-`(profile, policy)`
      `n_seeds`, mean, and population SD (`np.std`, rounded to 4 decimals)
      for `sync_count`, `rmse_ee_m`, `min_true_clearance_m`,
      `true_violation_steps`, `unrecognized_violation_steps`, `halt_time_s`,
      and `task_completion_time_s` (ordered `no_sync`, `periodic_sync`,
      `send_on_delta`, `uncertainty_aware`).
"""

import csv
import glob
import json
import math
import os
import subprocess
import numpy as np
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(SCRIPT_DIR)  # points to .../src
OUT_ROOT = os.path.join(SRC_DIR, 'experiment_results', 'supervisor_eval')
BASE_CFG = os.path.join(SRC_DIR, 'husky_ur5_estimation', 'config', 'base_estimation.yaml')

UKF_CSVS = [
    os.path.join(SRC_DIR, 'experiment_results', 'mm_results', 'UKF_pred_results.csv'),
    os.path.join(SRC_DIR, 'experiment_results', 'mm_results', 'UKF_nis_results.csv'),
]
os.makedirs(OUT_ROOT, exist_ok=True)

PROFILES = [
    ('constant', {'profile': 'constant', 'delay_mean': 0.3, 'delay_std': 0.0}),
    ('jitter',   {'profile': 'jitter',   'delay_mean': 0.3, 'delay_std': 0.15}),
    ('burst',    {'profile': 'burst',    'delay_mean': 0.1, 'delay_std': 0.0, 'burst_period': 20.0, 'burst_duration': 5.0}),
]
# Run uncertainty_aware first so periodic_sync and send_on_delta match its exact bandwidth per (profile, seed)
POLICIES = ['uncertainty_aware', 'periodic_sync', 'send_on_delta', 'no_sync']
SEEDS = [1, 2, 3]  # Extend to [1, 2, 3, 4, 5] later if required; completed runs are automatically skipped

def trim_ukf_baselines():
    for uf in UKF_CSVS:
        with open(uf) as f_in:
            lines = f_in.readlines()[:232]
        with open(uf, 'w') as f_out:
            f_out.writelines(lines)

def get_matched_budgets(prof_name, seed):
    matches = sorted(glob.glob(os.path.join(OUT_ROOT, f'uncertainty_aware_{prof_name}_*_s{seed}_*', 'supervisor_summary.json')))
    if not matches:
        return 5.5, 1.25
    ua_dir = os.path.dirname(matches[-1])
    ua = json.load(open(matches[-1]))
    n_sync = max(int(ua['sync_count']), 1)
    t_total = float(ua['task_completion_time_s'])
    periodic_s = round(t_total / n_sync, 2)

    ts_path = os.path.join(ua_dir, 'timeseries.csv')
    pts = []
    with open(ts_path) as f:
        for r in csv.DictReader(f):
            pts.append((float(r['est_x']), float(r['est_y'])))
    path_len = sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts)))
    sod_delta = round(max(path_len / n_sync, 0.15), 2)
    return periodic_s, sod_delta

for prof_name, prof_params in PROFILES:
    for seed in SEEDS:
        with open(BASE_CFG) as f:
            y = yaml.safe_load(f)
        y['base_sensor_sim']['ros__parameters'].update(
            **prof_params,
            degraded_zone=[6.5, 13.0, -24.0, 4.0],
            zone_sigma_gain=4.0,
            seed=seed,
        )
        y['base_logger']['ros__parameters'].update(
            out_dir=OUT_ROOT,
            run_name='',
            duration_s=345.0,
        )
        cfg_p = f'/tmp/grid_{prof_name}_s{seed}.yaml'
        with open(cfg_p, 'w') as f:
            yaml.safe_dump(y, f, sort_keys=False)

        for pol in POLICIES:
            existing = glob.glob(os.path.join(OUT_ROOT, f'{pol}_{prof_name}_*_s{seed}_*', 'supervisor_summary.json'))
            if existing:
                print(f'[SKIP] {pol} | {prof_name} | seed={seed}')
                continue

            periodic_s, sod_delta = get_matched_budgets(prof_name, seed)
            print(f'[RUN ] {pol} | {prof_name} | seed={seed} (periodic_s={periodic_s}s, sod_delta={sod_delta}m)')
            subprocess.run([
                'ros2', 'launch', 'husky_ur5_estimation', 'base_experiment.launch.py',
                'rviz:=false',
                f'config:={cfg_p}',
                f'policy:={pol}',
                f'periodic_sync_s:={periodic_s}',
                f'sod_delta_m:={sod_delta}',
            ], check=False)
            trim_ukf_baselines()

# Aggregate all completed runs into paper-ready CSVs
rows = []
for sp in sorted(glob.glob(os.path.join(OUT_ROOT, '*', 'supervisor_summary.json'))):
    run_dir = os.path.basename(os.path.dirname(sp))
    meta = json.load(open(os.path.join(os.path.dirname(sp), 'meta.json')))
    s = json.load(open(sp))
    rows.append({
        'run': run_dir,
        'policy': s['policy'],
        'profile': meta['profile'],
        'seed': meta['seed'],
        'periodic_sync_s': s['periodic_sync_s'],
        'sod_delta_m': s['sod_delta_m'],
        'sync_count': s['sync_count'],
        'rmse_ee_m': s['rmse_ee_m'],
        'min_true_clearance_m': s['min_true_clearance_m'],
        'true_violation_steps': s['true_violation_steps'],
        'unrecognized_violation_steps': s['unrecognized_violation_steps'],
        'unrecognized_violation_rate': s['unrecognized_violation_rate'],
        'halt_time_s': s['halt_time_s'],
        'task_completion_time_s': s['task_completion_time_s'],
    })

all_csv = os.path.join(OUT_ROOT, 'eval_all_runs.csv')
if rows:
    with open(all_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    agg_csv = os.path.join(OUT_ROOT, 'eval_summary_by_policy_profile.csv')
    metrics = ['sync_count', 'rmse_ee_m', 'min_true_clearance_m', 'true_violation_steps',
               'unrecognized_violation_steps', 'halt_time_s', 'task_completion_time_s']
    with open(agg_csv, 'w', newline='') as f:
        fieldnames = ['profile', 'policy', 'n_seeds'] + [f'{m}_mean' for m in metrics] + [f'{m}_std' for m in metrics]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for prof_name, _ in PROFILES:
            for pol in ['no_sync', 'periodic_sync', 'send_on_delta', 'uncertainty_aware']:
                sub = [r for r in rows if r['profile'] == prof_name and r['policy'] == pol]
                if not sub:
                    continue
                out_r = {'profile': prof_name, 'policy': pol, 'n_seeds': len(sub)}
                for m in metrics:
                    vals = np.array([float(r[m]) for r in sub])
                    out_r[f'{m}_mean'] = round(float(np.mean(vals)), 4)
                    out_r[f'{m}_std'] = round(float(np.std(vals)), 4)
                w.writerow(out_r)
    print(f'Saved {len(rows)} runs to {all_csv} and {agg_csv}')
