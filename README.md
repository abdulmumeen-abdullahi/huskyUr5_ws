# Uncertainty-Triggered, Latency-Aware Digital Twin Synchronisation for a Husky A200–UR5 Mobile Manipulator

[![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/jazzy/)
[![Gazebo](https://img.shields.io/badge/Simulation-Gazebo_Harmonic-F58025?logo=gazebo&logoColor=white)](https://gazebosim.org/docs/harmonic/)
[![MoveIt 2](https://img.shields.io/badge/Motion_Planning-MoveIt_2-009688)](https://moveit.ros.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Adapted UKF](https://img.shields.io/badge/Estimator-ukf__dt__sync-6E40C9)](ukf_dt_sync/README.md)
[![License](https://img.shields.io/badge/License-All_Rights_Reserved-red)](LICENSE)

> ⚠️
> **Under review for publication:** This repository accompanies a research manuscript currently under peer review and is shared publicly solely for high-level inspection. Full architectural diagrams, algorithmic formulations, tuning parameters, build/launch instructions, ablation configurations, and benchmark results are **withheld until publication**. All rights reserved — see [`LICENSE`](LICENSE).

A ROS 2 Jazzy simulation, state-estimation, and supervisory control workspace for a **Clearpath Husky A200** mobile base equipped with a **Universal Robots UR5** 6-DOF manipulator operating inside an indoor Gazebo Harmonic warehouse.

<img width="1920" height="1080" alt="Husky A200-UR5 Mobile Manipulator in Gazebo Warehouse" src="https://github.com/user-attachments/assets/96a07cd5-7236-48af-ae64-0fd3b18728ca" />

*Husky A200–UR5 mobile manipulator operating inside the simulated Clearpath warehouse environment.*

---

## Overview

Under degraded or intermittent communication links (constant delay, Gaussian jitter, or periodic burst dropouts), naive digital twins silently diverge from the physical robot. This workspace implements an end-to-end simulation testbed investigating **when** a mobile manipulator should synchronise with its digital twin—and **when** it should halt—by coupling mobile-base localisation uncertainty, arm joint-space prediction uncertainty, Normalised Innovation Squared (NIS) filter consistency, and 3D obstacle clearance.

At runtime, the supervisor evaluates end-effector signed clearance, the propagated $3\sigma$ uncertainty radius, and 3-DOF NIS consistency to emit one of three discrete operating modes: `CONTINUE`, `SYNC_REQUEST`, or `HALT`.

---

## Workspace Packages

All packages required for the mobile manipulator testbed live inside this workspace (including the adapted manipulator estimator under `ukf_dt_sync/`):

- **`ukf_dt_sync`** — Adapted, hardware-agnostic $N$-DOF Unscented Kalman Filter (UKF) for latency-compensated UR5 joint estimation (see [`ukf_dt_sync/README.md`](ukf_dt_sync/README.md)).
- **`husky_ur5_estimation`** — Latency-compensated Extended Kalman Filter (EKF) for Husky base localisation, fault/latency injection, mission execution, and logging.
- **`husky_ur5_uncertainty`** — World-frame end-effector uncertainty propagation, warehouse obstacle clearance checks, rule-based supervisory controller, and RViz digital-twin ghost visualisation.
- **`husky_ur5_description`**, **`husky_ur5_gazebo`**, **`husky_ur5_moveit_config`**, **`ur5_moveit_config`** — Robot models, indoor warehouse simulation environment, and MoveIt 2 configurations.

---

## Environment

- **OS:** Ubuntu 24.04 LTS
- **ROS 2:** Jazzy Jalisco (`ros-jazzy-desktop`, `rviz2`, MoveIt 2)
- **Simulator:** Gazebo Harmonic (`ros_gz`)
- **Python:** 3.12

---

## Evaluation Scope

The end-to-end simulation pipeline spawns the Husky A200–UR5 inside the warehouse, runs the base EKF and arm UKF alongside uncertainty propagation, sync gating, supervision, and logging, and optionally renders side-by-side ground-truth and digital-twin ghost states in RViz.

The benchmark evaluates **3 latency profiles** (constant delay, jitter, and burst dropouts) × **4 synchronisation policies** (no-sync, periodic sync, send-on-delta, and uncertainty-aware) × **3 random seeds** (`36` closed-loop trials), plus **2 component ablations**. Detailed setup commands, exact threshold values, configuration files, and quantitative outputs will be released after publication.

---

## Licence

Copyright © 2026 Abdullahi Olalekan Abdulmumeen. **All Rights Reserved.** No reuse, modification, or redistribution is permitted without prior written permission; see [`LICENSE`](LICENSE) for full terms.
