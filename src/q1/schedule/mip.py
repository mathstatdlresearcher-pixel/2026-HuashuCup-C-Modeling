# -*- coding: utf-8 -*-
"""MIP global-optimal scheduler vs greedy (Q1, hours 2376-2399).

Formulation (assignment-based):
  x_{i,k} in {0,1}  -- task i takes feasible option k (region + integer start hour)
  sum_k x_{i,k} = 1
  GPU / IT capacity per region-hour (fractional overlap, seeded background)
  Objective: min weighted (SLA late, wait, migration, latency, congestion proxy)
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, lil_matrix

from config import CLOSURE_END, REGIONS, SCHED_W_LAT, SCHED_W_MIG, SCHED_W_SLA, SCHED_W_WAIT, SETTLEMENT_HOUR, TEST_END, TEST_START
from schedule.greedy import (
    ResourceState,
    ScheduleItem,
    _latest_start,
    _seed_prior_tasks,
    build_limits,
    build_nonai_baseline,
)


@dataclass
class Assignment:
    task_idx: int
    task_id: int
    region: str
    start: float
    duration_min: int
    demand: int
    gpu_power: float
    gpu_load: Dict[int, float]  # hour -> GPU-hour contribution
    ai_load: Dict[int, float]  # hour -> AI IT MW contribution
    cost: float
    latency_ms: int
    migrated: int
    wait_h: float
    late: int


def _overlap_load(start_h: float, duration_min: int, demand: int, gpu_power: float):
    end_h = start_h + duration_min / 60.0
    gpu_load: Dict[int, float] = {}
    ai_load: Dict[int, float] = {}
    h0 = max(0, int(np.floor(start_h)))
    h1 = min(SETTLEMENT_HOUR, int(np.floor(end_h - 1e-9)))
    for h in range(h0, h1 + 1):
        seg_lo = max(start_h, float(h))
        seg_hi = min(end_h, float(h + 1))
        frac = seg_hi - seg_lo
        if frac > 1e-9:
            gpu_load[h] = demand * frac
            ai_load[h] = demand * frac * gpu_power
    return gpu_load, ai_load


def _option_cost(
    wait_h: float,
    migrated: int,
    latency_ms: int,
    late: int,
    peak_util: float = 0.0,
) -> float:
    return (
        SCHED_W_SLA * late
        + SCHED_W_WAIT * wait_h
        + SCHED_W_MIG * migrated
        + SCHED_W_LAT * latency_ms
    )


def _build_assignments(
    tasks: pd.DataFrame,
    lat: pd.DataFrame,
    limits: Dict,
    seed_state: ResourceState,
    power_map: Dict[str, float],
    start_stride: int = 1,
) -> Tuple[List[Assignment], List[List[int]]]:
    """Enumerate feasible (region, start) options per task."""
    assignments: List[Assignment] = []
    task_opts: List[List[int]] = []

    for ti, row in tasks.reset_index(drop=True).iterrows():
        opts: List[int] = []
        src = str(row["SourceRegion"])
        task_type = str(row["TaskType"])
        demand = int(row["GPU_Demand"])
        dur = int(row["EstimatedDuration_min"])
        arrive = float(row["ArrivalHour"])
        latest_finish = min(int(row["LatestFinishHour"]), SETTLEMENT_HOUR)
        latest_start = _latest_start(latest_finish, dur)
        gpu_power = power_map.get(task_type, 0.1)
        max_lat = int(row["MaxLatency_ms"])

        if task_type == "RealTimeInference":
            starts = [arrive]
        else:
            lo = int(np.ceil(arrive - 1e-9))
            hi = int(np.floor(latest_start))
            starts = list(range(lo, hi + 1, max(1, start_stride)))

        cands = [r for r in REGIONS if int(lat.loc[src, r]) <= max_lat]
        for region in cands:
            cap = limits[region].gpu
            lim = limits[region]
            for st in starts:
                st_f = float(st)
                end_h = st_f + dur / 60.0
                if end_h > SETTLEMENT_HOUR + 1e-9:
                    continue
                late = int(end_h > latest_finish + 1e-9)
                gpu_load, ai_load = _overlap_load(st_f, dur, demand, gpu_power)

                # Prune: violates capacity with seed background only
                ok = True
                peak_util = 0.0
                for h, load in gpu_load.items():
                    used = seed_state.gpu_used[region][h] + load
                    if used > cap + 1e-6:
                        ok = False
                        break
                    peak_util = max(peak_util, used / max(cap, 1))
                    nonai = seed_state._nonai(region, h)
                    ai_it = seed_state.ai_it_used[region][h] + ai_load.get(h, 0.0)
                    total_it = nonai + ai_it
                    if total_it > lim.max_it_mw + 1e-6:
                        ok = False
                        break
                if not ok:
                    continue

                wait_h = max(0.0, st_f - arrive)
                migrated = int(region != src)
                latency_ms = int(lat.loc[src, region])
                cost = _option_cost(wait_h, migrated, latency_ms, late)
                idx = len(assignments)
                assignments.append(
                    Assignment(
                        task_idx=ti,
                        task_id=int(row["TaskID"]),
                        region=region,
                        start=st_f,
                        duration_min=dur,
                        demand=demand,
                        gpu_power=gpu_power,
                        gpu_load=gpu_load,
                        ai_load=ai_load,
                        cost=cost,
                        latency_ms=latency_ms,
                        migrated=migrated,
                        wait_h=wait_h,
                        late=late,
                    )
                )
                opts.append(idx)
        task_opts.append(opts)

    return assignments, task_opts


def _solve_mip(
    assignments: List[Assignment],
    task_opts: List[List[int]],
    limits: Dict,
    seed_state: ResourceState,
    time_limit_sec: float = 300.0,
    verbose: bool = True,
) -> Tuple[Optional[np.ndarray], Dict]:
    n = len(assignments)
    n_tasks = len(task_opts)
    if n == 0:
        return None, {"status": "no_assignments"}

    t0 = time.time()
    c = np.array([a.cost for a in assignments], dtype=np.float64)

    # Equality: one option per task
    A_eq = lil_matrix((n_tasks, n), dtype=np.float64)
    for ti, opts in enumerate(task_opts):
        for j in opts:
            A_eq[ti, j] = 1.0
    b_eq = np.ones(n_tasks, dtype=np.float64)

    # Inequality: GPU & IT per (region, hour)
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    b_ub: List[float] = []
    row = 0

    cap_map = {r: limits[r].gpu for r in REGIONS}
    it_map = {r: limits[r].max_it_mw for r in REGIONS}

    constraint_keys: Dict[Tuple[str, int, str], List[Tuple[int, float]]] = {}
    for j, a in enumerate(assignments):
        for h, load in a.gpu_load.items():
            key = (a.region, h, "gpu")
            constraint_keys.setdefault(key, []).append((j, load))
        for h, load in a.ai_load.items():
            key = (a.region, h, "it")
            constraint_keys.setdefault(key, []).append((j, load))

    for (region, h, kind), pairs in constraint_keys.items():
        if kind == "gpu":
            rhs = cap_map[region] - float(seed_state.gpu_used[region][h])
        else:
            nonai = seed_state._nonai(region, h)
            rhs = it_map[region] - float(seed_state.ai_it_used[region][h]) - nonai
        if rhs < 0:
            rhs = 0.0
        for j, coef in pairs:
            rows.append(row)
            cols.append(j)
            vals.append(coef)
        b_ub.append(rhs)
        row += 1

    if row == 0:
        A_ub = csr_matrix((0, n))
        b_ub_arr = np.array([], dtype=np.float64)
    else:
        A_ub = csr_matrix((vals, (rows, cols)), shape=(row, n))
        b_ub_arr = np.array(b_ub, dtype=np.float64)

    integrality = np.ones(n, dtype=np.int8)
    bounds = Bounds(lb=np.zeros(n), ub=np.ones(n))

    constraints = [
        LinearConstraint(A_eq.tocsr(), b_eq, b_eq),
    ]
    if row > 0:
        constraints.append(LinearConstraint(A_ub, -np.inf * np.ones(row), b_ub_arr))

    if verbose:
        print(f"  MIP size: {n} binaries, {n_tasks} task-eq, {row} capacity rows")

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={
            "time_limit": time_limit_sec,
            "disp": verbose,
        },
    )

    elapsed = time.time() - t0
    info = {
        "status": int(res.status),
        "success": bool(res.success),
        "objective": float(res.fun) if res.fun is not None else None,
        "elapsed_sec": elapsed,
        "n_vars": n,
        "n_eq": n_tasks,
        "n_ub": row,
        "message": str(res.message) if hasattr(res, "message") else "",
    }
    if not res.success and res.x is None:
        return None, info
    x = res.x
    if x is None:
        return None, info
    # Round to binary
    x_bin = (x > 0.5).astype(np.float64)
    info["objective_rounded"] = float(c @ x_bin)
    return x_bin, info


def _assignments_to_schedule(
    assignments: List[Assignment],
    x: np.ndarray,
    tasks: pd.DataFrame,
) -> Tuple[pd.DataFrame, ResourceState, List[int]]:
    chosen = [assignments[j] for j in range(len(assignments)) if x[j] > 0.5]
    failed_tasks = set(range(len(tasks)))
    schedule: List[ScheduleItem] = []
    task_rows = tasks.reset_index(drop=True)

    for a in chosen:
        failed_tasks.discard(a.task_idx)
        row = task_rows.iloc[a.task_idx]
        end_h = a.start + a.duration_min / 60.0
        schedule.append(
            ScheduleItem(
                TaskID=a.task_id,
                TaskType=str(row["TaskType"]),
                SourceRegion=str(row["SourceRegion"]),
                ExecRegion=a.region,
                ArrivalHour=int(row["ArrivalHour"]),
                StartHour=round(a.start, 4),
                EndHour=round(end_h, 4),
                Duration_min=a.duration_min,
                GPU_Demand=a.demand,
                Latency_ms=a.latency_ms,
                Migrated=a.migrated,
                Wait_h=round(a.wait_h, 4),
                OnTime=int(a.late == 0),
            )
        )

    failed = [int(task_rows.iloc[ti]["TaskID"]) for ti in sorted(failed_tasks)]
    sched_df = pd.DataFrame([s.__dict__ for s in schedule])
    return sched_df, failed


def compute_objective(sched_df: pd.DataFrame) -> Dict[str, float]:
    if sched_df.empty:
        return {
            "total": 1e12,
            "sla_penalty": 0,
            "wait_penalty": 0,
            "migration_penalty": 0,
            "latency_penalty": 0,
            "sla_violations": 0,
            "mean_wait": 0,
            "migration_rate": 0,
            "mean_latency": 0,
            "n_migrated": 0,
        }
    sla_v = int((sched_df["OnTime"] == 0).sum())
    wait_sum = float(sched_df["Wait_h"].sum())
    mig_sum = int(sched_df["Migrated"].sum())
    lat_sum = float(sched_df["Latency_ms"].sum())
    sla_p = SCHED_W_SLA * sla_v
    wait_p = SCHED_W_WAIT * wait_sum
    mig_p = SCHED_W_MIG * mig_sum
    lat_p = SCHED_W_LAT * lat_sum
    return {
        "total": float(sla_p + wait_p + mig_p + lat_p),
        "sla_penalty": sla_p,
        "wait_penalty": wait_p,
        "migration_penalty": mig_p,
        "latency_penalty": lat_p,
        "sla_violations": sla_v,
        "mean_wait": float(sched_df["Wait_h"].mean()),
        "migration_rate": float(sched_df["Migrated"].mean()),
        "mean_latency": float(sched_df["Latency_ms"].mean()),
        "n_migrated": mig_sum,
    }


def build_util_from_schedule(
    sched_df: pd.DataFrame,
    seed_state: ResourceState,
    limits: Dict,
    nonai: pd.DataFrame,
    hour_start: int = TEST_START,
) -> pd.DataFrame:
    state = ResourceState(
        n_hours=SETTLEMENT_HOUR + 1,
        limits=limits,
        nonai_it=nonai,
    )
    # copy seed
    for r in REGIONS:
        state.gpu_used[r] = seed_state.gpu_used[r].copy()
        state.ai_it_used[r] = seed_state.ai_it_used[r].copy()

    power_stub = {"RealTimeInference": 0.08, "BatchInference": 0.10, "AITraining": 0.16}
    for _, row in sched_df.iterrows():
        tt = str(row["TaskType"])
        pwr = power_stub.get(tt, 0.1)
        state.place(str(row["ExecRegion"]), float(row["StartHour"]), int(row["Duration_min"]), int(row["GPU_Demand"]), pwr)

    hours = list(range(hour_start, CLOSURE_END + 1))
    rows = []
    for r in REGIONS:
        cap = limits[r].gpu
        lim = limits[r]
        for h in hours:
            u = float(state.gpu_used[r][h])
            ai_it = float(state.ai_it_used[r][h])
            nonai_h = float(nonai.loc[h, r]) if h in nonai.index else 0.0
            total_it = nonai_h + ai_it
            rows.append(
                {
                    "Hour": h,
                    "Region": r,
                    "Used_GPUh": round(u, 4),
                    "Available_GPU": cap,
                    "Utilization": u / cap if cap else 0.0,
                    "AI_IT_MW": round(ai_it, 4),
                    "Total_IT_MW": round(total_it, 4),
                    "Facility_MW": round(total_it * lim.pue, 4),
                }
            )
    return pd.DataFrame(rows)


def schedule_q1_mip(
    workload: pd.DataFrame,
    gpu_df: pd.DataFrame,
    latency_df: pd.DataFrame,
    power_map: Optional[Dict[str, float]] = None,
    region_time: Optional[pd.DataFrame] = None,
    hour_start: int = TEST_START,
    hour_end: int = TEST_END,
    time_limit_sec: float = 300.0,
    start_stride: int = 1,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    if power_map is None:
        power_map = {
            "RealTimeInference": 0.08,
            "BatchInference": 0.10,
            "AITraining": 0.16,
        }

    limits = build_limits(gpu_df)
    lat = latency_df.pivot(index="FromRegion", columns="ToRegion", values="NetworkLatency_ms")
    nonai = build_nonai_baseline(region_time)

    seed_state = ResourceState(n_hours=SETTLEMENT_HOUR + 1, limits=limits, nonai_it=nonai)
    _seed_prior_tasks(seed_state, workload, lat, power_map, before_hour=hour_start)

    tasks = workload[(workload["ArrivalHour"] >= hour_start) & (workload["ArrivalHour"] <= hour_end)].copy()
    tasks["Duration_min"] = tasks["EstimatedDuration_min"].astype(int)

    assignments, task_opts = _build_assignments(tasks, lat, limits, seed_state, power_map, start_stride)
    empty_tasks = sum(1 for o in task_opts if not o)
    if empty_tasks:
        if verbose:
            print(f"  Warning: {empty_tasks} tasks have zero feasible options after pruning")

    x, mip_info = _solve_mip(assignments, task_opts, limits, seed_state, time_limit_sec, verbose)
    if x is None:
        meta = {"method": "MIP", "success": False, **mip_info, "n_tasks": len(tasks)}
        return pd.DataFrame(), pd.DataFrame(), meta

    sched_df, failed = _assignments_to_schedule(assignments, x, tasks)
    util_df = build_util_from_schedule(sched_df, seed_state, limits, nonai, hour_start)
    obj = compute_objective(sched_df)

    meta = {
        "method": "MIP",
        "success": mip_info.get("success", False),
        "n_tasks": int(len(tasks)),
        "n_scheduled": int(len(sched_df)),
        "n_failed": int(len(failed)),
        "failed_ids": failed[:50],
        "migration_rate": obj["migration_rate"],
        "mean_latency_ms": obj["mean_latency"],
        "mean_wait_h": obj["mean_wait"],
        "sla_violations": obj["sla_violations"],
        "objective": obj["total"],
        "mip_solver_objective": mip_info.get("objective"),
        "tail_tasks_past_2399": int((sched_df["EndHour"] > TEST_END + 1).sum()) if len(sched_df) else 0,
        "max_utilization": float(util_df["Utilization"].max()) if len(util_df) else 0.0,
    }
    meta.update(mip_info)
    meta["objective"] = obj["total"]  # keep unified KPI objective
    return sched_df, util_df, meta
