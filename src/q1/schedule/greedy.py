# -*- coding: utf-8 -*-
"""Basic compute scheduling model for Q1 (hours 2376-2399 arrivals).

Constraints (Q1, no price/carbon/renewable/storage):
- One exec region + one start time per task; non-preemptive, non-splittable.
- GPU capacity: hourly load = sum(GPU_Demand * overlap_fraction) <= Available_GPU.
- IT / facility power from power_mapping + region PUE + NonAI baseline.
- Network latency <= MaxLatency_ms; finish before hour 2406 (no occupancy in 2406).
- Priority: SLA/deadline > low wait > low migration > low congestion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import CLOSURE_END, REGIONS, SETTLEMENT_HOUR, TEST_END, TEST_START


@dataclass
class ScheduleItem:
    TaskID: int
    TaskType: str
    SourceRegion: str
    ExecRegion: str
    ArrivalHour: int
    StartHour: float
    EndHour: float
    Duration_min: int
    GPU_Demand: int
    Latency_ms: int
    Migrated: int
    Wait_h: float
    OnTime: int


@dataclass
class RegionLimits:
    gpu: int
    max_it_mw: float
    max_facility_mw: float
    pue: float


@dataclass
class ResourceState:
    """Per-region hourly GPU-hour usage and AI IT power (MW)."""

    n_hours: int
    limits: Dict[str, RegionLimits]
    gpu_used: Dict[str, np.ndarray] = field(init=False)
    ai_it_used: Dict[str, np.ndarray] = field(init=False)
    nonai_it: Optional[pd.DataFrame] = None  # index Hour, columns Region

    def __post_init__(self):
        self.gpu_used = {r: np.zeros(self.n_hours, dtype=np.float64) for r in REGIONS}
        self.ai_it_used = {r: np.zeros(self.n_hours, dtype=np.float64) for r in REGIONS}

    def overlap_slices(self, start_h: float, duration_min: int) -> List[Tuple[int, float]]:
        """Return (hour_index, overlap_fraction) for [start_h, start_h + duration)."""
        end_h = start_h + duration_min / 60.0
        if end_h <= 0:
            return []
        h0 = max(0, int(np.floor(start_h)))
        h1 = min(self.n_hours - 1, int(np.floor(end_h - 1e-9)))
        slices = []
        for h in range(h0, h1 + 1):
            seg_lo = max(start_h, float(h))
            seg_hi = min(end_h, float(h + 1))
            frac = seg_hi - seg_lo
            if frac > 1e-9:
                slices.append((h, frac))
        return slices

    def _nonai(self, region: str, hour: int) -> float:
        if self.nonai_it is None:
            return 0.0
        try:
            return float(self.nonai_it.loc[hour, region])
        except (KeyError, TypeError):
            return 0.0

    def can_place(
        self,
        region: str,
        start_h: float,
        duration_min: int,
        demand: int,
        gpu_power: float,
    ) -> bool:
        lim = self.limits[region]
        for h, frac in self.overlap_slices(start_h, duration_min):
            if h >= SETTLEMENT_HOUR:
                return False
            if self.gpu_used[region][h] + demand * frac > lim.gpu + 1e-6:
                return False
            ai_it = self.ai_it_used[region][h] + demand * frac * gpu_power
            total_it = self._nonai(region, h) + ai_it
            if total_it > lim.max_it_mw + 1e-6:
                return False
            if total_it * lim.pue > lim.max_facility_mw + 1e-6:
                return False
        return True

    def place(
        self,
        region: str,
        start_h: float,
        duration_min: int,
        demand: int,
        gpu_power: float,
    ) -> None:
        for h, frac in self.overlap_slices(start_h, duration_min):
            self.gpu_used[region][h] += demand * frac
            self.ai_it_used[region][h] += demand * frac * gpu_power

    def peak_gpu(self, region: str, start_h: float, duration_min: int, demand: int) -> float:
        """Max concurrent GPU equivalent in any affected hour (for congestion penalty)."""
        peak = 0.0
        for h, frac in self.overlap_slices(start_h, duration_min):
            if frac > 0:
                # concurrent GPUs while task runs in this hour = demand
                concurrent = self.gpu_used[region][h] + demand
                peak = max(peak, concurrent)
        return peak


def build_limits(gpu_df: pd.DataFrame) -> Dict[str, RegionLimits]:
    out = {}
    for _, row in gpu_df.iterrows():
        r = str(row["Region"])
        out[r] = RegionLimits(
            gpu=int(row["Available_GPU"]),
            max_it_mw=float(row["Max_IT_Power_MW"]),
            max_facility_mw=float(row["Max_Facility_Power_MW"]),
            pue=float(row["PUE"]),
        )
    return out


def build_nonai_baseline(region_time: pd.DataFrame) -> pd.DataFrame:
    """Hour x Region NonAI IT load (MW)."""
    if region_time is None or region_time.empty:
        return pd.DataFrame(0.0, index=range(SETTLEMENT_HOUR + 1), columns=REGIONS)
    df = region_time.copy()
    if "Hour" not in df.columns:
        return pd.DataFrame(0.0, index=range(SETTLEMENT_HOUR + 1), columns=REGIONS)
    pivot = df.pivot(index="Hour", columns="Region", values="NonAI_IT_Load_MW")
    pivot = pivot.reindex(range(SETTLEMENT_HOUR + 1)).reindex(columns=REGIONS).fillna(0.0)
    return pivot


def _latest_start(latest_finish: int, duration_min: int) -> float:
    """Latest start (hour) so that finish time <= latest_finish boundary."""
    return float(latest_finish) - duration_min / 60.0


def _region_preference(
    task_type: str,
    src: str,
    cands: List[str],
    capacity: Dict[str, int],
    lat: pd.DataFrame,
) -> List[str]:
    if task_type == "AITraining":
        preferred = [r for r in ["RegionD", "RegionE", "RegionF", src] if r in cands]
        rest = sorted([r for r in cands if r not in preferred], key=lambda r: -capacity[r])
        return preferred + rest
    preferred = [src] + [r for r in ["RegionA", "RegionB", "RegionC"] if r in cands and r != src]
    rest = sorted(
        [r for r in cands if r not in preferred],
        key=lambda r: (int(lat.loc[src, r]), -capacity[r]),
    )
    return preferred + rest


def _seed_prior_tasks(
    state: ResourceState,
    workload: pd.DataFrame,
    lat: pd.DataFrame,
    power_map: Dict[str, float],
    before_hour: int,
) -> None:
    """Reserve capacity for tasks arriving before `before_hour` (source-region placement)."""
    prior = workload[workload["ArrivalHour"] < before_hour].sort_values(["ArrivalHour", "TaskID"])
    for _, row in prior.iterrows():
        src = str(row["SourceRegion"])
        demand = int(row["GPU_Demand"])
        dur = int(row["EstimatedDuration_min"])
        start = float(row["ArrivalHour"])
        end = start + dur / 60.0
        if end <= before_hour - 1e-9:
            continue
        max_lat = int(row["MaxLatency_ms"])
        cands = [r for r in REGIONS if int(lat.loc[src, r]) <= max_lat]
        if src not in cands:
            cands = cands or REGIONS
        region = src if src in cands else cands[0]
        pwr = power_map.get(str(row["TaskType"]), 0.1)
        if state.can_place(region, start, dur, demand, pwr):
            state.place(region, start, dur, demand, pwr)


def _first_feasible_start(
    state: ResourceState,
    region: str,
    arrive: float,
    latest_start: float,
    duration_min: int,
    demand: int,
    gpu_power: float,
) -> Optional[float]:
    if latest_start < arrive:
        return None
    lo = int(np.floor(arrive))
    hi = int(np.floor(latest_start))
    for start in range(lo, hi + 1):
        st = float(max(start, int(np.ceil(arrive - 1e-9))) if arrive > start else start)
        if st > latest_start + 1e-9:
            break
        st = max(st, arrive)
        if state.can_place(region, st, duration_min, demand, gpu_power):
            return st
    return None


def schedule_q1(
    workload: pd.DataFrame,
    gpu_df: pd.DataFrame,
    latency_df: pd.DataFrame,
    power_map: Optional[Dict[str, float]] = None,
    region_time: Optional[pd.DataFrame] = None,
    hour_start: int = TEST_START,
    hour_end: int = TEST_END,
    seed_prior: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Foundational non-preemptive greedy scheduler with fractional GPU-hour overlap,
    IT/facility power, latency and deadline constraints.
    """
    if power_map is None:
        power_map = {
            "RealTimeInference": 0.08,
            "BatchInference": 0.10,
            "AITraining": 0.16,
        }

    limits = build_limits(gpu_df)
    capacity = {r: limits[r].gpu for r in REGIONS}
    lat = latency_df.pivot(index="FromRegion", columns="ToRegion", values="NetworkLatency_ms")
    nonai = build_nonai_baseline(region_time)

    n_hours = SETTLEMENT_HOUR + 1
    state = ResourceState(n_hours=n_hours, limits=limits, nonai_it=nonai)

    if seed_prior:
        _seed_prior_tasks(state, workload, lat, power_map, before_hour=hour_start)

    tasks = workload[(workload["ArrivalHour"] >= hour_start) & (workload["ArrivalHour"] <= hour_end)].copy()
    tasks["Duration_min"] = tasks["EstimatedDuration_min"].astype(int)

    realtime = tasks[tasks["TaskType"] == "RealTimeInference"].sort_values(["ArrivalHour", "TaskID"])
    flexible = tasks[tasks["TaskType"] != "RealTimeInference"].copy()
    flexible["LatestStart"] = flexible.apply(
        lambda r: _latest_start(min(int(r["LatestFinishHour"]), SETTLEMENT_HOUR), int(r["Duration_min"])),
        axis=1,
    )
    flexible["Urgency"] = flexible["LatestStart"] - flexible["ArrivalHour"]
    flexible = flexible.sort_values(["Urgency", "ArrivalHour", "TaskID"])

    schedule: List[ScheduleItem] = []
    failed: List[int] = []

    def feasible_regions(src: str, max_lat: int) -> List[str]:
        return [r for r in REGIONS if int(lat.loc[src, r]) <= int(max_lat)]

    def try_place_row(row: pd.Series, fixed_start: Optional[float] = None) -> Optional[ScheduleItem]:
        src = str(row["SourceRegion"])
        demand = int(row["GPU_Demand"])
        dur = int(row["Duration_min"])
        arrive = float(row["ArrivalHour"])
        task_type = str(row["TaskType"])
        latest_finish = min(int(row["LatestFinishHour"]), SETTLEMENT_HOUR)
        latest_start = _latest_start(latest_finish, dur)
        gpu_power = power_map.get(task_type, 0.1)
        cands = feasible_regions(src, int(row["MaxLatency_ms"]))
        if not cands:
            return None
        ordered = _region_preference(task_type, src, cands, capacity, lat)

        best: Optional[Tuple] = None  # (late_flag, delay, migrated, peak_util, latency, region, start)
        for r in ordered:
            if fixed_start is not None:
                st = fixed_start
                if st < arrive - 1e-9 or st > latest_start + 1e-9:
                    continue
                if not state.can_place(r, st, dur, demand, gpu_power):
                    continue
                end_h = st + dur / 60.0
                late = int(end_h > latest_finish + 1e-9)
                cand = (
                    late,
                    st - arrive,
                    int(r != src),
                    state.peak_gpu(r, st, dur, demand) / max(capacity[r], 1),
                    int(lat.loc[src, r]),
                    r,
                    st,
                )
                best = cand
                break
            else:
                st = _first_feasible_start(state, r, arrive, latest_start, dur, demand, gpu_power)
                if st is None:
                    continue
                end_h = st + dur / 60.0
                late = int(end_h > latest_finish + 1e-9)
                cand = (
                    late,
                    st - arrive,
                    int(r != src),
                    state.peak_gpu(r, st, dur, demand) / max(capacity[r], 1),
                    int(lat.loc[src, r]),
                    r,
                    st,
                )
                if best is None or cand < best:
                    best = cand
                if cand[1] == 0 and cand[2] == 0 and cand[0] == 0:
                    break

        if best is None:
            return None
        _, delay, migrated, _, latency_ms, chosen, start = best
        state.place(chosen, start, dur, demand, gpu_power)
        end_h = start + dur / 60.0
        on_time = int(end_h <= latest_finish + 1e-9)
        return ScheduleItem(
            TaskID=int(row["TaskID"]),
            TaskType=task_type,
            SourceRegion=src,
            ExecRegion=chosen,
            ArrivalHour=int(row["ArrivalHour"]),
            StartHour=round(start, 4),
            EndHour=round(end_h, 4),
            Duration_min=dur,
            GPU_Demand=demand,
            Latency_ms=latency_ms,
            Migrated=migrated,
            Wait_h=round(delay, 4),
            OnTime=on_time,
        )

    for _, row in realtime.iterrows():
        item = try_place_row(row, fixed_start=float(row["ArrivalHour"]))
        if item is None:
            failed.append(int(row["TaskID"]))
        else:
            schedule.append(item)

    for _, row in flexible.iterrows():
        item = try_place_row(row, fixed_start=None)
        if item is None:
            failed.append(int(row["TaskID"]))
        else:
            schedule.append(item)

    sched_df = pd.DataFrame([s.__dict__ for s in schedule])
    hours = list(range(hour_start, CLOSURE_END + 1))
    util_rows = []
    for r in REGIONS:
        cap = capacity[r]
        lim = limits[r]
        for h in hours:
            u = float(state.gpu_used[r][h])
            ai_it = float(state.ai_it_used[r][h])
            nonai_h = float(nonai.loc[h, r]) if h in nonai.index else 0.0
            total_it = nonai_h + ai_it
            util_rows.append(
                {
                    "Hour": h,
                    "Region": r,
                    "Used_GPUh": round(u, 4),
                    "Used_GPU": round(u, 4),  # alias: GPU-hour in 1h slot equals avg concurrent
                    "Available_GPU": cap,
                    "Utilization": u / cap if cap else 0.0,
                    "AI_IT_MW": round(ai_it, 4),
                    "NonAI_IT_MW": round(nonai_h, 4),
                    "Total_IT_MW": round(total_it, 4),
                    "Facility_MW": round(total_it * lim.pue, 4),
                    "Max_IT_MW": lim.max_it_mw,
                    "Max_Facility_MW": lim.max_facility_mw,
                }
            )
    util_df = pd.DataFrame(util_rows)

    meta = {
        "n_tasks": int(len(tasks)),
        "n_scheduled": int(len(sched_df)),
        "n_failed": int(len(failed)),
        "failed_ids": failed[:50],
        "success_rate": float(len(sched_df) / len(tasks)) if len(tasks) else 0.0,
        "migration_rate": float(sched_df["Migrated"].mean()) if len(sched_df) else 0.0,
        "mean_latency_ms": float(sched_df["Latency_ms"].mean()) if len(sched_df) else 0.0,
        "mean_wait_h": float(sched_df["Wait_h"].mean()) if len(sched_df) else 0.0,
        "sla_violations": int((sched_df["OnTime"] == 0).sum()) if len(sched_df) else 0,
        "tail_tasks_past_2399": int((sched_df["EndHour"] > TEST_END + 1).sum()) if len(sched_df) else 0,
        "max_utilization": float(util_df["Utilization"].max()) if len(util_df) else 0.0,
        "seed_prior": seed_prior,
        "overlap_model": "fractional_gpu_hour",
    }
    return sched_df, util_df, meta
