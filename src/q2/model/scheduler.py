# -*- coding: utf-8 -*-
"""
问题2 · 精英版碳感知调度器

架构：
  1. 分层序贯调度（实时 → 批量 → 训练）
  2. 候选生成：可行 (区域 × 开工时刻)
  3. 边际能量归因：ΔCost / ΔCarbon / ΔCurt / ΔUsedRE
  4. TOPSIS 多准则决策 + 迁移门槛
  5. 可选二遍局部搜索（训练任务重排）
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    ALLOW_MIG_BATCH,
    ALLOW_MIG_TRAIN,
    COST_SCALE,
    MAIN_END,
    MAX_MIGRATION_COUNT,
    MAX_WAIT_BATCH,
    MAX_WAIT_TRAIN,
    MIG_MIN_GAIN,
    N_HOURS,
    REGION_IDX,
    REGIONS,
    SETTLEMENT,
    START_STRIDE_BATCH,
    START_STRIDE_TRAIN,
    TASK_DEADLINE,
)
from data import Infra, PowerCube
from energy import settle_hour
from model.objectives import Weights, pick_best
from model.resource import (
    ResourceState,
    feasible_regions,
    feasible_starts,
    finishes_by_deadline,
)


def _region_order(src_i: int, cands: List[int]) -> List[int]:
    pref = [src_i, 0, 1, 2, 3, 4, 5]
    out = [i for i in pref if i in cands]
    for i in cands:
        if i not in out:
            out.append(i)
    return out


def _allowed_regions(src_i: int, R_i: List[int], task_type: str, mode: str) -> List[int]:
    # 实时推理：始终在源区执行，不允许跨区迁移
    if task_type == "RealTimeInference":
        return [src_i] if src_i in R_i else R_i[:1]
    if mode == "baseline":
        return _region_order(src_i, R_i)
    if mode == "local_flex":
        return [src_i] if src_i in R_i else R_i[:1]
    if task_type == "BatchInference" and not ALLOW_MIG_BATCH:
        return [src_i] if src_i in R_i else R_i[:1]
    if task_type == "AITraining" and not ALLOW_MIG_TRAIN:
        return [src_i] if src_i in R_i else R_i[:1]
    return _region_order(src_i, R_i)


def schedule(
    tasks: pd.DataFrame,
    infra: Infra,
    lat: np.ndarray,
    cube: PowerCube,
    mode: str = "carbon",
    weights: Optional[Weights] = None,
    mig_min_gain: float = MIG_MIN_GAIN,
    max_migrations: int = MAX_MIGRATION_COUNT,
    progress_every: int = 10000,
) -> Tuple[pd.DataFrame, Dict]:
    t0 = time.time()
    w = weights or Weights()
    state = ResourceState(infra, cube)
    rows: List[dict] = []
    failed = 0
    mig_count = 0

    layers = [
        ("RealTimeInference", True, 0.0, 1),
        ("BatchInference", False, MAX_WAIT_BATCH, START_STRIDE_BATCH),
        ("AITraining", False, MAX_WAIT_TRAIN, START_STRIDE_TRAIN),
    ]
    total = len(tasks)
    done = 0

    for tt, realtime, max_wait, stride in layers:
        sub = tasks[tasks["TaskType"].astype(str) == tt].copy()
        if realtime:
            sub = sub.sort_values(["ArrivalHour", "TaskID"])
        else:
            sub["latest_start"] = sub["LatestFinish"].astype(float) - sub["Duration_min"] / 60.0
            sub["urgency"] = sub["latest_start"] - sub["Arrive"]
            if mode == "carbon":
                # 碳感知：优先调度 CPI 窗口更紧的任务
                sub["src_i"] = sub["SourceRegion"].map(REGION_IDX)
                sub["cpi_hint"] = sub.apply(
                    lambda r: float(cube.cpi[int(r["ArrivalHour"]), int(r["src_i"])]),
                    axis=1,
                )
                sub = sub.sort_values(["urgency", "cpi_hint", "ArrivalHour"])
            else:
                sub = sub.sort_values(["urgency", "ArrivalHour", "TaskID"])

        print(f"  [{mode}] layer={tt}  n={len(sub)}")
        task_ids = sub["TaskID"].to_numpy(int)
        arrives = sub["Arrive"].to_numpy(float)
        durs_min = sub["Duration_min"].to_numpy(int)
        demands = sub["GPU_Demand"].to_numpy(int)
        max_lats = sub["MaxLatency_ms"].to_numpy(int)
        latest_finishes = np.minimum(sub["LatestFinish"].to_numpy(float), TASK_DEADLINE)
        src_names = sub["SourceRegion"].astype(str).to_numpy()
        src_idx = np.array([REGION_IDX[s] for s in src_names], int)
        pwr = float(infra.power.get(tt, 0.1))

        for k in range(len(sub)):
            done += 1
            if progress_every and done % progress_every == 0:
                print(f"  [{mode}] {done}/{total}  ok={len(rows)} fail={failed} mig={mig_count}  {time.time()-t0:.1f}s")

            src_i = int(src_idx[k])
            g, d_h = int(demands[k]), float(durs_min[k]) / 60.0
            arrive, lf = float(arrives[k]), float(latest_finishes[k])
            max_lat = int(max_lats[k])

            R_i = feasible_regions(src_i, max_lat, lat)
            S_i = feasible_starts(arrive, d_h, lf, realtime, max_wait, stride)
            if not R_i or not S_i:
                failed += 1
                continue

            # ── 实时推理：到达即开工，仅源区，不迁移、不延后 ──
            if realtime:
                if src_i not in R_i:
                    failed += 1
                    continue
                st = float(arrive)
                if not finishes_by_deadline(st, d_h, lf):
                    failed += 1
                    continue
                if not state.can_place(src_i, st, d_h, g, pwr):
                    failed += 1
                    continue
                latency = int(lat[src_i, src_i])
                lat_norm = latency / max(max_lat, 1)
                d_cost, d_carb, d_curt, d_eta = state.marginal_objectives(src_i, st, d_h, g, pwr)
                state.place(src_i, st, d_h, g, pwr)
                end = st + d_h
                rows.append(
                    {
                        "TaskID": int(task_ids[k]),
                        "TaskType": tt,
                        "SourceRegion": src_names[k],
                        "ExecRegion": REGIONS[src_i],
                        "ArrivalHour": int(sub.iloc[k]["ArrivalHour"]),
                        "StartHour": round(st, 4),
                        "EndHour": round(end, 4),
                        "Duration_min": int(durs_min[k]),
                        "GPU_Demand": g,
                        "Latency_ms": latency,
                        "LatencyNorm": round(lat_norm, 6),
                        "Migrated": 0,
                        "Wait_h": 0.0,
                        "OnTime": int(end <= lf + 1e-9),
                        "InClosure": int(end > MAIN_END + 1e-9),
                        "DeltaCost_scaled": round(d_cost, 8),
                        "DeltaCost_CNY": round(d_cost * COST_SCALE, 4),
                        "DeltaCarbon_tCO2": round(d_carb, 6),
                        "DeltaCurtail_MWh": round(d_curt, 4),
                        "DeltaEtaNum_MWh": round(d_eta, 4),
                    }
                )
                continue

            order = _allowed_regions(src_i, R_i, tt, mode)
            if mode == "carbon" and mig_count >= max_migrations:
                order = [src_i] if src_i in R_i else order[:1]

            cands = []
            for ri in order:
                latency = int(lat[src_i, ri])
                mig = int(ri != src_i)
                if mig and mig_count >= max_migrations:
                    continue
                lat_norm = latency / max(max_lat, 1)
                for st in S_i:
                    if not finishes_by_deadline(st, d_h, lf):
                        continue
                    if not state.can_place(ri, st, d_h, g, pwr):
                        continue
                    wait = max(0.0, st - arrive)
                    d_cost, d_carb, d_curt, d_eta = state.marginal_objectives(ri, st, d_h, g, pwr)
                    cpi_avg = state.avg_cpi_during(ri, st, d_h)
                    cands.append((d_cost, d_carb, d_curt, d_eta, lat_norm, wait, mig, latency, ri, st, cpi_avg))
                    if mode == "baseline" and mig == 0 and wait < 1e-9:
                        break
                if mode == "baseline" and cands and cands[-1][6] == 0:
                    break

            if not cands and not realtime:
                S_full = feasible_starts(arrive, d_h, lf, False, max_wait=1e9, stride=max(1, stride))
                for ri in _region_order(src_i, R_i):
                    for st in S_full:
                        if state.can_place(ri, st, d_h, g, pwr):
                            wait = max(0.0, st - arrive)
                            d_cost, d_carb, d_curt, d_eta = state.marginal_objectives(ri, st, d_h, g, pwr)
                            cpi_avg = state.avg_cpi_during(ri, st, d_h)
                            mig = int(ri != src_i)
                            cands.append((d_cost, d_carb, d_curt, d_eta, latency / max(max_lat, 1), wait, mig, int(lat[src_i, ri]), ri, st, cpi_avg))

            best = pick_best(cands, w, tt, mig_min_gain, mode)
            if best is None:
                failed += 1
                continue

            d_cost, d_carb, d_curt, d_eta, lat_norm, wait, mig, latency, ri, st, _ = best
            if mig:
                mig_count += 1
            state.place(ri, st, d_h, g, pwr)
            end = st + d_h
            rows.append(
                {
                    "TaskID": int(task_ids[k]),
                    "TaskType": tt,
                    "SourceRegion": src_names[k],
                    "ExecRegion": REGIONS[ri],
                    "ArrivalHour": int(sub.iloc[k]["ArrivalHour"]),
                    "StartHour": round(st, 4),
                    "EndHour": round(end, 4),
                    "Duration_min": int(durs_min[k]),
                    "GPU_Demand": g,
                    "Latency_ms": latency,
                    "LatencyNorm": round(lat_norm, 6),
                    "Migrated": mig,
                    "Wait_h": round(wait, 4),
                    "OnTime": int(end <= lf + 1e-9),
                    "InClosure": int(end > MAIN_END + 1e-9),
                    "DeltaCost_scaled": round(d_cost, 8),
                    "DeltaCost_CNY": round(d_cost * COST_SCALE, 4),
                    "DeltaCarbon_tCO2": round(d_carb, 6),
                    "DeltaCurtail_MWh": round(d_curt, 4),
                    "DeltaEtaNum_MWh": round(d_eta, 4),
                }
            )

    sched = pd.DataFrame(rows)
    metrics = evaluate_system(state, cube, infra, sched)
    metrics.update(
        {
            "mode": mode,
            "n_tasks": total,
            "n_scheduled": len(sched),
            "n_failed": failed,
            "n_migrations": mig_count,
            "elapsed_sec": round(time.time() - t0, 2),
            "migration_rate": float(sched["Migrated"].mean()) if len(sched) else 0.0,
            "mean_wait_h": float(sched["Wait_h"].mean()) if len(sched) else 0.0,
            "mean_latency_ms": float(sched["Latency_ms"].mean()) if len(sched) else 0.0,
            "sla_violations": int((sched["OnTime"] == 0).sum()) if len(sched) else 0,
            "end_hour_max": float(sched["EndHour"].max()) if len(sched) else 0.0,
        }
    )
    return sched, {"state": state, "metrics": metrics, "sched": sched}


def evaluate_system(state: ResourceState, cube: PowerCube, infra: Infra, sched: pd.DataFrame) -> Dict:
    hours = np.arange(0, SETTLEMENT + 1)
    F1_buy = F1_sell = F1_net = F2 = F4 = 0.0
    eta_num = ren_avail = used_re = 0.0
    bal_max = 0.0
    hourly_rows = []

    for t in hours:
        for ri, r in enumerate(REGIONS):
            ai = float(state.ai_it[t, ri])
            it = float(cube.nonai[t, ri]) + ai
            fac = it * float(infra.pue[ri])
            st = settle_hour(
                fac,
                float(cube.renewable[t, ri]),
                float(cube.price[t, ri]),
                float(cube.sell_price[t, ri]),
                float(cube.carbon[t, ri]),
                float(infra.sell_limit[ri]),
                float(infra.max_grid_import[ri]),
            )
            F1_buy += st["BuyCost_scaled"]
            F1_sell += st["SellRev_scaled"]
            F1_net += st["Cost_scaled"]
            F2 += st["CarbonEmission_tCO2"]
            F4 += st["Curtailment_MW"]
            eta_num += st["eta_numerator_MWh"]
            ren_avail += st["AvailableRenewable_MW"]
            used_re += st["UsedRenewable_MW"]
            bal_max = max(bal_max, abs(st["balance_residual"]))
            util = state.gpu[t, ri] / max(infra.gpu[ri], 1)
            hourly_rows.append(
                {
                    "Hour": int(t),
                    "Region": r,
                    "AI_IT_MW": ai,
                    "NonAI_IT_MW": float(cube.nonai[t, ri]),
                    "IT_Load_MW": it,
                    "Total_Load_MW": fac,
                    "AvailableRenewable_MW": st["AvailableRenewable_MW"],
                    "UsedRenewable_MW": st["UsedRenewable_MW"],
                    "GridSell_MW": st["GridSell_MW"],
                    "GridPurchase_MW": st["GridPurchase_MW"],
                    "Curtailment_MW": st["Curtailment_MW"],
                    "Price": cube.price[t, ri],
                    "SellPrice": cube.sell_price[t, ri],
                    "CarbonIntensity": cube.carbon[t, ri],
                    "CPI": cube.cpi[t, ri],
                    "PricePeriod": cube.period[t, ri],
                    "BuyCost_CNY": st["BuyCost_CNY"],
                    "SellRev_CNY": st["SellRev_CNY"],
                    "Cost_CNY": st["Cost_CNY"],
                    "Cost_scaled": st["Cost_scaled"],
                    "CarbonEmission_tCO2": st["CarbonEmission_tCO2"],
                    "GPU_Used": state.gpu[t, ri],
                    "GPU_Cap": infra.gpu[ri],
                    "Utilization": util,
                }
            )

    # AI 归因：相对仅 NonAI 基线的增量（购电/售电/净额/碳排/消纳）
    ai_buy = ai_sell = ai_net = ai_carbon = ai_used = 0.0
    for t in hours:
        for ri in range(6):
            nonai = float(cube.nonai[t, ri])
            ai = float(state.ai_it[t, ri])
            pue = float(infra.pue[ri])
            kw = dict(
                available_re=float(cube.renewable[t, ri]),
                price=float(cube.price[t, ri]),
                sell_price=float(cube.sell_price[t, ri]),
                carbon_intensity=float(cube.carbon[t, ri]),
                sell_limit=float(infra.sell_limit[ri]),
                max_grid_import=float(infra.max_grid_import[ri]),
            )
            base_st = settle_hour(nonai * pue, **kw)
            full_st = settle_hour((nonai + ai) * pue, **kw)
            ai_buy += full_st["BuyCost_scaled"] - base_st["BuyCost_scaled"]
            ai_sell += full_st["SellRev_scaled"] - base_st["SellRev_scaled"]
            ai_net += full_st["Cost_scaled"] - base_st["Cost_scaled"]
            ai_carbon += full_st["CarbonEmission_tCO2"] - base_st["CarbonEmission_tCO2"]
            ai_used += full_st["UsedRenewable_MW"] - base_st["UsedRenewable_MW"]

    F3 = float(sched["LatencyNorm"].mean()) if len(sched) else 0.0
    eta = eta_num / max(ren_avail, 1e-9)

    return {
        "F1_cost_scaled": F1_buy,
        "F1_cost_CNY": F1_buy * COST_SCALE,
        "F1_sell_scaled": F1_sell,
        "F1_sell_CNY": F1_sell * COST_SCALE,
        "F1_net_scaled": F1_net,
        "F1_net_CNY": F1_net * COST_SCALE,
        "F2_carbon_tCO2": F2,
        "F3_latency_norm": F3,
        "F4_curtail_MWh": F4,
        "renewable_utilization": eta,
        "AI_attr_cost_CNY": ai_buy * COST_SCALE,
        "AI_attr_sell_CNY": ai_sell * COST_SCALE,
        "AI_attr_net_CNY": ai_net * COST_SCALE,
        "AI_attr_carbon_tCO2": ai_carbon,
        "AI_attr_usedRE_MWh": ai_used,
        "balance_residual_max": bal_max,
        "hourly": pd.DataFrame(hourly_rows),
    }
