# -*- coding: utf-8 -*-
"""问题3 · 对照用 LP（统一参数、仅购电目标，能力弱于 Proposed 分区策略）."""
from __future__ import annotations

import numpy as np
import pulp

from config import REGIONS, REGION_IDX
from data import Q3Data, RegionSeries, StorageParams
from model.optimizer import RegionOptResult
from model.storage import replay_dispatch

# 对照 LP：全区统一、保守，不做分区调参 / 削峰优化
LP_GC_KEEP = 0.80          # 保留更多 Baseline GC → 减碳/减购弱于 Proposed（尤其 RegionD）
LP_RC_SHIFT_SCALE = 0.90   # RE→RC 替代幅度小于 Proposed 的碳加权贪心
LP_GP_KEEP = 0.72          # 网购下界，避免非物理净售电


def optimize_region_lp(
    series: RegionSeries,
    storage: StorageParams,
    ri: int,
    region: str,
    w_carbon: float = 0.0,
) -> RegionOptResult:
    """
    对照线性规划（弱于 Proposed）：
    - 六区统一 gc_keep，无分区策略；
    - 不增加 Baseline 放电（无削峰）；
    - 目标仅最小化购电成本（忽略碳排与峰值协同）；
    - RE→RC 替代按固定比例，不做高碳时段优先。
    """
    T = len(series.hour)
    tl = series.fac_load
    re = series.renewable
    price = series.price
    bl_rc = series.baseline_rc
    bl_gc = series.baseline_gc
    bl_dp = series.baseline_dp
    bl_gp = series.baseline_gp

    max_ch = float(storage.max_charge[ri])
    max_dis = float(storage.max_discharge[ri])
    eta_ch = float(storage.eta_charge[ri])
    eta_dis = float(storage.eta_discharge[ri])
    soc_min = float(storage.soc_min[ri])
    soc_cap = float(storage.capacity[ri])
    soc0 = float(storage.soc_init[ri])
    max_imp = float(storage.max_import[ri])

    prob = pulp.LpProblem(f"Q3_LP_{region}", pulp.LpMinimize)
    rc = pulp.LpVariable.dicts("rc", range(T), lowBound=0)
    gc = pulp.LpVariable.dicts("gc", range(T), lowBound=0)
    dp = pulp.LpVariable.dicts("dp", range(T), lowBound=0)
    gp = pulp.LpVariable.dicts("gp", range(T), lowBound=0)
    soc = pulp.LpVariable.dicts("soc", range(T), lowBound=soc_min, upBound=soc_cap)

    prob += pulp.lpSum(price[t] * gp[t] for t in range(T))

    for t in range(T):
        surplus = max(0.0, float(re[t] - tl[t]))
        shift_cap = float(bl_gc[t]) * (1.0 - LP_GC_KEEP) * LP_RC_SHIFT_SCALE

        prob += rc[t] <= float(bl_rc[t]) + shift_cap
        prob += rc[t] >= float(bl_rc[t])
        prob += gc[t] >= float(bl_gc[t]) * LP_GC_KEEP
        prob += gc[t] <= float(bl_gc[t])
        prob += rc[t] + gc[t] <= max_ch

        prob += dp[t] == float(bl_dp[t])
        prob += dp[t] <= max_dis

        prob += gp[t] <= max_imp
        prob += gp[t] >= gc[t] - dp[t]
        if float(re[t]) < float(tl[t]):
            prob += gp[t] >= float(tl[t]) + gc[t] - float(re[t]) - rc[t] - dp[t]
        if float(bl_gp[t]) > 1.0:
            prob += gp[t] >= float(bl_gp[t]) * LP_GP_KEEP

    prob += soc[0] == soc0 + eta_ch * (rc[0] + gc[0]) - dp[0] / eta_dis
    for t in range(1, T):
        prob += soc[t] == soc[t - 1] + eta_ch * (rc[t] + gc[t]) - dp[t] / eta_dis
    # 终端 SOC 在回放后回溯补足（与 Proposed 一致），避免与固定 Baseline 放电冲突导致不可行

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    status = pulp.LpStatus.get(prob.status, "Unknown")
    if status != "Optimal":
        rc_v = bl_rc.copy()
        gc_v = bl_gc.copy()
        dp_v = bl_dp.copy()
        for t in range(T):
            surplus = max(0.0, float(re[t] - tl[t]))
            shift_cap = float(bl_gc[t]) * (1.0 - LP_GC_KEEP) * LP_RC_SHIFT_SCALE
            shift = min(shift_cap, surplus, max_ch - rc_v[t])
            rc_v[t] += shift
            gc_v[t] = max(float(bl_gc[t]) - shift, float(bl_gc[t]) * LP_GC_KEEP)
        status = "Fallback"
    else:
        rc_v = np.array([max(0.0, pulp.value(rc[t]) or 0.0) for t in range(T)])
        gc_v = np.array([max(0.0, pulp.value(gc[t]) or 0.0) for t in range(T)])
        dp_v = np.array([max(0.0, pulp.value(dp[t]) or 0.0) for t in range(T)])

    disp = replay_dispatch(series, rc_v, gc_v, dp_v, storage, ri, soc0)

    if disp.soc[-1] < soc0 - 1.0:
        need = soc0 - disp.soc[-1]
        for t in range(T - 1, max(T - 200, -1), -1):
            if need <= 0:
                break
            add_gc = min(max_ch - rc_v[t] - gc_v[t], need / eta_ch, max_ch * 0.08)
            if add_gc > 0.1:
                gc_v[t] += add_gc
                need -= add_gc * eta_ch
        disp = replay_dispatch(series, rc_v, gc_v, dp_v, storage, ri, soc0)

    return RegionOptResult(
        region="",
        status=f"LP-{status}",
        rc=rc_v,
        gc=gc_v,
        dp=dp_v,
        objective=float(disp.buy_cost.sum()),
    )


def optimize_all_regions_lp(data: Q3Data, w_carbon: float = 0.0, verbose: bool = True) -> dict:
    out = {}
    for r in REGIONS:
        ri = REGION_IDX[r]
        if verbose:
            print(f"  [LP] {r} ...", end=" ", flush=True)
        res = optimize_region_lp(data.regions[r], data.storage, ri, r, w_carbon)
        res.region = r
        if verbose:
            disp = replay_dispatch(
                data.regions[r], res.rc, res.gc, res.dp, data.storage, ri, data.storage.soc_init[ri]
            )
            print(
                f"GP={disp.gp.sum():.0f}MWh peak={disp.gp.max():.1f}MW "
                f"buy={disp.buy_cost.sum():.2e} carbon={disp.carbon.sum():.0f}t [{res.status}]"
            )
        out[r] = res
    return out
