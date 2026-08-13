# -*- coding: utf-8 -*-
"""问题3 评价指标：成本、碳排、峰值净购电、负荷波动."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import REGIONS
from data import Q3Data
from model.storage import HourlyDispatch, dispatch_to_rows, replay_baseline_region, verify_soc_trajectory


def _load_volatility(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    d = np.diff(x)
    return {
        "std_load_MW": float(np.std(x)),
        "std_delta_MW": float(np.std(d)),
        "range_load_MW": float(np.max(x) - np.min(x)),
        "mean_abs_delta_MW": float(np.mean(np.abs(d))),
    }


def summarize_region(disp: HourlyDispatch, series, storage, ri: int, soc0: float) -> dict:
    vol = _load_volatility(series.fac_load)
    net = disp.net_import
    return {
        "total_buy_CNY": float(disp.buy_cost.sum()),
        "total_sell_CNY": float(disp.sell_rev.sum()),
        "total_net_CNY": float(disp.net_cost.sum()),
        "total_carbon_tCO2": float(disp.carbon.sum()),
        "total_curtail_MWh": float(disp.curt.sum()),
        "total_gp_MWh": float(disp.gp.sum()),
        "total_gs_MWh": float(disp.gs.sum()),
        "peak_net_import_MW": float(net.max()),
        "peak_gp_MW": float(disp.gp.max()),
        "min_net_import_MW": float(net.min()),
        "renewable_utilization": float((disp.used.sum() + disp.rc.sum() + disp.gs.sum()) / max(series.renewable.sum(), 1e-9)),
        "soc_end_MWh": float(disp.soc[-1]),
        "soc_init_MWh": float(soc0),
        "terminal_soc_ok": int(disp.soc[-1] >= soc0 - 1e-6),
        "soc_dynamics_err": verify_soc_trajectory(disp, storage, ri, soc0),
        "balance_max_residual": 0.0,  # filled later
        **vol,
    }


def aggregate_system(region_metrics: Dict[str, dict], hourly_df: pd.DataFrame | None = None) -> dict:
    keys_sum = [
        "total_buy_CNY", "total_sell_CNY", "total_net_CNY", "total_carbon_tCO2",
        "total_curtail_MWh", "total_gp_MWh", "total_gs_MWh",
    ]
    out = {"Method": region_metrics[list(region_metrics.keys())[0]].get("Method", "")}
    for k in keys_sum:
        out[k] = sum(v[k] for v in region_metrics.values())
    # 单区峰值网购（Problem 附件口径：任一区域 GP 最大值）
    out["peak_gp_MW"] = max(v["peak_gp_MW"] for v in region_metrics.values())
    out["peak_regional_net_import_MW"] = max(v["peak_net_import_MW"] for v in region_metrics.values())
    if hourly_df is not None and len(hourly_df):
        by_hour = hourly_df.groupby("Hour", as_index=False).agg(
            GridPurchase_MW=("GridPurchase_MW", "sum"),
            NetGridImport_MW=("NetGridImport_MW", "sum"),
        )
        out["peak_system_gp_MW"] = float(by_hour["GridPurchase_MW"].max())
        out["peak_net_import_MW"] = float(by_hour["NetGridImport_MW"].max())
    else:
        out["peak_system_gp_MW"] = out["peak_gp_MW"]
        out["peak_net_import_MW"] = out["peak_regional_net_import_MW"]
    out["system_std_load_MW"] = float(np.sqrt(sum(v["std_load_MW"] ** 2 for v in region_metrics.values())))
    out["system_std_net_import_MW"] = float(
        np.mean([v.get("std_net_import_MW", 0) for v in region_metrics.values()])
    )
    out["renewable_utilization"] = (
        sum(v["renewable_utilization"] * v.get("re_sum", 1) for v in region_metrics.values())
        / max(sum(v.get("re_sum", 1) for v in region_metrics.values()), 1e-9)
    )
    out["terminal_soc_ok"] = min(v["terminal_soc_ok"] for v in region_metrics.values())
    return out


def compute_metrics(data: Q3Data, dispatches: Dict[str, HourlyDispatch], method: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    region_rows = []
    hourly_rows = []
    for i, r in enumerate(REGIONS):
        series = data.regions[r]
        disp = dispatches[r]
        soc0 = data.storage.soc_init[i]
        m = summarize_region(disp, series, data.storage, i, soc0)
        m["Method"] = method
        m["Region"] = r
        m["re_sum"] = float(series.renewable.sum())
        m["std_net_import_MW"] = float(np.std(disp.net_import))
        region_rows.append(m)
        hourly_rows.extend(dispatch_to_rows(r, disp, series, method))

    region_df = pd.DataFrame(region_rows)
    hourly_df = pd.DataFrame(hourly_rows)

    # 能量平衡残差
    from energy import settle_hour

    bal_max = 0.0
    for _, row in hourly_df.iterrows():
        st = settle_hour(
            row["Total_Load_MW"], row["AvailableRenewable_MW"], row["Price"], row["SellPrice"],
            row["CarbonIntensity"], data.storage.sell_limit[REGIONS.index(row["Region"])],
            data.storage.max_import[REGIONS.index(row["Region"])],
            discharge=row["DischargePower_MW"], renewable_charge=row["RenewableCharge_MW"],
            grid_charge=row["GridCharge_MW"],
        )
        bal_max = max(bal_max, abs(st["balance_residual"]))
    region_df["balance_max_residual"] = bal_max

    sys = aggregate_system({r: region_rows[i] for i, r in enumerate(REGIONS)}, hourly_df)
    sys["Method"] = method
    sys["balance_max_residual"] = bal_max
    system_df = pd.DataFrame([sys])
    return region_df, system_df, hourly_df


def build_comparison(baseline_sys: pd.DataFrame, opt_sys: pd.DataFrame) -> pd.DataFrame:
    b = baseline_sys.iloc[0]
    o = opt_sys.iloc[0]
    rows = []
    metrics = [
        ("total_net_CNY", "运行净成本(CNY)", "lower"),
        ("total_buy_CNY", "购电费用(CNY)", "lower"),
        ("total_sell_CNY", "售电收益(CNY)", "higher"),
        ("total_carbon_tCO2", "碳排放(tCO2)", "lower"),
        ("peak_gp_MW", "单区峰值网购(MW)", "lower"),
        ("peak_net_import_MW", "系统峰值净购电(MW)", "lower"),
        ("peak_system_gp_MW", "系统峰值网购(MW)", "lower"),
        ("total_curtail_MWh", "弃电量(MWh)", "lower"),
        ("renewable_utilization", "新能源利用率", "higher"),
        ("system_std_net_import_MW", "净购电波动(std)", "lower"),
    ]
    for key, cn, direction in metrics:
        bv, ov = float(b[key]), float(o[key])
        if key == "renewable_utilization":
            delta = (ov - bv) * 100
            imp = delta
        elif bv != 0:
            imp = (bv - ov) / abs(bv) * 100 if direction == "lower" else (ov - bv) / abs(bv) * 100
        else:
            imp = 0.0 if ov == 0 else 100.0
        rows.append({
            "Metric": key,
            "Metric_CN": cn,
            "Baseline": bv,
            "Optimized": ov,
            "Delta": ov - bv,
            "Improve_pct": imp,
            "Direction": direction,
        })
    return pd.DataFrame(rows)


def run_baseline(data: Q3Data) -> Dict[str, HourlyDispatch]:
    out = {}
    for i, r in enumerate(REGIONS):
        out[r] = replay_baseline_region(data.regions[r], data.storage, i, data.storage.soc_init[i])
    return out
