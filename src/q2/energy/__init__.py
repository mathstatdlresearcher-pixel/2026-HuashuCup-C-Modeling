# -*- coding: utf-8 -*-
"""附件1 统一能量结算（问题2 · 储能项=0）."""
from __future__ import annotations

from typing import Dict, Tuple

from config import COST_SCALE


def settle_hour(
    total_load: float,
    available_re: float,
    price: float,
    sell_price: float,
    carbon_intensity: float,
    sell_limit: float,
    max_grid_import: float,
    discharge: float = 0.0,
    renewable_charge: float = 0.0,
    grid_charge: float = 0.0,
) -> Dict[str, float]:
    tl = float(max(0.0, total_load))
    re = float(max(0.0, available_re))
    dp = float(max(0.0, discharge))
    rc = float(max(0.0, renewable_charge))
    gc = float(max(0.0, grid_charge))
    cp = rc + gc
    sell_cap = float(max(0.0, sell_limit))

    re_after_rc = max(0.0, re - rc)
    used = min(tl, re_after_rc)
    remain = re_after_rc - used
    grid_sell = min(remain, sell_cap)
    curt = remain - grid_sell
    grid_purchase = max(0.0, tl + gc - used - dp)

    buy_cost = grid_purchase * float(price)
    sell_rev = grid_sell * float(sell_price)
    net_cost = buy_cost - sell_rev
    eta_num = used + rc + grid_sell

    return {
        "Total_Load_MW": tl,
        "AvailableRenewable_MW": re,
        "UsedRenewable_MW": used,
        "RenewableCharge_MW": rc,
        "GridCharge_MW": gc,
        "ChargePower_MW": cp,
        "DischargePower_MW": dp,
        "GridSell_MW": grid_sell,
        "Curtailment_MW": curt,
        "GridPurchase_MW": grid_purchase,
        "NetGridImport_MW": grid_purchase - grid_sell,
        "CarbonEmission_tCO2": grid_purchase * float(carbon_intensity),
        "BuyCost_CNY": buy_cost,
        "SellRev_CNY": sell_rev,
        "Cost_CNY": net_cost,
        "Cost_scaled": net_cost / COST_SCALE,
        "BuyCost_scaled": buy_cost / COST_SCALE,
        "SellRev_scaled": sell_rev / COST_SCALE,
        "eta_numerator_MWh": eta_num,
        "balance_residual": (grid_purchase + re + dp) - (tl + cp + grid_sell + curt),
        "grid_import_violation": max(0.0, grid_purchase - float(max_grid_import)),
    }


def settle_delta(
    old_tl: float,
    new_tl: float,
    available_re: float,
    price: float,
    sell_price: float,
    carbon_intensity: float,
    sell_limit: float,
    max_grid_import: float,
) -> Tuple[float, float, float, float]:
    a = settle_hour(old_tl, available_re, price, sell_price, carbon_intensity, sell_limit, max_grid_import)
    b = settle_hour(new_tl, available_re, price, sell_price, carbon_intensity, sell_limit, max_grid_import)
    return (
        b["Cost_scaled"] - a["Cost_scaled"],
        b["CarbonEmission_tCO2"] - a["CarbonEmission_tCO2"],
        b["Curtailment_MW"] - a["Curtailment_MW"],
        b["eta_numerator_MWh"] - a["eta_numerator_MWh"],
    )


def carbon_price_index(
    price: float,
    carbon: float,
    renewable: float,
    w_price: float = 0.4,
    w_carbon: float = 0.4,
    w_re: float = 0.2,
    price_ref: float = 500.0,
    carbon_ref: float = 0.5,
    re_ref: float = 100.0,
) -> float:
    """联合碳-价-新能源信号（越低越适合放置弹性任务）."""
    p_norm = float(price) / max(price_ref, 1e-9)
    c_norm = float(carbon) / max(carbon_ref, 1e-9)
    r_norm = 1.0 - min(float(renewable) / max(re_ref, 1e-9), 1.0)
    return w_price * p_norm + w_carbon * c_norm + w_re * r_norm
