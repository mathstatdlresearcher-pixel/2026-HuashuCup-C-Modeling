# -*- coding: utf-8 -*-
"""Plotly 交互图 — 白底 · HTML + PNG(360dpi)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import (
    FIG_DPI,
    INTERACTIVE_DIR,
    MAIN_END,
    REGION_CN,
    REGION_COLORS,
    REGION_GEO,
    REGIONS,
    TASK_CN,
    TASK_COLORS,
    THEME,
)
from viz.sankey import make_migration_sankey_figure

# Plotly scale → 约等于 360dpi（96dpi 基准）
_PLOTLY_SCALE = FIG_DPI / 96.0


def _white_layout(title: str, height: int = 600) -> dict:
    return dict(
        title=dict(text=title, font=dict(color=THEME["text"], size=16)),
        template="plotly_white",
        paper_bgcolor=THEME["bg"],
        plot_bgcolor=THEME["panel"],
        font=dict(color=THEME["text"], family="Microsoft YaHei, SimHei, Arial"),
        height=height,
        margin=dict(l=60, r=40, t=70, b=50),
    )


def _save_dual(fig: go.Figure, stem: str, width: int = 1400, height: int = 800):
    """同时导出 HTML 与 PNG."""
    html_path = INTERACTIVE_DIR / f"{stem}.html"
    png_path = INTERACTIVE_DIR / f"{stem}.png"
    fig.write_html(str(html_path), include_plotlyjs="cdn", full_html=True)
    try:
        fig.write_image(str(png_path), width=width, height=height, scale=_PLOTLY_SCALE)
        print(f"  [html+png] {stem}.html / {stem}.png ({FIG_DPI}dpi)")
    except Exception as e:
        print(f"  [html] {stem}.html  (png skipped: {e})")
    return html_path


def build_master_dashboard(base_m: Dict, carb_m: Dict, hourly_c: pd.DataFrame, sched_c: pd.DataFrame):
    h = hourly_c[hourly_c["Hour"] <= MAIN_END].copy()
    h["Day"] = h["Hour"] // 24
    daily = h.groupby("Day").agg(
        SellRev=("SellRev_CNY", "sum"),
        UsedRE=("UsedRenewable_MW", "sum"),
        Curtail=("Curtailment_MW", "sum"),
    ).reset_index()

    fig = make_subplots(
        rows=3,
        cols=2,
        specs=[[{"type": "indicator"}, {"type": "indicator"}], [{"colspan": 2}, None], [{"type": "xy"}, {"type": "domain"}]],
        subplot_titles=("AI售电归因变化", "AI碳减排", "日售电收益", "分区利用率", "任务类型分布"),
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    sell_delta = carb_m["AI_attr_sell_CNY"] - base_m["AI_attr_sell_CNY"]
    save_carbon = base_m["AI_attr_carbon_tCO2"] - carb_m["AI_attr_carbon_tCO2"]

    fig.add_trace(
        go.Indicator(
            mode="number+delta",
            value=sell_delta,
            number={"prefix": "¥", "valueformat": ".2e"},
            delta={"reference": 0},
            title={"text": "AI售电归因变化"},
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Indicator(
            mode="number+delta",
            value=save_carbon,
            number={"suffix": " tCO2"},
            title={"text": "AI碳减排"},
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=daily["Day"], y=daily["SellRev"] / 1e8,
            mode="lines", fill="tozeroy", name="售电收益",
            line=dict(color=THEME["teal"], width=2.5),
        ),
        row=2, col=1,
    )
    reg = h.groupby("Region", group_keys=False).apply(
        lambda g: (g["UsedRenewable_MW"].sum() + g["GridSell_MW"].sum()) / max(g["AvailableRenewable_MW"].sum(), 1e-9),
        include_groups=False,
    ).reindex(REGIONS)
    fig.add_trace(
        go.Bar(
            x=[REGION_CN[r] for r in REGIONS], y=reg.values * 100,
            marker_color=[REGION_COLORS[r] for r in REGIONS], name="利用率",
        ),
        row=3, col=1,
    )
    tt = sched_c.groupby("TaskType").size().reindex(list(TASK_CN.keys())).fillna(0)
    fig.add_trace(
        go.Pie(
            labels=[TASK_CN[t] for t in tt.index], values=tt.values,
            marker=dict(colors=[TASK_COLORS[t] for t in tt.index]), hole=0.45,
        ),
        row=3, col=2,
    )

    fig.update_layout(**_white_layout("问题2 · 碳感知调度 · 交互式总览", height=920), showlegend=False)
    return _save_dual(fig, "dashboard_master", width=1500, height=920)


def build_migration_network(sched: pd.DataFrame, lat_ms: np.ndarray):
    mig = sched[sched["Migrated"] == 1]
    if len(mig) == 0:
        fig = go.Figure()
        fig.add_annotation(text="无迁移任务", showarrow=False, font=dict(size=20, color=THEME["text"]))
        fig.update_layout(**_white_layout("跨区迁移网络图"))
        return _save_dual(fig, "migration_network", width=1100, height=620)

    od = mig.groupby(["SourceRegion", "ExecRegion"]).size().reset_index(name="Count")
    edge_traces = []
    max_c = od["Count"].max()
    for _, row in od.iterrows():
        s, d = row["SourceRegion"], row["ExecRegion"]
        if s == d:
            continue
        x0, y0 = REGION_GEO[s]
        x1, y1 = REGION_GEO[d]
        w = row["Count"]
        edge_traces.append(
            go.Scatter(
                x=[x0, x1, None], y=[y0, y1, None], mode="lines",
                line=dict(width=1 + 4 * w / max_c, color=REGION_COLORS.get(s, "#94A3B8")),
                hoverinfo="text", text=f"{REGION_CN[s]}→{REGION_CN[d]}: {int(w)}", showlegend=False,
            )
        )
    node_trace = go.Scatter(
        x=[REGION_GEO[r][0] for r in REGIONS],
        y=[REGION_GEO[r][1] for r in REGIONS],
        mode="markers+text",
        text=[REGION_CN[r] for r in REGIONS],
        textposition="top center",
        marker=dict(size=28, color=[REGION_COLORS[r] for r in REGIONS], line=dict(width=2, color="#334155")),
    )
    fig = go.Figure(data=edge_traces + [node_trace])
    fig.update_layout(
        **_white_layout(f"跨区迁移网络图（{len(mig)} 次）", height=640),
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
    )
    return _save_dual(fig, "migration_network", width=1200, height=640)


def build_pareto_interactive(pareto_df: pd.DataFrame, front_df: Optional[pd.DataFrame] = None):
    fig = px.scatter_3d(
        pareto_df,
        x="AI_attr_cost_CNY", y="AI_attr_carbon_tCO2", z="renewable_utilization",
        color="migration_rate", size="n_migrations",
        hover_data=["w_cost", "w_carbon", "w_renewable", "mean_latency_ms"],
        color_continuous_scale="Plasma",
        title="多目标权重扫描 · 3D Pareto 前沿",
    )
    if front_df is not None and len(front_df):
        fig.add_trace(
            go.Scatter3d(
                x=front_df["AI_attr_cost_CNY"], y=front_df["AI_attr_carbon_tCO2"],
                z=front_df["renewable_utilization"], mode="markers",
                marker=dict(size=12, color=THEME["teal"], symbol="diamond"),
                name="Pareto非支配解",
            )
        )
    fig.update_layout(**_white_layout("多目标权重扫描 · 3D Pareto 前沿", height=760))
    return _save_dual(fig, "pareto_3d_interactive", width=1300, height=760)


def build_energy_heatmap(hourly: pd.DataFrame):
    h = hourly[hourly["Hour"] <= MAIN_END].copy()
    h["HoD"] = h["Hour"] % 24
    mat = h.groupby(["Region", "HoD"])["UsedRenewable_MW"].mean().unstack("HoD").reindex(REGIONS)
    fig = go.Figure(
        data=go.Heatmap(
            z=mat.values, x=list(range(24)), y=[REGION_CN[r] for r in REGIONS],
            colorscale="Viridis", colorbar=dict(title="MW"),
        )
    )
    fig.update_layout(**_white_layout("新能源直接消纳 · 区域×小时 热力图", height=500), xaxis_title="Hour of Day")
    return _save_dual(fig, "renewable_heatmap", width=1300, height=500)


def build_timeline_utilization(hourly: pd.DataFrame):
    h = hourly[hourly["Hour"] <= MAIN_END].copy()
    fig = go.Figure()
    for r in REGIONS:
        sub = h[h["Region"] == r]
        fig.add_trace(
            go.Scatter(
                x=sub["Hour"], y=sub["Utilization"], mode="lines",
                name=REGION_CN[r], line=dict(width=1.2, color=REGION_COLORS[r]),
            )
        )
    fig.update_layout(
        **_white_layout("六区域 GPU 利用率时序", height=540),
        xaxis_title="Hour", yaxis_title="Utilization", hovermode="x unified",
    )
    return _save_dual(fig, "utilization_timeline", width=1400, height=540)


def build_sankey_migration(sched: pd.DataFrame):
    fig = make_migration_sankey_figure(sched)
    if fig is None:
        return None
    return _save_dual(fig, "migration_sankey", width=1200, height=680)


def build_radar_comparison(base_m: Dict, carb_m: Dict):
    cats = ["AI电费↓", "AI碳排↓", "利用率↑", "售电↑", "时延↓", "迁移↓"]
    b = np.array([
        base_m["AI_attr_cost_CNY"] / 1e8, base_m["AI_attr_carbon_tCO2"] / 1e3,
        base_m["renewable_utilization"] * 100, base_m["F1_sell_scaled"],
        base_m["mean_latency_ms"], base_m["migration_rate"] * 100,
    ])
    c = np.array([
        carb_m["AI_attr_cost_CNY"] / 1e8, carb_m["AI_attr_carbon_tCO2"] / 1e3,
        carb_m["renewable_utilization"] * 100, carb_m["F1_sell_scaled"],
        carb_m["mean_latency_ms"], carb_m["migration_rate"] * 100,
    ])
    mx = np.maximum(b, c)
    mx[mx < 1e-9] = 1.0
    b_n, c_n = b / mx, c / mx
    for i in [0, 1, 4, 5]:
        b_n[i], c_n[i] = 1 - b_n[i], 1 - c_n[i]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=list(b_n) + [b_n[0]], theta=cats + [cats[0]], name="基线", line=dict(color=THEME["rose"], width=2), fill="toself", opacity=0.25))
    fig.add_trace(go.Scatterpolar(r=list(c_n) + [c_n[0]], theta=cats + [cats[0]], name="碳感知", line=dict(color=THEME["teal"], width=2), fill="toself", opacity=0.25))
    fig.update_layout(
        **_white_layout("多指标雷达对比（归一化）", height=580),
        polar=dict(radialaxis=dict(visible=True, range=[0, 1], gridcolor=THEME["grid"])),
        showlegend=True,
    )
    return _save_dual(fig, "radar_comparison", width=900, height=580)


def build_all_interactive(
    base_pack: Dict,
    carb_pack: Dict,
    lat: np.ndarray,
    pareto_df: Optional[pd.DataFrame] = None,
    front_df: Optional[pd.DataFrame] = None,
):
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    bm, cm = base_pack["metrics"], carb_pack["metrics"]
    hc, sched = cm["hourly"], carb_pack["sched"]
    print(f"[viz-interactive] generating HTML+PNG ({FIG_DPI}dpi, white bg) ...")
    build_master_dashboard(bm, cm, hc, sched)
    build_migration_network(sched, lat)
    build_energy_heatmap(hc)
    build_timeline_utilization(hc)
    build_sankey_migration(sched)
    build_radar_comparison(bm, cm)
    if pareto_df is not None and len(pareto_df):
        build_pareto_interactive(pareto_df, front_df)
    print("[viz-interactive] done.")
