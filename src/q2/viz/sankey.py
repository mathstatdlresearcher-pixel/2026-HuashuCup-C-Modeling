# -*- coding: utf-8 -*-
"""跨区迁移 Sankey — 三源 · 三任务 · 六目标 · 右上任务图例."""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go

from config import REGION_CN, REGION_COLORS, REGIONS, TASK_CN, TASK_COLORS, TASK_TYPES, THEME

_COL_X = (0.14, 0.50, 0.86)
# sankey 节点 y(0~1) → 纸面 y（与 margin 对齐）
_PY = dict(lo=0.14, hi=0.78)


def _to_paper(y: float) -> float:
    return _PY["lo"] + y * (_PY["hi"] - _PY["lo"])


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _lighten(hex_color: str, mix: float = 0.50) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"#{int(r + (255 - r) * mix):02x}{int(g + (255 - g) * mix):02x}{int(b + (255 - b) * mix):02x}"


def _even_y(n: int, top: float = 0.92, bottom: float = 0.08) -> List[float]:
    if n <= 0:
        return []
    if n == 1:
        return [0.5]
    step = (top - bottom) / (n - 1)
    return [bottom + i * step for i in range(n)]


def prepare_migration_sankey(sched: pd.DataFrame) -> Optional[Dict]:
    mig = sched[sched["Migrated"] == 1].copy()
    if len(mig) == 0:
        return None

    st = mig.groupby(["SourceRegion", "TaskType"]).size().reset_index(name="Count")
    te = mig.groupby(["TaskType", "ExecRegion"]).size().reset_index(name="Count")

    # 固定结构：3 个有迁移的源区 + 3 任务类型 + 6 执行区
    active_src = [r for r in REGIONS if (mig["SourceRegion"] == r).any()]
    si = {r: i for i, r in enumerate(active_src)}
    ti = {t: i for i, t in enumerate(TASK_TYPES)}
    ei = {r: i for i, r in enumerate(REGIONS)}

    n1, n2, n3 = len(active_src), len(TASK_TYPES), len(REGIONS)
    o2, o3 = n1, n1 + n2

    colors: List[str] = []
    colors += [_lighten(REGION_COLORS[r]) for r in active_src]
    colors += [TASK_COLORS[t] for t in TASK_TYPES]
    colors += [REGION_COLORS[r] for r in REGIONS]

    xs = [_COL_X[0]] * n1 + [_COL_X[1]] * n2 + [_COL_X[2]] * n3
    ys = _even_y(n1) + _even_y(n2) + _even_y(n3)

    src, tgt, val, lcol, ltip = [], [], [], [], []
    mv = max(int(st["Count"].max()), int(te["Count"].max()), 1) if len(st) else 1

    for _, row in st.iterrows():
        s, t, v = row["SourceRegion"], row["TaskType"], int(row["Count"])
        if s not in si:
            continue
        src.append(si[s])
        tgt.append(o2 + ti[t])
        val.append(v)
        lcol.append(_rgba(TASK_COLORS[t], 0.35 + 0.40 * v / mv))
        ltip.append(f"{REGION_CN[s]} → {TASK_CN[t]}")

    for _, row in te.iterrows():
        t, e, v = row["TaskType"], row["ExecRegion"], int(row["Count"])
        src.append(o2 + ti[t])
        tgt.append(o3 + ei[e])
        val.append(v)
        lcol.append(_rgba(TASK_COLORS[t], 0.35 + 0.40 * v / mv))
        ltip.append(f"{TASK_CN[t]} → {REGION_CN[e]}")

    return dict(
        colors=colors, xs=xs, ys=ys,
        src=src, tgt=tgt, val=val, lcol=lcol, ltip=ltip,
        active_src=active_src,
    )


def _side_label(fig: go.Figure, x: float, y_trace: float, text: str, anchor: str):
    fig.add_annotation(
        x=x, y=_to_paper(y_trace), xref="paper", yref="paper",
        text=text, showarrow=False, xanchor=anchor, yanchor="middle",
        font=dict(size=13, color="#334155", family="Microsoft YaHei, SimHei, Arial"),
    )


def _add_legend_topright(fig: go.Figure):
    x0, y1 = 0.775, 0.995
    row_h = 0.030
    y0 = y1 - 0.022 - row_h * len(TASK_TYPES)
    fig.add_shape(
        type="rect", xref="paper", yref="paper",
        x0=x0, y0=y0, x1=0.995, y1=y1,
        line=dict(color="#E2E8F0", width=1), fillcolor="#FFFFFF",
    )
    fig.add_annotation(
        x=x0 + 0.012, y=y1 - 0.008, xref="paper", yref="paper",
        text="<b>任务类型</b>", showarrow=False, xanchor="left", yanchor="top",
        font=dict(size=12, color="#334155"),
    )
    for i, t in enumerate(TASK_TYPES):
        y = y1 - 0.028 - i * row_h
        fig.add_shape(
            type="rect", xref="paper", yref="paper",
            x0=x0 + 0.012, y0=y - 0.008, x1=x0 + 0.048, y1=y + 0.008,
            fillcolor=TASK_COLORS[t], line=dict(color="#334155", width=1),
        )
        fig.add_annotation(
            x=x0 + 0.055, y=y, xref="paper", yref="paper",
            text=TASK_CN[t], showarrow=False, xanchor="left", yanchor="middle",
            font=dict(size=11, color="#475569"),
        )


def make_migration_sankey_figure(sched: pd.DataFrame) -> Optional[go.Figure]:
    p = prepare_migration_sankey(sched)
    if p is None:
        return None

    fig = go.Figure(
        go.Sankey(
            arrangement="fixed",
            node=dict(
                pad=40, thickness=16,
                line=dict(color="#FFFFFF", width=2.5),
                label=[""] * len(p["colors"]),
                color=p["colors"], x=p["xs"], y=p["ys"],
            ),
            link=dict(
                source=p["src"], target=p["tgt"], value=p["val"],
                color=p["lcol"], hovertemplate="%{customdata}<extra></extra>",
                customdata=p["ltip"],
            ),
        )
    )

    fig.update_layout(
        title=dict(
            text="<b>跨区迁移流向</b>",
            x=0.22, y=0.98, xanchor="center", yanchor="top",
            font=dict(size=20, color=THEME["text"], family="Microsoft YaHei, SimHei, Arial"),
        ),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=720, width=1200,
        margin=dict(l=180, r=195, t=30, b=40),
    )

    # 列名（在图例下方）
    for x, lb in zip(_COL_X, ("源区", "任务类型", "执行区")):
        fig.add_annotation(
            x=x, y=0.865, xref="paper", yref="paper", text=f"<b>{lb}</b>",
            showarrow=False, font=dict(size=13, color="#64748B"),
        )

    n1 = len(p["active_src"])
    n2 = len(TASK_TYPES)
    ys1 = _even_y(n1)
    ys2 = _even_y(n2)
    ys3 = _even_y(len(REGIONS))

    # 源区（3 个出发点）
    for i, r in enumerate(p["active_src"]):
        _side_label(fig, 0.008, ys1[i], REGION_CN[r], "left")

    # 执行区（6 个目标）— 中间任务类型靠节点颜色 + 右上 legend，不再贴字
    for i, r in enumerate(REGIONS):
        _side_label(fig, 0.992, ys3[i], REGION_CN[r], "right")

    _add_legend_topright(fig)

    return fig
