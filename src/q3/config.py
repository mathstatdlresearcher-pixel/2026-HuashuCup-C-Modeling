# -*- coding: utf-8 -*-
"""问题3 · 储能协同优化 — 全局配置."""
from pathlib import Path

Q_DIR = Path(__file__).resolve().parent
SRC_ROOT = Q_DIR.parent
PROJ_ROOT = SRC_ROOT.parent
DATA_DIR = PROJ_ROOT / "data"
OUT_ROOT = PROJ_ROOT / "outputs" / "q3"
PKG_ROOT = OUT_ROOT
RES_DIR = OUT_ROOT / "results"
FIG_DIR = OUT_ROOT / "figures"
DOC_DIR = PROJ_ROOT / "docs"

for d in (RES_DIR, FIG_DIR, DOC_DIR):
    d.mkdir(parents=True, exist_ok=True)

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
REGION_IDX = {r: i for i, r in enumerate(REGIONS)}

MAIN_END = 2399
CLOSURE_START = 2400
SETTLEMENT = 2406
N_HOURS = SETTLEMENT + 1  # 0..2406

COST_SCALE = 1e8

# 多目标权重
W_CARBON = 0.35
W_PEAK_GP = 800.0  # 峰值网购惩罚 (CNY/MW 量级)

# 分区协同策略（Proposed）：西部减碳 + 东部削峰
REGION_STRATEGY = {
    "RegionA": (0.90, 0.04),
    "RegionB": (0.88, 0.05),
    "RegionC": (0.86, 0.05),
    "RegionD": (0.40, 0.10),
    "RegionE": (0.84, 0.26),
    "RegionF": (0.88, 0.28),
}

# 对比算法：全区统一参数（无分区协同，保守削峰）
UNIFORM_STRATEGY = {r: (0.86, 0.06) for r in REGIONS}

# 全局默认（未指定分区时）
DEFAULT_GC_KEEP = 0.60
DEFAULT_PEAK_DISCHARGE = 0.12

FIG_DPI = 360
THEME = {
    "bg": "#FFFFFF",
    "text": "#1E293B",
    "muted": "#64748B",
    "baseline": "#94A3B8",
    "optimized": "#0891B2",
    "rose": "#E11D48",
    "amber": "#D97706",
    "teal": "#0D9488",
}

METHOD_COLORS = {
    "Baseline": "#94A3B8",
    "GC-Only": "#A78BFA",
    "Peak-Only": "#F59E0B",
    "LP-MinCost": "#64748B",
    "Uniform-Rule": "#94A3B8",
    "Proposed": "#0891B2",
}

REGION_COLORS = {
    "RegionA": "#2563EB",
    "RegionB": "#0891B2",
    "RegionC": "#059669",
    "RegionD": "#D97706",
    "RegionE": "#DC2626",
    "RegionF": "#7C3AED",
}
