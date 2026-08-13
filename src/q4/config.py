# -*- coding: utf-8 -*-
"""问题4 · 多区域算—储—电协同优化 — 全局配置."""
from pathlib import Path

Q_DIR = Path(__file__).resolve().parent
SRC_ROOT = Q_DIR.parent
PROJ_ROOT = SRC_ROOT.parent
DATA_DIR = PROJ_ROOT / "data"
OUT_ROOT = PROJ_ROOT / "outputs" / "q4"
PKG_ROOT = OUT_ROOT
RES_DIR = OUT_ROOT / "results"
FIG_DIR = OUT_ROOT / "figures"
DOC_DIR = PROJ_ROOT / "docs"
Q2_SRC = SRC_ROOT / "q2"
Q3_SRC = SRC_ROOT / "q3"

for d in (RES_DIR, FIG_DIR, DOC_DIR):
    d.mkdir(parents=True, exist_ok=True)

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
REGION_IDX = {r: i for i, r in enumerate(REGIONS)}
TASK_TYPES = ["RealTimeInference", "BatchInference", "AITraining"]

MAIN_END = 2399
SETTLEMENT = 2406
N_HOURS = SETTLEMENT + 1
COST_SCALE = 1e8

CARBON_SCENARIOS = {
    "Loose": {"cap_factor": None, "storage_w_carbon": 0.15},
    "Medium": {"cap_factor": 0.85, "storage_w_carbon": 0.35},
    "Strict": {"cap_factor": 0.65, "storage_w_carbon": 0.65},
}

PRICING_SCENARIOS = {
    "TOU_Original": "original",
    "Flat_Average": "flat",
    "Carbon_Linked": "carbon_linked",
}

RE_SCENARIOS = {
    "Baseline": {"scale": 1.0, "volatility": 0.0},
    "High_Volatility": {"scale": 1.0, "volatility": 0.28},
    "Low_RE": {"scale": 0.72, "volatility": 0.0},
}

PRESET_POLICIES = {
    "Cost_First": {
        "w_cost": 0.50, "w_carbon": 0.12, "w_renewable": 0.15, "w_latency": 0.08,
        "w_migration": 0.10, "gc_keep": 0.82, "peak_discharge": 0.08, "mig_min_gain": 0.015,
    },
    "Carbon_First": {
        "w_cost": 0.10, "w_carbon": 0.48, "w_renewable": 0.22, "w_latency": 0.05,
        "w_migration": 0.08, "gc_keep": 0.55, "peak_discharge": 0.18, "mig_min_gain": 0.006,
    },
    "Balanced": {
        "w_cost": 0.26, "w_carbon": 0.26, "w_renewable": 0.20, "w_latency": 0.08,
        "w_migration": 0.12, "gc_keep": 0.68, "peak_discharge": 0.14, "mig_min_gain": 0.010,
    },
    "Peak_Shave": {
        "w_cost": 0.22, "w_carbon": 0.22, "w_renewable": 0.18, "w_latency": 0.06,
        "w_migration": 0.14, "gc_keep": 0.75, "peak_discharge": 0.26, "mig_min_gain": 0.008,
    },
    "Migration_Aware": {
        "w_cost": 0.15, "w_carbon": 0.38, "w_renewable": 0.22, "w_latency": 0.05,
        "w_migration": 0.15, "gc_keep": 0.62, "peak_discharge": 0.16, "mig_min_gain": 0.005,
    },
}

MOEAD_POP = 12
MOEAD_GEN = 8
MOEAD_NEIGHBOR = 3
MOEAD_T = 20

FIG_DPI = 360
THEME = {
    "bg": "#FFFFFF",
    "text": "#1E293B",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "cost": "#2563EB",
    "carbon": "#059669",
    "latency": "#DC2626",
    "qos": "#D97706",
    "re": "#0D9488",
    "peak": "#7C3AED",
    "proposed": "#0891B2",
    "baseline": "#94A3B8",
}

REGION_COLORS = {
    "RegionA": "#2563EB",
    "RegionB": "#0891B2",
    "RegionC": "#059669",
    "RegionD": "#D97706",
    "RegionE": "#DC2626",
    "RegionF": "#7C3AED",
}

REGION_CN = {
    "RegionA": "东部高负荷A",
    "RegionB": "东部综合B",
    "RegionC": "东部边缘C",
    "RegionD": "西部算力D",
    "RegionE": "光伏富集E",
    "RegionF": "风电富集F",
}

POLICY_COLORS = {
    "Cost_First": "#2563EB",
    "Carbon_First": "#059669",
    "Balanced": "#0891B2",
    "Peak_Shave": "#7C3AED",
    "Migration_Aware": "#E11D48",
    "MOEA_D_Best": "#DC2626",
}
