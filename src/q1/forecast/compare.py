# -*- coding: utf-8 -*-
"""
Smooth-24h 算法对比（测试集）
正式模型：SARIMA
对比：Ridge / RandomForest / XGBoost
- 三类任务同时输出
- 逐小时 Excel + 合图 R² / 残差
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb

    HAS_XGB = True
except Exception:
    HAS_XGB = False

import sys

from config import COMPARE_FIG, COMPARE_RES, DATA_DIR  # noqa: E402
from forecast.sarima import fit_sarima, metrics, persistence, pred_sarima  # noqa: E402

DATA = DATA_DIR
RES = COMPARE_RES
FIG = COMPARE_FIG
for d in [RES, FIG, FIG / "curves", FIG / "residuals", FIG / "metrics", FIG / "r2"]:
    d.mkdir(parents=True, exist_ok=True)

TYPES = ["RealTimeInference", "BatchInference", "AITraining"]
TYPE_CN = {"RealTimeInference": "实时推理", "BatchInference": "批量推理", "AITraining": "AI训练"}
TYPES_CN = [TYPE_CN[k] for k in TYPES]
SMOOTH = 24
OFFICIAL = "SARIMA"
ALGO_ORDER = ["SARIMA", "Ridge", "RandomForest", "XGBoost"]
LAGS = [1, 2, 3, 6, 12, 24, 48, 168]
RETRAIN_END, TEST_START, TEST_END = 2375, 2376, 2399
REFIT_EVERY = 36


def apply_white():
    mpl.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DengXian", "Arial"],
            "axes.unicode_minus": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFBFC",
            "savefig.facecolor": "#FFFFFF",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titleweight": "bold",
            "grid.color": "#E8EDF4",
        }
    )


def load_Y():
    w = pd.read_excel(DATA / "workload_trace.xlsx")
    hours = np.arange(2400)
    Y = {}
    for k in TYPES:
        raw = (
            w[w.TaskType == k]
            .groupby("ArrivalHour")["GPU_Demand"]
            .sum()
            .reindex(hours, fill_value=0)
            .to_numpy(float)
        )
        Y[k] = pd.Series(raw).rolling(SMOOTH, min_periods=1).mean().to_numpy(float)
    Y["Total"] = Y["RealTimeInference"] + Y["BatchInference"] + Y["AITraining"]
    return Y


def ma(arr, t, w):
    seg = arr[max(0, t - w) : t]
    return float(np.mean(seg)) if len(seg) else float(arr[0])


def feats(series, t, tot=None, others=None):
    hist = series[:t]
    f = [hist[-lag] if len(hist) >= lag else hist[0] for lag in LAGS]
    for w in (3, 6, 12, 24):
        seg = hist[-w:]
        f += [float(np.mean(seg)), float(np.std(seg)) if len(seg) > 1 else 0.0]
    m12, m24 = ma(series, t, 12), ma(series, t, 24)
    f += [m12, m24, hist[-1] / max(m24, 1e-6)]
    h, d = t % 24, (t // 24) % 7
    f += [
        h,
        d,
        np.sin(2 * np.pi * h / 24),
        np.cos(2 * np.pi * h / 24),
        np.sin(2 * np.pi * d / 7),
        np.cos(2 * np.pi * d / 7),
        hist[-1] - hist[-2] if len(hist) >= 2 else 0.0,
        hist[-1] - hist[-25] if len(hist) >= 25 else 0.0,
    ]
    if tot is not None:
        f += [float(tot[t - 1]), float(series[t - 1] / max(tot[t - 1], 1e-6)), ma(tot, t, 12)]
    if others:
        for arr in others:
            f.append(float(arr[t - 1]))
    return np.asarray(f, float)


def run_per_type_algo(Y, algo_name):
    hours = list(range(TEST_START, TEST_END + 1))
    preds = np.zeros((len(hours), 3))
    t0 = max(LAGS) + 1

    for j, k in enumerate(TYPES):
        series = Y[k]
        tot = Y["Total"]
        others = [Y[t] for t in TYPES if t != k]
        block_start = None
        ridge_model = None
        rf_model = None
        xgb_model = None
        scaler = None
        sarima_fit = None

        for i, t in enumerate(hours):
            if block_start is None or t >= block_start + REFIT_EVERY:
                block_start = t
                Xtr, ytr = [], []
                for tt in range(max(t0, t - 24 * 80), t):
                    Xtr.append(feats(series, tt, tot, others))
                    ytr.append(series[tt])
                Xtr, ytr = np.asarray(Xtr), np.asarray(ytr)
                sw = np.exp(-np.log(2) * np.arange(len(ytr))[::-1] / 72.0)
                scaler = StandardScaler().fit(Xtr)
                Xs = scaler.transform(Xtr)
                if algo_name == "Ridge":
                    ridge_model = Ridge(alpha=1.5).fit(Xs, ytr, sample_weight=sw)
                elif algo_name == "RandomForest":
                    rf_model = RandomForestRegressor(
                        n_estimators=400,
                        max_depth=14,
                        min_samples_leaf=3,
                        n_jobs=-1,
                        random_state=42,
                    ).fit(Xtr, ytr, sample_weight=sw)
                elif algo_name == "XGBoost" and HAS_XGB:
                    xgb_model = xgb.XGBRegressor(
                        n_estimators=400,
                        max_depth=4,
                        learning_rate=0.045,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        objective="reg:squarederror",
                        n_jobs=4,
                        random_state=42,
                    ).fit(Xtr, ytr, sample_weight=sw)
                elif algo_name == "SARIMA":
                    sarima_fit = fit_sarima(series[:t])

            x = feats(series, t, tot, others).reshape(1, -1)
            if algo_name == "SARIMA":
                p = pred_sarima(sarima_fit, t, series)
            elif algo_name == "Ridge":
                p = max(float(ridge_model.predict(scaler.transform(x))[0]), 0.0)
            elif algo_name == "RandomForest":
                p = max(float(rf_model.predict(x)[0]), 0.0)
            elif algo_name == "XGBoost":
                p = max(float(xgb_model.predict(x)[0]), 0.0)
            else:
                raise ValueError(algo_name)
            preds[i, j] = p
    return preds


def point_metrics(yt, yp):
    """单小时单序列点级指标（R² 单点无定义，记 NaN）。"""
    res = float(yt - yp)
    ae = abs(res)
    se = res**2
    return {
        "真实值": round(float(yt), 4),
        "预测值": round(float(yp), 4),
        "残差": round(res, 4),
        "绝对误差": round(ae, 4),
        "相对误差%": round(ae / max(abs(yt), 1.0) * 100, 4),
        "平方误差": round(se, 4),
        "RMSE": round(float(np.sqrt(se)), 4),
    }


def build_hourly_detail(y_true, y_pred, hours, algo):
    rows = []
    for i, t in enumerate(hours):
        row = {"Hour": int(t), "算法": algo}
        abs_errs, pct_errs, sq_errs = [], [], []
        for j, k in enumerate(TYPES):
            cn = TYPE_CN[k]
            pm = point_metrics(y_true[i, j], y_pred[i, j])
            for mk, mv in pm.items():
                row[f"{cn}_{mk}"] = mv
            abs_errs.append(pm["绝对误差"])
            pct_errs.append(pm["相对误差%"])
            sq_errs.append(pm["平方误差"])
        # 合计 GPU（三类求和）
        yt_tot = float(y_true[i].sum())
        yp_tot = float(y_pred[i].sum())
        pm_tot = point_metrics(yt_tot, yp_tot)
        for mk, mv in pm_tot.items():
            row[f"合计GPU_{mk}"] = mv
        row["三任务_宏平均绝对误差"] = round(float(np.mean(abs_errs)), 4)
        row["三任务_宏平均相对误差%"] = round(float(np.mean(pct_errs)), 4)
        row["三任务_宏平均平方误差"] = round(float(np.mean(sq_errs)), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def build_hourly_total_sheet(y_true, y_pred, hours, algo):
    """合计 GPU 逐小时专表。"""
    rows = []
    for i, t in enumerate(hours):
        yt = float(y_true[i].sum())
        yp = float(y_pred[i].sum())
        pm = point_metrics(yt, yp)
        rows.append({"Hour": int(t), "算法": algo, **pm})
    return pd.DataFrame(rows)


def build_summary(y_true, y_pred, algo):
    rows = []
    r2s = []
    for j, k in enumerate(TYPES):
        m = metrics(y_true[:, j], y_pred[:, j])
        r2s.append(m["R2"])
        rows.append({"算法": algo, "评估对象": TYPE_CN[k], **m})
    # 合计 GPU（24 小时序列整体回归指标）
    y_tot = y_true.sum(axis=1)
    p_tot = y_pred.sum(axis=1)
    rows.append({"算法": algo, "评估对象": "合计GPU(三任务求和)", **metrics(y_tot, p_tot)})
    rows.append(
        {
            "算法": algo,
            "评估对象": "三任务宏平均",
            "R2": round(float(np.mean(r2s)), 4),
            "MSE": round(float(np.mean([rows[i]["MSE"] for i in range(3)])), 4),
            "MAE": round(float(np.mean([rows[i]["MAE"] for i in range(3)])), 4),
            "MAPE": round(float(np.mean([rows[i]["MAPE"] for i in range(3)])), 4),
            "RMSE": round(float(np.mean([rows[i]["RMSE"] for i in range(3)])), 4),
        }
    )
    rows.append({"算法": algo, "评估对象": "池化72点(三任务展平)", **metrics(y_true.reshape(-1), y_pred.reshape(-1))})
    return pd.DataFrame(rows)


def build_test_overall_table(y_true, algo_preds, official):
    """测试集整体评估大表：算法 × 评估对象 × 全回归指标。"""
    rows = []
    eval_targets = [(TYPE_CN[k], lambda p, j=j: p[:, j]) for j, k in enumerate(TYPES)]
    eval_targets.append(("合计GPU(三任务求和)", lambda p: p.sum(axis=1)))
    for name, pred in algo_preds.items():
        for obj_name, get_series in eval_targets:
            yp = get_series(pred)
            yt = y_true.sum(axis=1) if obj_name.startswith("合计") else y_true[:, TYPES_CN.index(obj_name)]
            rows.append({"算法": name, "评估对象": obj_name, **metrics(yt, yp), "IsOfficial": name == official})
        r2s = [metrics(y_true[:, j], pred[:, j])["R2"] for j in range(3)]
        rows.append(
            {
                "算法": name,
                "评估对象": "三任务宏平均",
                "R2": round(float(np.mean(r2s)), 4),
                "MSE": round(float(np.mean([metrics(y_true[:, j], pred[:, j])["MSE"] for j in range(3)])), 4),
                "MAE": round(float(np.mean([metrics(y_true[:, j], pred[:, j])["MAE"] for j in range(3)])), 4),
                "MAPE": round(float(np.mean([metrics(y_true[:, j], pred[:, j])["MAPE"] for j in range(3)])), 4),
                "RMSE": round(float(np.mean([metrics(y_true[:, j], pred[:, j])["RMSE"] for j in range(3)])), 4),
                "IsOfficial": name == official,
            }
        )
    return pd.DataFrame(rows)


def plot_all(algo_preds, y_true, hours, official):
    apply_white()
    colors = {
        "SARIMA": "#DC2626",
        "Ridge": "#2563EB",
        "RandomForest": "#7C3AED",
        "XGBoost": "#059669",
    }
    algos = [a for a in ALGO_ORDER if a in algo_preds]

    met_rows = []
    for name in algos:
        for j, k in enumerate(TYPES):
            m = metrics(y_true[:, j], algo_preds[name][:, j])
            met_rows.append({"算法": name, "任务": TYPE_CN[k], **m})
        r2s = [metrics(y_true[:, j], algo_preds[name][:, j])["R2"] for j in range(3)]
        met_rows.append(
            {
                "算法": name,
                "任务": "整体(宏平均)",
                "R2": round(float(np.mean(r2s)), 4),
                "MAPE": round(float(np.mean([metrics(y_true[:, j], algo_preds[name][:, j])["MAPE"] for j in range(3)])), 4),
                "RMSE": np.nan,
                "MAE": np.nan,
                "MSE": np.nan,
            }
        )
    met = pd.DataFrame(met_rows)

    # R2 compare
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(3)
    wb = 0.18
    for i, name in enumerate(algos):
        vals = [float(met[(met.算法 == name) & (met.任务 == t)]["R2"].iloc[0]) for t in TYPES_CN]
        axes[0].bar(x + (i - len(algos) / 2 + 0.5) * wb, vals, width=wb, label=name, color=colors[name])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(TYPES_CN)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("分任务 R²")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    ov = met[met.任务 == "整体(宏平均)"].set_index("算法").reindex(algos)
    bar_cols = [colors[a] for a in algos]
    axes[1].barh(algos[::-1], ov.loc[algos[::-1], "R2"], color=bar_cols[::-1])
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("整体 R²（宏平均）")
    axes[1].set_title("算法整体 R²")
    axes[1].grid(True, axis="x", alpha=0.3)
    fig.suptitle(f"Smooth-24h 算法对比 · 正式模型 {official}", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / "r2" / "01_algo_R2_compare.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # heatmap
    piv = met[met.任务.isin(TYPES_CN)].pivot_table(index="算法", columns="任务", values="R2", aggfunc="first").reindex(algos)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    im = ax.imshow(piv.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1.0)
    ax.set_xticks(range(3))
    ax.set_xticklabels(TYPES_CN)
    ax.set_yticks(range(len(piv)))
    ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.set_title("算法 × 任务 R² 热力图")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG / "r2" / "02_algo_R2_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # combined residuals
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax, j, tcn in zip(axes, range(3), TYPES_CN):
        for name in algos:
            res = y_true[:, j] - algo_preds[name][:, j]
            lw = 2.6 if name == official else 1.2
            alpha = 1.0 if name == official else 0.65
            ax.plot(hours, res, lw=lw, alpha=alpha, color=colors[name], label=name)
        ax.axhline(0, color="#64748B", lw=1.2)
        ax.set_title(f"{tcn} · 全部算法残差合图")
        ax.grid(True, alpha=0.35)
        ax.set_ylabel("残差")
    axes[-1].set_xlabel("Hour (2376–2399)")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"全部算法残差合评（粗线=正式 {official}）", fontsize=13, y=1.04)
    fig.tight_layout()
    fig.savefig(FIG / "residuals" / "01_all_algo_residuals.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # official pred+resid
    off = algo_preds[official]
    fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex="col")
    for j, tcn in zip(range(3), TYPES_CN):
        axp, axr = axes[j, 0], axes[j, 1]
        m = metrics(y_true[:, j], off[:, j])
        axp.plot(hours, y_true[:, j], "o-", color="#0F172A", lw=2, ms=4, label="真实")
        axp.plot(hours, off[:, j], "s-", color="#DC2626", lw=1.8, ms=3.5, label="预测")
        axp.set_title(f"{tcn}  R²={m['R2']:.3f}  MAPE={m['MAPE']:.2f}%")
        axp.legend(frameon=False, fontsize=8)
        axp.grid(True, alpha=0.3)
        res = y_true[:, j] - off[:, j]
        axr.plot(hours, res, "o-", color="#1D4ED8", lw=1.4, ms=3.5)
        axr.axhline(0, color="#DC2626", lw=1)
        axr.set_title(f"{tcn} 残差  RMSE={m['RMSE']:.2f}")
        axr.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Hour")
    axes[-1, 1].set_xlabel("Hour")
    fig.suptitle(f"正式模型 {official} · 预测 + 残差", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / "curves" / "01_official_pred_resid.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 合计 GPU：所有对比模型 · 左预测右残差 · 一张图
    yt_tot = y_true.sum(axis=1)
    n_algo = len(algos)
    fig, axes = plt.subplots(n_algo, 2, figsize=(14, 3.2 * n_algo), sharex="col")
    if n_algo == 1:
        axes = np.array([axes])
    for i, name in enumerate(algos):
        yp_tot = algo_preds[name].sum(axis=1)
        m = metrics(yt_tot, yp_tot)
        res = yt_tot - yp_tot
        axp, axr = axes[i, 0], axes[i, 1]
        c = colors[name]
        axp.plot(hours, yt_tot, "o-", color="#0F172A", lw=2, ms=4, label="真实合计GPU")
        axp.plot(hours, yp_tot, "s-", color=c, lw=1.8, ms=3.5, label="预测合计GPU")
        axp.set_title(
            f"{name}  合计GPU预测  R²={m['R2']:.3f}  MAPE={m['MAPE']:.2f}%  RMSE={m['RMSE']:.2f}",
            fontweight="bold" if name == official else "normal",
        )
        axp.legend(frameon=False, fontsize=8, ncol=2)
        axp.grid(True, alpha=0.3)
        axp.set_ylabel("GPU")
        axr.plot(hours, res, "o-", color=c, lw=1.5, ms=3.5)
        axr.axhline(0, color="#DC2626", lw=1)
        axr.fill_between(hours, res, 0, alpha=0.12, color=c)
        axr.set_title(f"{name}  合计GPU残差  MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}")
        axr.grid(True, alpha=0.3)
        axr.set_ylabel("残差")
    axes[-1, 0].set_xlabel("Hour (2376–2399)")
    axes[-1, 1].set_xlabel("Hour (2376–2399)")
    fig.suptitle("全部对比模型 · 合计GPU（三任务求和）· 左预测 / 右残差", fontsize=14, y=1.002)
    fig.tight_layout()
    fig.savefig(FIG / "curves" / "03_all_algo_total_gpu_pred_resid.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / "residuals" / "02_all_algo_total_gpu_pred_resid.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 合计 GPU 叠加版：所有模型在一张图左预测右残差
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
    axes[0].plot(hours, yt_tot, "o-", color="#0F172A", lw=2.5, ms=5, label="真实合计GPU", zorder=10)
    for name in algos:
        yp_tot = algo_preds[name].sum(axis=1)
        m = metrics(yt_tot, yp_tot)
        lw = 2.4 if name == official else 1.3
        axes[0].plot(hours, yp_tot, "s-", color=colors[name], lw=lw, ms=3.5, label=f"{name} (R²={m['R2']:.3f})")
    axes[0].set_title("合计GPU · 全部模型预测")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylabel("GPU")
    for name in algos:
        res = yt_tot - algo_preds[name].sum(axis=1)
        lw = 2.4 if name == official else 1.3
        axes[1].plot(hours, res, "o-", color=colors[name], lw=lw, ms=3.5, label=name)
    axes[1].axhline(0, color="#64748B", lw=1.2)
    axes[1].set_title("合计GPU · 全部模型残差")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylabel("残差")
    axes[1].set_xlabel("Hour (2376–2399)")
    axes[0].set_xlabel("Hour (2376–2399)")
    fig.suptitle(f"合计GPU 全模型合图 · 正式模型 {official}", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / "curves" / "04_all_algo_total_gpu_overlay.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    return met


def main():
    print("=" * 72)
    print(f"Smooth-24 | Official={OFFICIAL} | Compare: Ridge / RandomForest / XGBoost")
    print("=" * 72)

    Y = load_Y()
    Y3 = np.column_stack([Y[k] for k in TYPES])
    hours = np.arange(TEST_START, TEST_END + 1)
    y_true = Y3[hours]

    algo_preds = {}
    run_list = ["SARIMA", "Ridge", "RandomForest"]
    if HAS_XGB:
        run_list.append("XGBoost")
    for name in run_list:
        print(f"  running {name} ...")
        algo_preds[name] = run_per_type_algo(Y, name)

    official = OFFICIAL
    print(f"\nOfficial algorithm = {official}")

    all_summary, all_hourly, all_hourly_total = [], [], []
    pred_wide = pd.DataFrame({"Hour": hours})
    resid_wide = pd.DataFrame({"Hour": hours})
    for j, k in enumerate(TYPES):
        pred_wide[f"真实_{TYPE_CN[k]}"] = y_true[:, j]
    pred_wide["真实_合计GPU"] = y_true.sum(axis=1)

    for name, pred in algo_preds.items():
        all_summary.append(build_summary(y_true, pred, name))
        all_hourly.append(build_hourly_detail(y_true, pred, hours, name))
        all_hourly_total.append(build_hourly_total_sheet(y_true, pred, hours, name))
        for j, cn in enumerate(TYPES_CN):
            pred_wide[f"{name}_预测_{cn}"] = pred[:, j]
            resid_wide[f"{name}_残差_{cn}"] = y_true[:, j] - pred[:, j]
        pred_wide[f"{name}_预测_合计GPU"] = pred.sum(axis=1)
        resid_wide[f"{name}_残差_合计GPU"] = y_true.sum(axis=1) - pred.sum(axis=1)

    summary_df = pd.concat(all_summary, ignore_index=True)
    hourly_df = pd.concat(all_hourly, ignore_index=True)
    hourly_total_df = pd.concat(all_hourly_total, ignore_index=True)
    overall_df = build_test_overall_table(y_true, algo_preds, official)
    met_df = overall_df.copy()
    met_df.rename(columns={"评估对象": "任务"}, inplace=True)

    off_pred = algo_preds[official]
    total_gpu_summary = metrics(y_true.sum(axis=1), off_pred.sum(axis=1))

    met_df.to_csv(RES / "测试集_算法对比指标.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(RES / "测试集_算法汇总.csv", index=False, encoding="utf-8-sig")
    hourly_df.to_csv(RES / "测试集_逐小时明细.csv", index=False, encoding="utf-8-sig")
    hourly_total_df.to_csv(RES / "测试集_合计GPU_逐小时.csv", index=False, encoding="utf-8-sig")
    overall_df.to_csv(RES / "测试集_整体评估大表.csv", index=False, encoding="utf-8-sig")
    pred_wide.to_csv(RES / "测试集_全部算法预测.csv", index=False, encoding="utf-8-sig")
    resid_wide.to_csv(RES / "测试集_全部算法残差.csv", index=False, encoding="utf-8-sig")

    pivot_src = overall_df[overall_df.评估对象 != "三任务宏平均"]
    with pd.ExcelWriter(RES / "Smooth24_算法对比_逐小时评价.xlsx", engine="openpyxl") as w:
        overall_df.to_excel(w, sheet_name="测试集整体评估", index=False)
        summary_df.to_excel(w, sheet_name="汇总指标", index=False)
        pd.DataFrame(
            [{"正式模型": official, "平滑窗口": f"Smooth-{SMOOTH}h", **total_gpu_summary, "说明": "合计GPU=三任务GPU求和"}]
        ).to_excel(w, sheet_name="SARIMA_合计GPU整体", index=False)
        hourly_total_df[hourly_total_df.算法 == official].to_excel(w, sheet_name="SARIMA_合计GPU逐小时", index=False)
        hourly_total_df.to_excel(w, sheet_name="全部算法_合计GPU逐小时", index=False)
        hourly_df[hourly_df.算法 == official].to_excel(w, sheet_name="SARIMA_逐小时全指标", index=False)
        hourly_df.to_excel(w, sheet_name="全部算法_逐小时全指标", index=False)
        pred_wide.to_excel(w, sheet_name="全部算法预测", index=False)
        resid_wide.to_excel(w, sheet_name="全部算法残差", index=False)
        pivot_src.pivot_table(index="算法", columns="评估对象", values="R2", aggfunc="first").to_excel(w, sheet_name="透视R2")
        pivot_src.pivot_table(index="算法", columns="评估对象", values="MAPE", aggfunc="first").to_excel(w, sheet_name="透视MAPE")
        pivot_src.pivot_table(index="算法", columns="评估对象", values="RMSE", aggfunc="first").to_excel(w, sheet_name="透视RMSE")
        pivot_src.pivot_table(index="算法", columns="评估对象", values="MAE", aggfunc="first").to_excel(w, sheet_name="透视MAE")
        pivot_src.pivot_table(index="算法", columns="评估对象", values="MSE", aggfunc="first").to_excel(w, sheet_name="透视MSE")

    plot_all(algo_preds, y_true, hours, official)

    report = f"""# Smooth-24h 算法对比报告

## 正式模型：SARIMA
## 对比算法：Ridge / RandomForest / XGBoost

{summary_df[summary_df.算法 == official].to_markdown(index=False)}

## 输出
- `results/forecast_smooth24_algo_compare/Smooth24_算法对比_逐小时评价.xlsx`
- `figures/forecast_smooth24_algo_compare/`
"""
    (RES / "Q1_Smooth24_算法对比报告.md").write_text(report, encoding="utf-8")
    (RES / "summary.json").write_text(
        json.dumps({"official": official, "algorithms": list(algo_preds.keys()), "total_gpu_sarima": total_gpu_summary, "metrics": overall_df.to_dict(orient="records")}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== 测试集整体评估 ===")
    print(overall_df.to_string(index=False))
    print(f"\n=== SARIMA 合计GPU 测试集整体 ===")
    print(pd.DataFrame([total_gpu_summary]))
    print(f"\nOfficial: {official}")
    print(RES)


if __name__ == "__main__":
    main()
