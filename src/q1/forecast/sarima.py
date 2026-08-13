# -*- coding: utf-8 -*-
"""
SARIMA × Smooth-6/12/24 对比
- 正式模型 SARIMA，三种平滑窗口
- 合计GPU 整体：左预测 / 右残差 合图
- 测试集逐小时 + 整体指标 Excel
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

import sys

from config import DATA_DIR, FORECAST_FIG, FORECAST_RES  # noqa: E402

DATA = DATA_DIR
RES = FORECAST_RES
FIG = FORECAST_FIG
for d in [RES, FIG, FIG / "curves", FIG / "residuals", FIG / "metrics"]:
    d.mkdir(parents=True, exist_ok=True)

TYPES = ["RealTimeInference", "BatchInference", "AITraining"]
TYPE_CN = {"RealTimeInference": "实时推理", "BatchInference": "批量推理", "AITraining": "AI训练"}
TYPES_CN = [TYPE_CN[k] for k in TYPES]
SMOOTHS = [6, 12, 24]
COLORS = {6: "#2563EB", 12: "#059669", 24: "#DC2626"}
TEST_START, TEST_END = 2376, 2399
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


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    return {
        "R2": round(float(r2_score(y_true, y_pred)), 4) if len(np.unique(y_true)) > 1 else np.nan,
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE": float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1.0))) * 100),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def load_raw():
    w = pd.read_excel(DATA / "workload_trace.xlsx")
    hours = np.arange(2400)
    raw = np.zeros((2400, 3), float)
    for j, k in enumerate(TYPES):
        raw[:, j] = (
            w[w.TaskType == k]
            .groupby("ArrivalHour")["GPU_Demand"]
            .sum()
            .reindex(hours, fill_value=0)
            .to_numpy(float)
        )
    return raw


def smooth_Y(raw, win):
    Y = {}
    for j, k in enumerate(TYPES):
        Y[k] = pd.Series(raw[:, j]).rolling(win, min_periods=1).mean().to_numpy(float)
    Y["Total"] = Y["RealTimeInference"] + Y["BatchInference"] + Y["AITraining"]
    return Y


def persistence(s, t):
    return float(s[t - 1])


def fit_sarima(hist):
    y = hist[-24 * 35 :] if len(hist) > 24 * 35 else hist
    try:
        return SARIMAX(
            y,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 1, 24),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=40, method="lbfgs")
    except Exception:
        try:
            return SARIMAX(
                y,
                order=(1, 0, 0),
                seasonal_order=(0, 1, 1, 24),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=40)
        except Exception:
            return None


def pred_sarima(fit, t, s):
    if fit is None:
        return persistence(s, t)
    try:
        train_len = len(fit.model.endog)
        window = s[max(0, t - train_len) : t]
        if len(window) < train_len:
            window = np.pad(window, (train_len - len(window), 0), mode="edge")
        return max(float(np.asarray(fit.apply(window, refit=False).forecast(1))[0]), 0.0)
    except Exception:
        return persistence(s, t)


def run_sarima(Y):
    hours = list(range(TEST_START, TEST_END + 1))
    preds = np.zeros((len(hours), 3))
    for j, k in enumerate(TYPES):
        series = Y[k]
        block_start = None
        sarima_fit = None
        for i, t in enumerate(hours):
            if block_start is None or t >= block_start + REFIT_EVERY:
                block_start = t
                sarima_fit = fit_sarima(series[:t])
            preds[i, j] = pred_sarima(sarima_fit, t, series)
    return preds


def build_hourly_total(y_true, y_pred, hours, smooth):
    rows = []
    for i, t in enumerate(hours):
        yt, yp = float(y_true[i].sum()), float(y_pred[i].sum())
        res = yt - yp
        ae = abs(res)
        rows.append(
            {
                "Hour": int(t),
                "Smooth": smooth,
                "真实_合计GPU": round(yt, 4),
                "预测_合计GPU": round(yp, 4),
                "残差_合计GPU": round(res, 4),
                "绝对误差": round(ae, 4),
                "相对误差%": round(ae / max(abs(yt), 1.0) * 100, 4),
                "平方误差": round(res**2, 4),
                "RMSE": round(float(np.sqrt(res**2)), 4),
            }
        )
    return pd.DataFrame(rows)


def plot_smooth_compare(store, hours):
    apply_white()
    n = len(SMOOTHS)

    # 1) 分平滑：每行左预测右残差（合计GPU）
    fig, axes = plt.subplots(n, 2, figsize=(14, 3.6 * n), sharex="col")
    for i, sm in enumerate(SMOOTHS):
        yt = store[sm]["y_true"].sum(axis=1)
        yp = store[sm]["pred"].sum(axis=1)
        m = metrics(yt, yp)
        res = yt - yp
        c = COLORS[sm]
        axp, axr = axes[i, 0], axes[i, 1]
        axp.plot(hours, yt, "o-", color="#0F172A", lw=2, ms=4, label="真实合计GPU")
        axp.plot(hours, yp, "s-", color=c, lw=1.8, ms=3.5, label="SARIMA预测")
        axp.set_title(f"Smooth-{sm}h · 合计GPU预测  R²={m['R2']:.3f}  MAPE={m['MAPE']:.2f}%  RMSE={m['RMSE']:.2f}")
        axp.legend(frameon=False, fontsize=8)
        axp.grid(True, alpha=0.3)
        axp.set_ylabel("GPU")
        axr.plot(hours, res, "o-", color=c, lw=1.5, ms=3.5)
        axr.axhline(0, color="#DC2626", lw=1)
        axr.fill_between(hours, res, 0, alpha=0.12, color=c)
        axr.set_title(f"Smooth-{sm}h · 合计GPU残差  MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}")
        axr.grid(True, alpha=0.3)
        axr.set_ylabel("残差")
    axes[-1, 0].set_xlabel("Hour (2376–2399)")
    axes[-1, 1].set_xlabel("Hour (2376–2399)")
    fig.suptitle("SARIMA · Smooth-6/12/24 · 合计GPU · 左预测 / 右残差", fontsize=14, y=1.002)
    fig.tight_layout()
    fig.savefig(FIG / "curves" / "01_sarima_smooth_total_gpu_pred_resid.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / "residuals" / "01_sarima_smooth_total_gpu_pred_resid.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2) 三平滑叠加：一张图左预测右残差
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
    for sm in SMOOTHS:
        yt = store[sm]["y_true"].sum(axis=1)
        yp = store[sm]["pred"].sum(axis=1)
        m = metrics(yt, yp)
        c = COLORS[sm]
        if sm == SMOOTHS[0]:
            axes[0].plot(hours, yt, "o-", color="#0F172A", lw=2.5, ms=5, label="真实合计GPU", zorder=10)
        axes[0].plot(hours, yp, "s-", color=c, lw=1.8, ms=3.5, label=f"S{sm} (R²={m['R2']:.3f})")
        axes[1].plot(hours, yt - yp, "o-", color=c, lw=1.5, ms=3.5, label=f"Smooth-{sm}h")
    axes[0].set_title("合计GPU · SARIMA 三平滑预测")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylabel("GPU")
    axes[1].axhline(0, color="#64748B", lw=1.2)
    axes[1].set_title("合计GPU · SARIMA 三平滑残差")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylabel("残差")
    for ax in axes:
        ax.set_xlabel("Hour (2376–2399)")
    fig.suptitle("SARIMA 平滑窗口对比 · 合计GPU 整体", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / "curves" / "02_sarima_smooth_total_gpu_overlay.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 3) 分任务 + 合计 各平滑 2x2 网格（S24 为主展示）
    for sm in SMOOTHS:
        yt3 = store[sm]["y_true"]
        yp3 = store[sm]["pred"]
        fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex="col")
        targets = TYPES_CN + ["合计GPU"]
        for r, name in enumerate(targets):
            axp, axr = axes[r, 0], axes[r, 1]
            if name == "合计GPU":
                yt, yp = yt3.sum(axis=1), yp3.sum(axis=1)
            else:
                j = TYPES_CN.index(name)
                yt, yp = yt3[:, j], yp3[:, j]
            m = metrics(yt, yp)
            res = yt - yp
            c = COLORS[sm]
            axp.plot(hours, yt, "o-", color="#0F172A", lw=2, ms=3.5, label="真实")
            axp.plot(hours, yp, "s-", color=c, lw=1.6, ms=3, label="预测")
            axp.set_title(f"{name}  R²={m['R2']:.3f}  MAPE={m['MAPE']:.2f}%")
            axp.legend(frameon=False, fontsize=7)
            axp.grid(True, alpha=0.3)
            axr.plot(hours, res, "o-", color=c, lw=1.3, ms=3)
            axr.axhline(0, color="#DC2626", lw=1)
            axr.set_title(f"{name} 残差  RMSE={m['RMSE']:.2f}")
            axr.grid(True, alpha=0.3)
        axes[-1, 0].set_xlabel("Hour")
        axes[-1, 1].set_xlabel("Hour")
        fig.suptitle(f"SARIMA · Smooth-{sm}h · 全任务+合计GPU · 左预测/右残差", fontsize=13)
        fig.tight_layout()
        fig.savefig(FIG / "curves" / f"S{sm}_sarima_all_tasks_pred_resid.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    # 4) R2 bar for total GPU across smooths
    fig, ax = plt.subplots(figsize=(8, 4))
    r2s = [metrics(store[sm]["y_true"].sum(axis=1), store[sm]["pred"].sum(axis=1))["R2"] for sm in SMOOTHS]
    mapes = [metrics(store[sm]["y_true"].sum(axis=1), store[sm]["pred"].sum(axis=1))["MAPE"] for sm in SMOOTHS]
    bars = ax.bar([f"Smooth-{s}h" for s in SMOOTHS], r2s, color=[COLORS[s] for s in SMOOTHS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("合计GPU R²")
    ax.set_title("SARIMA · 合计GPU 测试集 R²")
    for b, r, mp in zip(bars, r2s, mapes):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.02, f"R²={r:.3f}\nMAPE={mp:.2f}%", ha="center", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "metrics" / "01_sarima_smooth_total_r2.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=" * 72)
    print("SARIMA × Smooth-6/12/24 | 合计GPU 整体预测+残差")
    print("=" * 72)
    raw = load_raw()
    hours = np.arange(TEST_START, TEST_END + 1)
    store = {}
    all_hourly, all_summary = [], []

    for sm in SMOOTHS:
        print(f"\n>>> Smooth-{sm}h SARIMA ...")
        Y = smooth_Y(raw, sm)
        pred = run_sarima(Y)
        y_true = np.column_stack([Y[k][hours] for k in TYPES])
        store[sm] = {"y_true": y_true, "pred": pred, "Y": Y}

        # 分任务 + 合计 汇总
        for j, k in enumerate(TYPES):
            m = metrics(y_true[:, j], pred[:, j])
            all_summary.append({"Smooth": sm, "评估对象": TYPE_CN[k], **m})
        m_tot = metrics(y_true.sum(axis=1), pred.sum(axis=1))
        all_summary.append({"Smooth": sm, "评估对象": "合计GPU(三任务求和)", **m_tot})
        r2s = [metrics(y_true[:, j], pred[:, j])["R2"] for j in range(3)]
        all_summary.append(
            {
                "Smooth": sm,
                "评估对象": "三任务宏平均",
                "R2": round(float(np.mean(r2s)), 4),
                "MSE": round(float(np.mean([metrics(y_true[:, j], pred[:, j])["MSE"] for j in range(3)])), 4),
                "MAE": round(float(np.mean([metrics(y_true[:, j], pred[:, j])["MAE"] for j in range(3)])), 4),
                "MAPE": round(float(np.mean([metrics(y_true[:, j], pred[:, j])["MAPE"] for j in range(3)])), 4),
                "RMSE": round(float(np.mean([metrics(y_true[:, j], pred[:, j])["RMSE"] for j in range(3)])), 4),
            }
        )
        all_hourly.append(build_hourly_total(y_true, pred, hours, sm))
        print(f"  TotalGPU R2={m_tot['R2']:.4f}  MAPE={m_tot['MAPE']:.2f}%  RMSE={m_tot['RMSE']:.2f}")

    summary_df = pd.DataFrame(all_summary)
    hourly_df = pd.concat(all_hourly, ignore_index=True)

    pred_wide = pd.DataFrame({"Hour": hours})
    resid_wide = pd.DataFrame({"Hour": hours})
    for sm in SMOOTHS:
        yt = store[sm]["y_true"]
        yp = store[sm]["pred"]
        pred_wide[f"S{sm}_真实_合计GPU"] = yt.sum(axis=1)
        pred_wide[f"S{sm}_预测_合计GPU"] = yp.sum(axis=1)
        resid_wide[f"S{sm}_残差_合计GPU"] = yt.sum(axis=1) - yp.sum(axis=1)
        for j, cn in enumerate(TYPES_CN):
            pred_wide[f"S{sm}_真实_{cn}"] = yt[:, j]
            pred_wide[f"S{sm}_预测_{cn}"] = yp[:, j]
            resid_wide[f"S{sm}_残差_{cn}"] = yt[:, j] - yp[:, j]

    summary_df.to_csv(RES / "SARIMA_多平滑_测试集汇总.csv", index=False, encoding="utf-8-sig")
    hourly_df.to_csv(RES / "SARIMA_多平滑_合计GPU逐小时.csv", index=False, encoding="utf-8-sig")
    pred_wide.to_csv(RES / "SARIMA_多平滑_预测.csv", index=False, encoding="utf-8-sig")
    resid_wide.to_csv(RES / "SARIMA_多平滑_残差.csv", index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(RES / "SARIMA_Smooth6_12_24_评价.xlsx", engine="openpyxl") as w:
        summary_df.to_excel(w, sheet_name="测试集整体评估", index=False)
        hourly_df.to_excel(w, sheet_name="合计GPU逐小时", index=False)
        pred_wide.to_excel(w, sheet_name="全部预测", index=False)
        resid_wide.to_excel(w, sheet_name="全部残差", index=False)
        summary_df[summary_df.评估对象 == "合计GPU(三任务求和)"].to_excel(w, sheet_name="合计GPU整体", index=False)
        summary_df.pivot_table(index="Smooth", columns="评估对象", values="R2", aggfunc="first").to_excel(w, sheet_name="透视R2")
        summary_df.pivot_table(index="Smooth", columns="评估对象", values="MAPE", aggfunc="first").to_excel(w, sheet_name="透视MAPE")

    plot_smooth_compare(store, hours)

    report = f"""# SARIMA × Smooth-6/12/24 报告

## 模型
SARIMA，三种平滑窗口对比

## 合计GPU 测试集整体
{summary_df[summary_df.评估对象 == '合计GPU(三任务求和)'].to_markdown(index=False)}

## 图
- `figures/forecast_sarima_smooth_compare/curves/01_sarima_smooth_total_gpu_pred_resid.png`
- `figures/forecast_sarima_smooth_compare/curves/02_sarima_smooth_total_gpu_overlay.png`
"""
    (RES / "Q1_SARIMA_多平滑对比报告.md").write_text(report, encoding="utf-8")
    (RES / "summary.json").write_text(
        json.dumps(
            {
                "model": "SARIMA",
                "smooths": SMOOTHS,
                "total_gpu": summary_df[summary_df.评估对象 == "合计GPU(三任务求和)"].to_dict(orient="records"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== 合计GPU 整体 ===")
    print(summary_df[summary_df.评估对象 == "合计GPU(三任务求和)"].to_string(index=False))
    print(RES)


if __name__ == "__main__":
    main()
