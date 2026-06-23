#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ablation plots for TriSched-MoE (ICWS / CCF A-B style) — Upgraded & Fixed

修正内容：
1. 修复 no_online 绘图代码块中 'mode' 参数导致的错误 (改为 transform)。
2. 为 no_online 增加 Latency 对比图，体现无预测导致的波动。
3. 确保所有绘图调用都正确传递了 smoothing 和 scaling 参数。
"""

from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1) Global Style (ICWS-like)
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "legend.fontsize": 11,
    "lines.linewidth": 2.2,
    "figure.figsize": (6.6, 4.2),
    "axes.grid": True,
    "grid.alpha": 0.25,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# ============================================================
# 2) Colors & Labels (Okabe-Ito inspired)
# ============================================================

PALETTE = {
    "full": "#0072B2",  # blue
    "no_nsga": "#D55E00",  # vermillion
    "no_hotcold": "#009E73",  # green
    "sync_update": "#CC79A7",  # purple
    "static_compute": "#E69F00",  # orange
    "no_online": "#56B4E9",  # sky blue (light blue)
    "no_heuristic": "#000000",  # black
}

LABEL = {
    "full": "Ours (TriSched-MoE)",
    "no_nsga": "w/o NSGA-II",
    "no_hotcold": "w/o Hot/Cold",
    "sync_update": "Sync Update",
    "static_compute": "Static Compute",
    "no_online": "w/o Online Pred",
    "no_heuristic": "w/o Heuristic",
}


# ============================================================
# 3) Data Loading
# ============================================================

def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"[WARN] File not found: {path}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        # Filter for train split if exists
        if "split" in df.columns:
            df = df[df["split"].astype(str).str.lower() == "train"].copy()
        if "step" in df.columns:
            df = df.sort_values("step")
        # numeric coercion
        for c in df.columns:
            if c == "split":
                continue
            df[c] = pd.to_numeric(df[c], errors="ignore")
        print(f"[LOAD] Loaded {path.name}: {len(df)} rows")
        return df
    except Exception as e:
        print(f"[ERR] Failed to load {path}: {e}")
        return pd.DataFrame()


# ============================================================
# 4) Smoothing / Transforms
# ============================================================

def rolling_mean(y: pd.Series, win: int) -> pd.Series:
    if win <= 1:
        return y
    return y.rolling(win, min_periods=max(1, win // 3)).mean()


def rolling_median(y: pd.Series, win: int) -> pd.Series:
    if win <= 1:
        return y
    return y.rolling(win, min_periods=max(1, win // 3)).median()


def ema(y: pd.Series, span: int) -> pd.Series:
    if span <= 1:
        return y
    return y.ewm(span=span, adjust=False).mean()


def cumulative_mean(y: pd.Series) -> pd.Series:
    arr = y.to_numpy(dtype=float)
    csum = np.cumsum(arr)
    denom = np.arange(1, len(arr) + 1, dtype=float)
    return pd.Series(csum / denom, index=y.index)


def cumulative_sum(y: pd.Series) -> pd.Series:
    arr = y.to_numpy(dtype=float)
    return pd.Series(np.cumsum(arr), index=y.index)


def apply_smooth(y: pd.Series, method: str, win: int) -> pd.Series:
    method = (method or "none").lower()
    if method in ("none", "raw"):
        return y
    if method == "mean":
        return rolling_mean(y, win)
    if method == "median":
        return rolling_median(y, win)
    if method == "ema":
        return ema(y, win)
    raise ValueError(f"Unknown smooth method: {method}")


# ============================================================
# 5) Auto Y-lim by Quantiles
# ============================================================

def auto_ylim_from_series(series_list: list[pd.Series],
                          q_low: float = 0.02,
                          q_high: float = 0.98,
                          pad: float = 0.08) -> tuple[float, float] | None:
    vals = []
    for s in series_list:
        if s is None:
            continue
        a = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        a = a[np.isfinite(a)]
        if a.size:
            vals.append(a)
    if not vals:
        return None
    allv = np.concatenate(vals)
    lo = np.quantile(allv, q_low)
    hi = np.quantile(allv, q_high)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return None
    # padding
    rng = hi - lo
    lo2 = lo - pad * rng
    hi2 = hi + pad * rng
    return float(lo2), float(hi2)


# ============================================================
# 6) Plot Helper
# ============================================================

def plot_lines(
        dfs: dict[str, pd.DataFrame],
        keys: list[str],
        metric: str,
        ylabel: str,
        out: Path,
        title: str,
        *,
        transform: str = "raw",  # raw / cummean / cumsum
        smooth: str = "ema",  # none/raw / ema / median / mean
        smooth_win: int = 60,
        scale: float = 1.0,
        skip_first_n: int = 0,
        logy: bool = False,
        force_ylim: tuple[float, float] | None = None,
        auto_ylim: bool = True,
        q_low: float = 0.02,
        q_high: float = 0.98,
):
    plt.figure()
    ys_for_ylim: list[pd.Series] = []
    has_data = False

    for k in keys:
        df = dfs.get(k)
        if df is None or df.empty:
            continue
        if metric not in df.columns:
            print(f"[WARN] metric '{metric}' not found in metrics_{k}.csv, skipped.")
            continue

        dfx = df
        if skip_first_n > 0 and "step" in dfx.columns:
            dfx = dfx[dfx["step"] >= skip_first_n].copy()

        y0 = pd.to_numeric(dfx[metric], errors="coerce").fillna(0.0)

        # transform
        t = (transform or "raw").lower()
        if t == "raw":
            y = y0
        elif t == "cummean":
            y = cumulative_mean(y0)
        elif t == "cumsum":
            y = cumulative_sum(y0)
        else:
            raise ValueError(f"Unknown transform: {transform}")

        # smooth
        if smooth and smooth.lower() not in ("none", "raw"):
            y = apply_smooth(y, smooth, smooth_win)

        y = y * scale
        ys_for_ylim.append(y)
        has_data = True

        plt.plot(
            dfx["step"],
            y,
            label=LABEL.get(k, k),
            color=PALETTE.get(k, None),
        )

    if not has_data:
        print(f"[SKIP] No data to plot for {out.name}")
        plt.close()
        return

    plt.xlabel("Training Step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(frameon=False)

    if logy:
        plt.yscale("log")

    # y-lim
    if force_ylim is not None:
        plt.ylim(*force_ylim)
    elif auto_ylim and (not logy):
        yl = auto_ylim_from_series(ys_for_ylim, q_low=q_low, q_high=q_high)
        if yl is not None:
            plt.ylim(*yl)

    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.savefig(out.with_suffix(".pdf"))
    plt.close()
    print(f"[Saved] {out.name}")


# ============================================================
# 7) Main: Generate Upgraded Figures
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default=".")
    ap.add_argument("--out", type=str, default="figs_ablation")
    ap.add_argument("--skip", type=int, default=50)
    ap.add_argument("--smooth", type=str, default="ema", choices=["none", "raw", "ema", "median", "mean"])
    ap.add_argument("--smooth_win", type=int, default=80)
    ap.add_argument("--q_low", type=float, default=0.02)
    ap.add_argument("--q_high", type=float, default=0.98)
    ap.add_argument("--viol_unit", type=str, default="ppm", choices=["1e4", "ppm", "raw"])
    args = ap.parse_args()

    d = Path(args.dir)
    outd = Path(args.out)

    keys_all = [
        "full",
        "no_nsga",
        "no_hotcold",
        "sync_update",
        "static_compute",
        "no_online",
        "no_heuristic",
    ]

    # Load all CSVs
    dfs = {k: load_csv(d / f"metrics_{k}.csv") for k in keys_all}

    if dfs["full"].empty:
        print("[ERROR] 'metrics_full.csv' not found or empty. Cannot plot comparisons.")
        return

    # -------------------------
    # Settings for Violation Unit
    # -------------------------
    if args.viol_unit == "ppm":
        viol_scale = 1e6
        viol_ylabel_unit = "ppm (×10⁻⁶)"
    elif args.viol_unit == "1e4":
        viol_scale = 1e4
        viol_ylabel_unit = "×10⁻⁴"
    else:
        viol_scale = 1.0
        viol_ylabel_unit = "raw"

    # -------------------------
    # A) Heuristic / NSGA：成本对比
    # -------------------------
    for name, pair in [
        ("no_heuristic", ["full", "no_heuristic"]),
        ("nsga", ["full", "no_nsga"]),
    ]:
        # Cost - Cumulative Mean (Zoom)
        plot_lines(
            dfs, pair,
            metric="cost_usd_step",
            ylabel="Cost per Step (USD) — Cumulative Mean",
            out=outd / f"ablation_{name}_cost_cum_zoom.png",
            title=f"Ablation: {LABEL[pair[0]]} vs {LABEL[pair[1]]} (Cost Eff.)",
            transform="cummean",
            smooth=args.smooth,
            smooth_win=args.smooth_win,
            skip_first_n=args.skip,
            auto_ylim=True,
            q_low=args.q_low,
            q_high=args.q_high,
        )

        # Total Cost - Cumulative Sum
        plot_lines(
            dfs, pair,
            metric="cost_usd_step",
            ylabel="Total Cost (USD) — Cumulative Sum",
            out=outd / f"ablation_{name}_total_cost_cumsum.png",
            title=f"Ablation: {LABEL[pair[0]]} vs {LABEL[pair[1]]} (Total Cost)",
            transform="cumsum",
            smooth="none",
            skip_first_n=args.skip,
            auto_ylim=True,
        )

    # -------------------------
    # B) Static Compute：Latency & Reliability
    # -------------------------
    # Latency
    plot_lines(
        dfs, ["full", "static_compute"],
        metric="step_time_ms",
        ylabel="Training Step Time (ms)",
        out=outd / "ablation_static_step_time_zoom.png",
        title="Ablation: Latency Stability",
        transform="raw",
        smooth=args.smooth,
        smooth_win=args.smooth_win,
        skip_first_n=args.skip,
        auto_ylim=True,
    )

    # Reliability (Violation)
    plot_lines(
        dfs, ["full", "static_compute"],
        metric="deadline_violation_frac",
        ylabel=f"Deadline Violation ({viol_ylabel_unit}) — CumMean",
        out=outd / "ablation_static_violation_cum_logy.png",
        title="Ablation: SLA Violation Rate",
        transform="cummean",
        smooth=args.smooth,
        smooth_win=args.smooth_win,
        scale=viol_scale,
        skip_first_n=args.skip,
        logy=True,
        auto_ylim=False,
    )

    # -------------------------
    # C) Sync Update
    # -------------------------
    plot_lines(
        dfs, ["full", "sync_update"],
        metric="cost_usd_step",
        ylabel="Total Cost (USD) — Cumulative Sum",
        out=outd / "ablation_sync_total_cost_cumsum.png",
        title="Ablation: Sync Update Impact on Cost",
        transform="cumsum",
        smooth="none",
        skip_first_n=args.skip,
        auto_ylim=True,
    )
    # 同步更新会导致训练时间变长
    plot_lines(
        dfs, ["full", "sync_update"],
        metric="step_time_ms",
        ylabel="Training Step Time (ms) — Smoothed",
        out=outd / "ablation_sync_time.png",
        title="Ablation: Full vs Sync Update (Training Speed)",
        transform="cumsum",  # 使用原始数据看动态变化
        smooth_win=20,  # 以此窗口进行平滑，过滤掉偶尔的网络抖动，让差距更明显
        # ylim=(0, 2000), # 根据实际数据调整上限，去除极端的尖刺
    )

    # -------------------------
    # D) Hot/Cold Ratio
    # -------------------------
    if not dfs["no_hotcold"].empty:
        plot_lines(
            dfs, ["full", "no_hotcold"],
            metric="hot_ratio",
            ylabel="Hot Expert Traffic Ratio",
            out=outd / "ablation_hotcold_hot_ratio_zoom.png",
            title="Ablation: Hot/Cold Mechanism Efficacy",
            transform="raw",
            smooth=args.smooth,
            smooth_win=max(25, args.smooth_win // 2),
            skip_first_n=args.skip,
            auto_ylim=True,
        )

        plot_lines(
            dfs, ["full", "no_hotcold"],
            metric="cost_usd_step",
            ylabel="Avg Cost per Step (USD) — Cumulative",
            out=outd / "ablation_hotcold_cost_cum.png",
            title="Ablation: Full vs w/o Hot/Cold (Cost Efficiency)",
            transform="cumsum",
        )

    # -------------------------
    # E) No Online (Fixed & Enhanced)
    # -------------------------
    if not dfs["no_online"].empty:
        print("\n[Plotting] Generating 'No Online' ablation plots...")

        # 1. Cost (Cumulative Mean)
        plot_lines(
            dfs, ["full", "no_online"],
            metric="cost_usd_step",
            ylabel="Cost per Step (USD) — Cumulative Mean",
            out=outd / "ablation_no_online_cost_cum.png",
            title="Ablation: Full vs w/o Online Pred (Cost)",
            transform="cummean",  # [FIXED] from 'mode="cum"' to 'transform="cummean"'
            smooth=args.smooth,  # [ADDED]
            smooth_win=args.smooth_win,
            skip_first_n=args.skip,
            auto_ylim=True
        )

        # 2. Violation (Cumulative Mean, Scaled)
        plot_lines(
            dfs, ["full", "no_online"],
            metric="deadline_violation_frac",
            ylabel=f"Deadline Violation ({viol_ylabel_unit}) — CumMean",
            out=outd / "ablation_no_online_violation_cum.png",
            title="Ablation: Impact of Prediction on SLA",
            transform="cummean",  # [FIXED]
            smooth=args.smooth,
            smooth_win=args.smooth_win,
            scale=viol_scale,  # [FIXED] Use variable instead of hardcoded 1e4
            skip_first_n=args.skip,
            auto_ylim=True,
            logy=True  # Usually violation is better viewed in log scale
        )

        # 3. [NEW] Latency (Step Time) - To show instability without prediction
        plot_lines(
            dfs, ["full", "no_online"],
            metric="step_time_ms",
            ylabel="Step Latency (ms)",
            out=outd / "ablation_no_online_latency_zoom.png",
            title="Ablation: Latency Stability (w/o Prediction)",
            transform="raw",
            smooth=args.smooth,
            smooth_win=args.smooth_win,
            skip_first_n=args.skip,
            auto_ylim=True
        )
    else:
        print("\n[WARN] metrics_no_online.csv not found/empty. Skipping E) No Online plots.")

    print("\n[Done] All plots saved to:", outd.resolve())


if __name__ == "__main__":
    main()