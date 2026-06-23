#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Comparison plots across baselines vs Full method.

Generates:
- step_time_ms (training efficiency)
- acc_top5
- loss
- cost_usd_step (economic cost)
- inv_queue_ms (resource utilization / congestion)
- deadline_violation_frac (stability)

Default includes:
full + baseline_round_robin + baseline_greedy + baseline_random + baseline_static + baseline_bsp + baseline_ssp + baseline_asp

Outputs: ./figs_compare/*.png (and .pdf if --pdf)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


COLORS = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#000000", "#F0E442"
]
LINESTYLES = ["-", "--", "-.", ":", "-", "--", "-.", ":"]

LABEL_MAP = {
    "full": "TriSched-MoE (Full)",
    "baseline_round_robin": "Round-Robin",
    "baseline_greedy": "Greedy (min RTT)",
    "baseline_random": "Random",
    "baseline_static": "Static",
    "baseline_bsp": "BSP",
    "baseline_ssp": "SSP",
    "baseline_asp": "ASP",
}

def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "split" in df.columns:
        df = df[df["split"].astype(str).str.lower() == "train"].copy()
    df = df.sort_values("step")
    for c in df.columns:
        if c in ("split",):
            continue
        df[c] = pd.to_numeric(df[c], errors="ignore")
    return df

def smooth(series: pd.Series, win: int) -> pd.Series:
    if win <= 1:
        return series
    return series.rolling(win, min_periods=max(1, win//3)).mean()

def savefig(out: Path, pdf: bool):
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    if pdf:
        plt.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()

def plot_metric(dfs: dict[str, pd.DataFrame], metric: str, out: Path, title: str,
                win: int = 15, pdf: bool = False, y_label: str | None = None, ylim: tuple[float,float] | None = None):
    plt.figure(figsize=(7.6, 4.4))
    for i, (k, df) in enumerate(dfs.items()):
        if metric not in df.columns:
            continue
        c = COLORS[i % len(COLORS)]
        ls = LINESTYLES[i % len(LINESTYLES)]
        label = LABEL_MAP.get(k, k)
        plt.plot(df["step"], smooth(df[metric], win), label=label, linewidth=2.0, color=c, linestyle=ls)

    plt.xlabel("Training step")
    plt.ylabel(y_label or metric)
    plt.title(title)
    if ylim:
        plt.ylim(*ylim)
    plt.grid(True, alpha=0.25)
    plt.legend(frameon=False, ncols=2, fontsize=9)
    savefig(out, pdf)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default=".", help="Directory containing metrics_*.csv")
    ap.add_argument("--out", type=str, default="figs_compare", help="Output directory")
    ap.add_argument("--smooth", type=int, default=15, help="Rolling mean window for line charts")
    ap.add_argument("--pdf", action="store_true", help="Also save PDF")
    ap.add_argument("--skip", type=int, default=0, help="Skip first N steps (warmup)")
    ap.add_argument("--only", type=str, default="", help="Comma-separated keys to plot (override defaults)")
    args = ap.parse_args()

    d = Path(args.dir)
    outd = Path(args.out)

    default_keys = [
        "full",
        "baseline_round_robin",
        "baseline_greedy",
        "baseline_random",
        "baseline_static",
        "baseline_bsp",
        "baseline_ssp",
        "baseline_asp",
    ]
    keys = [k.strip() for k in args.only.split(",") if k.strip()] if args.only else default_keys

    dfs = {}
    missing = []
    for k in keys:
        p = d / f"metrics_{k}.csv"
        if not p.exists():
            missing.append(k)
            continue
        df = load_csv(p)
        if args.skip > 0:
            df = df[df["step"] >= args.skip].copy()
        dfs[k] = df

    if not dfs:
        raise FileNotFoundError(f"No metrics files found under {d.resolve()} for keys={keys}")
    if missing:
        print(f"[WARN] missing files (skipped): {missing}")

    plot_metric(dfs, "step_time_ms", outd / "compare_step_time_ms.png",
                "Training Efficiency: Step Time (ms)", win=args.smooth, pdf=args.pdf, y_label="step_time_ms")
    plot_metric(dfs, "acc_top5", outd / "compare_acc_top5.png",
                "Model Quality: Top-5 Accuracy", win=args.smooth, pdf=args.pdf, y_label="acc_top5")
    plot_metric(dfs, "loss", outd / "compare_loss.png",
                "Model Quality: Training Loss", win=args.smooth, pdf=args.pdf, y_label="loss")

    plot_metric(dfs, "cost_usd_step", outd / "compare_cost_usd_step.png",
                "Economic Cost: Cost per Step (USD)", win=args.smooth, pdf=args.pdf, y_label="cost_usd_step")

    plot_metric(dfs, "inv_queue_ms", outd / "compare_inv_queue_ms.png",
                "Resource Utilization: Queueing Delay (ms)", win=args.smooth, pdf=args.pdf, y_label="inv_queue_ms")

    plot_metric(dfs, "deadline_violation_frac", outd / "compare_deadline_violation.png",
                "System Stability: Deadline Violation Fraction", win=args.smooth, pdf=args.pdf,
                y_label="deadline_violation_frac", ylim=(0.0, 1.0))

    print(f"[OK] Comparison figures saved to: {outd.resolve()}")

if __name__ == "__main__":
    main()
