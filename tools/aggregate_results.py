import argparse
import os
import re
import glob
import pandas as pd
import numpy as np


def parse_meta(path: str):
    name = os.path.basename(path)

    seed_match = re.search(r"seed(\d+)", name)
    seed = int(seed_match.group(1)) if seed_match else -1

    if name.startswith("metrics_baseline_"):
        exp_type = "baseline"
        method = name.replace("metrics_baseline_", "").split("_seed")[0]
    else:
        exp_type = "ablation"
        method = name.replace("metrics_", "").split("_seed")[0]

    tag = ""
    m = re.search(r"seed\d+_(.+)\.csv", name)
    if m:
        tag = m.group(1)

    return exp_type, method, seed, tag


def summarize_file(path: str):
    df = pd.read_csv(path)
    if df.empty:
        return None

    exp_type, method, seed, tag = parse_meta(path)

    train = df[df["phase"] == "train"] if "phase" in df.columns else df
    last = train.tail(max(1, min(50, len(train))))

    def safe_mean(col):
        return float(last[col].mean()) if col in last.columns else np.nan

    def safe_last(col):
        return float(train[col].dropna().iloc[-1]) if col in train.columns and train[col].dropna().shape[0] else np.nan

    return {
        "file": os.path.basename(path),
        "exp_type": exp_type,
        "method": method,
        "seed": seed,
        "tag": tag,
        "final_loss": safe_last("loss"),
        "final_top5": safe_last("acc_top5"),
        "mean_step_ms": safe_mean("step_time_ms"),
        "p95_step_ms": safe_mean("step_time_p95_ms"),
        "p99_step_ms": safe_mean("step_time_p99_ms"),
        "global_cv": safe_last("step_time_global_cv"),
        "predictor_mae": safe_mean("predictor_mae"),
        "predictor_r2": safe_mean("predictor_r2"),
        "cold_cnt": safe_mean("inv_cold_cnt"),
        "cold_ms": safe_mean("inv_cold_ms"),
        "net_ms": safe_mean("inv_net_ms"),
        "compute_ms": safe_mean("inv_compute_ms"),
        "queue_ms": safe_mean("inv_queue_ms"),
        "deadline_violation": safe_mean("deadline_violation_frac"),
        "cost_step": safe_mean("cost_usd_step"),
        "total_cost": float(train["cost_usd_step"].sum()) if "cost_usd_step" in train.columns else np.nan,
    }


def ci95(x):
    x = pd.Series(x).dropna()
    if len(x) <= 1:
        return np.nan
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default="summary")
    args = parser.parse_args()

    files = glob.glob(os.path.join(args.root, "**", "metrics*.csv"), recursive=True)
    rows = [summarize_file(f) for f in files]
    rows = [r for r in rows if r is not None]

    raw = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    raw.to_csv(os.path.join(args.out, "summary_raw.csv"), index=False)

    metrics = [
        "final_loss", "final_top5", "mean_step_ms", "p95_step_ms",
        "p99_step_ms", "global_cv", "predictor_mae", "predictor_r2",
        "cold_cnt", "cold_ms", "net_ms", "compute_ms",
        "queue_ms", "deadline_violation", "cost_step", "total_cost"
    ]

    grouped = raw.groupby(["exp_type", "method", "tag"], dropna=False)

    records = []
    for key, g in grouped:
        rec = {
            "exp_type": key[0],
            "method": key[1],
            "tag": key[2],
            "n_seed": g["seed"].nunique()
        }
        for m in metrics:
            rec[f"{m}_mean"] = g[m].mean()
            rec[f"{m}_std"] = g[m].std(ddof=1)
            rec[f"{m}_ci95"] = ci95(g[m])
        records.append(rec)

    out = pd.DataFrame(records)
    out.to_csv(os.path.join(args.out, "summary_mean_std_ci.csv"), index=False)

    print(f"Found {len(files)} metric files.")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()