#!/usr/bin/env python3
"""
No-Docker serverless-style prototype for HeatMoE.

It starts several HTTP-triggered function-like services as independent local
processes:
  - hot store service: Redis-like in-memory KV path
  - cold store service: object-storage-like file path
  - pre/post functions
  - multiple expert functions

Then it runs a small prototype experiment comparing:
  HeatMoE / No-HotCold / RoundRobin / Greedy

This is intended as a minimum-deliverable prototype validation when Docker or a
commercial FaaS platform is unavailable.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import multiprocessing as mp
import os
import random
import signal
import time
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel


class InvokeReq(BaseModel):
    step: int = 0
    expert_id: int = 0
    mode: str = "hot"
    payload_kb: int = 64
    simulate_compute_ms: float = 10.0


class StoreReq(BaseModel):
    step: int = 0
    expert_id: int = 0
    payload_kb: int = 64
    object_id: str = ""


def make_hot_store_app(extra_ms: float = 0.5) -> FastAPI:
    app = FastAPI(title="HeatMoE Hot Store")
    kv: Dict[str, bytes] = {}

    @app.get("/health")
    def health():
        return {"ok": True, "role": "hot_store", "items": len(kv)}

    @app.post("/put")
    def put(req: StoreReq):
        t0 = time.perf_counter()
        if extra_ms > 0:
            time.sleep(extra_ms / 1000.0)
        key = req.object_id or f"hot:{req.step}:{req.expert_id}:{uuid.uuid4()}"
        # Keep payload bounded so this prototype does not consume excessive RAM.
        size = max(1, min(req.payload_kb, 256)) * 1024
        kv[key] = b"x" * size
        t1 = time.perf_counter()
        return {"ok": True, "key": key, "store_ms": (t1 - t0) * 1000.0}

    return app


def make_cold_store_app(root: str, extra_ms: float = 6.0) -> FastAPI:
    app = FastAPI(title="HeatMoE Cold Store")
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)

    @app.get("/health")
    def health():
        return {"ok": True, "role": "cold_store", "root": str(root_path)}

    @app.post("/put")
    def put(req: StoreReq):
        t0 = time.perf_counter()
        if extra_ms > 0:
            time.sleep(extra_ms / 1000.0)
        object_id = req.object_id or f"cold/e{req.expert_id}/step_{req.step}_{uuid.uuid4()}.bin"
        path = root_path / object_id
        path.parent.mkdir(parents=True, exist_ok=True)
        # Keep payload bounded but larger than hot path by default.
        size = max(1, min(req.payload_kb, 1024)) * 1024
        with open(path, "wb") as f:
            f.write(b"x" * size)
        t1 = time.perf_counter()
        return {"ok": True, "object": object_id, "store_ms": (t1 - t0) * 1000.0}

    return app


def make_function_app(
    role: str,
    worker_id: str,
    hot_url: str,
    cold_url: str,
    cold_start_ms: float,
) -> FastAPI:
    app = FastAPI(title=f"HeatMoE Function {worker_id}")
    seen_experts = set()

    @app.get("/health")
    def health():
        return {"ok": True, "role": role, "worker_id": worker_id}

    @app.post("/pre")
    def pre(req: InvokeReq):
        t0 = time.perf_counter()
        time.sleep(max(0.0, req.simulate_compute_ms) / 1000.0)
        t1 = time.perf_counter()
        return {"role": "pre", "worker_id": worker_id, "total_ms": (t1 - t0) * 1000.0}

    @app.post("/post")
    def post(req: InvokeReq):
        t0 = time.perf_counter()
        time.sleep(max(0.0, req.simulate_compute_ms) / 1000.0)
        t1 = time.perf_counter()
        return {"role": "post", "worker_id": worker_id, "total_ms": (t1 - t0) * 1000.0}

    @app.post("/expert")
    def expert(req: InvokeReq):
        t0 = time.perf_counter()

        expert_key = f"{worker_id}:{req.expert_id}"
        cold_start = False
        if expert_key not in seen_experts:
            cold_start = True
            seen_experts.add(expert_key)
            time.sleep(max(0.0, cold_start_ms) / 1000.0)

        compute_start = time.perf_counter()
        time.sleep(max(0.0, req.simulate_compute_ms) / 1000.0)
        compute_end = time.perf_counter()

        comm_start = time.perf_counter()
        mode = req.mode.lower()
        object_id = f"{mode}/e{req.expert_id}/step_{req.step}_{uuid.uuid4()}"
        store_ms = 0.0

        if mode == "hot":
            out = requests.post(
                hot_url,
                json={
                    "step": req.step,
                    "expert_id": req.expert_id,
                    "payload_kb": req.payload_kb,
                    "object_id": object_id,
                },
                timeout=10,
            )
            out.raise_for_status()
            store_ms = float(out.json().get("store_ms", 0.0))
        elif mode == "cold":
            out = requests.post(
                cold_url,
                json={
                    "step": req.step,
                    "expert_id": req.expert_id,
                    "payload_kb": req.payload_kb,
                    "object_id": object_id + ".bin",
                },
                timeout=20,
            )
            out.raise_for_status()
            store_ms = float(out.json().get("store_ms", 0.0))
        elif mode == "http":
            pass
        else:
            raise ValueError(f"Unknown mode: {mode}")

        comm_end = time.perf_counter()
        t1 = time.perf_counter()

        return {
            "role": "expert",
            "worker_id": worker_id,
            "expert_id": req.expert_id,
            "mode": mode,
            "cold_start": cold_start,
            "compute_ms": (compute_end - compute_start) * 1000.0,
            "comm_ms": (comm_end - comm_start) * 1000.0,
            "store_ms": store_ms,
            "total_ms": (t1 - t0) * 1000.0,
        }

    return app


def serve_app(app: FastAPI, port: int):
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def wait_health(url: str, timeout_s: float = 20.0):
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=1.0)
            if r.status_code == 200 and r.json().get("ok"):
                return
        except Exception as e:  # noqa: BLE001
            last_err = e
        time.sleep(0.2)
    raise RuntimeError(f"Service not ready: {url}, last_err={last_err}")


def call_json(url: str, payload: dict, timeout: float = 20.0) -> dict:
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def update_heat(heat: np.ndarray, counts: np.ndarray, alpha: float) -> np.ndarray:
    # Matches the paper: H_e(t)=alpha*H_e(t-1)+(1-alpha)*c_e(t)
    return alpha * heat + (1.0 - alpha) * counts


def sample_active_experts(
    rng: random.Random,
    step: int,
    num_experts: int,
    top_k: int,
    hot_prob: float,
    hotspot_drift_every: int,
) -> List[int]:
    phase = step // max(1, hotspot_drift_every)
    hot_base = (phase * 3) % num_experts
    hot_pool = [(hot_base + i) % num_experts for i in range(max(2, num_experts // 4))]

    active = set()
    while len(active) < top_k:
        if rng.random() < hot_prob:
            active.add(rng.choice(hot_pool))
        else:
            active.add(rng.randrange(num_experts))
    return list(active)


def choose_worker(method: str, expert_id: int, rr_counter: int, worker_ema: List[float]) -> int:
    n = len(worker_ema)
    if method == "round_robin":
        return rr_counter % n
    if method == "greedy":
        return int(np.argmin(worker_ema))
    # HeatMoE and No-HotCold use the same sticky placement here, so their
    # difference mainly isolates the tiered communication mechanism.
    return expert_id % n


def choose_mode(method: str, expert_id: int, hot_set: set) -> str:
    if method == "heatmoe":
        return "hot" if expert_id in hot_set else "cold"
    if method == "no_hotcold":
        return "cold"
    return "cold"


def run_one_method(args, method: str, seed: int, endpoints: Dict[str, object], out_dir: Path):
    rng = random.Random(seed)
    np.random.seed(seed)

    heat = np.zeros(args.num_experts, dtype=np.float32)
    worker_ema = [0.0 for _ in endpoints["experts"]]
    rr_counter = 0
    rows = []

    for step in range(args.steps):
        step_start = time.perf_counter()

        active = sample_active_experts(
            rng=rng,
            step=step,
            num_experts=args.num_experts,
            top_k=args.top_k,
            hot_prob=args.hot_prob,
            hotspot_drift_every=args.hotspot_drift_every,
        )
        counts = np.zeros(args.num_experts, dtype=np.float32)
        for e in active:
            counts[e] += 1.0
        heat = update_heat(heat, counts, args.heat_alpha)
        ranked = np.argsort(-heat)
        hot_set = set(int(x) for x in ranked[: args.hotset_size])

        pre_t0 = time.perf_counter()
        call_json(endpoints["pre"], {"step": step, "simulate_compute_ms": args.pre_ms})
        pre_ms = (time.perf_counter() - pre_t0) * 1000.0

        expert_results = []

        def invoke_expert(expert_id: int, worker_idx: int, mode: str):
            payload = {
                "step": step,
                "expert_id": expert_id,
                "mode": mode,
                "payload_kb": args.payload_kb,
                "simulate_compute_ms": args.expert_ms,
            }
            t0 = time.perf_counter()
            out = call_json(endpoints["experts"][worker_idx], payload)
            out["http_ms"] = (time.perf_counter() - t0) * 1000.0
            out["selected_worker"] = worker_idx
            return out

        with futures.ThreadPoolExecutor(max_workers=args.top_k) as ex:
            futs = []
            for e in active:
                worker_idx = choose_worker(method, e, rr_counter, worker_ema)
                mode = choose_mode(method, e, hot_set)
                futs.append(ex.submit(invoke_expert, e, worker_idx, mode))
                if method == "round_robin":
                    rr_counter += 1
            for fut in futs:
                expert_results.append(fut.result())

        for out in expert_results:
            w = int(out["selected_worker"])
            latency = float(out["http_ms"])
            worker_ema[w] = latency if worker_ema[w] <= 0 else 0.8 * worker_ema[w] + 0.2 * latency

        post_t0 = time.perf_counter()
        call_json(endpoints["post"], {"step": step, "simulate_compute_ms": args.post_ms})
        post_ms = (time.perf_counter() - post_t0) * 1000.0

        step_ms = (time.perf_counter() - step_start) * 1000.0

        expert_http_ms = [float(x["http_ms"]) for x in expert_results]
        expert_comm_ms = [float(x["comm_ms"]) for x in expert_results]
        expert_compute_ms = [float(x["compute_ms"]) for x in expert_results]
        cold_cnt = sum(1 for x in expert_results if bool(x["cold_start"]))
        hot_cnt = sum(1 for x in expert_results if x["mode"] == "hot")
        cold_mode_cnt = sum(1 for x in expert_results if x["mode"] == "cold")

        rows.append(
            {
                "method": method,
                "seed": seed,
                "step": step,
                "step_ms": step_ms,
                "pre_ms": pre_ms,
                "post_ms": post_ms,
                "expert_http_mean_ms": float(np.mean(expert_http_ms)),
                "expert_http_max_ms": float(np.max(expert_http_ms)),
                "comm_mean_ms": float(np.mean(expert_comm_ms)),
                "compute_mean_ms": float(np.mean(expert_compute_ms)),
                "cold_start_cnt": cold_cnt,
                "hot_mode_cnt": hot_cnt,
                "cold_mode_cnt": cold_mode_cnt,
                "active_experts": ",".join(str(x) for x in active),
                "hot_set": ",".join(str(x) for x in sorted(hot_set)),
            }
        )

        if (step + 1) % 20 == 0:
            print(f"[{method} seed={seed}] step {step + 1}/{args.steps}, step_ms={step_ms:.2f}")

    df = pd.DataFrame(rows)
    detail_path = out_dir / f"prototype_{method}_seed{seed}.csv"
    df.to_csv(detail_path, index=False)

    summary = {
        "method": method,
        "seed": seed,
        "steps": args.steps,
        "mean_step_ms": df["step_ms"].mean(),
        "p95_step_ms": df["step_ms"].quantile(0.95),
        "p99_step_ms": df["step_ms"].quantile(0.99),
        "mean_comm_ms": df["comm_mean_ms"].mean(),
        "mean_expert_http_ms": df["expert_http_mean_ms"].mean(),
        "cold_start_cnt": df["cold_start_cnt"].sum(),
        "hot_mode_cnt": df["hot_mode_cnt"].sum(),
        "cold_mode_cnt": df["cold_mode_cnt"].sum(),
    }
    pd.DataFrame([summary]).to_csv(out_dir / f"summary_{method}_seed{seed}.csv", index=False)
    return summary


def merge_summaries(out_dir: Path):
    files = list(out_dir.glob("summary_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    metrics = [
        "mean_step_ms",
        "p95_step_ms",
        "p99_step_ms",
        "mean_comm_ms",
        "mean_expert_http_ms",
        "cold_start_cnt",
    ]
    rows = []
    for method, g in df.groupby("method"):
        row = {"method": method, "n_seed": g["seed"].nunique()}
        for m in metrics:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_std"] = g[m].std(ddof=1)
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("method")
    out.to_csv(out_dir / "prototype_summary_mean_std.csv", index=False)
    print("\n=== Prototype Summary ===")
    print(out.to_string(index=False))


def start_services(args, out_dir: Path) -> Tuple[List[mp.Process], Dict[str, object]]:
    hot_port = args.base_port
    cold_port = args.base_port + 1
    pre_port = args.base_port + 2
    post_port = args.base_port + 3
    expert_ports = [args.base_port + 10 + i for i in range(args.num_workers)]

    hot_url = f"http://127.0.0.1:{hot_port}/put"
    cold_url = f"http://127.0.0.1:{cold_port}/put"

    services = [
        (make_hot_store_app(args.hot_store_extra_ms), hot_port),
        (make_cold_store_app(str(out_dir / "cold_objects"), args.cold_store_extra_ms), cold_port),
        (make_function_app("pre", "pre", hot_url, cold_url, args.cold_start_ms), pre_port),
        (make_function_app("post", "post", hot_url, cold_url, args.cold_start_ms), post_port),
    ]
    for i, p in enumerate(expert_ports):
        services.append(
            (
                make_function_app("expert", f"expert{i}", hot_url, cold_url, args.cold_start_ms),
                p,
            )
        )

    procs: List[mp.Process] = []
    for app, port in services:
        proc = mp.Process(target=serve_app, args=(app, port), daemon=True)
        proc.start()
        procs.append(proc)

    # Health checks.
    wait_health(f"http://127.0.0.1:{hot_port}/health")
    wait_health(f"http://127.0.0.1:{cold_port}/health")
    wait_health(f"http://127.0.0.1:{pre_port}/health")
    wait_health(f"http://127.0.0.1:{post_port}/health")
    for p in expert_ports:
        wait_health(f"http://127.0.0.1:{p}/health")

    endpoints = {
        "pre": f"http://127.0.0.1:{pre_port}/pre",
        "post": f"http://127.0.0.1:{post_port}/post",
        "experts": [f"http://127.0.0.1:{p}/expert" for p in expert_ports],
    }
    return procs, endpoints


def stop_services(procs: List[mp.Process]):
    for p in procs:
        if p.is_alive():
            p.terminate()
    for p in procs:
        p.join(timeout=3)
        if p.is_alive():
            try:
                os.kill(p.pid, signal.SIGKILL)
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default="results_prototype")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--methods", default="heatmoe,no_hotcold,round_robin,greedy")
    parser.add_argument("--num-experts", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--hotset-size", type=int, default=2)
    parser.add_argument("--heat-alpha", type=float, default=0.95)
    parser.add_argument("--hot-prob", type=float, default=0.60)
    parser.add_argument("--hotspot-drift-every", type=int, default=20)
    parser.add_argument("--payload-kb", type=int, default=256)
    parser.add_argument("--pre-ms", type=float, default=3.0)
    parser.add_argument("--expert-ms", type=float, default=12.0)
    parser.add_argument("--post-ms", type=float, default=3.0)
    parser.add_argument("--cold-start-ms", type=float, default=120.0)
    parser.add_argument("--hot-store-extra-ms", type=float, default=0.5)
    parser.add_argument("--cold-store-extra-ms", type=float, default=8.0)
    parser.add_argument("--base-port", type=int, default=19000)
    args = parser.parse_args()

    ts = time.strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = Path(args.out_root) / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f">>> Prototype results: {out_dir}")

    procs: List[mp.Process] = []
    try:
        procs, endpoints = start_services(args, out_dir)
        print(">>> All function-like services are ready.")

        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        for seed in seeds:
            for method in methods:
                print(f"\n>>> Running method={method}, seed={seed}")
                run_one_method(args, method, seed, endpoints, out_dir)

        merge_summaries(out_dir)
        print(f"\n>>> Done. Summary: {out_dir / 'prototype_summary_mean_std.csv'}")
    finally:
        stop_services(procs)


if __name__ == "__main__":
    # Fork is usually available on Linux/AutoDL and makes FastAPI app startup simple.
    try:
        mp.set_start_method("fork")
    except RuntimeError:
        pass
    main()
