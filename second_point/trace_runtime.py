
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, List
import csv
import json
import math
import random


def _lognormal_from_quantiles(q50: float, q95: float):
    q50 = max(float(q50), 1e-3)
    q95 = max(float(q95), q50 + 1e-3)
    mu = math.log(q50)
    sigma = max((math.log(q95) - mu) / 1.6448536269514722, 1e-3)
    return mu, sigma


class AzureArrivalSampler:
    """
    Two modes:
    1) replay from raw Azure trace gaps (preferred for realism)
    2) fallback to profile-fitted lognormal
    """
    def __init__(self, profile_path: Path, trace_path: Optional[Path] = None, seed: int = 42, max_records: int = 200000):
        self.rng = random.Random(seed)
        self.mu = math.log(500.0)
        self.sigma = 0.8
        self.idle_threshold_ms = 300000.0
        self.global_gaps_ms: List[float] = []
        self.burst_gaps_ms: List[float] = []
        self._load_profile(profile_path)
        if trace_path is not None and trace_path.exists():
            self._load_trace(trace_path, max_records=max_records)

    def _load_profile(self, profile_path: Path):
        if profile_path.exists():
            try:
                js = json.loads(profile_path.read_text(encoding='utf-8'))
                pairs = js.get("pairs", {})
                q50s, q95s, counts = [], [], []
                for _, item in list(pairs.items())[:200]:
                    gap = item.get("inter_arrival_gap_s", {})
                    q50 = gap.get("p50", gap.get("mean", 0.5))
                    q95 = gap.get("p95", max(q50, gap.get("p99", q50 * 3)))
                    c = float(item.get("count", 1.0))
                    q50s.append(float(q50) * c)
                    q95s.append(float(q95) * c)
                    counts.append(c)
                if counts:
                    q50 = sum(q50s) / sum(counts)
                    q95 = sum(q95s) / sum(counts)
                    self.mu, self.sigma = _lognormal_from_quantiles(q50 * 1000.0, q95 * 1000.0)
                self.idle_threshold_ms = float(js.get("idle_threshold_s", 300.0)) * 1000.0
            except Exception:
                pass

    def _load_trace(self, trace_path: Path, max_records: int = 200000):
        prev_global = None
        prev_by_app = {}
        burst_gaps = []
        global_gaps = []
        try:
            with trace_path.open('r', encoding='utf-8', errors='ignore') as f:
                rd = csv.DictReader(f)
                for i, row in enumerate(rd):
                    if i >= max_records:
                        break
                    try:
                        app = str(row.get('app', ''))
                        t = float(row.get('end_timestamp', 0.0)) * 1000.0
                    except Exception:
                        continue
                    if prev_global is not None:
                        g = max(1.0, t - prev_global)
                        global_gaps.append(g)
                    prev_global = t
                    if app in prev_by_app:
                        g = max(1.0, t - prev_by_app[app])
                        burst_gaps.append(g)
                    prev_by_app[app] = t
        except Exception:
            return
        if global_gaps:
            self.global_gaps_ms = global_gaps
        if burst_gaps:
            self.burst_gaps_ms = burst_gaps

    def sample_gap_ms(self, behavior: str = "warm") -> float:
        # Prefer empirical replay gaps when available
        if self.global_gaps_ms:
            if behavior == 'bursty' and self.burst_gaps_ms:
                pool = self.burst_gaps_ms
            else:
                pool = self.global_gaps_ms
            gap = float(pool[self.rng.randrange(len(pool))])
            scale = {"hot": 0.55, "warm": 1.0, "cold": 2.0, "bursty": 0.35}.get(behavior, 1.0)
            gap *= scale
            if behavior == 'bursty' and self.rng.random() < 0.25:
                gap *= 0.15
            return max(1.0, gap)
        behavior_scale = {"hot": 0.45, "warm": 1.0, "cold": 2.2, "bursty": 0.65}.get(behavior, 1.0)
        gap = self.rng.lognormvariate(self.mu, self.sigma) * behavior_scale
        if behavior == "bursty" and self.rng.random() < 0.18:
            gap *= 0.18
        return max(1.0, gap)


class AlibabaComputeSampler:
    def __init__(self, profile_path: Path, seed: int = 42):
        self.rng = random.Random(seed + 7)
        self.mu = math.log(120.0)
        self.sigma = 0.8
        if profile_path.exists():
            try:
                js = json.loads(profile_path.read_text(encoding="utf-8"))
                glob = js.get("global", {}).get("duration_s", {})
                q50 = float(glob.get("p50", 100.0))
                q95 = float(glob.get("p95", max(q50 * 4, q50 + 1)))
                self.mu, self.sigma = _lognormal_from_quantiles(max(1.0, q50), max(q95, q50 + 1))
            except Exception:
                pass

    def sample_compute_ms(self, base_ms: float, performance: float, active_tokens: int, active_experts: int,
                          service_kind: str = 'expert') -> float:
        perf = max(0.2, float(performance))
        if service_kind == 'pre':
            token_factor = max(1.0, active_tokens / 128.0)
            expert_factor = 1.0
        elif service_kind == 'post':
            token_factor = max(1.0, active_tokens / 128.0)
            expert_factor = max(1.0, active_experts / 4.0)
        else:
            token_factor = max(1.0, active_tokens / 64.0)
            expert_factor = max(1.0, active_experts / 2.0)
        jitter = self.rng.lognormvariate(0.0, min(0.65, self.sigma / 8.0))
        return float(base_ms * token_factor * expert_factor * jitter / perf)


@dataclass
class ServerlessInvocationBreakdown:
    arrival_gap_ms: float
    queue_ms: float
    cold_start_ms: float
    network_ms: float
    service_ms: float


class TraceDrivenServerlessSimulator:
    """
    Higher-fidelity trace-driven simulator:
    - Azure raw trace replay for arrivals (if enabled)
    - Alibaba profile for compute jitter
    - per-instance multi-slot reservation
    - stage-aware reserve(pre/expert/post)
    """
    def __init__(self, azure_profile: Path, alibaba_profile: Path, instances: Dict[str, object],
                 seed: int = 42, azure_trace_path: Optional[Path] = None, use_trace_replay: bool = True,
                 trace_max_records: int = 200000, target_instance_util: float = 0.9,
                 expert_concurrency_scale: float = 0.75):
        self.arrival = AzureArrivalSampler(azure_profile, azure_trace_path if use_trace_replay else None,
                                           seed=seed, max_records=trace_max_records)
        self.compute = AlibabaComputeSampler(alibaba_profile, seed=seed)
        self.now_ms = 0.0
        self.idle_threshold_ms = self.arrival.idle_threshold_ms
        self.target_instance_util = float(target_instance_util)
        self.expert_concurrency_scale = float(expert_concurrency_scale)
        self.slot_available_at_ms: Dict[str, List[float]] = {}
        self.slot_last_used_ms: Dict[str, List[Optional[float]]] = {}
        for iid, inst in instances.items():
            meta = getattr(inst, "meta", {}) or {}
            conc = int(meta.get("max_concurrency", meta.get("cpu_cores", 1)) or 1)
            conc = max(1, int(math.ceil(conc * self.target_instance_util)))
            self.slot_available_at_ms[iid] = [0.0 for _ in range(conc)]
            self.slot_last_used_ms[iid] = [None for _ in range(conc)]

    def advance_arrival(self, behavior: str) -> float:
        gap = self.arrival.sample_gap_ms(behavior)
        self.now_ms += gap
        return gap

    def reserve(self, inst, active_tokens: int, active_experts: int, service_kind: str = 'expert', base_compute_ms: float = 15.0) -> ServerlessInvocationBreakdown:
        inst_id = inst.inst_id
        slot_times = self.slot_available_at_ms[inst_id]
        slot_last = self.slot_last_used_ms[inst_id]
        slot_idx = min(range(len(slot_times)), key=lambda i: slot_times[i])

        avail = slot_times[slot_idx]
        queue_ms = max(0.0, avail - self.now_ms)
        last = slot_last[slot_idx]
        cold_ms = 0.0
        if last is None or (self.now_ms - last) > self.idle_threshold_ms:
            cold_ms = float(inst.cold_start_ms())
            if service_kind == 'expert':
                cold_ms *= 1.15
        network_ms = float(inst.rtt_ms())
        if service_kind == 'expert':
            network_ms *= 1.10
        service_ms = self.compute.sample_compute_ms(base_compute_ms, inst.performance(), active_tokens, active_experts, service_kind)
        total_service = cold_ms + network_ms + service_ms
        slot_times[slot_idx] = max(self.now_ms, avail) + total_service
        slot_last[slot_idx] = self.now_ms
        return ServerlessInvocationBreakdown(
            arrival_gap_ms=0.0,
            queue_ms=queue_ms,
            cold_start_ms=cold_ms,
            network_ms=network_ms,
            service_ms=service_ms,
        )
