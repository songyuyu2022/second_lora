import os
import random
from typing import Dict, Any, List, Optional, Sequence, Tuple

import numpy as np


def _env_flag(name: str, default: str = "0") -> bool:
    return str(os.getenv(name, default)).strip().lower() in {"1", "true", "yes", "y", "on"}


def feasible_modes() -> List[str]:
    """
    Return communication modes available to the scheduler.

    In a real deployment, 'hot' and 'cold' are enabled by REDIS_URL and OSS_URI_PREFIX.
    In local simulation, ENABLE_SIM_CHANNELS/LOCAL_COMPUTE allows us to evaluate
    the hot/cold communication policy without requiring external services.
    """
    modes: List[str] = []

    enable_sim_channels = (
        _env_flag("ENABLE_SIM_CHANNELS", "1")
        or _env_flag("LOCAL_COMPUTE", "0")
        or _env_flag("FAST_LOCAL_BYPASS_COMM", "0")
    )

    if os.getenv("REDIS_URL", "") or enable_sim_channels:
        modes.append("hot")
    if os.getenv("OSS_URI_PREFIX", "") or enable_sim_channels:
        modes.append("cold")

    # HTTP is always available as a fallback path.
    modes.append("http")

    # Preserve order while removing duplicates.
    seen = set()
    unique_modes: List[str] = []
    for m in modes:
        if m not in seen:
            unique_modes.append(m)
            seen.add(m)
    return unique_modes


def _get_dyn_value(inst: Dict[str, Any], keys: Sequence[str], default: float = 0.0) -> float:
    dyn = inst.get("dyn", {}) or {}
    meta = inst.get("meta", {}) or {}
    for k in keys:
        if k in dyn:
            try:
                return float(dyn[k])
            except (TypeError, ValueError):
                pass
        if k in meta:
            try:
                return float(meta[k])
            except (TypeError, ValueError):
                pass
        if k in inst:
            try:
                return float(inst[k])
            except (TypeError, ValueError):
                pass
    return float(default)


def estimate_objectives(
    inst: Dict[str, Any],
    mode: str,
    req: Dict[str, Any],
    deadline_ms: float,
) -> np.ndarray:
    """
    Estimate objectives for a candidate (instance, communication mode).

    The returned vector follows the paper-level formulation:
    - 0: latency_ms : predicted backward latency, including compute, communication,
                    queueing, and possible cold-start overhead.
    - 1: cost       : estimated serverless execution cost.
    - 2: imbalance  : load-imbalance / straggler-risk proxy.
    - 3: stall      : SLO violation amount, used as a hard feasibility constraint.
    """
    bw_table = {
        "hot": float(os.getenv("HOT_BW_MBPS", "800")),
        "cold": float(os.getenv("COLD_BW_MBPS", "200")),
        "http": float(os.getenv("HTTP_BW_MBPS", "100")),
    }
    rtt_table = {
        "hot": float(os.getenv("HOT_RTT_MS", "2")),
        "cold": float(os.getenv("COLD_RTT_MS", "15")),
        "http": float(os.getenv("HTTP_RTT_MS", "8")),
    }
    if mode not in bw_table:
        raise ValueError(f"Unknown mode: {mode}")

    bw_mbps = max(1e-3, bw_table[mode])
    rtt_ms = max(0.0, rtt_table[mode])

    grad_bytes = float(req.get("grad_bytes", req.get("bytes", 1.0)))

    # Computation time can be supplied by the caller. If it is unavailable, this
    # module treats the NSGA-II selector as a communication-aware placement layer.
    compute_ms = float(
        req.get(
            "compute_ms",
            req.get(
                "est_compute_ms",
                req.get("bwd_compute_ms", 0.0),
            ),
        )
    )

    # Queueing/load state is a runtime signal of the selected serverless instance.
    queue_ms = _get_dyn_value(inst, ["avg_q_ms", "queue_ms", "q_ms"], 0.0)

    # Optional cold-start signal. Different controller versions may use different
    # keys, so we support several names without making them mandatory.
    cold_start_ms = float(req.get("cold_start_ms", req.get("T_cs", 0.0)))
    needs_cold_start = bool(
        req.get(
            "needs_cold_start",
            req.get("cold_start", req.get("is_cold", False)),
        )
    )

    # Transfer time: bytes -> bits / (Mbps * 1e6) -> seconds -> ms.
    tx_ms = (grad_bytes * 8.0) / (bw_mbps * 1e6) * 1000.0
    comm_ms = rtt_ms + tx_ms

    latency_ms = compute_ms + comm_ms + queue_ms
    if needs_cold_start:
        latency_ms += cold_start_ms

    price_cents_s = float(
        inst.get("meta", {}).get("price_cents_s", req.get("price_cents_s", 0.0))
    )
    cost = price_cents_s * (latency_ms / 1000.0)

    # Cold path usually incurs extra object-storage request cost.
    if mode == "cold":
        cost += float(os.getenv("OSS_PUT_CENTS", "0.002"))

    # Load-imbalance proxy. This term does not duplicate latency; it gives NSGA-II
    # a separate signal to avoid already congested instances and reduce stragglers.
    queue_len = _get_dyn_value(inst, ["queue_len", "q_len", "pending"], 0.0)
    inflight = _get_dyn_value(inst, ["inflight", "running", "active"], 0.0)
    imbalance = queue_ms + 5.0 * queue_len + 2.0 * inflight

    has_deadline = deadline_ms is not None and float(deadline_ms) > 0.0
    stall = max(0.0, latency_ms - float(deadline_ms)) if has_deadline else 0.0

    return np.array([latency_ms, cost, imbalance, stall], dtype=np.float32)


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """
    Standard Pareto dominance: all objectives <= and at least one objective <.
    """
    return bool(np.all(a <= b) and np.any(a < b))


def _fast_non_dominated_sort(
    pop_objs: Sequence[np.ndarray],
) -> Tuple[List[List[int]], List[int]]:
    N = len(pop_objs)
    S: List[List[int]] = [[] for _ in range(N)]
    n = [0] * N
    rank = [0] * N
    fronts: List[List[int]] = [[]]

    for p in range(N):
        for q in range(N):
            if p == q:
                continue
            if _dominates(pop_objs[p], pop_objs[q]):
                S[p].append(q)
            elif _dominates(pop_objs[q], pop_objs[p]):
                n[p] += 1
        if n[p] == 0:
            rank[p] = 0
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        Q: List[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    rank[q] = i + 1
                    if q not in Q:
                        Q.append(q)
        i += 1
        fronts.append(Q)

    if fronts and not fronts[-1]:
        fronts.pop()
    return fronts, rank


def _crowding_distance(front: List[int], objs: Sequence[np.ndarray]) -> Dict[int, float]:
    if len(front) == 0:
        return {}
    if len(front) == 1:
        return {front[0]: float("inf")}
    if len(front) == 2:
        return {front[0]: float("inf"), front[1]: float("inf")}

    m = len(objs[0])
    distance: Dict[int, float] = {i: 0.0 for i in front}

    for j in range(m):
        values = sorted(front, key=lambda i: objs[i][j])
        distance[values[0]] = float("inf")
        distance[values[-1]] = float("inf")
        min_val = objs[values[0]][j]
        max_val = objs[values[-1]][j]
        span = max(1e-9, max_val - min_val)
        for k in range(1, len(values) - 1):
            prev_idx = values[k - 1]
            next_idx = values[k + 1]
            distance[values[k]] += (objs[next_idx][j] - objs[prev_idx][j]) / span

    return distance


def _select_by_rank_and_crowding(
    candidates: List[int],
    candidate_objs: List[np.ndarray],
    pop_size: int,
) -> Tuple[List[int], List[np.ndarray]]:
    fronts, _ = _fast_non_dominated_sort(candidate_objs)

    new_pop: List[int] = []
    new_objs: List[np.ndarray] = []

    for front in fronts:
        if len(new_pop) + len(front) > pop_size:
            dist = _crowding_distance(front, candidate_objs)
            sorted_front = sorted(front, key=lambda i: dist[i], reverse=True)
            remain = max(0, pop_size - len(new_pop))
            chosen = sorted_front[:remain]
        else:
            chosen = front

        for idx in chosen:
            new_pop.append(candidates[idx])
            new_objs.append(candidate_objs[idx])

        if len(new_pop) >= pop_size:
            break

    return new_pop, new_objs


def nsga2_select(
    inst_list: Sequence[Dict[str, Any]],
    req: Dict[str, Any],
    deadline_ms: float,
    pop_size: Optional[int] = None,
    generations: Optional[int] = None,
    seed: Optional[int] = None,
    modes: Optional[Sequence[str]] = None,
) -> Optional[Tuple[Dict[str, Any], str]]:
    """
    Select a candidate (serverless instance, communication mode) using NSGA-II.

    The search is aligned with the camera-ready paper formulation:
    1) Estimate latency, cost, and imbalance for each feasible candidate.
    2) Use stall/SLO violation as a hard feasibility filter by default.
    3) Run Pareto-based NSGA-II within the feasible candidate space.
    4) Select one Pareto-efficient solution using a normalized runtime preference
       score after Pareto sorting. The weighted score is only used for final
       solution selection, not for collapsing the multi-objective search itself.
    """
    pop_size = int(pop_size if pop_size is not None else os.getenv("NSGA_POP_SIZE", "24"))
    generations = int(
        generations if generations is not None else os.getenv("NSGA_GENERATIONS", "8")
    )
    mutation_prob = float(os.getenv("NSGA_MUTATION_PROB", "0.15"))
    crossover_prob = float(os.getenv("NSGA_CROSSOVER_PROB", "0.80"))
    enforce_deadline = _env_flag("NSGA_ENFORCE_DEADLINE", "1")

    pop_size = max(2, pop_size)
    generations = max(1, generations)
    mutation_prob = min(max(mutation_prob, 0.0), 1.0)
    crossover_prob = min(max(crossover_prob, 0.0), 1.0)

    rnd = random.Random(seed if seed is not None else int(os.getenv("SEED", "1234")))
    modes = list(modes) if modes is not None else feasible_modes()

    if not inst_list or not modes:
        return None

    def eval_pair(inst: Dict[str, Any], mode: str) -> np.ndarray:
        return estimate_objectives(inst, mode, req, deadline_ms)

    all_pairs: List[Tuple[Dict[str, Any], str]] = []
    all_objs: List[np.ndarray] = []
    feasible_pairs: List[Tuple[Dict[str, Any], str]] = []
    feasible_objs: List[np.ndarray] = []

    for inst in inst_list:
        for mode in modes:
            obj = eval_pair(inst, mode)
            all_pairs.append((inst, mode))
            all_objs.append(obj)
            if (not enforce_deadline) or float(obj[3]) <= 0.0:
                feasible_pairs.append((inst, mode))
                feasible_objs.append(obj)

    # If no feasible candidate satisfies the SLO, fall back to minimum latency.
    # This keeps the system live while still prioritizing the least harmful choice.
    if not feasible_pairs:
        if not all_pairs:
            return None
        best_idx = int(np.argmin([float(obj[0]) for obj in all_objs]))
        return all_pairs[best_idx]

    def rand_ind() -> int:
        return rnd.randrange(0, len(feasible_pairs))

    def eval_ind(ind: int) -> np.ndarray:
        return feasible_objs[ind]

    init_size = min(pop_size, len(feasible_pairs))
    pop: List[int] = [rand_ind() for _ in range(init_size)]
    pop_objs: List[np.ndarray] = [eval_ind(i) for i in pop]

    for _ in range(generations):
        pop, pop_objs = _select_by_rank_and_crowding(pop, pop_objs, pop_size)

        # Offspring generation. Since each individual is a discrete candidate index,
        # crossover chooses one parent and mutation resamples a feasible candidate.
        offspring: List[int] = []
        while len(offspring) < len(pop):
            p1 = rnd.choice(pop)
            p2 = rnd.choice(pop)

            child = p1
            if rnd.random() < crossover_prob:
                child = p1 if rnd.random() < 0.5 else p2

            if rnd.random() < mutation_prob:
                child = rand_ind()

            offspring.append(child)

        combined = pop + offspring
        combined_objs = [eval_ind(i) for i in combined]
        pop, pop_objs = _select_by_rank_and_crowding(combined, combined_objs, pop_size)

    # Final solution choice from the Pareto-refined population.
    objs = np.stack(pop_objs, axis=0)
    minv = objs.min(axis=0)
    maxv = objs.max(axis=0)
    norm = (objs - minv) / np.maximum(maxv - minv, 1e-9)

    w_latency = float(os.getenv("NSGA_W_LATENCY", "0.50"))
    w_cost = float(os.getenv("NSGA_W_COST", "0.30"))
    w_imbalance = float(os.getenv("NSGA_W_IMBALANCE", "0.20"))

    weights = np.array([w_latency, w_cost, w_imbalance], dtype=np.float32)
    weights = np.maximum(weights, 0.0)
    weights = weights / max(float(weights.sum()), 1e-9)

    # Objectives are [latency, cost, imbalance, stall]. Stall has already been
    # handled by the hard feasibility filter, so final preference uses the first
    # three dimensions.
    score = norm[:, :3].dot(weights)
    best_idx = int(np.argmin(score))

    inst, mode = feasible_pairs[pop[best_idx]]
    return inst, mode
