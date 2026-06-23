
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
from collections import defaultdict
import torch

from .lora_runtime import StateKey
from .state_store import TierManager, SimInstance


@dataclass
class BundlePlan:
    inst_id: str
    keys: List[StateKey]
    score: float
    experts: List[int]
    bundle_id: str


@dataclass
class PlannerDecision:
    expert_to_inst: Dict[int, str]
    prefetch_keys: Dict[str, List[StateKey]]
    cpu_stage_bundles: List[BundlePlan]
    prefetch_bundles: List[BundlePlan]
    spill_bundles: List[BundlePlan]
    bundles: Dict[str, List[List[StateKey]]]


class DependencyGraphBundleBuilder:
    def __init__(self, threshold: float = 0.15, bundle_max_size: int = 4):
        self.threshold = float(threshold)
        self.bundle_max_size = int(bundle_max_size)
        self.cooccur = defaultdict(float)
        self.bundle_hits = defaultdict(float)

    def update_from_request(self, tenant_id: str, accessed_experts: List[int]):
        uniq = sorted(set(int(e) for e in accessed_experts))
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                self.cooccur[(tenant_id, uniq[i], uniq[j])] += 1.0

    def _edge_score(self, tenant_id: str, ei: int, ej: int, pred: torch.Tensor) -> float:
        p = pred.detach().cpu().float()
        hist = float(self.cooccur.get((tenant_id, min(ei, ej), max(ei, ej)), 0.0))
        pred_edge = float(p[ei] * p[ej])
        return hist + pred_edge

    def _connected_components(self, experts: List[int], pred: torch.Tensor, tenant_id: str) -> List[List[int]]:
        edges = defaultdict(list)
        for i in range(len(experts)):
            for j in range(i + 1, len(experts)):
                ei, ej = experts[i], experts[j]
                score = self._edge_score(tenant_id, ei, ej, pred)
                if score >= self.threshold:
                    edges[ei].append(ej)
                    edges[ej].append(ei)
        seen, comps = set(), []
        for e in experts:
            if e in seen:
                continue
            stack, comp = [e], []
            seen.add(e)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in edges.get(cur, []):
                    if nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            comps.append(sorted(comp))
        return comps

    def bundle_id(self, tenant_id: str, keys: List[StateKey]) -> str:
        experts = sorted(set(k.expert_id for k in keys))
        return f"{tenant_id}::{'-'.join(map(str, experts))}"

    def bundle_reuse(self, tenant_id: str, keys: List[StateKey]) -> float:
        return float(self.bundle_hits.get(self.bundle_id(tenant_id, keys), 0.0))

    def note_bundle_hit(self, tenant_id: str, keys: List[StateKey]):
        self.bundle_hits[self.bundle_id(tenant_id, keys)] += 1.0

    def build_bundles(self, tenant_id: str, pred: torch.Tensor, candidate_experts: List[int]) -> List[List[StateKey]]:
        experts = sorted(set(int(e) for e in candidate_experts))
        if not experts:
            return []
        bundles = []
        for comp in self._connected_components(experts, pred, tenant_id):
            for k in range(0, len(comp), self.bundle_max_size):
                chunk = comp[k:k + self.bundle_max_size]
                state_chunk = []
                for ce in chunk:
                    state_chunk.append(StateKey(tenant_id, ce, 'up'))
                    state_chunk.append(StateKey(tenant_id, ce, 'down'))
                bundles.append(state_chunk)
        return bundles


class RollingHorizonPlanner:
    def __init__(self, tier_mgr: TierManager, instances: Dict[str, SimInstance], func_map: Dict[str, List[str]],
                 horizon: int = 4, prefetch_topk: int = 4, discount: float = 0.82, bundle_budget: int = 3,
                 spill_budget: int = 2, bundle_reuse_bonus: float = 1.25, fragment_penalty: float = 0.2,
                 planner_mode: str = "rolling", enable_bundle: bool = True):
        self.tier_mgr = tier_mgr
        self.instances = instances
        self.func_map = func_map
        self.horizon = int(horizon)
        self.prefetch_topk = int(prefetch_topk)
        self.discount = float(discount)
        self.bundle_budget = int(bundle_budget)
        self.spill_budget = int(spill_budget)
        self.bundle_reuse_bonus = float(bundle_reuse_bonus)
        self.fragment_penalty = float(fragment_penalty)
        self.planner_mode = str(planner_mode)
        self.enable_bundle = bool(enable_bundle)

    def _expert_candidate_insts(self, expert_id: int) -> List[str]:
        k = f"moe.expert_fwd:{expert_id}"
        cands = list(self.func_map.get(k, []))
        return cands if cands else list(self.instances.keys())

    def _eviction_penalty(self, inst_id: str, keys: List[StateKey]) -> float:
        inst = self.instances[inst_id]
        extra = max(0, len(inst.gpu_keys) + len(keys) - self.tier_mgr.gpu_state_capacity)
        return float(extra) * 2.5

    def _bundle_future_benefit(self, tenant_id: str, keys: List[StateKey], pred: torch.Tensor, bundle_builder: DependencyGraphBundleBuilder) -> float:
        benefit = 0.0
        if self.planner_mode == "greedy":
            for k in keys:
                benefit += float(pred[k.expert_id])
            return float(benefit)
        for t in range(self.horizon):
            decay = self.discount ** t
            for k in keys:
                benefit += decay * float(pred[k.expert_id])
        benefit += self.bundle_reuse_bonus * bundle_builder.bundle_reuse(tenant_id, keys)
        benefit -= self.fragment_penalty * max(0, (len(keys) // 2) - 1)
        return float(benefit)

    def _placement_cost(self, inst_id: str, keys: List[StateKey], step: int) -> float:
        cold = self.tier_mgr.peek_cold_start(inst_id, step)
        network = self.instances[inst_id].rtt_ms() * 0.02
        mig = 0.0
        resident_gpu = 0
        resident_cpu = 0
        for k in keys:
            tier = self.tier_mgr.state_on_inst(inst_id, k)
            if tier == 'gpu':
                resident_gpu += 1
                mig += self.tier_mgr.gpu_hit_latency_ms
            elif tier == 'cpu':
                resident_cpu += 1
                mig += self.tier_mgr.cpu_to_gpu_latency_ms
            else:
                mig += self.tier_mgr.oss_to_cpu_latency_ms + self.tier_mgr.cpu_to_gpu_latency_ms + self.tier_mgr.migration_cost_ms
        cpu_bonus = 0.5 * resident_cpu
        gpu_bonus = 1.0 * resident_gpu
        return float(cold + network + mig + self._eviction_penalty(inst_id, keys) - cpu_bonus - gpu_bonus)

    def _best_bundle_inst(self, tenant_id: str, bundle: List[StateKey], pred: torch.Tensor,
                          bundle_builder: DependencyGraphBundleBuilder, step: int) -> BundlePlan:
        experts = sorted(set(k.expert_id for k in bundle))
        cand_insts = set()
        for e in experts:
            cand_insts.update(self._expert_candidate_insts(e))
        if not cand_insts:
            cand_insts = set(self.instances.keys())
        best, best_score = None, -1e18
        benefit = self._bundle_future_benefit(tenant_id, bundle, pred, bundle_builder)
        for inst_id in cand_insts:
            score = benefit - self._placement_cost(inst_id, bundle, step)
            if score > best_score:
                best_score, best = score, inst_id
        bundle_id = bundle_builder.bundle_id(tenant_id, bundle)
        return BundlePlan(inst_id=str(best), keys=list(bundle), score=float(best_score), experts=experts, bundle_id=bundle_id)

    def _resident_score(self, inst_id: str, tenant_id: str, expert_id: int, pred_prob: float) -> float:
        up = StateKey(tenant_id, expert_id, 'up')
        down = StateKey(tenant_id, expert_id, 'down')
        resident = sum(1.0 for k in (up, down) if self.tier_mgr.state_on_inst(inst_id, k) == 'gpu')
        cpu_res = sum(1.0 for k in (up, down) if self.tier_mgr.state_on_inst(inst_id, k) == 'cpu')
        perf = self.instances[inst_id].performance()
        pressure = self.tier_mgr.get_gpu_pressure(inst_id)
        return 4.0 * resident + 1.5 * cpu_res + 2.5 * pred_prob + 1.5 * perf - 2.0 * pressure

    def _best_expert_inst(self, tenant_id: str, expert_id: int, pred_prob: float, default_inst: str | None) -> str:
        best_score, best_inst = -1e18, default_inst
        for inst_id in self._expert_candidate_insts(expert_id):
            score = self._resident_score(inst_id, tenant_id, expert_id, pred_prob)
            if score > best_score:
                best_score, best_inst = score, inst_id
        return best_inst or list(self.instances.keys())[0]

    def _candidate_experts(self, pred: torch.Tensor, provided_topk: List[int]) -> List[int]:
        pred_top = torch.topk(pred, k=min(len(pred), max(self.prefetch_topk, len(provided_topk)))).indices.tolist()
        return sorted(set(int(e) for e in list(provided_topk) + pred_top))

    def _spill_candidates(self, tenant_id: str, pred: torch.Tensor) -> List[BundlePlan]:
        cands = []
        for inst_id, inst in self.instances.items():
            per_expert = defaultdict(list)
            for key in list(inst.gpu_keys):
                if key.tenant_id == tenant_id:
                    per_expert[key.expert_id].append(key)
            for expert_id, keys in per_expert.items():
                score = float(pred[expert_id]) - 2.0 * self.tier_mgr.get_gpu_pressure(inst_id)
                cands.append(BundlePlan(inst_id=inst_id, keys=list(keys), score=score, experts=[expert_id],
                                        bundle_id=f"{tenant_id}::spill::{expert_id}"))
        cands.sort(key=lambda x: x.score)
        return cands[: self.spill_budget]

    def _fallback_direct_prefetch(self, tenant_id: str, topk_experts: List[int]) -> Dict[str, List[StateKey]]:
        prefetch = defaultdict(list)
        for e in topk_experts[: self.prefetch_topk]:
            inst_id = self._best_expert_inst(tenant_id, int(e), 1.0, None)
            prefetch[inst_id].extend([StateKey(tenant_id, int(e), 'up'), StateKey(tenant_id, int(e), 'down')])
        return dict(prefetch)

    def plan(self, tenant_id: str, pred: torch.Tensor, topk_experts: List[int],
             bundle_builder: DependencyGraphBundleBuilder, step: int) -> PlannerDecision:
        # direct-state planning mode for ablations
        if not self.enable_bundle:
            prefetch_keys = self._fallback_direct_prefetch(tenant_id, topk_experts)
            expert_to_inst = {}
            for e in sorted(set(int(x) for x in topk_experts)):
                expert_to_inst[e] = self._best_expert_inst(tenant_id, e, float(pred[e]), None)
            return PlannerDecision(
                expert_to_inst=expert_to_inst,
                prefetch_keys=prefetch_keys,
                cpu_stage_bundles=[],
                prefetch_bundles=[],
                spill_bundles=[],
                bundles={},
            )

        candidate_experts = self._candidate_experts(pred, topk_experts)
        bundles_raw = bundle_builder.build_bundles(tenant_id, pred, candidate_experts)
        bundle_plans = [self._best_bundle_inst(tenant_id, b, pred, bundle_builder, step) for b in bundles_raw]
        bundle_plans.sort(key=lambda x: x.score, reverse=True)

        selected_bundles = [bp for bp in bundle_plans if bp.score > 0][: self.bundle_budget]
        cpu_stage_bundles = selected_bundles[: max(1, min(len(selected_bundles), self.bundle_budget))]
        promote_bundles = selected_bundles[: max(1, min(len(selected_bundles), self.bundle_budget // 2 + 1))]
        spill_bundles = self._spill_candidates(tenant_id, pred)

        prefetch_keys = defaultdict(list)
        for bp in selected_bundles:
            prefetch_keys[bp.inst_id].extend(bp.keys)

        expert_to_inst = {}
        bundle_inst_map = {}
        for bp in selected_bundles:
            for e in bp.experts:
                bundle_inst_map[e] = bp.inst_id

        actives = sorted(set(int(e) for e in topk_experts))
        for e in actives:
            expert_to_inst[e] = self._best_expert_inst(tenant_id, e, float(pred[e]), bundle_inst_map.get(e))

        bundles_by_inst = defaultdict(list)
        for bp in selected_bundles:
            bundles_by_inst[bp.inst_id].append(bp.keys)

        return PlannerDecision(
            expert_to_inst=expert_to_inst,
            prefetch_keys=dict(prefetch_keys),
            cpu_stage_bundles=cpu_stage_bundles,
            prefetch_bundles=promote_bundles,
            spill_bundles=spill_bundles,
            bundles=dict(bundles_by_inst),
        )
