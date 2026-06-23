from __future__ import annotations
from pathlib import Path
from collections import defaultdict
from typing import Dict, List
import csv, json, random, math, uuid
import numpy as np
import torch
import torch.nn.functional as F

from makeMoE import MakeMoEConfig
from makemoe_adapter import MakeMoEAdapter

from .config import SecondPointConfig
from .dataset import MultiTenantDomainData
from .lora_runtime import patch_expert_with_lora, clear_active_lora, StateKey
from .state_store import TenantLoRARegistry, TierManager, SimInstance
from .demand_predictor import SlidingWindowGRUResidualPredictor
from .planner import DependencyGraphBundleBuilder, RollingHorizonPlanner
from .trace_runtime import TraceDrivenServerlessSimulator
from .serverless_bridge import ControllerChainBridge


class SecondPointRunner:
    def __init__(self, cfg: SecondPointConfig):
        self.cfg = cfg
        cfg.apply_profile_and_mode()
        self.repo_root = Path(cfg.repo_root)
        self.device = torch.device("cuda" if (cfg.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        dataset_root = self.repo_root / cfg.dataset_root
        self.data = MultiTenantDomainData(
            dataset_root=str(dataset_root if dataset_root.exists() else self.repo_root),
            batch_size=cfg.batch_size,
            seq_len=cfg.seq_len,
            num_tenants=cfg.num_tenants,
            seed=cfg.seed,
            max_records_per_domain=cfg.max_records_per_domain,
            traffic_pattern=cfg.traffic_pattern,
            mmlu_subjects=list(cfg.mmlu_subjects),
        )

        self.model_cfg = MakeMoEConfig()
        self.model_cfg.vocab_size = self.data.vocab_size
        self.model_cfg.batch_size = cfg.batch_size
        self.model_cfg.block_size = cfg.seq_len
        self.model_cfg.n_embed = cfg.n_embed
        self.model_cfg.n_head = cfg.n_head
        self.model_cfg.n_layer = cfg.n_layer
        self.model_cfg.dropout = cfg.dropout
        self.model_cfg.num_experts = cfg.num_experts
        self.model_cfg.top_k = cfg.top_k

        self.adapter = MakeMoEAdapter(self.model_cfg, split_layer_idx=cfg.split_layer_idx)
        self.pre = self.adapter.get_pre_stage().to(self.device)
        self.post = self.adapter.get_post_stage().to(self.device)
        self.experts = self.adapter.experts.to(self.device)

        for p in self.pre.parameters():
            p.requires_grad = False
        for p in self.post.parameters():
            p.requires_grad = False
        for exp in self.experts:
            for p in exp.parameters():
                p.requires_grad = False

        self.exp_wrappers = {}
        first_up_in = first_up_out = first_down_in = first_down_out = None
        for eid, exp in enumerate(self.experts):
            wraps = patch_expert_with_lora(exp)
            self.exp_wrappers[eid] = wraps
            if first_up_in is None:
                first_up_in = wraps["up"].base.in_features
                first_up_out = wraps["up"].base.out_features
                first_down_in = wraps["down"].base.in_features
                first_down_out = wraps["down"].base.out_features

        self.tenant_ids = [f"tenant_{i}" for i in range(cfg.num_tenants)]
        self.registry = TenantLoRARegistry(
            tenant_ids=self.tenant_ids,
            num_experts=cfg.num_experts,
            up_in=first_up_in, up_out=first_up_out,
            down_in=first_down_in, down_out=first_down_out,
            rank=cfg.lora_rank, alpha=cfg.lora_alpha, dropout_p=cfg.lora_dropout,
            lr=cfg.lora_lr, weight_decay=cfg.weight_decay,
        )

        inst_records = json.loads((self.repo_root / cfg.instances_path).read_text(encoding="utf-8"))
        func_map = json.loads((self.repo_root / cfg.func_map_path).read_text(encoding="utf-8"))
        self.func_map = func_map
        self.instances = {r["id"]: SimInstance(r["id"], r.get("meta", {})) for r in inst_records}

        self.tier_mgr = TierManager(
            instances=self.instances,
            registry=self.registry,
            gpu_state_capacity=cfg.gpu_state_capacity,
            cpu_state_capacity=cfg.cpu_state_capacity,
            gpu_hit_latency_ms=cfg.gpu_hit_latency_ms,
            cpu_to_gpu_latency_ms=cfg.cpu_to_gpu_latency_ms,
            oss_to_cpu_latency_ms=cfg.oss_to_cpu_latency_ms,
            migration_cost_ms=cfg.migration_cost_ms,
            instance_idle_steps=cfg.instance_idle_steps,
            oss_root=self.repo_root / cfg.oss_root,
            use_pinned_cpu=cfg.cpu_cache_use_pinned,
            use_cpu_tier=cfg.use_cpu_tier,
            use_oss_tier=cfg.use_oss_tier,
            use_optimizer_tiering=cfg.use_optimizer_tiering,
        )

        self.predictor = SlidingWindowGRUResidualPredictor(
            num_experts=cfg.num_experts,
            window=cfg.demand_window,
            hidden=cfg.demand_hidden,
            use_gru=cfg.demand_use_gru,
            lr=cfg.demand_lr,
            residual_weight=cfg.demand_residual_weight,
            train_every=cfg.demand_train_every,
            min_obs=cfg.demand_min_obs,
            device=self.device,
            aux_dim=cfg.demand_dynamic_feat_dim,
        )
        self.bundle_builder = DependencyGraphBundleBuilder(
            threshold=cfg.graph_edge_threshold,
            bundle_max_size=cfg.bundle_max_size,
        )
        self.planner = RollingHorizonPlanner(
            tier_mgr=self.tier_mgr,
            instances=self.instances,
            func_map=self.func_map,
            horizon=cfg.horizon,
            prefetch_topk=cfg.prefetch_topk,
            discount=cfg.plan_discount,
            bundle_budget=cfg.prefetch_bundle_budget,
            spill_budget=cfg.spill_bundle_budget,
            bundle_reuse_bonus=cfg.bundle_reuse_bonus,
            fragment_penalty=cfg.bundle_fragment_penalty,
            planner_mode=cfg.planner_mode,
            enable_bundle=cfg.use_bundle,
        )

        self.trace_sim = TraceDrivenServerlessSimulator(
            azure_profile=self.repo_root / cfg.azure_profile_path,
            alibaba_profile=self.repo_root / cfg.alibaba_profile_path,
            instances=self.instances,
            seed=cfg.seed,
        ) if cfg.use_trace_driven_runtime else None

        bridge_ok = bool(cfg.use_controller_invoke and self.device.type == 'cuda')
        self.bridge = ControllerChainBridge(
            repo_root=self.repo_root,
            pre=self.pre, post=self.post, experts=self.experts, registry=self.registry,
            device=self.device, use_trace_calib=cfg.use_controller_trace_calib,
        ) if bridge_ok else None

        self.step_rows: List[dict] = []
        self.prev_metrics_by_tenant: Dict[str, dict] = defaultdict(dict)
        cfg.out_dir_path.mkdir(parents=True, exist_ok=True)
        (cfg.out_dir_path / "tenant_profiles.json").write_text(
            json.dumps(self.data.describe(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (cfg.out_dir_path / "runtime_mode.json").write_text(
            json.dumps({
                "profile": cfg.profile,
                "exp_mode": cfg.exp_mode,
                "device_resolved": str(self.device),
                "bridge_enabled": self.bridge is not None,
                "trace_enabled": self.trace_sim is not None,
                "use_predictor": cfg.use_predictor,
                "use_bundle": cfg.use_bundle,
                "use_cpu_tier": cfg.use_cpu_tier,
                "use_oss_tier": cfg.use_oss_tier,
                "use_optimizer_tiering": cfg.use_optimizer_tiering,
                "planner_mode": cfg.planner_mode,
            }, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        self._init_tenant_static_features()

    def _init_tenant_static_features(self):
        domains = sorted({p["domain"] for p in self.data.describe()})
        domain_to_idx = {d: i for i, d in enumerate(domains)}
        behavior_to_idx = {"hot": 0, "warm": 1, "cold": 2, "bursty": 3}
        for p in self.data.describe():
            vec = torch.zeros(self.cfg.demand_dynamic_feat_dim)
            vec[0] = float(p["weight"])
            vec[1] = math.log1p(float(p["corpus_len"])) / 16.0
            bidx = behavior_to_idx.get(p["behavior"], 1)
            if 2 + bidx < vec.numel():
                vec[2 + bidx] = 1.0
            didx = domain_to_idx.get(p["domain"], 0)
            if vec.numel() >= 8:
                vec[6] = float(didx) / max(1, len(domains) - 1)
                vec[7] = 1.0
            self.predictor.set_tenant_static_feature(p["tenant_id"], vec)

    def _build_dynamic_aux(self, tenant_id: str, arrival_gap_ms: float = 0.0) -> torch.Tensor:
        prev = self.prev_metrics_by_tenant.get(tenant_id, {})
        gpu_hit = float(prev.get("pre_gpu_hit_ratio", 0.0))
        miss = float(prev.get("pre_oss_miss_ratio", 0.0))
        load = float(prev.get("load_ms", 0.0)) / 1000.0
        prefetch = float(prev.get("prefetch_ms", 0.0)) / 1000.0
        active_frac = float(prev.get("active_frac", 0.0))
        queue = float(prev.get("queue_ms", 0.0)) / 1000.0
        cold = float(prev.get("cold_start_ms", 0.0)) / 1000.0
        arrival = float(arrival_gap_ms) / 1000.0
        return torch.tensor([gpu_hit, miss, load, prefetch, active_frac, queue, cold, arrival], dtype=torch.float32)


    def _fallback_pred(self, tenant_id: str) -> torch.Tensor:
        hist = self.predictor.history.get(tenant_id, [])
        if hist:
            return torch.stack(list(hist), dim=0).mean(dim=0)
        return torch.ones(self.cfg.num_experts, dtype=torch.float32) / max(1, self.cfg.num_experts)

    @staticmethod
    def _counts_from_sparse_inputs(expert_inputs, num_experts: int) -> torch.Tensor:
        counts = torch.zeros(num_experts, dtype=torch.float32)
        for k, v in expert_inputs.items():
            eid = int(k)
            if isinstance(v, dict) and ("positions" in v):
                counts[eid] = float(v["positions"].numel())
            elif torch.is_tensor(v):
                if v.dim() >= 2:
                    counts[eid] = float(v.shape[0] * v.shape[1])
                else:
                    counts[eid] = float(v.numel())
        return counts

    def _top_experts_by_count(self, counts: torch.Tensor, k: int) -> List[int]:
        if counts.sum() <= 0:
            return []
        k = max(1, min(int(k), int((counts > 0).sum().item())))
        vals, idx = torch.topk(counts, k=k)
        return [int(i) for v, i in zip(vals.tolist(), idx.tolist()) if v > 0]

    def _activate_states(self, tenant_id: str, expert_to_inst: Dict[int, str], step: int) -> Dict[str, float]:
        per_inst_load = defaultdict(float)
        for eid, inst_id in expert_to_inst.items():
            cold = self.tier_mgr.touch_instance(inst_id, step)
            up_k = StateKey(tenant_id, eid, "up")
            down_k = StateKey(tenant_id, eid, "down")
            _, lat1 = self.tier_mgr.ensure_state(inst_id, up_k, step, to_gpu=True)
            _, lat2 = self.tier_mgr.ensure_state(inst_id, down_k, step, to_gpu=True)
            per_inst_load[inst_id] += float(cold + lat1 + lat2)
            self.exp_wrappers[eid]["up"].set_active_state(self.registry.get_module(up_k).to(self.device))
            self.exp_wrappers[eid]["down"].set_active_state(self.registry.get_module(down_k).to(self.device))
        return dict(per_inst_load)

    def _apply_bundle_lifecycle(self, decision, step: int) -> float:
        total = 0.0
        for bp in getattr(decision, 'spill_bundles', []):
            total += self.tier_mgr.spill_bundle(bp.inst_id, bp.keys)
        for bp in getattr(decision, 'cpu_stage_bundles', []):
            total += self.tier_mgr.cpu_stage_bundle(bp.inst_id, bp.keys, step)
        for bp in decision.prefetch_bundles:
            total += self.tier_mgr.promote_bundle(bp.inst_id, bp.keys, step)
        covered = {(bp.inst_id, k) for bp in decision.prefetch_bundles for k in bp.keys}
        for inst_id, keys in decision.prefetch_keys.items():
            extra = [k for k in keys if (inst_id, k) not in covered]
            if extra:
                total += self.tier_mgr.prefetch_states(inst_id, extra, step, to_gpu=False)
        return float(total)

    def _combine_sparse_expert_outputs(self, expert_outputs: Dict[int, torch.Tensor], expert_inputs, residual: torch.Tensor) -> torch.Tensor:
        B, T, C = residual.shape
        combined_flat = torch.zeros(B * T, C, device=residual.device, dtype=residual.dtype)
        for eid, out in expert_outputs.items():
            pack = expert_inputs[str(eid)]
            if isinstance(pack, dict) and ("positions" in pack):
                pos = pack["positions"].to(residual.device)
                w = pack["weights"].to(residual.device).unsqueeze(-1)
                combined_flat.index_add_(0, pos, out * w)
            else:
                combined_flat += out.reshape(B * T, C)
        return residual + combined_flat.view(B, T, C)

    def _collect_meta(self, metas: List[dict]):
        if not metas:
            return 0.0, 0.0, 0.0, 0.0, 0
        queue = sum(float(m.get('queue_lat', 0.0)) for m in metas)
        cold = sum(float(m.get('cold_penalty', 0.0)) for m in metas)
        net = sum(float(m.get('net_lat', 0.0)) for m in metas)
        comp = sum(float(m.get('comp_lat', 0.0)) for m in metas)
        retry = sum(int(m.get('retry_cnt', 0)) for m in metas)
        return queue, cold, net, comp, retry

    def run_step(self, step: int, tenant_id: str):
        profile = self.data.get_profile(tenant_id)
        arrival_gap_ms = self.trace_sim.advance_arrival(profile.behavior) if self.trace_sim is not None else 0.0
        batch = self.data.next_batch(tenant_id)
        x = batch.x.to(self.device)
        y = batch.y.to(self.device)
        trace_id = f"sp_{step}_{tenant_id}_{uuid.uuid4().hex[:6]}"

        metrics_before = self.tier_mgr.snapshot_metrics()
        dynamic_aux = self._build_dynamic_aux(tenant_id, arrival_gap_ms)
        pred = self.predictor.predict(tenant_id, dynamic_aux) if self.cfg.use_predictor else self._fallback_pred(tenant_id)
        top_pred = torch.topk(pred, k=min(self.cfg.prefetch_topk, self.cfg.num_experts)).indices.tolist()
        plan_seed = torch.topk(pred, k=min(self.cfg.planner_candidate_topk, self.cfg.num_experts)).indices.tolist()
        decision = self.planner.plan(tenant_id, pred, plan_seed, self.bundle_builder, step)
        prefetch_ms = self._apply_bundle_lifecycle(decision, step)

        clear_active_lora(self.experts)
        self.registry.zero_grad(tenant_id)

        invoke_metas: List[dict] = []

        if self.bridge is not None:
            pre_iv = self.bridge.pre_fwd(x, step, trace_id)
            pre_out = pre_iv.obj
            invoke_metas.append({**pre_iv.meta, 'retry_cnt': pre_iv.retry_cnt})
        else:
            with torch.no_grad():
                pre_out = self.pre(x)

        expert_inputs = pre_out.get('expert_inputs_sparse', pre_out['expert_inputs'])
        residual = pre_out['context']['residual'].to(self.device)
        actual_counts = self._counts_from_sparse_inputs(expert_inputs, self.cfg.num_experts)
        unique_experts = sorted(int(e) for e in actual_counts.nonzero(as_tuple=False).reshape(-1).tolist())
        actual_top = self._top_experts_by_count(actual_counts, self.cfg.actual_topk)
        if not unique_experts:
            unique_experts = top_pred[:1]
            actual_top = unique_experts

        for e in unique_experts:
            if e not in decision.expert_to_inst:
                decision.expert_to_inst[e] = self.planner._expert_candidate_insts(e)[0]

        per_inst_load_ms = self._activate_states(tenant_id, decision.expert_to_inst, step)

        expert_outputs = {}
        expert_token_counts = {}
        modes = {eid: ('hot' if eid in actual_top else 'cold') for eid in unique_experts}
        inputs_by_eid: Dict[int, torch.Tensor] = {}
        for eid in unique_experts:
            pack = expert_inputs[str(eid)]
            if isinstance(pack, dict) and ('tokens' in pack):
                tokens = pack['tokens'].to(self.device)
                expert_token_counts[eid] = int(tokens.shape[0])
                inputs_by_eid[eid] = tokens
            else:
                tokens = pack.to(self.device)
                expert_token_counts[eid] = int(tokens.shape[0] * tokens.shape[1]) if tokens.dim() >= 2 else int(tokens.numel())
                inputs_by_eid[eid] = tokens

        if self.bridge is not None:
            exp_results = self.bridge.expert_fwd_many(inputs_by_eid, modes, step, trace_id)
            expert_results_payload = []
            for iv in exp_results:
                invoke_metas.append({**iv.meta, 'retry_cnt': iv.retry_cnt})
                eid = int(iv.obj['eid'])
                expert_outputs[eid] = iv.obj['out'].to(self.device)
                expert_results_payload.append({'eid': eid, 'out': iv.obj['out']})
            post_iv = self.bridge.post_fwd(expert_results_payload, pre_out['context'], y, unique_experts, step, trace_id)
            invoke_metas.append({**post_iv.meta, 'retry_cnt': post_iv.retry_cnt})
            logits = post_iv.obj['logits'].to(self.device)
            loss = torch.tensor(float(post_iv.obj['loss']), device=self.device, requires_grad=False)
            acc5 = float(post_iv.obj.get('acc5', 0.0))
            if self.cfg.use_controller_stage_backward:
                post_bw = self.bridge.post_bwd(step, trace_id)
                invoke_metas.append({**post_bw.meta, 'retry_cnt': post_bw.retry_cnt})
                grad_out_by_eid = {int(k): v.to(self.device) for k, v in post_bw.obj.get('grads_out_by_eid', {}).items()}
                grad_residual = post_bw.obj.get('grad_residual')
                grad_residual = None if grad_residual is None else grad_residual.to(self.device)
                exp_bw = self.bridge.expert_bwd_many(grad_out_by_eid, modes, step, trace_id)
                grad_inp_by_eid = {}
                for iv in exp_bw:
                    invoke_metas.append({**iv.meta, 'retry_cnt': iv.retry_cnt})
                    if iv.obj.get('ok', False):
                        grad_inp_by_eid[int(iv.obj['eid'])] = iv.obj['grad_inp'].to(self.device)
                pre_bw = self.bridge.pre_bwd(grad_residual, grad_inp_by_eid, step, trace_id)
                invoke_metas.append({**pre_bw.meta, 'retry_cnt': pre_bw.retry_cnt})
                step_ivs = self.bridge.expert_step_many(unique_experts, modes, step)
                for iv in step_ivs:
                    invoke_metas.append({**iv.meta, 'retry_cnt': iv.retry_cnt})
                self.registry.step(tenant_id)
            else:
                # fallback local backward only for training signal
                combined = self._combine_sparse_expert_outputs(expert_outputs, expert_inputs, residual)
                _, loss_t = self._post_forward(combined, y)
                loss_t.backward()
                self.registry.step(tenant_id)
                loss = loss_t.detach()
        else:
            for eid in unique_experts:
                expert_outputs[eid] = self.experts[eid](inputs_by_eid[eid])
            combined = self._combine_sparse_expert_outputs(expert_outputs, expert_inputs, residual)
            logits, loss_t = self._post_forward(combined, y)
            loss_t.backward()
            self.registry.step(tenant_id)
            loss = loss_t.detach()
            with torch.no_grad():
                top5 = torch.topk(logits.view(-1, logits.shape[-1]), k=min(5, logits.shape[-1]), dim=-1).indices
                acc5 = float((top5 == y.view(-1).unsqueeze(-1)).any(dim=-1).float().mean().item())

        self.predictor.update_history(tenant_id, actual_counts, dynamic_aux)
        self.bundle_builder.update_from_request(tenant_id, actual_top or unique_experts)
        for bp in decision.prefetch_bundles:
            if any(e in (actual_top or unique_experts) for e in bp.experts):
                self.bundle_builder.note_bundle_hit(tenant_id, bp.keys)

        if self.bridge is None:
            queue_ms = cold_start_ms = network_ms = compute_ms = 0.0
            retry_cnt = 0
            if self.trace_sim is not None:
                per_inst_token_counts = defaultdict(int)
                per_inst_expert_counts = defaultdict(int)
                for eid in unique_experts:
                    inst_id = decision.expert_to_inst[eid]
                    per_inst_token_counts[inst_id] += expert_token_counts[eid]
                    per_inst_expert_counts[inst_id] += 1
                service_paths = []
                for inst_id in sorted(set(decision.expert_to_inst[e] for e in unique_experts)):
                    bd = self.trace_sim.reserve(self.instances[inst_id], per_inst_token_counts[inst_id], per_inst_expert_counts[inst_id])
                    service_paths.append((bd.queue_ms, bd.cold_start_ms, bd.network_ms, bd.service_ms))
                if service_paths:
                    queue_ms = max(x[0] for x in service_paths)
                    cold_start_ms = max(x[1] for x in service_paths)
                    network_ms = max(x[2] for x in service_paths)
                    compute_ms = max(x[3] for x in service_paths)
        else:
            queue_ms, cold_start_ms, network_ms, compute_ms, retry_cnt = self._collect_meta(invoke_metas)

        request_base_ms = 5.0
        load_ms = max(per_inst_load_ms.values()) if per_inst_load_ms else 0.0
        total_ms = request_base_ms + queue_ms + prefetch_ms + load_ms + network_ms + compute_ms

        md = self.tier_mgr.metrics_delta(metrics_before)
        pre_gpu_hits = md.get('pre_gpu_hits', 0.0)
        pre_cpu_hits = md.get('pre_cpu_hits', 0.0)
        pre_oss_misses = md.get('pre_oss_misses', 0.0)
        total_keys = max(1.0, pre_gpu_hits + pre_cpu_hits + pre_oss_misses)
        pre_gpu_hit_ratio = pre_gpu_hits / total_keys
        pre_cpu_hit_ratio = pre_cpu_hits / total_keys
        pre_oss_miss_ratio = pre_oss_misses / total_keys
        post_gpu_resident = sum(1 for e in unique_experts for layer in ('up', 'down')
                                if self.tier_mgr.state_on_inst(decision.expert_to_inst[e], StateKey(tenant_id, e, layer)) == 'gpu')
        post_gpu_resident_ratio = post_gpu_resident / max(1.0, 2 * len(unique_experts))

        bundle_hit = 0.0
        if decision.prefetch_bundles:
            hit_bundles = 0
            for bp in decision.prefetch_bundles:
                if any(e in (actual_top or unique_experts) for e in bp.experts):
                    hit_bundles += 1
            bundle_hit = hit_bundles / max(1, len(decision.prefetch_bundles))

        row = {
            'step': step,
            'tenant_id': tenant_id,
            'tenant_domain': batch.domain,
            'tenant_behavior': profile.behavior,
            'loss': float(loss.item()) if torch.is_tensor(loss) else float(loss),
            'acc5': acc5,
            'num_active_experts': len(unique_experts),
            'active_token_dispatches': int(actual_counts.sum().item()),
            'active_frac': float(len(unique_experts) / max(1, self.cfg.num_experts)),
            'arrival_gap_ms': float(arrival_gap_ms),
            'queue_ms': float(queue_ms),
            'prefetch_ms': float(prefetch_ms),
            'load_ms': float(load_ms),
            'cold_start_ms': float(cold_start_ms),
            'network_ms': float(network_ms),
            'compute_ms': float(compute_ms),
            'retry_cnt': int(retry_cnt),
            'total_ms': float(total_ms),
            'pre_gpu_hit_count': int(pre_gpu_hits),
            'pre_cpu_hit_count': int(pre_cpu_hits),
            'pre_oss_miss_count': int(pre_oss_misses),
            'pre_gpu_hit_ratio': float(pre_gpu_hit_ratio),
            'pre_cpu_hit_ratio': float(pre_cpu_hit_ratio),
            'pre_oss_miss_ratio': float(pre_oss_miss_ratio),
            'post_gpu_resident_count': int(post_gpu_resident),
            'post_gpu_resident_ratio': float(post_gpu_resident_ratio),
            'planner_instances': '|'.join(sorted(set(decision.expert_to_inst.values()))),
            'bundle_count': int(len(decision.prefetch_bundles)),
            'bundle_hit_ratio': float(bundle_hit),
            'cpu_stage_bundle_count': int(len(getattr(decision, 'cpu_stage_bundles', []))),
            'spill_bundle_count': int(len(getattr(decision, 'spill_bundles', []))),
            'pred_top': ','.join(map(str, top_pred)),
            'actual_top': ','.join(map(str, actual_top)),
            'actual_all_active': ','.join(map(str, unique_experts)),
        }
        self.prev_metrics_by_tenant[tenant_id] = row
        self.step_rows.append(row)
        return row

    def _post_forward(self, x: torch.Tensor, targets: torch.Tensor):
        for block in self.post.post_blocks:
            x = block(x)
        x = self.post.ln_f(x)
        logits = self.post.lm_head(x)
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def run(self) -> Dict[str, float]:
        for step in range(1, self.cfg.num_steps + 1):
            tenant_id = self.data.sample_tenant(step)
            row = self.run_step(step, tenant_id)
            if step % self.cfg.log_every == 0:
                print(
                    f"[second-point] step={step} tenant={tenant_id} loss={row['loss']:.4f} acc5={row['acc5']:.4f} "
                    f"total_ms={row['total_ms']:.2f} active={row['num_active_experts']} queue={row['queue_ms']:.2f} "
                    f"bundle={row['bundle_count']} hit={row['pre_gpu_hit_ratio']:.2f}/{row['pre_cpu_hit_ratio']:.2f}/{row['pre_oss_miss_ratio']:.2f} retry={row['retry_cnt']}"
                )
        return self.write_outputs()

    def write_outputs(self) -> Dict[str, float]:
        out_csv = self.cfg.out_dir_path / 'second_point_step_metrics.csv'
        with out_csv.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(self.step_rows[0].keys()))
            w.writeheader()
            w.writerows(self.step_rows)
        totals = [r['total_ms'] for r in self.step_rows]
        losses = [r['loss'] for r in self.step_rows]
        accs = [r['acc5'] for r in self.step_rows]
        overlap = []
        for r in self.step_rows:
            pred = {int(x) for x in r['pred_top'].split(',') if x != ''}
            act = {int(x) for x in r['actual_top'].split(',') if x != ''}
            overlap.append(len(pred & act) / max(1, len(pred)))
        summary = {
            'avg_total_ms': float(np.mean(totals)),
            'p95_total_ms': float(np.percentile(totals, 95)),
            'p99_total_ms': float(np.percentile(totals, 99)),
            'avg_loss': float(np.mean(losses)),
            'avg_acc5': float(np.mean(accs)),
            'avg_pred_overlap': float(np.mean(overlap)),
            'avg_queue_ms': float(np.mean([r['queue_ms'] for r in self.step_rows])),
            'avg_cold_start_ms': float(np.mean([r['cold_start_ms'] for r in self.step_rows])),
            'avg_bundle_count': float(np.mean([r['bundle_count'] for r in self.step_rows])),
            'avg_bundle_hit_ratio': float(np.mean([r['bundle_hit_ratio'] for r in self.step_rows])),
            'avg_pre_gpu_hit_ratio': float(np.mean([r['pre_gpu_hit_ratio'] for r in self.step_rows])),
            'avg_pre_cpu_hit_ratio': float(np.mean([r['pre_cpu_hit_ratio'] for r in self.step_rows])),
            'avg_pre_oss_miss_ratio': float(np.mean([r['pre_oss_miss_ratio'] for r in self.step_rows])),
            'avg_post_gpu_resident_ratio': float(np.mean([r['post_gpu_resident_ratio'] for r in self.step_rows])),
            'avg_retry_cnt': float(np.mean([r['retry_cnt'] for r in self.step_rows])),
            'avg_cpu_stage_bundle_count': float(np.mean([r['cpu_stage_bundle_count'] for r in self.step_rows])),
        }
        summary.update(self.tier_mgr.summary())
        summary.update({
            'profile': self.cfg.profile,
            'exp_mode': self.cfg.exp_mode,
            'bridge_enabled': float(self.bridge is not None),
            'trace_enabled': float(self.trace_sim is not None),
            'use_predictor': float(self.cfg.use_predictor),
            'use_bundle': float(self.cfg.use_bundle),
            'use_cpu_tier': float(self.cfg.use_cpu_tier),
            'use_oss_tier': float(self.cfg.use_oss_tier),
            'use_optimizer_tiering': float(self.cfg.use_optimizer_tiering),
        })
        out_json = self.cfg.out_dir_path / 'second_point_summary.json'
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        return summary
