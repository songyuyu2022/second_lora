from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Iterable, Optional, Set, Any
from collections import defaultdict, deque
from pathlib import Path
import copy
import os
import torch
import torch.nn as nn

from .lora_runtime import StateKey, LoRAStateModule


@dataclass
class StateMeta:
    key: StateKey
    size_bytes: int
    global_tier: str = "oss"
    last_access_step: int = -1
    hit_count: int = 0
    miss_count: int = 0
    load_count: int = 0


@dataclass
class SimInstance:
    inst_id: str
    meta: dict
    gpu_keys: Set[StateKey] = field(default_factory=set)
    cpu_keys: Set[StateKey] = field(default_factory=set)
    last_used_step: int = -1

    def performance(self) -> float:
        return float((self.meta or {}).get("performance", 1.0))

    def rtt_ms(self) -> float:
        return float((self.meta or {}).get("rtt_ms", (self.meta or {}).get("net_latency_ms", 5.0)))

    def cold_start_ms(self) -> float:
        return float((self.meta or {}).get("cold_start_ms", 50.0))


class TenantLoRARegistry(nn.Module):
    def __init__(self, tenant_ids: List[str], num_experts: int, up_in: int, up_out: int, down_in: int, down_out: int,
                 rank: int, alpha: float, dropout_p: float, lr: float, weight_decay: float):
        super().__init__()
        self.tenant_ids = list(tenant_ids)
        self.num_experts = int(num_experts)
        self.modules_map = nn.ModuleDict()
        self.state_meta: Dict[StateKey, StateMeta] = {}
        self.optimizers: Dict[str, torch.optim.Optimizer] = {}
        self.param_to_key: Dict[int, StateKey] = {}
        for tenant_id in self.tenant_ids:
            per_tenant = nn.ModuleDict()
            params = []
            for e in range(self.num_experts):
                for layer_name, in_f, out_f in (("up", up_in, up_out), ("down", down_in, down_out)):
                    key = StateKey(tenant_id, e, layer_name)
                    key_str = self._key_to_str(key)
                    mod = LoRAStateModule(in_f, out_f, rank, alpha, dropout_p)
                    per_tenant[key_str] = mod
                    for p in mod.parameters():
                        self.param_to_key[id(p)] = key
                    params.extend(list(mod.parameters()))
                    self.state_meta[key] = StateMeta(key, self._estimate_size(mod))
            self.modules_map[tenant_id] = per_tenant
            self.optimizers[tenant_id] = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    def _estimate_size(self, module: LoRAStateModule) -> int:
        total = 0
        for p in module.parameters():
            total += p.numel() * torch.tensor([], dtype=p.dtype).element_size()
        return int(total)

    @staticmethod
    def _key_to_str(key: StateKey) -> str:
        return f"{key.tenant_id}__e{key.expert_id}__{key.layer_name}"

    def get_module(self, key: StateKey) -> LoRAStateModule:
        return self.modules_map[key.tenant_id][self._key_to_str(key)]

    def get_optimizer(self, tenant_id: str):
        return self.optimizers[tenant_id]

    def _module_params(self, key: StateKey):
        return list(self.get_module(key).parameters())

    def zero_grad(self, tenant_id: str):
        self.optimizers[tenant_id].zero_grad(set_to_none=True)

    def step(self, tenant_id: str):
        self.optimizers[tenant_id].step()

    def move_optimizer_state(self, key: StateKey, device: str | torch.device):
        opt = self.optimizers[key.tenant_id]
        dev = torch.device(device)
        for p in self._module_params(key):
            state = opt.state.get(p, None)
            if not state:
                continue
            for sk, sv in list(state.items()):
                if torch.is_tensor(sv):
                    state[sk] = sv.to(dev, non_blocking=(dev.type == 'cuda'))

    def optimizer_state_blob(self, key: StateKey, target_device: str | torch.device = 'cpu') -> Dict[str, Dict[str, Any]]:
        opt = self.optimizers[key.tenant_id]
        blob: Dict[str, Dict[str, Any]] = {}
        mod = self.get_module(key)
        for name, p in mod.named_parameters():
            state = opt.state.get(p, None)
            if not state:
                continue
            out = {}
            for sk, sv in state.items():
                if torch.is_tensor(sv):
                    out[sk] = sv.detach().to(target_device).clone()
                else:
                    out[sk] = copy.deepcopy(sv)
            blob[name] = out
        return blob

    def load_optimizer_state_blob(self, key: StateKey, blob: Dict[str, Dict[str, Any]], device: str | torch.device | None = None):
        if not blob:
            return
        opt = self.optimizers[key.tenant_id]
        dev = None if device is None else torch.device(device)
        mod = self.get_module(key)
        params = dict(mod.named_parameters())
        for name, state_blob in blob.items():
            p = params.get(name)
            if p is None:
                continue
            state = opt.state.setdefault(p, {})
            for sk, sv in state_blob.items():
                if torch.is_tensor(sv):
                    state[sk] = sv.to(dev if dev is not None else p.device, non_blocking=((dev or p.device).type == 'cuda'))
                else:
                    state[sk] = copy.deepcopy(sv)


class TierManager:
    def __init__(self, instances: Dict[str, SimInstance], registry: TenantLoRARegistry, gpu_state_capacity: int,
                 cpu_state_capacity: int, gpu_hit_latency_ms: float, cpu_to_gpu_latency_ms: float, oss_to_cpu_latency_ms: float,
                 migration_cost_ms: float, instance_idle_steps: int, oss_root: Optional[Path] = None,
                 use_pinned_cpu: bool = True, use_cpu_tier: bool = True, use_oss_tier: bool = True,
                 use_optimizer_tiering: bool = True):
        self.instances = instances
        self.registry = registry
        self.gpu_state_capacity = int(gpu_state_capacity)
        self.cpu_state_capacity = int(cpu_state_capacity)
        self.gpu_hit_latency_ms = float(gpu_hit_latency_ms)
        self.cpu_to_gpu_latency_ms = float(cpu_to_gpu_latency_ms)
        self.oss_to_cpu_latency_ms = float(oss_to_cpu_latency_ms)
        self.migration_cost_ms = float(migration_cost_ms)
        self.instance_idle_steps = int(instance_idle_steps)
        self.global_gpu_lru: Dict[str, deque] = {iid: deque() for iid in instances.keys()}
        self.global_cpu_lru: Dict[str, deque] = {iid: deque() for iid in instances.keys()}
        self.cpu_blobs: Dict[str, Dict[StateKey, dict]] = {iid: {} for iid in instances.keys()}
        self.cpu_opt_blobs: Dict[str, Dict[StateKey, dict]] = {iid: {} for iid in instances.keys()}
        self.oss_root = Path(oss_root) if oss_root is not None else Path("second_point_artifacts/oss_store")
        self.oss_root.mkdir(parents=True, exist_ok=True)
        self.use_pinned_cpu = bool(use_pinned_cpu)
        self.use_cpu_tier = bool(use_cpu_tier)
        self.use_oss_tier = bool(use_oss_tier)
        self.use_optimizer_tiering = bool(use_optimizer_tiering)
        self.metrics = defaultdict(float)

    def snapshot_metrics(self) -> Dict[str, float]:
        return dict(self.metrics)

    def metrics_delta(self, before: Dict[str, float]) -> Dict[str, float]:
        now = self.snapshot_metrics()
        keys = set(before.keys()) | set(now.keys())
        return {k: float(now.get(k, 0.0) - before.get(k, 0.0)) for k in keys}

    def _state_path(self, key: StateKey) -> Path:
        return self.oss_root / key.tenant_id / f"expert_{key.expert_id}" / f"{key.layer_name}.pt"

    def _opt_path(self, key: StateKey) -> Path:
        return self.oss_root / key.tenant_id / f"expert_{key.expert_id}" / f"{key.layer_name}.opt.pt"

    def _cpu_copy(self, key: StateKey) -> dict:
        mod = self.registry.get_module(key)
        blob = {}
        for name, tensor in mod.state_dict().items():
            t = tensor.detach().cpu().clone()
            if self.use_pinned_cpu and t.device.type == "cpu":
                try:
                    t = t.pin_memory()
                except Exception:
                    pass
            blob[name] = t
        return blob

    def _cpu_opt_copy(self, key: StateKey) -> dict:
        if not self.use_optimizer_tiering:
            return {}
        blob = self.registry.optimizer_state_blob(key, target_device='cpu')
        if self.use_pinned_cpu:
            for st in blob.values():
                for sk, sv in list(st.items()):
                    if torch.is_tensor(sv) and sv.device.type == 'cpu':
                        try:
                            st[sk] = sv.pin_memory()
                        except Exception:
                            pass
        return blob

    def _atomic_torch_save(self, obj: Any, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _save_to_oss(self, key: StateKey):
        if not self.use_oss_tier:
            return
        path = self._state_path(key)
        self._atomic_torch_save(self._cpu_copy(key), path)
        if self.use_optimizer_tiering:
            self._atomic_torch_save(self._cpu_opt_copy(key), self._opt_path(key))

    def _load_from_oss(self, key: StateKey) -> bool:
        if not self.use_oss_tier:
            return False
        path = self._state_path(key)
        if not path.exists():
            return False
        try:
            blob = torch.load(path, map_location="cpu")
            if not isinstance(blob, dict) or len(blob) == 0:
                raise RuntimeError("empty_or_invalid_param_blob")
        except Exception:
            # corrupted/truncated OSS file from prior interrupted run; rebuild from in-memory module
            try:
                if path.exists():
                    path.unlink()
            except Exception:
                pass
            self._save_to_oss(key)
            blob = torch.load(path, map_location="cpu")
        self.registry.get_module(key).load_state_dict(blob, strict=True)
        if self.use_optimizer_tiering:
            opt_path = self._opt_path(key)
            if opt_path.exists():
                try:
                    opt_blob = torch.load(opt_path, map_location='cpu')
                    if isinstance(opt_blob, dict):
                        self.registry.load_optimizer_state_blob(key, opt_blob, device='cpu')
                except Exception:
                    try:
                        if opt_path.exists():
                            opt_path.unlink()
                    except Exception:
                        pass
                    self._atomic_torch_save(self._cpu_opt_copy(key), opt_path)
                    try:
                        opt_blob = torch.load(opt_path, map_location='cpu')
                        if isinstance(opt_blob, dict):
                            self.registry.load_optimizer_state_blob(key, opt_blob, device='cpu')
                    except Exception:
                        pass
        return True

    def _ensure_cpu_blob(self, inst_id: str, key: StateKey):
        if key not in self.cpu_blobs[inst_id]:
            self.cpu_blobs[inst_id][key] = self._cpu_copy(key)
        if self.use_optimizer_tiering and key not in self.cpu_opt_blobs[inst_id]:
            self.cpu_opt_blobs[inst_id][key] = self._cpu_opt_copy(key)

    def touch_instance(self, inst_id: str, step: int) -> float:
        inst = self.instances[inst_id]
        cold = 0.0
        if inst.last_used_step < 0 or (step - inst.last_used_step) > self.instance_idle_steps:
            cold = inst.cold_start_ms()
        inst.last_used_step = step
        return float(cold)

    def peek_cold_start(self, inst_id: str, step: int) -> float:
        inst = self.instances[inst_id]
        if inst.last_used_step < 0 or (step - inst.last_used_step) > self.instance_idle_steps:
            return inst.cold_start_ms()
        return 0.0

    def _lru_touch(self, dq: deque, key: StateKey):
        try:
            dq.remove(key)
        except ValueError:
            pass
        dq.append(key)

    def _evict_gpu_to_cpu(self, inst: SimInstance, victim: StateKey):
        if victim not in inst.gpu_keys:
            return
        inst.gpu_keys.remove(victim)
        if not self.use_cpu_tier:
            # direct spill when CPU tier disabled
            if self.use_oss_tier:
                self._save_to_oss(victim)
                self.registry.state_meta[victim].global_tier = "oss"
                self.metrics["gpu_to_oss_evictions"] += 1
            return
        inst.cpu_keys.add(victim)
        self._ensure_cpu_blob(inst.inst_id, victim)
        if self.use_optimizer_tiering:
            self.registry.move_optimizer_state(victim, 'cpu')
            self.metrics["optimizer_gpu_to_cpu_evictions"] += 1
        self._lru_touch(self.global_cpu_lru[inst.inst_id], victim)
        self.registry.state_meta[victim].global_tier = "cpu"
        self.metrics["gpu_to_cpu_evictions"] += 1

    def _evict_cpu_to_oss(self, inst: SimInstance, victim: StateKey):
        if victim in inst.cpu_keys:
            inst.cpu_keys.remove(victim)
            self._ensure_cpu_blob(inst.inst_id, victim)
            self._save_to_oss(victim)
            self.cpu_blobs[inst.inst_id].pop(victim, None)
            self.cpu_opt_blobs[inst.inst_id].pop(victim, None)
            self.registry.state_meta[victim].global_tier = "oss"
            self.metrics["cpu_to_oss_evictions"] += 1
            self.metrics["optimizer_cpu_to_oss_evictions"] += 1

    def _ensure_capacity(self, inst: SimInstance, target: str):
        if target == "gpu":
            dq = self.global_gpu_lru[inst.inst_id]
            while len(inst.gpu_keys) > self.gpu_state_capacity and dq:
                victim = dq.popleft()
                if victim in inst.gpu_keys:
                    self._evict_gpu_to_cpu(inst, victim)
        elif target == "cpu":
            dq = self.global_cpu_lru[inst.inst_id]
            while len(inst.cpu_keys) > self.cpu_state_capacity and dq:
                victim = dq.popleft()
                if victim in inst.cpu_keys:
                    self._evict_cpu_to_oss(inst, victim)

    def state_on_inst(self, inst_id: str, key: StateKey) -> str:
        inst = self.instances[inst_id]
        if key in inst.gpu_keys:
            return "gpu"
        if key in inst.cpu_keys:
            return "cpu"
        return "oss"

    def ensure_state(self, inst_id: str, key: StateKey, step: int, to_gpu: bool = True) -> Tuple[str, float]:
        inst = self.instances[inst_id]
        meta = self.registry.state_meta[key]
        meta.last_access_step = step
        pre_tier = self.state_on_inst(inst_id, key)
        if pre_tier == "gpu":
            meta.hit_count += 1
            self.metrics["pre_gpu_hits"] += 1
            self._lru_touch(self.global_gpu_lru[inst_id], key)
            return "gpu_hit", self.gpu_hit_latency_ms
        if pre_tier == "cpu":
            meta.hit_count += 1
            self.metrics["pre_cpu_hits"] += 1
            blob = self.cpu_blobs[inst_id].get(key)
            if blob is not None:
                self.registry.get_module(key).load_state_dict(blob, strict=True)
            if self.use_optimizer_tiering:
                opt_blob = self.cpu_opt_blobs[inst_id].get(key)
                if opt_blob:
                    self.registry.load_optimizer_state_blob(key, opt_blob, device='cpu')
            if to_gpu:
                inst.gpu_keys.add(key)
                self.registry.get_module(key).to('cuda' if torch.cuda.is_available() else 'cpu')
                if self.use_optimizer_tiering:
                    self.registry.move_optimizer_state(key, 'cuda' if torch.cuda.is_available() else 'cpu')
                    self.metrics["optimizer_cpu_to_gpu_loads"] += 1
                self._lru_touch(self.global_gpu_lru[inst_id], key)
                self._ensure_capacity(inst, "gpu")
                meta.global_tier = "gpu"
                self.metrics["cpu_to_gpu_loads"] += 1
                return "cpu_to_gpu", self.cpu_to_gpu_latency_ms + self.migration_cost_ms
            return "cpu_stage", 0.5 * self.cpu_to_gpu_latency_ms

        self.metrics["pre_oss_misses"] += 1
        meta.miss_count += 1
        meta.load_count += 1
        loaded = self._load_from_oss(key)
        if (not loaded) and self.use_oss_tier:
            self._save_to_oss(key)
            self._load_from_oss(key)

        # if cpu tier disabled, load directly to gpu (or keep cpu local only)
        if not self.use_cpu_tier:
            if to_gpu:
                inst.gpu_keys.add(key)
                self.registry.get_module(key).to('cuda' if torch.cuda.is_available() else 'cpu')
                if self.use_optimizer_tiering:
                    self.registry.move_optimizer_state(key, 'cuda' if torch.cuda.is_available() else 'cpu')
                    self.metrics["optimizer_oss_to_gpu_loads"] += 1
                self._lru_touch(self.global_gpu_lru[inst_id], key)
                self._ensure_capacity(inst, "gpu")
                meta.global_tier = "gpu"
                self.metrics["oss_to_gpu_loads"] += 1
                return "oss_to_gpu", self.oss_to_cpu_latency_ms + self.cpu_to_gpu_latency_ms + self.migration_cost_ms
            return "oss_stub", self.oss_to_cpu_latency_ms

        inst.cpu_keys.add(key)
        self._ensure_cpu_blob(inst_id, key)
        self._lru_touch(self.global_cpu_lru[inst_id], key)
        self._ensure_capacity(inst, "cpu")
        self.metrics["oss_to_cpu_stages"] += 1
        if self.use_optimizer_tiering:
            self.metrics["optimizer_oss_to_cpu_stages"] += 1
        if to_gpu:
            inst.gpu_keys.add(key)
            self.registry.get_module(key).to('cuda' if torch.cuda.is_available() else 'cpu')
            if self.use_optimizer_tiering:
                self.registry.move_optimizer_state(key, 'cuda' if torch.cuda.is_available() else 'cpu')
                self.metrics["optimizer_oss_to_gpu_loads"] += 1
            self._lru_touch(self.global_gpu_lru[inst_id], key)
            self._ensure_capacity(inst, "gpu")
            meta.global_tier = "gpu"
            self.metrics["oss_to_gpu_loads"] += 1
            return "oss_to_gpu", self.oss_to_cpu_latency_ms + self.cpu_to_gpu_latency_ms + self.migration_cost_ms
        meta.global_tier = "cpu"
        return "oss_to_cpu", self.oss_to_cpu_latency_ms + self.migration_cost_ms

    def prefetch_states(self, inst_id: str, keys: Iterable[StateKey], step: int, to_gpu: bool = True) -> float:
        total = 0.0
        for key in keys:
            tier = self.state_on_inst(inst_id, key)
            if tier == "gpu" and to_gpu:
                self.metrics["prefetch_gpu_already"] += 1
                continue
            if tier == "cpu" and not to_gpu:
                self.metrics["prefetch_cpu_already"] += 1
                continue
            _, lat = self.ensure_state(inst_id, key, step, to_gpu=to_gpu)
            total += lat
            self.metrics["prefetch_ops"] += 1
        return total

    def cpu_stage_bundle(self, inst_id: str, bundle: Iterable[StateKey], step: int) -> float:
        total = self.prefetch_states(inst_id, bundle, step, to_gpu=False)
        self.metrics['cpu_stage_bundles'] += 1
        return total

    def promote_bundle(self, inst_id: str, bundle: Iterable[StateKey], step: int) -> float:
        total = self.prefetch_states(inst_id, bundle, step, to_gpu=True)
        self.metrics["promote_bundles"] += 1
        return total

    def prefetch_bundle(self, inst_id: str, bundle: Iterable[StateKey], step: int) -> float:
        total = self.prefetch_states(inst_id, bundle, step, to_gpu=False)
        self.metrics["prefetch_bundles"] += 1
        return total

    def demote_bundle(self, inst_id: str, bundle: Iterable[StateKey]) -> float:
        inst = self.instances[inst_id]
        moved = 0.0
        for key in bundle:
            if key in inst.gpu_keys:
                self._evict_gpu_to_cpu(inst, key)
                moved += self.migration_cost_ms
        self.metrics["demote_bundles"] += 1
        return moved

    def spill_bundle(self, inst_id: str, bundle: Iterable[StateKey]) -> float:
        inst = self.instances[inst_id]
        moved = 0.0
        for key in bundle:
            if key in inst.gpu_keys:
                self._evict_gpu_to_cpu(inst, key)
                moved += self.migration_cost_ms
            if key in inst.cpu_keys:
                self._evict_cpu_to_oss(inst, key)
                moved += self.migration_cost_ms
        self.metrics["spill_bundles"] += 1
        return moved

    def get_gpu_pressure(self, inst_id: str) -> float:
        return len(self.instances[inst_id].gpu_keys) / max(1, self.gpu_state_capacity)

    def summary(self) -> Dict[str, float]:
        out = dict(self.metrics)
        out["total_gpu_states"] = sum(len(v.gpu_keys) for v in self.instances.values())
        out["total_cpu_states"] = sum(len(v.cpu_keys) for v in self.instances.values())
        out["cpu_blob_states"] = sum(len(v) for v in self.cpu_blobs.values())
        out["cpu_opt_blob_states"] = sum(len(v) for v in self.cpu_opt_blobs.values())
        out["oss_files"] = sum(1 for _ in self.oss_root.rglob('*.pt'))
        return out
