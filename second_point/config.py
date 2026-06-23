
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Dict, Any
import json

@dataclass
class SecondPointConfig:
    repo_root: str = "."
    data_path: str = "input.txt"
    instances_path: str = "instances.json"
    func_map_path: str = "func_map.json"
    dataset_root: str = "second_point/dataset"
    device: str = "cuda"
    seed: int = 42

    # execution profiles
    profile: str = "gpu_real"   # smoke_cpu | gpu_real | hf_chain
    exp_mode: str = "full"      # full | no_predict | no_bundle | no_tiering | no_trace | no_controller | greedy | no_opt_tiering | no_cpu_tier | no_oss_tier
    run_tag: str = ""
    save_config_snapshot: bool = True

    num_tenants: int = 8
    batch_size: int = 8
    seq_len: int = 32
    num_steps: int = 200

    n_embed: int = 128
    n_head: int = 4
    n_layer: int = 4
    num_experts: int = 8
    top_k: int = 2
    split_layer_idx: int = 1
    dropout: float = 0.1

    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_lr: float = 3e-4
    weight_decay: float = 0.0

    # planner / bundle
    horizon: int = 4
    prefetch_topk: int = 4
    planner_candidate_topk: int = 6
    actual_topk: int = 4
    graph_edge_threshold: float = 0.15
    bundle_max_size: int = 4
    plan_discount: float = 0.82
    prefetch_bundle_budget: int = 3
    spill_bundle_budget: int = 2
    bundle_reuse_bonus: float = 1.25
    bundle_fragment_penalty: float = 0.2
    bundle_use_spectral: bool = False

    # execution / ablation hooks
    use_predictor: bool = True
    use_bundle: bool = True
    planner_mode: str = "rolling"      # rolling | greedy
    use_cpu_tier: bool = True
    use_oss_tier: bool = True
    use_optimizer_tiering: bool = True

    # state tiers
    instance_idle_steps: int = 20
    gpu_state_capacity: int = 48
    cpu_state_capacity: int = 192
    oss_root: str = "second_point_artifacts/oss_store"
    gpu_hit_latency_ms: float = 0.0
    cpu_to_gpu_latency_ms: float = 8.0
    oss_to_cpu_latency_ms: float = 25.0
    migration_cost_ms: float = 3.0
    cpu_cache_use_pinned: bool = True

    # predictor
    demand_window: int = 8
    demand_hidden: int = 32
    demand_use_gru: bool = True
    demand_train_every: int = 5
    demand_min_obs: int = 16
    demand_lr: float = 5e-3
    demand_residual_weight: float = 0.35
    demand_dynamic_feat_dim: int = 8

    # dataset-driven tenant stream
    max_records_per_domain: int = 3000
    traffic_pattern: str = "bursty"
    mmlu_subjects: List[str] = field(
        default_factory=lambda: [
            "astronomy",
            "business_ethics",
            "clinical_knowledge",
            "college_computer_science",
        ]
    )

    # trace-driven simulation
    azure_profile_path: str = "tools/calib/azure2021_profile.json"
    alibaba_profile_path: str = "tools/calib/alibaba2025_gpu_profile.json"
    use_trace_driven_runtime: bool = True
    azure_idle_threshold_ms: float = 300000.0

    # controller-chain integration
    use_controller_invoke: bool = False
    use_controller_stage_backward: bool = False
    controller_module: str = "controller"
    use_controller_trace_calib: bool = True

    # experiment ergonomics
    compare_group: str = "full"
    enable_summary_breakdown: bool = True

    log_every: int = 10
    out_dir: str = "second_point_artifacts"

    def apply_profile_and_mode(self) -> None:
        prof = (self.profile or "gpu_real").lower()
        mode = (self.exp_mode or "full").lower()

        # stable defaults for each profile
        if prof == "smoke_cpu":
            self.device = "cpu"
            self.use_controller_invoke = False
            self.use_controller_stage_backward = False
            self.use_trace_driven_runtime = False
            self.log_every = min(self.log_every, 5)
        elif prof == "gpu_real":
            # stable real run on GPU server
            self.use_trace_driven_runtime = True
            self.use_controller_invoke = False
            self.use_controller_stage_backward = False
        elif prof == "hf_chain":
            # highest fidelity, but also the most fragile
            self.use_trace_driven_runtime = True
            self.use_controller_invoke = True
            self.use_controller_stage_backward = True

        # ablation / comparison hooks
        if mode == "full":
            pass
        elif mode == "no_predict":
            self.use_predictor = False
        elif mode == "no_bundle":
            self.use_bundle = False
        elif mode == "greedy":
            self.planner_mode = "greedy"
            self.use_bundle = False
        elif mode == "no_tiering":
            self.use_cpu_tier = False
            self.use_oss_tier = False
        elif mode == "no_trace":
            self.use_trace_driven_runtime = False
        elif mode == "no_controller":
            self.use_controller_invoke = False
            self.use_controller_stage_backward = False
        elif mode == "no_opt_tiering":
            self.use_optimizer_tiering = False
        elif mode == "no_cpu_tier":
            self.use_cpu_tier = False
        elif mode == "no_oss_tier":
            self.use_oss_tier = False

        self.compare_group = mode

        # output separation
        tag = self.run_tag.strip()
        suffix = f"{prof}__{mode}" if not tag else f"{prof}__{mode}__{tag}"
        self.out_dir = str(Path(self.out_dir) / suffix)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def out_dir_path(self) -> Path:
        return Path(self.out_dir)

    @property
    def oss_root_path(self) -> Path:
        return Path(self.oss_root)

    def write_snapshot(self) -> None:
        if not self.save_config_snapshot:
            return
        self.out_dir_path.mkdir(parents=True, exist_ok=True)
        (self.out_dir_path / "config_snapshot.json").write_text(
            json.dumps(self.as_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
