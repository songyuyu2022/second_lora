
from __future__ import annotations
import argparse
from second_point.config import SecondPointConfig
from second_point.runtime import SecondPointRunner

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=str, default=".")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--tenants", type=int, default=6)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dataset-root", type=str, default="second_point/dataset")
    ap.add_argument("--max-records-per-domain", type=int, default=3000)
    ap.add_argument("--gpu-states", type=int, default=48)
    ap.add_argument("--cpu-states", type=int, default=192)
    ap.add_argument("--profile", type=str, default="gpu_real", choices=["smoke_cpu", "gpu_real", "hf_chain"])
    ap.add_argument("--exp-mode", type=str, default="full",
                    choices=["full", "no_predict", "no_bundle", "greedy", "no_tiering", "no_trace", "no_controller", "no_opt_tiering", "no_cpu_tier", "no_oss_tier"])
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="second_point_artifacts")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = SecondPointConfig(
        repo_root=args.repo_root,
        num_steps=args.steps,
        num_tenants=args.tenants,
        num_experts=args.experts,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        device=args.device,
        dataset_root=args.dataset_root,
        max_records_per_domain=args.max_records_per_domain,
        gpu_state_capacity=args.gpu_states,
        cpu_state_capacity=args.cpu_states,
        profile=args.profile,
        exp_mode=args.exp_mode,
        run_tag=args.tag,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    cfg.apply_profile_and_mode()
    cfg.write_snapshot()

    print(f"[second-point] profile={cfg.profile} exp_mode={cfg.exp_mode} device={cfg.device}")
    print(f"[second-point] controller={cfg.use_controller_invoke} trace={cfg.use_trace_driven_runtime} "
          f"bundle={cfg.use_bundle} predictor={cfg.use_predictor} cpu_tier={cfg.use_cpu_tier} "
          f"oss_tier={cfg.use_oss_tier} opt_tiering={cfg.use_optimizer_tiering} planner={cfg.planner_mode}")
    print(f"[second-point] out_dir={cfg.out_dir}")

    runner = SecondPointRunner(cfg)
    summary = runner.run()
    print("=== second point summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()
