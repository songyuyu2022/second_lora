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
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--prefetch-bundle-budget", type=int, default=3)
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
        horizon=args.horizon,
        prefetch_bundle_budget=args.prefetch_bundle_budget,
    )
    runner = SecondPointRunner(cfg)
    summary = runner.run()
    print("=== second point summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
