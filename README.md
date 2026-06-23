本补丁用于：
1. CPU 上做 smoke test 跑通链路
2. 3090/GPU 上做真实运行
3. 为后续对比/消融实验预留统一接口

主要改动：
- run_second_point.py: 新增 --profile / --exp-mode / --tag / --out-dir / --seed
- second_point/config.py: 新增 profile + exp_mode + tier/controller/bundle/predictor 开关
- second_point/runtime.py: 根据 profile/exp_mode 自动切换 CPU smoke / GPU real / hf_chain；写出 config/runtime snapshot
- second_point/planner.py: 新增 planner_mode 和 enable_bundle，支持 full / no_bundle / greedy
- second_point/state_store.py: 新增 use_cpu_tier / use_oss_tier / use_optimizer_tiering

推荐命令：
- CPU 链路冒烟：
  python run_second_point.py --profile smoke_cpu --device cpu --steps 20 --tenants 4 --experts 8 --dataset-root second_point/dataset

- GPU 真实运行（稳定优先）：
  python run_second_point.py --profile gpu_real --device cuda --steps 100 --tenants 8 --experts 8 --dataset-root second_point/dataset

- 高保真 controller 链（更真实但更脆弱）：
  python run_second_point.py --profile hf_chain --device cuda --steps 100 --tenants 8 --experts 8 --dataset-root second_point/dataset

消融接口：
- --exp-mode no_predict
- --exp-mode no_bundle
- --exp-mode greedy
- --exp-mode no_tiering
- --exp-mode no_trace
- --exp-mode no_controller
- --exp-mode no_opt_tiering
- --exp-mode no_cpu_tier
- --exp-mode no_oss_tier
