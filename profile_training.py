"""Dedicated Training Performance & Scaling Profiler for Navigation-Only 4-UAV MARL.

Measures actual wall-clock latency, throughput (env_steps/s, agent_samples/s),
peak memory (`tracemalloc`), static planner cold-start vs RAM/disk cache speedups,
parallel vectorization scaling (num_envs=1/2/4/8, sync vs subproc), and
CPU thread / device scaling without fabricating any estimates.
"""

import argparse
import json
import os
import tempfile
import time
import tracemalloc
from typing import Any, Dict, List
import numpy as np
import torch

from config import get_preset_config
from env import AStarGuidedEnv, MultiUAVEnv, make_vec_env
from models import AStar3DPlanner, HierarchicalAStar, IPPOAgent, MAPPOAgent
from train import CURRICULUM_STAGES, evaluate_held_out


def profile_planners_and_components(preset: str = "metropolis") -> Dict[str, Any]:
    cfg = get_preset_config(preset, num_uavs=4)
    bounds = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0)
    obs_list = list(cfg.airspace.obstacles)
    p_start = np.array([30.0, 100.0, 50.0], dtype=np.float32)
    p_goal = np.array([170.0, 100.0, 50.0], dtype=np.float32)

    with tempfile.TemporaryDirectory() as cache_dir:
        old_dir = HierarchicalAStar._DISK_CACHE_DIR
        HierarchicalAStar._DISK_CACHE_DIR = cache_dir
        try:
            HierarchicalAStar.clear_cache(clear_disk=True)
            t0 = time.perf_counter()
            hpa_cold = HierarchicalAStar(obs_list, bounds=bounds, grid_res=5.0, region_size=25.0, enable_disk_cache=True)
            cold_init_ms = (time.perf_counter() - t0) * 1000.0
            cold_prep_ms = hpa_cold.cold_start_prep_ms
            mem_bytes = hpa_cold.graph_memory_bytes

            # Disk cache hit (clear RAM only, keep disk cache)
            HierarchicalAStar._STATIC_GRAPH_CACHE.clear()
            t1 = time.perf_counter()
            hpa_disk = HierarchicalAStar(obs_list, bounds=bounds, grid_res=5.0, region_size=25.0, enable_disk_cache=True)
            disk_init_ms = (time.perf_counter() - t1) * 1000.0

            # RAM cache hit
            t2 = time.perf_counter()
            hpa_ram = HierarchicalAStar(obs_list, bounds=bounds, grid_res=5.0, region_size=25.0, enable_disk_cache=True)
            ram_init_ms = (time.perf_counter() - t2) * 1000.0

            queries = 20
            tq0 = time.perf_counter()
            for _ in range(queries):
                hpa_ram.plan_path_with_details(p_start, p_goal)
            hpa_query_ms = ((time.perf_counter() - tq0) * 1000.0) / queries
        finally:
            HierarchicalAStar._DISK_CACHE_DIR = old_dir

    # Flat 3D A* cold vs cached voxel grid
    AStar3DPlanner.clear_grid_cache()
    ta0 = time.perf_counter()
    ast_cold = AStar3DPlanner(obs_list, bounds=bounds, grid_res=5.0)
    ast_cold_prep_ms = (time.perf_counter() - ta0) * 1000.0
    ast_ram = AStar3DPlanner(obs_list, bounds=bounds, grid_res=5.0)
    taq0 = time.perf_counter()
    ast_ram.plan_path_with_details(p_start, p_goal)
    ast_query_ms = (time.perf_counter() - taq0) * 1000.0

    # Micro-breakdown on AStarGuidedEnv + MAPPOAgent
    env = AStarGuidedEnv(get_preset_config(preset, num_uavs=4), planner_type="hpa", lightweight_telemetry=True)
    agent = MAPPOAgent(env.obs_dim, env.state_dim, num_uavs=4, policy_variant="hpa_residual", device="cpu")
    t_rst = t_phys = t_obs = t_st = t_act = t_crt = 0.0
    for ep in range(2):
        tr0 = time.perf_counter()
        obs, state = env.reset(seed=70 + ep, scenario_mode="default")
        t_rst += time.perf_counter() - tr0
        for _ in range(40):
            ti0 = time.perf_counter()
            acts, _ = agent.select_actions(obs, deterministic=False)
            ti1 = time.perf_counter()
            _ = agent.get_value(state)
            ti2 = time.perf_counter()
            t_act += ti1 - ti0
            t_crt += ti2 - ti1

            tp0 = time.perf_counter()
            _, done, _ = env._step_physics(acts)
            tp1 = time.perf_counter()
            env._refresh_reference_commands()
            to0 = time.perf_counter()
            obs = env._get_observations()
            ts0 = time.perf_counter()
            state = env._get_global_state()
            ts1 = time.perf_counter()
            t_phys += tp1 - tp0
            t_obs += ts0 - to0
            t_st += ts1 - ts0
            if done:
                break

    t_val0 = time.perf_counter()
    evaluate_held_out(agent, "mappo", "hpa_residual", env, 500, 2, ["default"])
    val_2ep_ms = (time.perf_counter() - t_val0) * 1000.0

    with tempfile.TemporaryDirectory() as td:
        t_sv0 = time.perf_counter()
        agent.save_checkpoint(os.path.join(td, "ckpt.pt"))
        ckpt_save_ms = (time.perf_counter() - t_sv0) * 1000.0

    return {
        "preset": preset,
        "hpa_cold_start_ms": round(cold_init_ms, 3),
        "hpa_cold_graph_only_ms": round(cold_prep_ms, 3),
        "hpa_disk_hit_ms": round(disk_init_ms, 3),
        "hpa_ram_hit_ms": round(ram_init_ms, 4),
        "hpa_cached_query_ms": round(hpa_query_ms, 3),
        "hpa_graph_memory_kb": round(mem_bytes / 1024.0, 2),
        "astar_cold_grid_prep_ms": round(ast_cold_prep_ms, 3),
        "astar_query_ms": round(ast_query_ms, 3),
        "per_step_ms": {
            "reset_avg_ms": round((t_rst / 2.0) * 1000.0, 3),
            "physics_and_safety_ms": round((t_phys / 80.0) * 1000.0, 3),
            "obs_build_ms": round((t_obs / 80.0) * 1000.0, 3),
            "critic_state_build_ms": round((t_st / 80.0) * 1000.0, 3),
            "actor_infer_ms": round((t_act / 80.0) * 1000.0, 3),
            "critic_infer_ms": round((t_crt / 80.0) * 1000.0, 3),
        },
        "val_2ep_ms": round(val_2ep_ms, 2),
        "ckpt_save_ms": round(ckpt_save_ms, 2),
    }


def benchmark_rollout_and_update(
    policy: str,
    algo: str,
    num_envs: int,
    backend: str,
    target_steps: int = 320,
    preset: str = "benchmark",
    torch_threads: int = 0,
) -> Dict[str, Any]:
    if torch_threads > 0:
        torch.set_num_threads(int(torch_threads))
    cfg = get_preset_config(preset, num_uavs=4)
    need_state = (algo != "ippo")
    vec = make_vec_env(
        cfg=cfg, policy_variant=policy, num_envs=num_envs, backend=backend,
        base_seed=42, stage_num=6, modes=("nav_general",), curriculum_ratio=1.0, build_state=need_state,
    )
    if algo == "ippo":
        agent = IPPOAgent(vec.obs_dim, num_uavs=4, batch_size=256, device="cpu")
    else:
        agent = MAPPOAgent(vec.obs_dim, vec.state_dim, num_uavs=4, policy_variant=policy, batch_size=256, device="cpu")

    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        obs_b, state_b = vec.reset()
        steps = 0
        iters = max(1, target_steps // num_envs)
        for _ in range(iters):
            if algo == "ippo":
                acts_b, lp_b = agent.select_actions_batch(obs_b, deterministic=False)
                vals_b = agent.get_values_batch(obs_b)
            else:
                acts_b, lp_b = agent.select_actions_batch(obs_b, deterministic=False)
                vals_b = agent.get_values_batch(state_b)
            no_b, ns_b, rew_b, dn_b, tm_b, ir_b, am_b, tb, _ = vec.step(acts_b)
            if algo == "ippo":
                nv_b = np.zeros((num_envs, 4), dtype=np.float32)
                if tb:
                    bv = agent.get_values_batch(np.stack([x[1] for x in tb], axis=0))
                    for ki, (ei, _, _) in enumerate(tb):
                        nv_b[ei] = bv[ki]
                agent.buffer.add_batch(obs_b, acts_b, lp_b, ir_b, dn_b, vals_b, tm_b, nv_b, active_mask_arr=am_b)
            else:
                nv_b = np.zeros((num_envs,), dtype=np.float32)
                if tb:
                    bv = agent.get_values_batch(np.stack([x[2] for x in tb], axis=0))
                    for ki, (ei, _, _) in enumerate(tb):
                        nv_b[ei] = bv[ki]
                agent.buffer.add_batch(obs_b, state_b, acts_b, lp_b, rew_b, dn_b, vals_b, tm_b, nv_b, active_mask_arr=am_b)
            obs_b, state_b = no_b, ns_b
            steps += num_envs

        t_upd0 = time.perf_counter()
        if algo == "ippo":
            agent.buffer.compute_returns_and_advantages(last_values=agent.get_values_batch(obs_b))
        else:
            agent.buffer.compute_returns_and_advantages(last_value=agent.get_values_batch(state_b))
        agent.update()
        t_upd = time.perf_counter() - t_upd0
    finally:
        vec.close()

    total_dt = time.perf_counter() - t0
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "algo": algo,
        "policy": policy,
        "num_envs": num_envs,
        "backend": backend,
        "torch_threads": int(torch.get_num_threads()),
        "env_steps": steps,
        "agent_samples": steps * 4,
        "total_s": round(total_dt, 3),
        "ppo_update_s": round(t_upd, 3),
        "env_steps_per_s": round(steps / max(1e-6, total_dt), 1),
        "agent_samples_per_s": round((steps * 4) / max(1e-6, total_dt), 1),
        "peak_memory_mb": round(peak_mem / 1048576.0, 2),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Profile Navigation-Only 4-UAV MARL Pipeline")
    p.add_argument("--preset", type=str, default="benchmark")
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--output", type=str, default="results/nav_only/profile_report.json")
    args = p.parse_args(argv)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    comp = profile_planners_and_components(preset="metropolis")
    print("\n=== PLANNER & STEP COMPONENT PROFILE (20-obs metropolis) ===")
    print(json.dumps(comp, indent=2))

    # Algorithm comparison (fixed step budget, num_envs=1 sync & num_envs=4 subproc)
    algo_runs: List[Dict[str, Any]] = []
    for algo, pol in [("mappo", "pure"), ("ippo", "pure"), ("mappo", "hpa_residual")]:
        algo_runs.append(benchmark_rollout_and_update(pol, algo, num_envs=1, backend="sync", target_steps=args.steps, preset=args.preset, torch_threads=4))

    # Parallel env scaling across num_envs=1,2,4,8 (sync vs subproc) + thread scaling
    scaling_runs: List[Dict[str, Any]] = []
    for n_envs, bk in [(1, "sync"), (2, "sync"), (4, "sync"), (2, "subproc"), (4, "subproc"), (8, "subproc")]:
        scaling_runs.append(benchmark_rollout_and_update("pure", "mappo", num_envs=n_envs, backend=bk, target_steps=max(args.steps, n_envs * 80), preset=args.preset, torch_threads=1 if bk == "subproc" else 4))
    for n_envs, bk in [(1, "sync"), (4, "subproc")]:
        scaling_runs.append(benchmark_rollout_and_update("hpa_residual", "mappo", num_envs=n_envs, backend=bk, target_steps=max(args.steps, n_envs * 80), preset=args.preset, torch_threads=1 if bk == "subproc" else 4))

    thread_runs: List[Dict[str, Any]] = []
    for thr in (1, 2, 4):
        thread_runs.append(benchmark_rollout_and_update("pure", "mappo", num_envs=1, backend="sync", target_steps=args.steps, preset=args.preset, torch_threads=thr))

    report = {
        "hardware": {
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_count": os.cpu_count(),
        },
        "components_metropolis": comp,
        "algo_throughput": algo_runs,
        "parallel_scaling": scaling_runs,
        "thread_scaling": thread_runs,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== THROUGHPUT SUMMARY ===")
    for r in algo_runs + scaling_runs + thread_runs:
        print(
            f"  {r['algo']:5s}/{r['policy']:12s} E={r['num_envs']} ({r['backend']:7s}, thr={r['torch_threads']:2d}): "
            f"{r['env_steps_per_s']:6.1f} env_steps/s | {r['agent_samples_per_s']:7.1f} samples/s | upd={r['ppo_update_s']:.3f}s | tot={r['total_s']:.2f}s"
        )
    print(f"[Profile] Saved JSON -> {args.output}")


if __name__ == "__main__":
    main()
