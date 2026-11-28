"""Evaluate trained regional A* MAPPO with and without learned movement."""
import argparse
import json
import numpy as np
from config import MasterConfig
from env.astar_guided_env import AStarGuidedEnv
from models.mappo import MAPPOAgent


def evaluate(checkpoint, seeds, output):
    rows = []
    for seed in seeds:
        for mode in ("regional_astar_edge", "regional_astar_mappo_offload", "regional_astar_mappo_joint"):
            env = AStarGuidedEnv(MasterConfig(), residual_weight=float(mode.endswith("joint")))
            agent = MAPPOAgent(obs_dim=env.obs_dim,state_dim=env.state_dim,
                num_uavs=env.num_uavs,num_offload_actions=env.num_uavs+1,
                hidden_dim=env.cfg.mappo.hidden_dim,policy_variant="astar_residual",device="cpu")
            agent.load_checkpoint(checkpoint)
            obs,state = env.reset(seed=seed,scenario_mode="randomized")
            paths = {j:[env.positions[j].tolist()] for j in range(env.num_uavs)}
            reference_paths = {j:[p.tolist() for p in c.waypoints] for j,c in env.navigator.controllers.items()}
            totals = dict(reward=0.,energy=0.,completed=0,missed=0,interventions=0)
            for t in range(env.episode_length):
                actions,*_ = agent.get_actions(obs,deterministic=True)
                if mode.endswith("edge"):
                    for a in actions.values():
                        a["offload"] = env.num_uavs
                obs,state,reward,done,info = env.step(actions)
                totals["reward"] += float(reward)
                for key,source in (("energy","step_energy"),("completed","tasks_completed"),("missed","deadline_misses"),("interventions","safety_interventions")):
                    totals[key] += float(info[source])
                for j in paths:
                    paths[j].append(env.positions[j].tolist())
                if done:
                    break
            arrivals = sum(np.linalg.norm(env.positions[j]-env.stations[j]) <= env.cfg.physics.reach_tolerance for j in paths)
            rows.append(dict(seed=seed,mode=mode,arrivals=int(arrivals),fleet_success=bool(arrivals==env.num_uavs),
                trajectory_length=sum(float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()) for p in paths.values()),
                steps=t+1,paths=paths,reference_paths=reference_paths,
                region_routes=env.navigator.region_routes,planning_fallbacks=env.navigator.planning_fallbacks,**totals))
    with open(output,"w") as f:
        json.dump(rows,f,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())
    for mode in sorted({r["mode"] for r in rows}):
        group = [r for r in rows if r["mode"]==mode]
        print(mode,{k:float(np.mean([r[k] for r in group])) for k in ("fleet_success","arrivals","energy","trajectory_length","completed","missed","interventions")})


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--seeds",nargs="+",type=int,default=[2001,2002,2003,2004])
    p.add_argument("--output",default="astar_guided_evaluation.json")
    a=p.parse_args()
    evaluate(a.checkpoint,a.seeds,a.output)
