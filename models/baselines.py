"""Navigation-only classical and cooperative baseline wrappers.

All MEC/offloading heuristics have been removed; actions are normalized 3D
velocity commands in [-1, 1]^3 compatible with `MultiUAVEnv`.
"""

from typing import Dict
import numpy as np

from models.astar import AStarBaseline, HPABaseline
from models.orca import AStarORCABaseline


class CoopAStarBaseline(AStarBaseline):
    """3D A* + Pure Pursuit with lightweight inter-UAV repulsive separation."""

    def select_actions(self, obs_dict: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        actions = super().select_actions(obs_dict)
        p_cfg = self.env.cfg.physics
        rep_thresh = p_cfg.d_safe + 3.0

        adjusted: Dict[int, np.ndarray] = {}
        for j, act in actions.items():
            if self.env.arrived_flags.get(j, False) or float(np.linalg.norm(act)) < 1e-6:
                adjusted[j] = act
                continue
            pos = self.env.positions[j]
            repulsion = np.zeros(3, dtype=np.float32)
            for k in range(self.env.num_uavs):
                if k == j:
                    continue
                diff = pos - self.env.positions[k]
                d_peer = float(np.linalg.norm(diff))
                if d_peer < rep_thresh:
                    rep_dir = diff / max(1e-4, d_peer)
                    repulsion += rep_dir * float((rep_thresh - d_peer) / max(1.0, rep_thresh)) * 0.6
            comb = act + repulsion
            mag = float(np.linalg.norm(comb))
            if mag > 1.0 and mag > 1e-8:
                comb = comb / mag
            adjusted[j] = comb.astype(np.float32)
        return adjusted


__all__ = [
    "AStarBaseline",
    "AStarORCABaseline",
    "HPABaseline",
    "CoopAStarBaseline",
]
