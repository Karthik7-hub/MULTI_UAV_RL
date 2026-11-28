"""Navigation-only classical and cooperative baseline wrappers.

All MEC/offloading heuristics have been removed so benchmarking evaluates
pure 3D multi-UAV path planning, collision avoidance, and propulsion efficiency.
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from models.astar import AStarBaseline, HPABaseline


class CoopAStarBaseline(AStarBaseline):
    """3D A* / HPA* + Pure Pursuit with lightweight inter-UAV repulsive separation."""

    def select_actions(self, obs_dict: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        actions = super().select_actions(obs_dict)
        p_cfg = self.env.cfg.physics
        max_disp = p_cfg.v_max * p_cfg.delta_t
        rep_thresh = p_cfg.d_safe + 4.0

        adjusted: Dict[int, np.ndarray] = {}
        for j, disp in actions.items():
            if self.env.arrived_flags.get(j, False) or float(np.linalg.norm(disp)) < 1e-6:
                adjusted[j] = disp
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
                    repulsion += rep_dir * float(rep_thresh - d_peer) * 0.8
            comb = disp + repulsion
            mag = float(np.linalg.norm(comb))
            if mag > max_disp and mag > 1e-8:
                comb = comb * (max_disp / mag)
            adjusted[j] = comb.astype(np.float32)
        return adjusted


__all__ = [
    "AStarBaseline",
    "HPABaseline",
    "CoopAStarBaseline",
]
