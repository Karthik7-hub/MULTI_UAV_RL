"""Experimental A* guided MAPPO environment; preserves the original environment."""
import numpy as np
from gymnasium import spaces
from env.multi_uav_env import MultiUAVEnv
from models.astar import HybridAStarMAPPONavigator


class AStarGuidedEnv(MultiUAVEnv):
    def __init__(self, cfg, residual_weight=1.0):
        self.residual_weight = residual_weight
        self.sensing_radius = 25.0
        super().__init__(cfg)
        self.obs_dim += 14 + 7 * (self.num_uavs - 1)
        self.state_dim += self.num_uavs * (14 + 6 * (self.num_uavs - 1))
        self.observation_spaces = {j: spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32) for j in range(self.num_uavs)}

    def reset(self, *args, **kwargs):
        obs, state = super().reset(*args, **kwargs)
        self.navigator = HybridAStarMAPPONavigator(self)
        return self._augment(obs, state)

    def _augment(self, obs, state):
        self.reference = {}
        self.active = {}
        extra = []
        result = {}
        dt = self.cfg.physics.delta_t
        vmax = self.cfg.physics.v_max
        for j in range(self.num_uavs):
            p = self.positions[j]
            tracker = self.navigator.controllers[j]
            _, vel, idx, status = tracker.step(p, dt)
            self.reference[j] = vel * dt
            self.active[j] = status not in ("NO_PATH_FOUND", "GOAL_REACHED")
            path = tracker.waypoints
            obs[j] = obs[j].copy()
            if obs[j][19] * 50.0 > self.sensing_radius:
                obs[j][17:22] = [0,0,1,0,0]
            points = [path[min(idx+k, len(path)-1)] if path else p for k in range(3)]
            offsets = np.concatenate([(w-p)/200.0 for w in points])
            deviation = 0.0
            if len(path) > 1:
                distances = []
                for a,b in zip(path,path[1:]):
                    d = b-a
                    t = np.clip(np.dot(p-a,d)/max(float(np.dot(d,d)),1e-8),0,1)
                    distances.append(np.linalg.norm(p-a-t*d))
                deviation = min(distances)/200.0
            peers = []
            for k in range(1,self.num_uavs):
                peer = (j+k)%self.num_uavs
                relative = self.positions[peer]-p
                visible = float(np.linalg.norm(relative) <= self.sensing_radius)
                peers.extend(visible*relative/self.sensing_radius)
                peers.extend(visible*(self.velocities[peer]-self.velocities[j])/vmax)
                peers.append(visible)
            features = np.asarray([*offsets,deviation,idx/max(1,len(path)-1),*(vel/vmax),*peers],dtype=np.float32)
            extra.append(features)
            result[j] = np.concatenate([obs[j],features]).astype(np.float32)
        return result, np.concatenate([state,*extra]).astype(np.float32)

    def step(self, actions):
        limit = self.cfg.physics.v_max * self.cfg.physics.delta_t
        applied = {}
        for j in range(self.num_uavs):
            correction = np.asarray(actions[j]["move"],dtype=np.float32)
            norm = np.linalg.norm(correction)
            correction = correction * min(1.0,0.3*limit/max(float(norm),1e-8))
            distance = np.linalg.norm(self.stations[j] - self.positions[j])
            damping = np.clip((distance-self.cfg.physics.reach_tolerance)/10.0,0,1)
            move = self.reference[j] + self.residual_weight * damping * correction
            move *= min(1.0,limit/max(float(np.linalg.norm(move)),1e-8))
            if not self.navigator.planner.is_segment_valid(self.positions[j],self.positions[j]+move):
                move = self.reference[j].copy()
                if not self.navigator.planner.is_segment_valid(self.positions[j],self.positions[j]+move):
                    move = np.zeros(3,dtype=np.float32)
            if not self.active[j]:
                move = np.zeros(3,dtype=np.float32)
            applied[j] = {"move":move,"offload":actions[j]["offload"]}
        obs,state,reward,done,info = super().step(applied)
        obs,state = self._augment(obs,state)
        return obs,state,reward,done,info
