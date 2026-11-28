import unittest
import numpy as np
from models.hpa import HierarchicalAStar
from env.astar_guided_env import AStarGuidedEnv
from models.mappo import MAPPOAgent
from config import MasterConfig


class GuidedTests(unittest.TestCase):
    def test_path(self):
        p=HierarchicalAStar([(50,50,10,100)],bounds=(0,100,0,100,20,80),grid_res=5)
        path=p.plan_path(np.array([10,50,50]),np.array([90,50,50]))
        self.assertIsNotNone(path)
        self.assertTrue(all(p.is_segment_valid(a,b) for a,b in zip(path,path[1:])))

    def test_rollout(self):
        env=AStarGuidedEnv(MasterConfig())
        obs,state=env.reset(seed=42)
        self.assertEqual(state.shape,(env.state_dim,))
        self.assertEqual(env.obs_dim,57)
        self.assertTrue(all(v.shape==(57,) for v in obs.values()))
        agent=MAPPOAgent(obs_dim=env.obs_dim,state_dim=env.state_dim,policy_variant="astar_residual")
        actions,*_=agent.get_actions(obs)
        obs,state,reward,done,info=env.step(actions)
        self.assertTrue(np.isfinite(reward))
        self.assertEqual(state.shape,(env.state_dim,))


if __name__=="__main__":
    unittest.main()
