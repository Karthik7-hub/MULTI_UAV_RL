"""Two-resolution regional A*: coarse graph followed by restricted fine search."""
import heapq
import itertools
import numpy as np
from models.astar import AStar3DPlanner


class HierarchicalAStar(AStar3DPlanner):
    def __init__(self, *args, region_size=25.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.region_size = float(region_size)
        self.region_route = []
        self.used_fallback = False

    def plan_path(self, start, goal):
        start, goal = np.asarray(start), np.asarray(goal)
        self.region_route = []
        self.used_fallback = False
        lo = np.asarray(self.bounds[::2])
        hi = np.asarray(self.bounds[1::2])
        counts = np.maximum(1, np.ceil((hi-lo)/self.region_size).astype(int))
        def region(p):
            return tuple(np.clip(np.floor((p-lo)/self.region_size).astype(int),0,counts-1))
        def center(r):
            a = lo + np.asarray(r)*self.region_size
            return (a + np.minimum(a+self.region_size,hi))/2
        src, dst = region(start), region(goal)
        def point(r):
            return start if r == src else goal if r == dst else center(r)
        q = [(0.,0.,src)]
        costs, parents = {src:0.}, {}
        while q:
            _, g, r = heapq.heappop(q)
            if g > costs[r]:
                continue
            if r == dst:
                route = [r]
                while r in parents:
                    r = parents[r]
                    route.append(r)
                self.region_route = route[::-1]
                break
            for d in itertools.product((-1,0,1),repeat=3):
                if not any(d):
                    continue
                n = tuple(a+b for a,b in zip(r,d))
                if any(a<0 or a>=b for a,b in zip(n,counts)):
                    continue
                if not self.is_segment_valid(point(r),point(n)):
                    continue
                ng = g + float(np.linalg.norm(point(n)-point(r)))
                if ng < costs.get(n,float("inf")):
                    costs[n], parents[n] = ng,r
                    heapq.heappush(q,(ng+float(np.linalg.norm(point(n)-goal)),ng,n))
        if self.region_route:
            anchors = [start]+[center(r) for r in self.region_route[1:-1]]+[goal]
            result = [start]
            for a,b in zip(anchors,anchors[1:]):
                lower = np.maximum(lo,np.minimum(a,b)-self.region_size/2)
                upper = np.minimum(hi,np.maximum(a,b)+self.region_size/2)
                bounds = tuple(v for pair in zip(lower,upper) for v in pair)
                fine = AStar3DPlanner(self.obstacles,bounds=bounds,grid_res=self.grid_res,
                    d_safe=self.d_safe,obstacle_margin=self.eff_margin-self.d_safe/2)
                segment = fine.plan_path(a,b)
                if segment is None:
                    break
                result.extend(segment[1:])
            else:
                if all(self.is_segment_valid(a,b) for a,b in zip(result,result[1:])):
                    return result
        self.used_fallback = True
        return super().plan_path(start,goal)
