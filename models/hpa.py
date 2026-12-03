"""Genuine Portal-Based 3D Hierarchical Path-Finding A* (HPA*) Planner.

Implements canonical region-based hierarchical 3D path planning:
1. Subdivides 3D airspace into configurable cubic regions (default: 25.0 m)
   backed by a configurable fine voxel grid (default: 5.0 m).
2. Identifies traversable boundary connections and connected-component portals
   between adjacent regions (preserving multiple valid entrances when an
   obstacle splits a shared boundary face or when a wide opening spans cells).
3. Constructs and caches an abstract portal connectivity graph with intra-region
   (fine local A*) and inter-region edges over the static obstacle map.
4. Searches the abstract portal graph using A* and refines the resulting
   abstract portal sequence with fine-resolution local A* and continuous
   line-of-sight validation.
5. Tracks abstract and fine search expansions separately, handles unreachable
   goals cleanly (returns None), and explicitly records any fallback to flat A*.
"""

from collections import OrderedDict
import hashlib
import heapq
import math
import os
import pickle
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from env.geometry import (
    NormalizedObstacle,
    is_point_valid_3d,
    normalize_obstacles,
    segment_intersects_any_obstacle_3d,
)
from models.astar import AStar3DPlanner


def _compute_static_graph_bytes(graph: "_StaticHPAGraph") -> int:
    total = int(graph.valid_grid.nbytes)
    total += len(graph.portal_coords) * 80
    for nbs in graph.adj.values():
        total += len(nbs) * 32
    for seg in graph.intra_paths.values():
        total += len(seg) * 40
    return total


class _StaticHPAGraph:
    """Cached static region subdivision, voxel occupancy, portals, and abstract graph."""

    def __init__(
        self,
        bounds: Tuple[float, float, float, float, float, float],
        obstacles: Tuple[NormalizedObstacle, ...],
        grid_res: float,
        region_size: float,
        eff_margin: float,
    ):
        self.bounds = bounds
        self.obstacles = obstacles
        self.grid_res = grid_res
        self.region_size = region_size
        self.eff_margin = eff_margin

        x_min, x_max, y_min, y_max, z_min, z_max = bounds
        self.lo = np.array([x_min, y_min, z_min], dtype=np.float32)
        self.hi = np.array([x_max, y_max, z_max], dtype=np.float32)

        self.region_counts = (
            max(1, int(math.ceil((x_max - x_min) / region_size))),
            max(1, int(math.ceil((y_max - y_min) / region_size))),
            max(1, int(math.ceil((z_max - z_min) / region_size))),
        )

        # Fine voxel axis ticks anchored at bounds minimum
        self.xs = self._axis_ticks(x_min, x_max, grid_res)
        self.ys = self._axis_ticks(y_min, y_max, grid_res)
        self.zs = self._axis_ticks(z_min, z_max, grid_res)
        self.grid_shape = (len(self.xs), len(self.ys), len(self.zs))

        # Partition fine grid indices into owning 3D regions
        self.rx_of_ix = [self._coord_to_region_axis(x, x_min, self.region_counts[0]) for x in self.xs]
        self.ry_of_iy = [self._coord_to_region_axis(y, y_min, self.region_counts[1]) for y in self.ys]
        self.rz_of_iz = [self._coord_to_region_axis(z, z_min, self.region_counts[2]) for z in self.zs]

        self.region_ix_ranges = self._compute_axis_ranges(self.rx_of_ix, self.region_counts[0])
        self.region_iy_ranges = self._compute_axis_ranges(self.ry_of_iy, self.region_counts[1])
        self.region_iz_ranges = self._compute_axis_ranges(self.rz_of_iz, self.region_counts[2])

        # Region bounding boxes and per-region overlapping obstacle subsets
        self.region_boxes: Dict[Tuple[int, int, int], Tuple[float, float, float, float, float, float]] = {}
        self.region_obstacles: Dict[Tuple[int, int, int], Tuple[NormalizedObstacle, ...]] = {}
        self._build_region_metadata()

        # Precompute voxel validity mask across fine grid
        self.valid_grid = self._compute_valid_grid()

        # Portal nodes & abstract adjacency graph
        # Portal node ID: int -> (region_tuple, voxel_idx_tuple, world_coord_np)
        self.portal_coords: List[np.ndarray] = []
        self.portal_xyz: List[Tuple[float, float, float]] = []
        self.portal_voxels: List[Tuple[int, int, int]] = []
        self.portal_regions: List[Tuple[int, int, int]] = []
        self.region_portals: Dict[Tuple[int, int, int], List[int]] = {}
        self.adj: Dict[int, List[Tuple[int, float]]] = {}
        self.intra_paths: Dict[Tuple[int, int], List[np.ndarray]] = {}
        self.inter_portal_pairs: List[Tuple[int, int]] = []

        self._build_portals_and_graph()
        self.memory_bytes: int = _compute_static_graph_bytes(self)

    @staticmethod
    def _axis_ticks(lo: float, hi: float, res: float) -> List[float]:
        n = max(1, int(math.floor((hi - lo + 1e-6) / res)))
        ticks = [round(lo + i * res, 4) for i in range(n + 1)]
        if ticks[-1] > hi + 1e-4:
            ticks[-1] = round(hi, 4)
        return ticks

    def _coord_to_region_axis(self, val: float, lo: float, count: int) -> int:
        idx = int(math.floor((val - lo + 1e-6) / self.region_size))
        return max(0, min(count - 1, idx))

    @staticmethod
    def _compute_axis_ranges(r_of_i: List[int], count: int) -> List[Tuple[int, int]]:
        ranges = []
        for r in range(count):
            matches = [i for i, rr in enumerate(r_of_i) if rr == r]
            if matches:
                ranges.append((matches[0], matches[-1] + 1))
            else:
                ranges.append((0, 0))
        return ranges

    def coord_of(self, ix: int, iy: int, iz: int) -> np.ndarray:
        return np.array([self.xs[ix], self.ys[iy], self.zs[iz]], dtype=np.float32)

    def region_of_point(self, p: np.ndarray) -> Tuple[int, int, int]:
        rx = self._coord_to_region_axis(float(p[0]), float(self.lo[0]), self.region_counts[0])
        ry = self._coord_to_region_axis(float(p[1]), float(self.lo[1]), self.region_counts[1])
        rz = self._coord_to_region_axis(float(p[2]), float(self.lo[2]), self.region_counts[2])
        return (rx, ry, rz)

    def _build_region_metadata(self):
        nx_r, ny_r, nz_r = self.region_counts
        x_min, x_max, y_min, y_max, z_min, z_max = self.bounds
        pad = self.grid_res + 1e-3

        for rx in range(nx_r):
            rx0 = x_min + rx * self.region_size
            rx1 = min(x_max, rx0 + self.region_size)
            for ry in range(ny_r):
                ry0 = y_min + ry * self.region_size
                ry1 = min(y_max, ry0 + self.region_size)
                for rz in range(nz_r):
                    rz0 = z_min + rz * self.region_size
                    rz1 = min(z_max, rz0 + self.region_size)
                    reg = (rx, ry, rz)
                    self.region_boxes[reg] = (rx0, rx1, ry0, ry1, rz0, rz1)

                    local_obs = []
                    for obs in self.obstacles:
                        er = obs.radius + self.eff_margin + pad
                        if (rx1 < obs.cx - er) or (rx0 > obs.cx + er):
                            continue
                        if (ry1 < obs.cy - er) or (ry0 > obs.cy + er):
                            continue
                        if (rz1 < obs.z_min - self.eff_margin - pad) or (rz0 > obs.z_max + self.eff_margin + pad):
                            continue
                        local_obs.append(obs)
                    self.region_obstacles[reg] = tuple(local_obs)

    def _compute_valid_grid(self) -> np.ndarray:
        nx, ny, nz = self.grid_shape
        valid = np.ones((nx, ny, nz), dtype=bool)
        if not self.obstacles:
            return valid

        xs_arr = np.array(self.xs, dtype=np.float32)[:, None, None]
        ys_arr = np.array(self.ys, dtype=np.float32)[None, :, None]
        zs_arr = np.array(self.zs, dtype=np.float32)[None, None, :]

        for obs in self.obstacles:
            eff_r = obs.radius + self.eff_margin
            if obs.kind == "sphere":
                dist2 = (xs_arr - obs.cx) ** 2 + (ys_arr - obs.cy) ** 2 + (zs_arr - obs.cz) ** 2
                valid &= dist2 >= (eff_r * eff_r)
            else:
                eff_z_min = obs.z_min - self.eff_margin
                eff_z_max = obs.z_max + self.eff_margin
                z_mask = (zs_arr >= eff_z_min) & (zs_arr <= eff_z_max)
                xy_mask = ((xs_arr - obs.cx) ** 2 + (ys_arr - obs.cy) ** 2) < (eff_r * eff_r)
                valid &= ~(xy_mask & z_mask)
        return valid

    def _is_segment_valid_local(self, p0: np.ndarray, p1: np.ndarray, local_obs: Tuple[NormalizedObstacle, ...]) -> bool:
        if not local_obs:
            return True
        return not segment_intersects_any_obstacle_3d(p0, p1, local_obs, margin=self.eff_margin)

    def _add_portal(self, region: Tuple[int, int, int], voxel: Tuple[int, int, int]) -> int:
        pid = len(self.portal_coords)
        coord = self.coord_of(*voxel)
        self.portal_regions.append(region)
        self.portal_voxels.append(voxel)
        self.portal_coords.append(coord)
        self.portal_xyz.append((float(coord[0]), float(coord[1]), float(coord[2])))
        self.region_portals.setdefault(region, []).append(pid)
        self.adj[pid] = []
        return pid

    def _build_portals_and_graph(self):
        nx_r, ny_r, nz_r = self.region_counts

        # 1. Identify traversable portals on all shared adjacent region faces (+X, +Y, +Z)
        for rx in range(nx_r):
            for ry in range(ny_r):
                for rz in range(nz_r):
                    reg_a = (rx, ry, rz)
                    if rx + 1 < nx_r:
                        self._extract_face_portals(reg_a, (rx + 1, ry, rz), axis=0)
                    if ry + 1 < ny_r:
                        self._extract_face_portals(reg_a, (rx, ry + 1, rz), axis=1)
                    if rz + 1 < nz_r:
                        self._extract_face_portals(reg_a, (rx, ry, rz + 1), axis=2)

        # 2. Build intra-region edges between portals belonging to the same region
        for rx in range(nx_r):
            for ry in range(ny_r):
                for rz in range(nz_r):
                    reg = (rx, ry, rz)
                    pids = self.region_portals.get(reg, [])
                    if len(pids) < 2:
                        continue
                    local_obs = self.region_obstacles[reg]
                    if not local_obs:
                        # Obstacle-free region: all portals connect directly in straight 3D lines
                        for i in range(len(pids)):
                            pi = pids[i]
                            ci = self.portal_coords[pi]
                            for j in range(i + 1, len(pids)):
                                pj = pids[j]
                                cj = self.portal_coords[pj]
                                dist = float(np.linalg.norm(cj - ci))
                                self.adj[pi].append((pj, dist))
                                self.adj[pj].append((pi, dist))
                                self.intra_paths[(pi, pj)] = [ci, cj]
                                self.intra_paths[(pj, pi)] = [cj, ci]
                    else:
                        self._connect_portals_with_local_dijkstra(reg, pids, local_obs)

    def _extract_face_portals(
        self,
        reg_a: Tuple[int, int, int],
        reg_b: Tuple[int, int, int],
        axis: int,
    ):
        """Finds connected traversable openings on the shared boundary between reg_a and reg_b."""
        ix0_a, ix1_a = self.region_ix_ranges[reg_a[0]]
        iy0_a, iy1_a = self.region_iy_ranges[reg_a[1]]
        iz0_a, iz1_a = self.region_iz_ranges[reg_a[2]]

        ix0_b, ix1_b = self.region_ix_ranges[reg_b[0]]
        iy0_b, iy1_b = self.region_iy_ranges[reg_b[1]]
        iz0_b, iz1_b = self.region_iz_ranges[reg_b[2]]

        if axis == 0:
            if ix1_a <= ix0_a or ix1_b <= ix0_b:
                return
            fa = ix1_a - 1
            fb = ix0_b
            u_range = range(iy0_a, iy1_a)
            v_range = range(iz0_a, iz1_a)
            make_vox = lambda f, u, v: (f, u, v)
        elif axis == 1:
            if iy1_a <= iy0_a or iy1_b <= iy0_b:
                return
            fa = iy1_a - 1
            fb = iy0_b
            u_range = range(ix0_a, ix1_a)
            v_range = range(iz0_a, iz1_a)
            make_vox = lambda f, u, v: (u, f, v)
        else:
            if iz1_a <= iz0_a or iz1_b <= iz0_b:
                return
            fa = iz1_a - 1
            fb = iz0_b
            u_range = range(ix0_a, ix1_a)
            v_range = range(iy0_a, iy1_a)
            make_vox = lambda f, u, v: (u, v, f)

        combined_obs = tuple(dict.fromkeys(self.region_obstacles[reg_a] + self.region_obstacles[reg_b]))

        # Collect traversable boundary cell pairs (u, v) using tuple coordinates to avoid NumPy heap churn
        xs, ys, zs = self.xs, self.ys, self.zs
        traversable: set = set()
        for u in u_range:
            for v in v_range:
                va = make_vox(fa, u, v)
                vb = make_vox(fb, u, v)
                if not (self.valid_grid[va] and self.valid_grid[vb]):
                    continue
                if combined_obs:
                    pa = (xs[va[0]], ys[va[1]], zs[va[2]])
                    pb = (xs[vb[0]], ys[vb[1]], zs[vb[2]])
                    if not self._is_segment_valid_local(pa, pb, combined_obs):
                        continue
                traversable.add((u, v))

        if not traversable:
            return

        # 8-connected components on the 2D boundary face -> each component is an opening
        visited: set = set()
        components: List[List[Tuple[int, int]]] = []
        for cell in sorted(traversable):
            if cell in visited:
                continue
            comp = []
            stack = [cell]
            visited.add(cell)
            while stack:
                cu, cv = stack.pop()
                comp.append((cu, cv))
                for du in (-1, 0, 1):
                    for dv in (-1, 0, 1):
                        if du == 0 and dv == 0:
                            continue
                        nb = (cu + du, cv + dv)
                        if nb in traversable and nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
            components.append(comp)

        # Create portal node pairs per component (splitting very wide openings into multiple entrances)
        for comp in components:
            us = [c[0] for c in comp]
            vs = [c[1] for c in comp]
            u_span = max(us) - min(us) + 1
            v_span = max(vs) - min(vs) + 1

            sub_groups: List[List[Tuple[int, int]]] = []
            # Split wide connected openings into multiple entrances when obstacles are adjacent
            # or when the span is very wide; obstacle-split faces already yield separate components.
            if combined_obs and max(u_span, v_span) >= 4 and len(comp) >= 4:
                if u_span >= v_span:
                    u_mid = 0.5 * (min(us) + max(us))
                    g1 = [c for c in comp if c[0] <= u_mid]
                    g2 = [c for c in comp if c[0] > u_mid]
                else:
                    v_mid = 0.5 * (min(vs) + max(vs))
                    g1 = [c for c in comp if c[1] <= v_mid]
                    g2 = [c for c in comp if c[1] > v_mid]
                if g1:
                    sub_groups.append(g1)
                if g2:
                    sub_groups.append(g2)
            else:
                sub_groups.append(comp)

            for grp in sub_groups:
                mean_u = sum(c[0] for c in grp) / len(grp)
                mean_v = sum(c[1] for c in grp) / len(grp)
                rep_u, rep_v = min(grp, key=lambda c: (c[0] - mean_u) ** 2 + (c[1] - mean_v) ** 2)
                va = make_vox(fa, rep_u, rep_v)
                vb = make_vox(fb, rep_u, rep_v)

                pid_a = self._add_portal(reg_a, va)
                pid_b = self._add_portal(reg_b, vb)
                edge_w = float(np.linalg.norm(self.portal_coords[pid_b] - self.portal_coords[pid_a]))
                self.adj[pid_a].append((pid_b, edge_w))
                self.adj[pid_b].append((pid_a, edge_w))
                self.inter_portal_pairs.append((pid_a, pid_b))

    def _connect_portals_with_local_dijkstra(
        self,
        reg: Tuple[int, int, int],
        pids: List[int],
        local_obs: Tuple[NormalizedObstacle, ...],
    ):
        """Computes intra-region portal-to-portal paths via local 26-connected search."""
        ix0, ix1 = self.region_ix_ranges[reg[0]]
        iy0, iy1 = self.region_iy_ranges[reg[1]]
        iz0, iz1 = self.region_iz_ranges[reg[2]]

        vox_to_pids: Dict[Tuple[int, int, int], List[int]] = {}
        for pid in pids:
            vox_to_pids.setdefault(self.portal_voxels[pid], []).append(pid)

        dirs = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    step_dist = math.sqrt((dx * self.grid_res) ** 2 + (dy * self.grid_res) ** 2 + (dz * self.grid_res) ** 2)
                    dirs.append((dx, dy, dz, step_dist))

        xs, ys, zs = self.xs, self.ys, self.zs
        valid_grid = self.valid_grid
        portal_xyz = self.portal_xyz

        for i_src in range(len(pids)):
            src_pid = pids[i_src]
            src_vox = self.portal_voxels[src_pid]
            src_coord = self.portal_coords[src_pid]
            src_xyz = portal_xyz[src_pid]

            targets_remaining = set(pids[i_src + 1 :])
            if not targets_remaining:
                continue

            # Direct LOS fast check for each remaining portal before running Dijkstra
            still_needed = set()
            for dst_pid in targets_remaining:
                dst_coord = self.portal_coords[dst_pid]
                if self._is_segment_valid_local(src_xyz, portal_xyz[dst_pid], local_obs):
                    d_direct = float(np.linalg.norm(dst_coord - src_coord))
                    self.adj[src_pid].append((dst_pid, d_direct))
                    self.adj[dst_pid].append((src_pid, d_direct))
                    self.intra_paths[(src_pid, dst_pid)] = [src_coord, dst_coord]
                    self.intra_paths[(dst_pid, src_pid)] = [dst_coord, src_coord]
                else:
                    still_needed.add(dst_pid)

            if not still_needed:
                continue

            dist_map: Dict[Tuple[int, int, int], float] = {src_vox: 0.0}
            parent_map: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
            pq: List[Tuple[float, Tuple[int, int, int]]] = [(0.0, src_vox)]
            found_pids: set = set()

            while pq and len(found_pids) < len(still_needed):
                g, cur = heapq.heappop(pq)
                if g > dist_map.get(cur, float("inf")):
                    continue

                for tpid in vox_to_pids.get(cur, ()):
                    if tpid in still_needed and tpid not in found_pids:
                        found_pids.add(tpid)

                if len(found_pids) == len(still_needed):
                    break

                cx, cy, cz = cur
                cur_xyz = (xs[cx], ys[cy], zs[cz])
                for dx, dy, dz, step_d in dirs:
                    nx, ny, nz = cx + dx, cy + dy, cz + dz
                    if not (ix0 <= nx < ix1 and iy0 <= ny < iy1 and iz0 <= nz < iz1):
                        continue
                    nv = (nx, ny, nz)
                    if not valid_grid[nv]:
                        continue
                    nb_xyz = (xs[nx], ys[ny], zs[nz])
                    if not self._is_segment_valid_local(cur_xyz, nb_xyz, local_obs):
                        continue
                    ng = g + step_d
                    if ng < dist_map.get(nv, float("inf")):
                        dist_map[nv] = ng
                        parent_map[nv] = cur
                        heapq.heappush(pq, (ng, nv))

            for dst_pid in found_pids:
                dst_vox = self.portal_voxels[dst_pid]
                path_coords = []
                cur = dst_vox
                while cur in parent_map:
                    path_coords.append(self.coord_of(*cur))
                    cur = parent_map[cur]
                path_coords.append(src_coord)
                path_coords.reverse()
                cost = float(dist_map[dst_vox])
                self.adj[src_pid].append((dst_pid, cost))
                self.adj[dst_pid].append((src_pid, cost))
                self.intra_paths[(src_pid, dst_pid)] = path_coords
                self.intra_paths[(dst_pid, src_pid)] = list(reversed(path_coords))


class HierarchicalAStar(AStar3DPlanner):
    """
    Genuine Portal-Based 3D Hierarchical A* (HPA*) Planner.
    Inherits continuous obstacle geometry & fallback capability from AStar3DPlanner.
    """

    _STATIC_GRAPH_CACHE: "OrderedDict[Tuple[Any, ...], _StaticHPAGraph]" = OrderedDict()
    _MAX_CACHE_ENTRIES: int = 128
    _CACHE_STATS: Dict[str, int] = {"ram_hits": 0, "disk_hits": 0, "misses": 0}
    _DISK_CACHE_DIR: str = os.environ.get("HPA_DISK_CACHE_DIR", os.path.join(".cache", "nav_only_planners"))

    def __init__(
        self,
        obstacles: Sequence[Any],
        bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0),
        grid_res: float = 5.0,
        region_size: float = 25.0,
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        max_abstract_expansions: int = 20000,
        max_fine_expansions: int = 50000,
        enable_disk_cache: bool = True,
        use_static_cache: bool = True,
    ):
        self.use_static_cache = bool(use_static_cache)
        super().__init__(
            obstacles=list(obstacles),
            bounds=bounds,
            grid_res=grid_res,
            d_safe=d_safe,
            obstacle_margin=obstacle_margin,
            use_grid_cache=self.use_static_cache,
        )
        self.region_size = float(region_size)
        self.max_abstract_expansions = int(max_abstract_expansions)
        self.max_fine_expansions = int(max_fine_expansions)
        self.enable_disk_cache = bool(enable_disk_cache)

        self.norm_obstacles = normalize_obstacles(self.obstacles)
        t_prep0 = time.perf_counter()
        self.graph, self.cache_source = self._get_or_build_static_graph()
        self.cold_start_prep_ms: float = (time.perf_counter() - t_prep0) * 1000.0
        self.static_graph_hit: bool = (self.cache_source != "miss")
        self.graph_memory_bytes: int = int(getattr(self.graph, "memory_bytes", _compute_static_graph_bytes(self.graph)))

        # Per-query inspection metadata
        self.region_route: List[Tuple[int, int, int]] = []
        self.abstract_path: List[np.ndarray] = []
        self.portals_used: List[np.ndarray] = []
        self.all_portals: List[np.ndarray] = list(self.graph.portal_coords)
        self.region_boxes: Dict[Tuple[int, int, int], Tuple[float, float, float, float, float, float]] = self.graph.region_boxes
        self.used_fallback: bool = False
        self.abstract_expansions: int = 0
        self.fine_expansions: int = 0
        self.last_query_time_ms: float = 0.0
        self.last_explored: List[Tuple[float, float, float]] = []

    def _cache_key(self) -> Tuple[Any, ...]:
        return (
            "hpa_v1",
            self.bounds,
            round(self.grid_res, 6),
            round(self.region_size, 6),
            round(self.eff_margin, 6),
            self.norm_obstacles,
        )

    def _disk_cache_path(self, key: Tuple[Any, ...]) -> str:
        digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:24]
        return os.path.join(self._DISK_CACHE_DIR, f"hpa_{digest}.pkl")

    def _get_or_build_static_graph(self) -> Tuple[_StaticHPAGraph, str]:
        if not self.use_static_cache:
            graph = _StaticHPAGraph(
                bounds=self.bounds,
                obstacles=self.norm_obstacles,
                grid_res=self.grid_res,
                region_size=self.region_size,
                eff_margin=self.eff_margin,
            )
            return graph, "miss"

        key = self._cache_key()
        cached = self._STATIC_GRAPH_CACHE.get(key)
        if cached is not None:
            self._STATIC_GRAPH_CACHE.move_to_end(key)
            self._CACHE_STATS["ram_hits"] += 1
            return cached, "ram"

        if self.enable_disk_cache:
            dpath = self._disk_cache_path(key)
            if os.path.exists(dpath):
                try:
                    with open(dpath, "rb") as f:
                        graph = pickle.load(f)
                    if isinstance(graph, _StaticHPAGraph):
                        self._STATIC_GRAPH_CACHE[key] = graph
                        if len(self._STATIC_GRAPH_CACHE) > self._MAX_CACHE_ENTRIES:
                            self._STATIC_GRAPH_CACHE.popitem(last=False)
                        self._CACHE_STATS["disk_hits"] += 1
                        return graph, "disk"
                except Exception:
                    pass

        self._CACHE_STATS["misses"] += 1
        graph = _StaticHPAGraph(
            bounds=self.bounds,
            obstacles=self.norm_obstacles,
            grid_res=self.grid_res,
            region_size=self.region_size,
            eff_margin=self.eff_margin,
        )
        self._STATIC_GRAPH_CACHE[key] = graph
        if len(self._STATIC_GRAPH_CACHE) > self._MAX_CACHE_ENTRIES:
            self._STATIC_GRAPH_CACHE.popitem(last=False)

        if self.enable_disk_cache:
            try:
                os.makedirs(self._DISK_CACHE_DIR, exist_ok=True)
                dpath = self._disk_cache_path(key)
                with open(dpath, "wb") as f:
                    pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                pass
        return graph, "miss"

    @classmethod
    def clear_cache(cls, clear_disk: bool = False):
        """Clears cached static HPA* region/portal graphs."""
        cls._STATIC_GRAPH_CACHE.clear()
        cls._CACHE_STATS = {"ram_hits": 0, "disk_hits": 0, "misses": 0}
        if clear_disk and os.path.isdir(cls._DISK_CACHE_DIR):
            for fname in os.listdir(cls._DISK_CACHE_DIR):
                if fname.startswith("hpa_") and fname.endswith(".pkl"):
                    try:
                        os.remove(os.path.join(cls._DISK_CACHE_DIR, fname))
                    except OSError:
                        pass

    def _local_fine_astar(
        self,
        start_pt: np.ndarray,
        target_pt: np.ndarray,
        local_bounds: Tuple[float, float, float, float, float, float],
    ) -> Tuple[Optional[List[np.ndarray]], float, int, List[Tuple[float, float, float]]]:
        """Runs fine-resolution local A* restricted to local_bounds."""
        sub_planner = AStar3DPlanner(
            obstacles=self.obstacles,
            bounds=local_bounds,
            grid_res=self.grid_res,
            d_safe=self.d_safe,
            obstacle_margin=self.obstacle_margin,
            use_grid_cache=self.use_static_cache,
        )
        path, _, explored = sub_planner.plan_path_with_details(
            start_pt, target_pt, max_expansions=min(self.max_fine_expansions, 8000)
        )
        if path is None:
            return None, float("inf"), sub_planner.last_expansions, explored
        length = sum(float(np.linalg.norm(b - a)) for a, b in zip(path, path[1:]))
        return path, length, sub_planner.last_expansions, explored

    def _connect_endpoint_to_region_portals(
        self,
        pt: np.ndarray,
        reg: Tuple[int, int, int],
        is_start: bool,
    ) -> Tuple[List[Tuple[int, float, List[np.ndarray]]], int, List[Tuple[float, float, float]]]:
        """Connects a dynamic endpoint (start or goal) to reachable portals of its region (or 1-ring fallback)."""
        g = self.graph
        fine_exp = 0
        explored_acc: List[Tuple[float, float, float]] = []

        candidate_pids = list(g.region_portals.get(reg, []))
        local_bounds = g.region_boxes[reg]

        def attempt(pids_to_try: List[int], bnds: Tuple[float, float, float, float, float, float]):
            nonlocal fine_exp
            conns: List[Tuple[int, float, List[np.ndarray]]] = []
            for pid in pids_to_try:
                p_coord = g.portal_coords[pid]
                a, b = (pt, p_coord) if is_start else (p_coord, pt)
                if self.is_segment_valid(a, b):
                    conns.append((pid, float(np.linalg.norm(b - a)), [a, b]))
                else:
                    seg_path, seg_cost, exp_cnt, exp_pts = self._local_fine_astar(a, b, bnds)
                    fine_exp += exp_cnt
                    explored_acc.extend(exp_pts)
                    if seg_path is not None:
                        conns.append((pid, seg_cost, seg_path))
            return conns

        connections = attempt(candidate_pids, local_bounds)
        if not connections:
            # Expand search slightly to adjacent regions if boundary/obstacle blocks direct region portals
            x0, x1, y0, y1, z0, z1 = local_bounds
            pad = self.region_size
            padded_bounds = (
                max(self.bounds[0], x0 - pad),
                min(self.bounds[1], x1 + pad),
                max(self.bounds[2], y0 - pad),
                min(self.bounds[3], y1 + pad),
                max(self.bounds[4], z0 - pad),
                min(self.bounds[5], z1 + pad),
            )
            near_pids = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nr = (reg[0] + dx, reg[1] + dy, reg[2] + dz)
                        near_pids.extend(g.region_portals.get(nr, []))
            near_pids = list(dict.fromkeys(near_pids))
            px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
            near_pids.sort(
                key=lambda pid: (
                    (g.portal_xyz[pid][0] - px) ** 2
                    + (g.portal_xyz[pid][1] - py) ** 2
                    + (g.portal_xyz[pid][2] - pz) ** 2
                )
            )
            connections = attempt(near_pids[:12], padded_bounds)
            if not connections and len(near_pids) > 12:
                connections = attempt(near_pids[12:], padded_bounds)

        return connections, fine_exp, explored_acc

    def _shortcut_path(self, raw_path: List[np.ndarray]) -> List[np.ndarray]:
        """Continuously-validated line-of-sight smoothing of refined waypoints."""
        if len(raw_path) <= 2:
            return raw_path
        dedup = [raw_path[0]]
        for pt in raw_path[1:]:
            if float(np.linalg.norm(pt - dedup[-1])) > 1e-4:
                dedup.append(pt)
        if len(dedup) <= 2:
            return dedup

        smoothed = [dedup[0]]
        i = 0
        while i < len(dedup) - 1:
            furthest = i + 1
            for j in range(len(dedup) - 1, i + 1, -1):
                if self.is_segment_valid(dedup[i], dedup[j]):
                    furthest = j
                    break
            smoothed.append(dedup[furthest])
            i = furthest
        return smoothed

    def _record_query_time(self, t0: float) -> float:
        dt = (time.perf_counter() - t0) * 1000.0
        self.last_query_time_ms = dt
        self.last_planning_time_ms = dt
        return dt

    def plan_path_with_details(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        max_expansions: Optional[int] = None,
    ) -> Tuple[Optional[List[np.ndarray]], float, List[Tuple[float, float, float]]]:
        """Plans a collision-free 3D path using portal-based HPA* with fine local refinement."""
        t0 = time.perf_counter()
        start = np.asarray(start, dtype=np.float32)
        goal = np.asarray(goal, dtype=np.float32)

        self.region_route = []
        self.abstract_path = []
        self.portals_used = []
        self.used_fallback = False
        self.abstract_expansions = 0
        self.fine_expansions = 0
        self.last_expansions = 0
        self.last_explored = []

        if not self.is_point_valid(start) or not self.is_point_valid(goal):
            return None, self._record_query_time(t0), []

        src_reg = self.graph.region_of_point(start)
        dst_reg = self.graph.region_of_point(goal)

        # Fast line-of-sight check
        if self.is_segment_valid(start, goal):
            self.region_route = [src_reg] if src_reg == dst_reg else [src_reg, dst_reg]
            self.abstract_path = [start.copy(), goal.copy()]
            return [start, goal], self._record_query_time(t0), []

        explored_nodes: List[Tuple[float, float, float]] = []

        # Same-region fast path: try fine local A* inside src_reg first
        if src_reg == dst_reg:
            local_path, _, f_exp, f_explored = self._local_fine_astar(
                start, goal, self.graph.region_boxes[src_reg]
            )
            self.fine_expansions += f_exp
            explored_nodes.extend(f_explored)
            if local_path is not None and all(self.is_segment_valid(a, b) for a, b in zip(local_path, local_path[1:])):
                self.region_route = [src_reg]
                self.abstract_path = [start.copy(), goal.copy()]
                self.last_expansions = self.fine_expansions
                self.last_explored = explored_nodes
                return local_path, self._record_query_time(t0), explored_nodes

        # 1. Connect start and goal dynamically into the abstract portal graph
        start_conns, exp_s, pts_s = self._connect_endpoint_to_region_portals(start, src_reg, is_start=True)
        goal_conns, exp_g, pts_g = self._connect_endpoint_to_region_portals(goal, dst_reg, is_start=False)
        self.fine_expansions += exp_s + exp_g
        explored_nodes.extend(pts_s)
        explored_nodes.extend(pts_g)

        # 2. Abstract A* search over portal connectivity graph
        SRC_ID = -1
        DST_ID = -2
        goal_adj: Dict[int, Tuple[float, List[np.ndarray]]] = {pid: (cost, seg) for pid, cost, seg in goal_conns}
        start_segs: Dict[int, List[np.ndarray]] = {pid: seg for pid, _, seg in start_conns}

        if start_conns and goal_conns:
            gx, gy, gz = float(goal[0]), float(goal[1]), float(goal[2])
            portal_xyz = self.graph.portal_xyz
            open_heap: List[Tuple[float, float, int]] = []
            g_abs: Dict[int, float] = {SRC_ID: 0.0}
            parents: Dict[int, int] = {}

            for pid, cost, _ in start_conns:
                g_abs[pid] = cost
                parents[pid] = SRC_ID
                px, py, pz = portal_xyz[pid]
                h_val = math.sqrt((px - gx) ** 2 + (py - gy) ** 2 + (pz - gz) ** 2)
                heapq.heappush(open_heap, (cost + h_val, cost, pid))

            abs_exp = 0
            found_abstract = False
            abs_limit = self.max_abstract_expansions

            while open_heap and abs_exp < abs_limit:
                _, cur_g, cur_pid = heapq.heappop(open_heap)
                if cur_g > g_abs.get(cur_pid, float("inf")):
                    continue
                abs_exp += 1

                if cur_pid == DST_ID:
                    found_abstract = True
                    break

                # Transition to virtual goal if cur_pid is connected to goal
                if cur_pid in goal_adj:
                    g_cost, _ = goal_adj[cur_pid]
                    tent_g = cur_g + g_cost
                    if tent_g < g_abs.get(DST_ID, float("inf")):
                        g_abs[DST_ID] = tent_g
                        parents[DST_ID] = cur_pid
                        heapq.heappush(open_heap, (tent_g, tent_g, DST_ID))

                # Expand static portal adjacency edges
                for nb_pid, edge_w in self.graph.adj.get(cur_pid, ()):
                    tent_g = cur_g + edge_w
                    if tent_g < g_abs.get(nb_pid, float("inf")):
                        g_abs[nb_pid] = tent_g
                        parents[nb_pid] = cur_pid
                        px, py, pz = portal_xyz[nb_pid]
                        h_val = math.sqrt((px - gx) ** 2 + (py - gy) ** 2 + (pz - gz) ** 2)
                        heapq.heappush(open_heap, (tent_g + h_val, tent_g, nb_pid))

            self.abstract_expansions = abs_exp

            if found_abstract:
                # Reconstruct portal sequence
                portal_seq: List[int] = []
                cur = parents[DST_ID]
                while cur != SRC_ID:
                    portal_seq.append(cur)
                    cur = parents[cur]
                portal_seq.reverse()

                # Record region route and abstract portal waypoints
                raw_regions = [src_reg] + [self.graph.portal_regions[p] for p in portal_seq] + [dst_reg]
                dedup_regions = [raw_regions[0]]
                for rr in raw_regions[1:]:
                    if rr != dedup_regions[-1]:
                        dedup_regions.append(rr)
                self.region_route = dedup_regions
                self.portals_used = [self.graph.portal_coords[p].copy() for p in portal_seq]
                self.abstract_path = [start.copy()] + self.portals_used + [goal.copy()]

                # 3. Stitch fine-resolution segments along the abstract portal route
                refined: List[np.ndarray] = list(start_segs[portal_seq[0]])
                stitched_ok = True
                for pa, pb in zip(portal_seq, portal_seq[1:]):
                    cached_seg = self.graph.intra_paths.get((pa, pb))
                    if cached_seg is not None:
                        refined.extend(cached_seg[1:])
                    else:
                        # Inter-region transition or fallback fine local connection
                        ca, cb = self.graph.portal_coords[pa], self.graph.portal_coords[pb]
                        if self.is_segment_valid(ca, cb):
                            refined.append(cb)
                        else:
                            ra, rb = self.graph.portal_regions[pa], self.graph.portal_regions[pb]
                            ba, bb = self.graph.region_boxes[ra], self.graph.region_boxes[rb]
                            merged = (
                                min(ba[0], bb[0]), max(ba[1], bb[1]),
                                min(ba[2], bb[2]), max(ba[3], bb[3]),
                                min(ba[4], bb[4]), max(ba[5], bb[5]),
                            )
                            seg_p, _, f_cnt, f_exp = self._local_fine_astar(ca, cb, merged)
                            self.fine_expansions += f_cnt
                            explored_nodes.extend(f_exp)
                            if seg_p is None:
                                stitched_ok = False
                                break
                            refined.extend(seg_p[1:])

                if stitched_ok:
                    _, end_seg = goal_adj[portal_seq[-1]]
                    refined.extend(end_seg[1:])
                    smoothed = self._shortcut_path(refined)
                    if len(smoothed) >= 2 and all(self.is_segment_valid(a, b) for a, b in zip(smoothed, smoothed[1:])):
                        self.last_expansions = self.abstract_expansions + self.fine_expansions
                        self.last_explored = explored_nodes
                        return smoothed, self._record_query_time(t0), explored_nodes

        # 4. Explicit fallback to flat 3D A* (only if abstract portal route unavailable)
        self.used_fallback = True
        fb_limit = max_expansions if max_expansions is not None else self.max_fine_expansions
        fb_path, _, fb_explored = super().plan_path_with_details(start, goal, max_expansions=fb_limit)
        self.fine_expansions += self.last_expansions
        explored_nodes.extend(fb_explored)
        self.last_expansions = self.abstract_expansions + self.fine_expansions
        self.last_explored = explored_nodes

        if fb_path is not None:
            fb_regs = [self.graph.region_of_point(pt) for pt in fb_path]
            dedup_fb = [fb_regs[0]]
            for rr in fb_regs[1:]:
                if rr != dedup_fb[-1]:
                    dedup_fb.append(rr)
            self.region_route = dedup_fb
            self.abstract_path = list(fb_path)

        return fb_path, self._record_query_time(t0), explored_nodes

    def plan_path_with_time(self, start: np.ndarray, goal: np.ndarray) -> Tuple[Optional[List[np.ndarray]], float]:
        path, dt, _ = self.plan_path_with_details(start, goal)
        return path, dt

    def plan_path(self, start: np.ndarray, goal: np.ndarray) -> Optional[List[np.ndarray]]:
        path, _, _ = self.plan_path_with_details(start, goal)
        return path
