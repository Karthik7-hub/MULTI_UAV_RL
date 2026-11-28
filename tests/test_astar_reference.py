"""Tests for Canonical Portal-Based 3D HPA* & Flat 3D A* Global Path Planners."""

import numpy as np
import pytest

from config import ENV_PRESETS
from env.geometry import is_point_valid_3d, segment_intersects_any_obstacle_3d
from models.astar import AStar3DPlanner, PurePursuit3DController
from models.hpa import HierarchicalAStar


BOUNDS = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0)


def test_hpa_portal_regions_graph_and_continuous_validation():
    obstacles = ENV_PRESETS["benchmark"]
    planner = HierarchicalAStar(
        obstacles=obstacles,
        bounds=BOUNDS,
        grid_res=5.0,
        region_size=25.0,
        d_safe=5.0,
        obstacle_margin=2.0,
    )
    assert len(planner.region_boxes) > 0
    assert len(planner.all_portals) > 0

    start = np.array([30.0, 100.0, 45.0], dtype=np.float32)
    goal = np.array([170.0, 100.0, 45.0], dtype=np.float32)
    path, dt_ms, _ = planner.plan_path_with_details(start, goal)

    assert path is not None and len(path) >= 2
    assert dt_ms >= 0.0
    assert planner.abstract_expansions > 0
    assert planner.used_fallback is False
    assert len(planner.region_route) >= 2

    eff_margin = (5.0 / 2.0) + 2.0
    assert is_point_valid_3d(path[0], obstacles, bounds=BOUNDS, margin=eff_margin)
    assert is_point_valid_3d(path[-1], obstacles, bounds=BOUNDS, margin=eff_margin)
    for a, b in zip(path, path[1:]):
        assert not segment_intersects_any_obstacle_3d(a, b, obstacles, margin=eff_margin)


def test_hpa_static_graph_cache_reuse():
    obstacles = ENV_PRESETS["metropolis"]
    p1 = HierarchicalAStar(obstacles=obstacles, bounds=BOUNDS, grid_res=5.0, region_size=25.0)
    p2 = HierarchicalAStar(obstacles=obstacles, bounds=BOUNDS, grid_res=5.0, region_size=25.0)
    assert p1.graph is p2.graph


def test_hpa_finite_height_overflight_and_spheres():
    wall_obs = [(100.0, 100.0, 15.0, 35.0)]
    hpa = HierarchicalAStar(obstacles=wall_obs, bounds=BOUNDS, grid_res=5.0, region_size=25.0, d_safe=5.0, obstacle_margin=2.0)
    p = hpa.plan_path(np.array([65.0, 100.0, 20.0], dtype=np.float32), np.array([135.0, 100.0, 20.0], dtype=np.float32))
    assert p is not None and len(p) >= 2
    for a, b in zip(p, p[1:]):
        assert not segment_intersects_any_obstacle_3d(a, b, wall_obs, margin=4.5)

    sphere_obs = ENV_PRESETS["spheres"]
    hpa_sph = HierarchicalAStar(obstacles=sphere_obs, bounds=BOUNDS, grid_res=5.0, region_size=25.0, d_safe=5.0, obstacle_margin=2.0)
    sp = hpa_sph.plan_path(np.array([30.0, 30.0, 35.0], dtype=np.float32), np.array([175.0, 175.0, 50.0], dtype=np.float32))
    assert sp is not None and len(sp) >= 2
    for a, b in zip(sp, sp[1:]):
        assert not segment_intersects_any_obstacle_3d(a, b, sphere_obs, margin=4.5)


def test_hpa_unreachable_and_fallback_flag():
    # Boxed enclave around (100, 100) cleanly blocks goal at (100, 100, 30)
    box_obs = [
        {"type": "cylinder", "cx": 100.0, "cy": 100.0, "radius": 22.0, "height": 98.0},
    ]
    hpa = HierarchicalAStar(obstacles=box_obs, bounds=BOUNDS, grid_res=5.0, region_size=25.0)
    res = hpa.plan_path(np.array([25.0, 25.0, 30.0], dtype=np.float32), np.array([100.0, 100.0, 30.0], dtype=np.float32))
    assert res is None

    # Tiny abstract limit triggers flat A* fallback explicitly
    hpa_fb = HierarchicalAStar(
        obstacles=ENV_PRESETS["benchmark"],
        bounds=BOUNDS,
        grid_res=5.0,
        region_size=25.0,
        max_abstract_expansions=1,
        max_fine_expansions=20000,
    )
    fb_path = hpa_fb.plan_path(np.array([30.0, 100.0, 50.0], dtype=np.float32), np.array([170.0, 100.0, 50.0], dtype=np.float32))
    assert hpa_fb.used_fallback is True
    assert fb_path is not None


def test_pure_pursuit_reset_and_arrival():
    wps = [np.array([0.0, 0.0, 50.0], dtype=np.float32), np.array([40.0, 0.0, 50.0], dtype=np.float32)]
    ctrl = PurePursuit3DController(wps, v_max=5.0, lookahead_dist=8.0, acceptance_radius=2.0, decel_dist=8.0)
    _, cmd_vel, _, status = ctrl.step(np.array([5.0, 0.0, 50.0], dtype=np.float32), dt=0.5)
    assert status == "PATH_FOUND" and np.linalg.norm(cmd_vel) <= 5.0 + 1e-4

    _, stop_vel, _, stop_status = ctrl.step(np.array([39.0, 0.0, 50.0], dtype=np.float32), dt=0.5)
    assert stop_status == "GOAL_REACHED" and np.allclose(stop_vel, 0.0)


def test_hpa_separated_timings_disk_cache_and_memory(tmp_path):
    from models.orca import ORCANavigator, solve_orca_3d

    old_dir = HierarchicalAStar._DISK_CACHE_DIR
    HierarchicalAStar._DISK_CACHE_DIR = str(tmp_path)
    try:
        HierarchicalAStar.clear_cache(clear_disk=True)
        h1 = HierarchicalAStar(obstacles=ENV_PRESETS["benchmark"], bounds=BOUNDS, grid_res=5.0, region_size=25.0, enable_disk_cache=True)
        assert h1.cache_source == "miss"
        assert h1.cold_start_prep_ms > 0.0
        assert h1.graph_memory_bytes > 0

        HierarchicalAStar._STATIC_GRAPH_CACHE.clear()
        h2 = HierarchicalAStar(obstacles=ENV_PRESETS["benchmark"], bounds=BOUNDS, grid_res=5.0, region_size=25.0, enable_disk_cache=True)
        assert h2.cache_source == "disk" and h2.static_graph_hit is True

        h3 = HierarchicalAStar(obstacles=ENV_PRESETS["benchmark"], bounds=BOUNDS, grid_res=5.0, region_size=25.0, enable_disk_cache=True)
        assert h3.cache_source == "ram" and h3.static_graph_hit is True
        _, qt, _ = h3.plan_path_with_details(np.array([30.0, 100.0, 50.0]), np.array([170.0, 100.0, 50.0]))
        assert h3.last_query_time_ms == qt
    finally:
        HierarchicalAStar._DISK_CACHE_DIR = old_dir

    # ORCA RVO2-3D solver verification: feasible half-planes satisfied, head-on symmetry broken, LP3 infeasible recorded
    orca = ORCANavigator(obstacles=[], d_safe=5.0, sensing_radius=25.0, v_max=5.0, delta_t=0.5)
    p0, p1 = np.array([95.0, 100.0, 50.0], dtype=np.float32), np.array([105.0, 100.0, 50.0], dtype=np.float32)
    v0 = orca.compute_velocity(0, p0, np.array([4.0, 0.0, 0.0]), np.array([5.0, 0.0, 0.0]), {1: p1}, {1: np.array([-4.0, 0.0, 0.0])})
    v1 = orca.compute_velocity(1, p1, np.array([-4.0, 0.0, 0.0]), np.array([-5.0, 0.0, 0.0]), {0: p0}, {0: np.array([4.0, 0.0, 0.0])})
    assert np.linalg.norm(v0) <= 5.0 + 1e-4 and np.linalg.norm(v1) <= 5.0 + 1e-4
    assert np.linalg.norm(v0 + v1) < 1e-3  # exact head-on symmetry breaking
    assert orca.halfplane_violations == 0 and orca.speed_violations == 0

    # Contradictory planes trigger LP3 minimum-penetration fallback explicitly
    infeas = [
        (np.array([4.0, 0.0, 0.0], dtype=np.float32), np.array([1.0, 0.0, 0.0], dtype=np.float32)),
        (np.array([-4.0, 0.0, 0.0], dtype=np.float32), np.array([-1.0, 0.0, 0.0], dtype=np.float32)),
    ]
    v_inf, used_lp3, _, sp_v = solve_orca_3d(infeas, num_obs_planes=0, max_speed=5.0, v_pref=np.array([5.0, 0.0, 0.0]))
    assert used_lp3 is True and not sp_v and np.linalg.norm(v_inf) <= 5.0 + 1e-3
