"""Flask API Server for the Synchronized 4-UAV 3D Navigation WebGL Simulator."""

import os
from flask import Flask, jsonify, request, send_from_directory

from config import ENV_PRESETS
from simulator.flight_engine import FlightEngine, PLANNER_LABELS, discover_nav_checkpoints


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "simulator", "static")

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
engine = FlightEngine()


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/presets", methods=["GET"])
def api_presets():
    presets_info = {}
    for name, obs_or_dict in ENV_PRESETS.items():
        obs_list = obs_or_dict if isinstance(obs_or_dict, list) else obs_or_dict.get("obstacles", [])
        presets_info[name] = {
            "name": name,
            "description": f"{name.title()} ({len(obs_list)} obstacles)",
            "num_obstacles": len(obs_list),
        }
    return jsonify({
        "presets": presets_info,
        "planners": PLANNER_LABELS,
        "checkpoints": discover_nav_checkpoints(),
    })


@app.route("/api/world", methods=["GET"])
def api_world():
    preset = request.args.get("preset", "benchmark")
    diag = request.args.get("diagnostic_single_uav", "false").lower() == "true"
    return jsonify(engine.get_world_state(preset=preset, diagnostic_single_uav=diag))


@app.route("/api/plan", methods=["POST"])
def api_plan():
    payload = request.get_json(force=True, silent=True) or {}
    result = engine.simulate_mission(payload)
    http_code = 200 if result["status"] not in ("INVALID_CONFIGURATION",) else 400
    return jsonify(result), http_code


@app.route("/api/compare", methods=["POST"])
def api_compare():
    payload = request.get_json(force=True, silent=True) or {}
    planners = payload.get("planners") or ["hpa", "astar", "rrt_star", "sapf"]
    comparisons = []
    for p_id in planners:
        sub_payload = dict(payload)
        sub_payload["planner"] = p_id
        res = engine.simulate_mission(sub_payload)
        comparisons.append({
            "planner": p_id,
            "label": PLANNER_LABELS.get(p_id, p_id),
            "status": res["status"],
            "error": res.get("error"),
            "fleet": res["fleet"],
            "uavs": [
                {
                    "id": u["id"],
                    "planned_path_length": u["planned_path_length"],
                    "executed_path_length": u["executed_path_length"],
                    "planning_time_ms": u["planning_time_ms"],
                    "abstract_expansions": u["abstract_expansions"],
                    "fine_expansions": u["fine_expansions"],
                    "used_fallback": u["used_fallback"],
                    "arrived": u["arrived"],
                    "energy_j": u["energy_j"],
                    "min_clearance": u["min_clearance"],
                }
                for u in res.get("uavs", [])
            ],
        })
    return jsonify({"comparisons": comparisons})


def run_server(host: str = "127.0.0.1", port: int = 5000, debug: bool = False) -> None:
    app.run(host=host, port=port, debug=debug, use_reloader=False)


if __name__ == "__main__":
    run_server(host="127.0.0.1", port=5000, debug=False)
