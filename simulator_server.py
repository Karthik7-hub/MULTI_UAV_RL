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
            "obstacles": obs_list,
        }
    model_status = engine.get_model_status()
    return jsonify({
        "presets": presets_info,
        "planners": PLANNER_LABELS,
        "checkpoints": model_status.get("checkpoints", []),
        "model_status": model_status,
    })


@app.route("/api/model_status", methods=["GET"])
def api_model_status():
    return jsonify(engine.get_model_status())


@app.route("/api/world", methods=["GET"])
def api_world():
    preset = request.args.get("preset", "benchmark")
    diag = request.args.get("diagnostic_single_uav", "false").lower() == "true"
    scenario_mode = request.args.get("scenario_mode", "default")
    num_uavs = int(request.args.get("num_uavs", "4") or 4)
    seed = int(request.args.get("seed", "42") or 42)
    return jsonify(engine.get_world_state(preset=preset, diagnostic_single_uav=diag, scenario_mode=scenario_mode, num_uavs=num_uavs, seed=seed))


@app.route("/api/random_endpoints", methods=["GET", "POST"])
def api_random_endpoints():
    payload = request.get_json(force=True, silent=True) or {}
    if request.args.get("preset"):
        payload.setdefault("preset", request.args.get("preset"))
    if request.args.get("diagnostic_single_uav"):
        payload.setdefault("diagnostic_single_uav", request.args.get("diagnostic_single_uav", "false").lower() == "true")
    result = engine.generate_random_endpoints(payload)
    http_code = 200 if not result.get("error") else 400
    return jsonify(result), http_code


@app.route("/api/plan", methods=["POST"])
def api_plan():
    payload = request.get_json(force=True, silent=True) or {}
    result = engine.simulate_mission(payload)
    http_code = 200 if result["status"] not in ("INVALID_CONFIGURATION",) else 400
    return jsonify(result), http_code


@app.route("/api/compare", methods=["POST"])
def api_compare():
    payload = request.get_json(force=True, silent=True) or {}
    return jsonify(engine.compare_flights(payload))


def run_server(host: str = "127.0.0.1", port: int = 5000, debug: bool = False) -> None:
    app.run(host=host, port=port, debug=debug, use_reloader=False)


if __name__ == "__main__":
    run_server(host="127.0.0.1", port=5000, debug=False)
