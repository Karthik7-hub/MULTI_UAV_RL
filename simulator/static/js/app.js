/**
 * AeroPlan 3D — Synchronized Multi-UAV Navigation Simulator Frontend
 * Strictly navigation-only (zero MEC/offloading).
 * Coordinates world sync, backend /api/plan & /api/compare execution,
 * piecewise straight-segment executed trajectories (optional visual-only spline OFF),
 * HPA* 3D regions/portals, 25m sensing sphere, peer links, and ref/corr/exec vectors.
 */

const UAV_COLORS = ["#0284c7", "#8b5cf6", "#f59e0b", "#10b981"];

const state = {
    preset: "benchmark",
    diagnosticSingle: false,
    world: null,
    mission: null,
    selectedUav: 0,
    currentStep: 0,
    playing: false,
    timerId: null,
    checkpoints: [],
    presets: {},
};

// Three.js scene objects
let scene, camera, renderer, controls;
let worldGroup, pathGroup, dynamicGroup;
let uavMeshes = [];

function initScene() {
    const container = document.getElementById("canvas-container");
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf8fafc);

    camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 1, 2000);
    camera.position.set(220, 170, 230);

    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);

    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(100, 30, 100);

    const amb = new THREE.AmbientLight(0xffffff, 0.72);
    scene.add(amb);
    const dir = new THREE.DirectionalLight(0xffffff, 0.65);
    dir.position.set(150, 260, 140);
    scene.add(dir);

    worldGroup = new THREE.Group();
    pathGroup = new THREE.Group();
    dynamicGroup = new THREE.Group();
    scene.add(worldGroup);
    scene.add(pathGroup);
    scene.add(dynamicGroup);

    window.addEventListener("resize", () => {
        camera.aspect = window.innerWidth / window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, window.innerHeight);
    });

    function animate() {
        requestAnimationFrame(animate);
        controls.update();
        renderer.render(scene, camera);
    }
    animate();
}

// Convert env coordinates (X, Y, Z=up) -> Three.js (X, Y=up, Z)
function toThree(p) {
    return new THREE.Vector3(p[0], p[2], p[1]);
}

function clearGroup(group) {
    while (group.children.length > 0) {
        const obj = group.children.pop();
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
            if (Array.isArray(obj.material)) obj.material.forEach(m => m.dispose());
            else obj.material.dispose();
        }
    }
}

function renderWorld() {
    clearGroup(worldGroup);
    if (!state.world) return;
    const [x0, x1, y0, y1, z0, z1] = state.world.bounds;
    const spanX = x1 - x0;
    const spanY = y1 - y0;
    const cx = 0.5 * (x0 + x1);
    const cy = 0.5 * (y0 + y1);

    // Ground grid synced to backend bounds
    const grid = new THREE.GridHelper(Math.max(spanX, spanY), Math.max(8, Math.round(spanX / 20)), 0xcbd5e1, 0xe2e8f0);
    grid.position.set(cx, 0, cy);
    worldGroup.add(grid);

    // Airspace bounding box wireframe
    const boxGeom = new THREE.BoxGeometry(spanX, z1 - z0, spanY);
    const edges = new THREE.EdgesGeometry(boxGeom);
    const boxLine = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.45 }));
    boxLine.position.set(cx, 0.5 * (z0 + z1), cy);
    worldGroup.add(boxLine);

    // Obstacles (finite cylinders & 3D spheres)
    const obsList = state.world.obstacles || [];
    for (const obs of obsList) {
        const isSphere = Array.isArray(obs) ? obs.length === 5 : obs.type === "sphere";
        if (isSphere) {
            const ox = Array.isArray(obs) ? obs[0] : obs.cx;
            const oy = Array.isArray(obs) ? obs[1] : obs.cy;
            const oz = Array.isArray(obs) ? obs[2] : obs.cz;
            const r = Array.isArray(obs) ? obs[3] : obs.radius;
            const geom = new THREE.SphereGeometry(r, 24, 18);
            const mat = new THREE.MeshPhongMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.45 });
            const mesh = new THREE.Mesh(geom, mat);
            mesh.position.copy(toThree([ox, oy, oz]));
            worldGroup.add(mesh);
        } else {
            const ox = Array.isArray(obs) ? obs[0] : obs.cx;
            const oy = Array.isArray(obs) ? obs[1] : obs.cy;
            const r = Array.isArray(obs) ? obs[2] : obs.radius;
            const h = Array.isArray(obs) ? obs[3] : obs.height;
            const zmin = Array.isArray(obs) ? 0.0 : (obs.z_min ?? 0.0);
            const zmax = Array.isArray(obs) ? h : (obs.z_max ?? h);
            const height = Math.max(0.5, zmax - zmin);
            const geom = new THREE.CylinderGeometry(r, r, height, 24);
            const mat = new THREE.MeshPhongMaterial({ color: 0x64748b, transparent: true, opacity: 0.55 });
            const mesh = new THREE.Mesh(geom, mat);
            mesh.position.copy(toThree([ox, oy, zmin + 0.5 * height]));
            worldGroup.add(mesh);
        }
    }

    // Start & Goal markers for active UAVs
    const starts = state.world.starts || [];
    const goals = state.world.goals || [];
    for (let j = 0; j < starts.length; j++) {
        const col = new THREE.Color(UAV_COLORS[j % UAV_COLORS.length]);
        const sMesh = new THREE.Mesh(
            new THREE.CylinderGeometry(2.2, 2.2, 0.8, 16),
            new THREE.MeshBasicMaterial({ color: col })
        );
        sMesh.position.copy(toThree(starts[j]));
        worldGroup.add(sMesh);

        if (goals[j]) {
            const gMesh = new THREE.Mesh(
                new THREE.OctahedronGeometry(2.8, 0),
                new THREE.MeshPhongMaterial({ color: col, emissive: col, emissiveIntensity: 0.25 })
            );
            gMesh.position.copy(toThree(goals[j]));
            worldGroup.add(gMesh);

            const tol = state.world.reach_tolerance || 5.0;
            const gTol = new THREE.Mesh(
                new THREE.SphereGeometry(tol, 16, 12),
                new THREE.MeshBasicMaterial({ color: col, wireframe: true, transparent: true, opacity: 0.25 })
            );
            gTol.position.copy(toThree(goals[j]));
            worldGroup.add(gTol);
        }
    }

    controls.target.set(cx, 35, cy);
}

function buildDroneMesh(colorHex) {
    const grp = new THREE.Group();
    const col = new THREE.Color(colorHex);
    const body = new THREE.Mesh(
        new THREE.BoxGeometry(3.2, 1.0, 3.2),
        new THREE.MeshPhongMaterial({ color: col })
    );
    grp.add(body);
    const rotorGeom = new THREE.CylinderGeometry(1.1, 1.1, 0.2, 12);
    const rotorMat = new THREE.MeshBasicMaterial({ color: 0x0f172a });
    const offsets = [[2.0, 0.5, 2.0], [-2.0, 0.5, 2.0], [2.0, 0.5, -2.0], [-2.0, 0.5, -2.0]];
    for (const [ox, oy, oz] of offsets) {
        const r = new THREE.Mesh(rotorGeom, rotorMat);
        r.position.set(ox, oy, oz);
        grp.add(r);
    }
    return grp;
}

function renderMissionPaths() {
    clearGroup(pathGroup);
    clearGroup(dynamicGroup);
    uavMeshes = [];
    if (!state.mission || !state.mission.uavs) return;

    const showExec = document.getElementById("lyrExecPath").checked;
    const showRef = document.getElementById("lyrRefPath").checked;
    const showRegions = document.getElementById("lyrRegions").checked;
    const showPortals = document.getElementById("lyrPortals").checked;
    const useSpline = document.getElementById("chkSpline").checked;

    for (const uav of state.mission.uavs) {
        const col = new THREE.Color(uav.color || UAV_COLORS[uav.id % UAV_COLORS.length]);

        // Executed trajectory (strict piecewise linear segments unless Visual-Only Spline explicitly toggled)
        if (showExec && uav.trajectory && uav.trajectory.length >= 2) {
            const rawPts = uav.trajectory.map(toThree);
            const pts = (useSpline && rawPts.length >= 3)
                ? new THREE.CatmullRomCurve3(rawPts).getPoints(rawPts.length * 4)
                : rawPts;
            const geom = new THREE.BufferGeometry().setFromPoints(pts);
            const line = new THREE.Line(geom, new THREE.LineBasicMaterial({ color: col, linewidth: 2 }));
            pathGroup.add(line);
        }

        // Global Planned Reference Path (dashed)
        if (showRef && uav.global_path && uav.global_path.length >= 2) {
            const pts = uav.global_path.map(toThree);
            const geom = new THREE.BufferGeometry().setFromPoints(pts);
            const mat = new THREE.LineDashedMaterial({ color: col, dashSize: 3, gapSize: 2, transparent: true, opacity: 0.65 });
            const line = new THREE.Line(geom, mat);
            line.computeLineDistances();
            pathGroup.add(line);
        }

        // Traversed HPA* 3D Region Boxes (render cleanly for selected UAV to avoid visual clutter)
        if (showRegions && uav.id === state.selectedUav && uav.region_boxes) {
            for (const box of uav.region_boxes) {
                const [bx0, bx1, by0, by1, bz0, bz1] = box;
                const g = new THREE.BoxGeometry(bx1 - bx0, bz1 - bz0, by1 - by0);
                const e = new THREE.EdgesGeometry(g);
                const wire = new THREE.LineSegments(e, new THREE.LineBasicMaterial({ color: 0x0ea5e9, transparent: true, opacity: 0.35 }));
                wire.position.copy(toThree([0.5 * (bx0 + bx1), 0.5 * (by0 + by1), 0.5 * (bz0 + bz1)]));
                pathGroup.add(wire);
            }
        }

        // HPA* Portal Nodes
        if (showPortals && uav.portals_used) {
            for (const pt of uav.portals_used) {
                const pm = new THREE.Mesh(
                    new THREE.SphereGeometry(1.1, 10, 10),
                    new THREE.MeshBasicMaterial({ color: 0x0284c7 })
                );
                pm.position.copy(toThree(pt));
                pathGroup.add(pm);
            }
        }

        // Instantiate synchronized drone mesh
        const mesh = buildDroneMesh(uav.color || UAV_COLORS[uav.id % UAV_COLORS.length]);
        mesh.position.copy(toThree(uav.start));
        dynamicGroup.add(mesh);
        uavMeshes.push(mesh);
    }
}

function addVectorArrow(origin, vec, colorHex, scale = 1.0) {
    const v3 = toThree(vec);
    const len = v3.length() * scale;
    if (len < 0.25) return;
    const dir = v3.clone().normalize();
    const arrow = new THREE.ArrowHelper(dir, origin, Math.min(25.0, len), colorHex, 2.0, 1.1);
    dynamicGroup.add(arrow);
}

function updatePlaybackFrame() {
    if (!state.mission || !state.mission.steps_timeline || state.mission.steps_timeline.length === 0) return;

    const timeline = state.mission.steps_timeline;
    const idx = Math.max(0, Math.min(state.currentStep, timeline.length - 1));
    state.currentStep = idx;

    const frame = timeline[idx];
    document.getElementById("stepCounterLabel").textContent = `Step ${frame.step} / ${timeline[timeline.length - 1].step}`;
    document.getElementById("stepSlider").max = timeline.length - 1;
    document.getElementById("stepSlider").value = idx;
    document.getElementById("inspStepNum").textContent = frame.step;

    // Remove temporary overlays (keep uavMeshes only)
    const keepSet = new Set(uavMeshes);
    for (let i = dynamicGroup.children.length - 1; i >= 0; i--) {
        const ch = dynamicGroup.children[i];
        if (!keepSet.has(ch)) {
            if (ch.geometry) ch.geometry.dispose();
            dynamicGroup.remove(ch);
        }
    }

    const showSensing = document.getElementById("lyrSensing").checked;
    const showVectors = document.getElementById("lyrVectors").checked;
    const sensR = parseFloat(document.getElementById("inSensingRadius").value) || 25.0;

    for (const st of frame.uav_states) {
        const mesh = uavMeshes[st.id];
        if (mesh) {
            mesh.position.copy(toThree(st.pos));
        }

        if (st.safety_intervened || st.collided) {
            const ring = new THREE.Mesh(
                new THREE.TorusGeometry(4.0, 0.35, 8, 24),
                new THREE.MeshBasicMaterial({ color: st.collided ? 0xdc2626 : 0xf59e0b })
            );
            ring.rotation.x = Math.PI / 2;
            ring.position.copy(toThree(st.pos));
            dynamicGroup.add(ring);
        }

        if (st.id === state.selectedUav) {
            const origin = toThree(st.pos);

            if (showSensing) {
                const sph = new THREE.Mesh(
                    new THREE.SphereGeometry(sensR, 20, 14),
                    new THREE.MeshBasicMaterial({ color: 0x0284c7, wireframe: true, transparent: true, opacity: 0.14 })
                );
                sph.position.copy(origin);
                dynamicGroup.add(sph);

                // Peer communication / visibility lines inside sensing_radius
                for (const peerId of (st.visible_peers || [])) {
                    const pState = frame.uav_states.find(u => u.id === peerId);
                    if (pState) {
                        const lg = new THREE.BufferGeometry().setFromPoints([origin, toThree(pState.pos)]);
                        dynamicGroup.add(new THREE.Line(lg, new THREE.LineBasicMaterial({ color: 0x06b6d4, transparent: true, opacity: 0.6 })));
                    }
                }
            }

            if (showVectors) {
                addVectorArrow(origin, st.reference_vector, 0x0284c7, 1.2);
                addVectorArrow(origin, st.weighted_correction_vector, 0xf97316, 2.5);
                addVectorArrow(origin, st.executed_vector, 0x10b981, 1.2);
            }

            if (st.active_waypoint) {
                const wpRing = new THREE.Mesh(
                    new THREE.TorusGeometry(2.2, 0.25, 8, 16),
                    new THREE.MeshBasicMaterial({ color: 0x0ea5e9 })
                );
                wpRing.rotation.x = Math.PI / 2;
                wpRing.position.copy(toThree(st.active_waypoint));
                dynamicGroup.add(wpRing);
            }
        }
    }

    updateInspectorPanel(frame);
}

function updateInspectorPanel(frame) {
    if (!state.mission) return;
    const fleet = state.mission.fleet || {};
    const status = state.mission.status || "READY";

    const tag = document.getElementById("missionStatusTag");
    tag.className = "status-tag";
    if (status === "GOAL_REACHED") tag.classList.add("tag-success");
    else if (status === "PARTIAL_ARRIVAL" || status === "TIMEOUT" || status === "STALLED") tag.classList.add("tag-warning");
    else tag.classList.add("tag-danger");
    tag.innerHTML = `<span class="tag-bullet"></span>${status}`;

    const errBox = document.getElementById("errorAlertBox");
    if (state.mission.error) {
        errBox.textContent = state.mission.error;
        errBox.classList.add("visible");
    } else {
        errBox.textContent = "";
        errBox.classList.remove("visible");
    }

    const arrivedCnt = (state.mission.uavs || []).filter(u => u.arrived).length;
    document.getElementById("mArrivals").textContent = `${arrivedCnt}/${fleet.num_uavs || 0} (${fleet.arrival_rate_pct ?? 0}%)`;
    document.getElementById("mCollisions").textContent = `${fleet.actual_collisions ?? 0} (${fleet.actual_obstacle_collisions ?? 0}/${fleet.actual_peer_collisions ?? 0})`;
    document.getElementById("mInterventions").textContent = `${fleet.safety_interventions ?? 0}`;
    document.getElementById("mMinObsClear").textContent = `${fleet.min_obstacle_clearance_m ?? 0} m`;
    document.getElementById("mMinPeerSep").textContent = `${fleet.min_inter_uav_separation_m ?? 0} m`;
    document.getElementById("mLengths").textContent = `${fleet.total_executed_length_m ?? 0} / ${fleet.total_planned_length_m ?? 0} m`;
    document.getElementById("mEnergy").textContent = `${((fleet.total_energy_j ?? 0) / 1000.0).toFixed(2)} kJ`;
    document.getElementById("mTimings").textContent = `${fleet.total_planning_time_ms ?? 0} / ${fleet.mean_inference_time_ms ?? 0}`;
    document.getElementById("mCkptStatus").textContent = fleet.checkpoint_loaded ? "LOADED" : (fleet.planner.includes("mappo") || ["ippo","maddpg","cppo"].includes(fleet.planner) ? "NONE" : "N/A");
    document.getElementById("mResWeight").textContent = `${fleet.effective_residual_weight ?? 0}`;

    // Build UAV tabs
    const tabRow = document.getElementById("uavTabRow");
    tabRow.innerHTML = "";
    for (const u of (state.mission.uavs || [])) {
        const btn = document.createElement("button");
        btn.className = "uav-tab-btn" + (u.id === state.selectedUav ? " active" : "");
        btn.innerHTML = `<span class="uav-dot" style="background:${u.color}"></span>UAV ${u.id}`;
        btn.onclick = () => {
            state.selectedUav = u.id;
            renderMissionPaths();
            updatePlaybackFrame();
        };
        tabRow.appendChild(btn);
    }

    if (!frame) return;
    const uState = frame.uav_states.find(u => u.id === state.selectedUav);
    const uMeta = (state.mission.uavs || []).find(u => u.id === state.selectedUav);
    if (!uState || !uMeta) return;

    const fmt = v => v.map(x => Number(x).toFixed(1)).join(", ");
    document.getElementById("uPos").textContent = fmt(uState.pos);
    document.getElementById("uSpeedDist").textContent = `${uState.speed} m/s | ${uState.dist_to_goal} m`;
    document.getElementById("uClearSep").textContent = `${uState.min_clearance} m | ${uState.min_peer_sep} m`;
    document.getElementById("uSensed").textContent = `${uState.nearby_obstacles_count} obs | ${(uState.visible_peers || []).length} peers`;
    document.getElementById("uRegion").textContent = `(${uState.region_id.join(",")})`;
    document.getElementById("uDevReplan").textContent = `${uState.path_deviation} m | ${uMeta.replanning_count}x`;
    document.getElementById("uExpansions").textContent = `${uMeta.abstract_expansions} / ${uMeta.fine_expansions}`;
    document.getElementById("uStatusFb").textContent = `${uState.arrived ? "ARRIVED" : uState.tracker_status} | fb=${uMeta.used_fallback}`;
    document.getElementById("uVecRef").textContent = `[${fmt(uState.reference_vector)}]`;
    document.getElementById("uVecCorr").textContent = `[${fmt(uState.weighted_correction_vector)}]`;
    document.getElementById("uVecExec").textContent = `[${fmt(uState.executed_vector)}]`;
}

async function fetchPresetsAndWorld() {
    const resP = await fetch("/api/presets");
    const pData = await resP.json();
    state.presets = pData.presets || {};
    state.checkpoints = pData.checkpoints || [];

    const pSel = document.getElementById("presetSelect");
    pSel.innerHTML = "";
    for (const [k, info] of Object.entries(state.presets)) {
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = `${k} (${info.num_obstacles} obs)`;
        pSel.appendChild(opt);
    }

    const ckSel = document.getElementById("checkpointSelect");
    ckSel.innerHTML = '<option value="">Auto-Discover Nav Checkpoint</option>';
    for (const ck of state.checkpoints) {
        const opt = document.createElement("option");
        opt.value = ck.path;
        opt.textContent = `${ck.name} [${ck.algorithm}/${ck.policy_variant || "base"}, ${ck.num_uavs}u]`;
        ckSel.appendChild(opt);
    }

    await loadWorld(state.preset);
}

async function loadWorld(presetName) {
    state.preset = presetName;
    state.diagnosticSingle = document.getElementById("diagSingleToggle").checked;
    const badge = document.getElementById("fleetModeBadge");
    badge.textContent = state.diagnosticSingle ? "1-UAV Diagnostic (Stage 1)" : "4-UAV Fleet";
    badge.className = "diag-badge" + (state.diagnosticSingle ? " single" : "");

    const res = await fetch(`/api/world?preset=${encodeURIComponent(presetName)}&diagnostic_single_uav=${state.diagnosticSingle}`);
    state.world = await res.json();
    if (state.world.params) {
        document.getElementById("inRegionSize").value = state.world.params.region_size;
        document.getElementById("inVoxelRes").value = state.world.params.voxel_resolution;
        document.getElementById("inSensingRadius").value = state.world.params.sensing_radius;
        document.getElementById("inResidualWeight").value = state.world.params.residual_weight;
        document.getElementById("resWLabel").textContent = Number(state.world.params.residual_weight).toFixed(2);
    }
    state.selectedUav = 0;
    renderWorld();
}

function buildPlanPayload() {
    return {
        preset: state.preset,
        planner: document.getElementById("plannerSelect").value,
        checkpoint_path: document.getElementById("checkpointSelect").value || null,
        diagnostic_single_uav: document.getElementById("diagSingleToggle").checked,
        bounds: state.world ? state.world.bounds : undefined,
        obstacles: state.world ? state.world.obstacles : undefined,
        starts: state.world ? state.world.starts : undefined,
        goals: state.world ? state.world.goals : undefined,
        region_size: parseFloat(document.getElementById("inRegionSize").value) || 25.0,
        voxel_resolution: parseFloat(document.getElementById("inVoxelRes").value) || 5.0,
        sensing_radius: parseFloat(document.getElementById("inSensingRadius").value) || 25.0,
        residual_weight: parseFloat(document.getElementById("inResidualWeight").value),
        enable_safety_filter: document.getElementById("chkSafetyFilter").checked,
        seed: 42,
    };
}

async function runPlanAndSimulate() {
    stopPlayback();
    const res = await fetch("/api/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPlanPayload()),
    });
    state.mission = await res.json();
    if (state.mission.world) {
        state.world.bounds = state.mission.world.bounds;
        state.world.obstacles = state.mission.world.obstacles;
        state.world.reach_tolerance = state.mission.world.reach_tolerance;
    }
    renderWorld();
    state.currentStep = 0;
    renderMissionPaths();
    if (state.mission.steps_timeline && state.mission.steps_timeline.length > 0) {
        updatePlaybackFrame();
        startPlayback();
    } else {
        updateInspectorPanel(null);
    }
}

function startPlayback() {
    stopPlayback();
    if (!state.mission || !state.mission.steps_timeline || state.mission.steps_timeline.length <= 1) return;
    state.playing = true;
    document.getElementById("btnPlayPause").innerHTML = "&#10074;&#10074;";
    const delay = parseInt(document.getElementById("speedSelect").value, 10) || 200;
    state.timerId = setInterval(() => {
        if (state.currentStep < state.mission.steps_timeline.length - 1) {
            state.currentStep += 1;
            updatePlaybackFrame();
        } else {
            stopPlayback();
        }
    }, delay);
}

function stopPlayback() {
    state.playing = false;
    if (state.timerId) {
        clearInterval(state.timerId);
        state.timerId = null;
    }
    document.getElementById("btnPlayPause").innerHTML = "&#9654;";
}

async function openCompareModal() {
    const modal = document.getElementById("compareModal");
    const tbody = document.getElementById("compareTableBody");
    tbody.innerHTML = '<tr><td colspan="8">Running synchronized 4-UAV planners...</td></tr>';
    modal.style.display = "flex";

    const payload = buildPlanPayload();
    const chosen = document.getElementById("plannerSelect").value;
    const planners = ["hpa", "astar", "rrt_star", "sapf"];
    if (!planners.includes(chosen)) planners.push(chosen);
    payload.planners = planners;

    const res = await fetch("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
    });
    const data = await res.json();
    tbody.innerHTML = "";
    for (const item of (data.comparisons || [])) {
        const fl = item.fleet || {};
        const tr = document.createElement("tr");
        tr.innerHTML = `
            <td><strong>${item.label}</strong></td>
            <td class="mono">${item.status}</td>
            <td class="mono">${fl.arrival_rate_pct ?? 0}%</td>
            <td class="mono">${fl.actual_collisions ?? 0}</td>
            <td class="mono">${fl.min_obstacle_clearance_m ?? 0} m</td>
            <td class="mono">${fl.total_planned_length_m ?? 0} / ${fl.total_executed_length_m ?? 0}</td>
            <td class="mono">${((fl.total_energy_j ?? 0) / 1000.0).toFixed(2)}</td>
            <td class="mono">${fl.total_planning_time_ms ?? 0}</td>
        `;
        tbody.appendChild(tr);
    }
}

document.addEventListener("DOMContentLoaded", async () => {
    initScene();
    await fetchPresetsAndWorld();

    document.getElementById("presetSelect").addEventListener("change", e => loadWorld(e.target.value));
    document.getElementById("diagSingleToggle").addEventListener("change", () => loadWorld(state.preset));
    document.getElementById("inResidualWeight").addEventListener("input", e => {
        document.getElementById("resWLabel").textContent = Number(e.target.value).toFixed(2);
    });

    ["lyrExecPath", "lyrRefPath", "lyrRegions", "lyrPortals", "chkSpline", "lyrSensing", "lyrVectors"].forEach(id => {
        document.getElementById(id).addEventListener("change", () => {
            renderMissionPaths();
            updatePlaybackFrame();
        });
    });

    document.getElementById("btnPlanFly").addEventListener("click", runPlanAndSimulate);
    document.getElementById("btnPlayPause").addEventListener("click", () => state.playing ? stopPlayback() : startPlayback());
    document.getElementById("btnStepBack").addEventListener("click", () => {
        stopPlayback();
        state.currentStep = Math.max(0, state.currentStep - 1);
        updatePlaybackFrame();
    });
    document.getElementById("btnStepFwd").addEventListener("click", () => {
        stopPlayback();
        state.currentStep += 1;
        updatePlaybackFrame();
    });
    document.getElementById("btnRestart").addEventListener("click", () => {
        stopPlayback();
        state.currentStep = 0;
        updatePlaybackFrame();
    });
    document.getElementById("stepSlider").addEventListener("input", e => {
        stopPlayback();
        state.currentStep = parseInt(e.target.value, 10) || 0;
        updatePlaybackFrame();
    });
    document.getElementById("speedSelect").addEventListener("change", () => {
        if (state.playing) startPlayback();
    });

    document.getElementById("btnAddCyl").addEventListener("click", () => {
        if (!state.world) return;
        const [x0, x1, y0, y1] = state.world.bounds;
        const cx = Math.round(x0 + 0.25 * (x1 - x0) + Math.random() * 0.5 * (x1 - x0));
        const cy = Math.round(y0 + 0.25 * (y1 - y0) + Math.random() * 0.5 * (y1 - y0));
        state.world.obstacles.push([cx, cy, 10, 65]);
        renderWorld();
    });
    document.getElementById("btnAddSphere").addEventListener("click", () => {
        if (!state.world) return;
        const [x0, x1, y0, y1, z0, z1] = state.world.bounds;
        const cx = Math.round(x0 + 0.25 * (x1 - x0) + Math.random() * 0.5 * (x1 - x0));
        const cy = Math.round(y0 + 0.25 * (y1 - y0) + Math.random() * 0.5 * (y1 - y0));
        const cz = Math.round(z0 + 0.35 * (z1 - z0) + Math.random() * 0.35 * (z1 - z0));
        state.world.obstacles.push({ type: "sphere", cx, cy, cz, radius: 11 });
        renderWorld();
    });
    document.getElementById("btnResetWorld").addEventListener("click", () => loadWorld(state.preset));

    document.getElementById("btnCompare").addEventListener("click", openCompareModal);
    document.getElementById("btnCloseCompare").addEventListener("click", () => {
        document.getElementById("compareModal").style.display = "none";
    });
    document.getElementById("btnCloseCompareFooter").addEventListener("click", () => {
        document.getElementById("compareModal").style.display = "none";
    });

    // Run initial HPA* 4-UAV fleet preview cleanly on load
    await runPlanAndSimulate();
});
