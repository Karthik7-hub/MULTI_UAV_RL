/**
 * AEROPLAN 3D — Multi-UAV Navigation & Policy Inspector Frontend
 * Restored 3-Column AeroPlan 3D Workstation integrated with:
 * - Simultaneous 4-UAV fleet navigation & Stage-1 1-UAV diagnostic mode
 * - Full HPA* 3D regions, portals, explored nodes, 25m sensing sphere & peer links
 * - Strict checkpoint & honest N/A metric reporting (never displays null as 0)
 * - Full World Configuration Editor (bounds, per-UAV endpoints, obstacle CRUD)
 * - 11-Algorithm Multi-Trajectory 3D Compare Overlay & Matched Benchmark Modal
 */

const UAV_COLORS = ["#0284c7", "#8b5cf6", "#f59e0b", "#10b981"];

const ALGO_META = [
    { id: "hpa",          label: "Portal 3D HPA*",        color: "#0284c7", isRL: false, ours: false },
    { id: "astar",        label: "Flat 3D A*",            color: "#dc2626", isRL: false, ours: false },
    { id: "astar_orca",   label: "3D A* + ORCA",          color: "#0891b2", isRL: false, ours: false },
    { id: "rrt_star",     label: "3D RRT*",               color: "#16a34a", isRL: false, ours: false },
    { id: "sapf",         label: "3D SAPF",               color: "#d97706", isRL: false, ours: false },
    { id: "hpa_mappo",    label: "HPA* + MAPPO",          color: "#1d4ed8", isRL: true,  ours: true  },
    { id: "astar_mappo",  label: "Flat A* + MAPPO",       color: "#ea580c", isRL: true,  ours: false },
    { id: "mappo_pure",   label: "Pure MAPPO (CTDE)",     color: "#8b5cf6", isRL: true,  ours: false },
    { id: "ippo",         label: "IPPO (DTDE)",           color: "#0d9488", isRL: true,  ours: false },
    { id: "maddpg",       label: "MADDPG (Off-Policy)",   color: "#ec4899", isRL: true,  ours: false },
    { id: "cppo",         label: "CPPO (CTCE)",           color: "#6366f1", isRL: true,  ours: false },
];

const ALGO_COLOR_MAP = Object.fromEntries(ALGO_META.map(a => [a.id, a.color]));
const RL_IDS = new Set(ALGO_META.filter(a => a.isRL).map(a => a.id));

const state = {
    preset: "benchmark",
    diagnosticSingle: false,
    activePlanner: "hpa",
    compareMode: false,
    world: null,
    mission: null,
    comparisonResults: [],
    selectedUav: 0,
    endpointUav: 0,
    currentStep: 0,
    playing: false,
    timerId: null,
    checkpoints: [],
    modelStatus: {},
    presets: {},
    visibleOverlayPlanners: Object.fromEntries(ALGO_META.map(a => [a.id, true])),
    compareCheckpointPaths: {},
};

// Three.js Scene Objects
let scene, camera, renderer, controls;
let cageGroup, obstacleGroup, markerGroup, pathGroup, compareGroup, exploredGroup, dynamicGroup;
let haloMeshes = [];
let uavMeshes = [];

// ---------------------------------------------------------------------------
// INITIALIZATION & THREE.JS SCENE
// ---------------------------------------------------------------------------
function simToThree(p) {
    return new THREE.Vector3(p[0], p[2], p[1]);
}

function makeTextSprite(text, options = {}) {
    const fontSize = options.fontSize || 24;
    const fontColor = options.fontColor || "#64748b";
    const fontWeight = options.fontWeight || "600";
    const canvas = document.createElement("canvas");
    canvas.width = 256;
    canvas.height = 96;
    const ctx = canvas.getContext("2d");
    ctx.font = `${fontWeight} ${fontSize}px Inter, sans-serif`;
    ctx.fillStyle = fontColor;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, 128, 48);

    const tex = new THREE.CanvasTexture(canvas);
    const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
    const sprite = new THREE.Sprite(mat);
    const sc = options.scale || [12, 4.5, 1];
    sprite.scale.set(sc[0], sc[1], sc[2]);
    return sprite;
}

function clearGroup(group) {
    if (!group) return;
    while (group.children.length > 0) {
        const obj = group.children.pop();
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
            if (Array.isArray(obj.material)) obj.material.forEach(m => m.dispose());
            else {
                if (obj.material.map) obj.material.map.dispose();
                obj.material.dispose();
            }
        }
    }
}

function initThreeScene() {
    const container = document.getElementById("canvas-container");
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0xffffff);

    camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 1, 3000);
    camera.position.set(-90, 195, -90);

    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);

    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(100, 35, 100);

    scene.add(new THREE.AmbientLight(0xffffff, 0.78));
    const dir = new THREE.DirectionalLight(0xffffff, 0.58);
    dir.position.set(140, 260, 120);
    scene.add(dir);

    cageGroup = new THREE.Group();
    obstacleGroup = new THREE.Group();
    markerGroup = new THREE.Group();
    pathGroup = new THREE.Group();
    compareGroup = new THREE.Group();
    exploredGroup = new THREE.Group();
    dynamicGroup = new THREE.Group();

    scene.add(cageGroup);
    scene.add(obstacleGroup);
    scene.add(markerGroup);
    scene.add(pathGroup);
    scene.add(compareGroup);
    scene.add(exploredGroup);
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

// ---------------------------------------------------------------------------
// WORLD & OBSTACLE NORMALIZATION / RENDERING
// ---------------------------------------------------------------------------
function normalizeObstacleObj(obs) {
    if (Array.isArray(obs)) {
        if (obs.length === 5) {
            return { type: "sphere", cx: Number(obs[0]), cy: Number(obs[1]), cz: Number(obs[2]), radius: Number(obs[3]), enabled: true };
        }
        return { type: "cylinder", cx: Number(obs[0]), cy: Number(obs[1]), radius: Number(obs[2]), height: Number(obs[3]), enabled: true };
    }
    return {
        type: obs.type || "cylinder",
        cx: Number(obs.cx),
        cy: Number(obs.cy),
        cz: obs.cz !== undefined ? Number(obs.cz) : 40.0,
        radius: Number(obs.radius || 10),
        height: Number(obs.height || 65),
        z_min: obs.z_min !== undefined ? Number(obs.z_min) : 0.0,
        z_max: obs.z_max !== undefined ? Number(obs.z_max) : Number(obs.height || 65),
        enabled: obs.enabled !== false,
    };
}

function renderAirspaceCage() {
    clearGroup(cageGroup);
    if (!state.world || !state.world.bounds) return;

    const [x0, x1, y0, y1, z0, z1] = state.world.bounds;
    const spanX = Math.max(10, x1 - x0);
    const spanY = Math.max(10, y1 - y0);
    const spanZ = Math.max(10, z1 - z0);
    const cx = 0.5 * (x0 + x1);
    const cy = 0.5 * (y0 + y1);

    const gridSize = Math.max(spanX, spanY);
    const divs = Math.max(8, Math.round(gridSize / 10));
    const grid = new THREE.GridHelper(gridSize, divs, 0xcbd5e1, 0xf1f5f9);
    grid.position.set(cx, z0, cy);
    cageGroup.add(grid);

    const boxMat = new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.75 });
    const boxGeom = new THREE.BoxGeometry(spanX, spanZ, spanY);
    const wireframe = new THREE.LineSegments(new THREE.EdgesGeometry(boxGeom), boxMat);
    wireframe.position.set(cx, z0 + 0.5 * spanZ, cy);
    cageGroup.add(wireframe);

    const stepX = Math.max(25, Math.round(spanX / 4 / 10) * 10);
    for (let x = x0; x <= x1; x += stepX) {
        const lbl = makeTextSprite(`${Math.round(x)}`, { fontSize: 24, fontColor: "#64748b", scale: [10, 4.5, 1] });
        lbl.position.set(x, z0, y1 + 8.0);
        cageGroup.add(lbl);
    }
    const xTitle = makeTextSprite("X (m)", { fontSize: 28, fontColor: "#0f172a", fontWeight: "700", scale: [14, 6, 1] });
    xTitle.position.set(cx, z0, y1 + 16.0);
    cageGroup.add(xTitle);

    const stepY = Math.max(25, Math.round(spanY / 4 / 10) * 10);
    for (let y = y0; y <= y1; y += stepY) {
        const lbl = makeTextSprite(`${Math.round(y)}`, { fontSize: 24, fontColor: "#64748b", scale: [10, 4.5, 1] });
        lbl.position.set(x1 + 8.0, z0, y);
        cageGroup.add(lbl);
    }
    const yTitle = makeTextSprite("Y (m)", { fontSize: 28, fontColor: "#0f172a", fontWeight: "700", scale: [14, 6, 1] });
    yTitle.position.set(x1 + 16.0, z0, cy);
    cageGroup.add(yTitle);

    const stepZ = Math.max(25, Math.round(spanZ / 2 / 10) * 10);
    for (let z = z0; z <= z1; z += stepZ) {
        const lbl = makeTextSprite(`${Math.round(z)}`, { fontSize: 24, fontColor: "#64748b", scale: [10, 4.5, 1] });
        lbl.position.set(x0 - 8.0, z, y0);
        cageGroup.add(lbl);
    }
    const zTitle = makeTextSprite("Z (m)", { fontSize: 28, fontColor: "#0f172a", fontWeight: "700", scale: [14, 6, 1] });
    zTitle.position.set(x0 - 16.0, z0 + 0.5 * spanZ, y0);
    cageGroup.add(zTitle);

    const badge = document.getElementById("world-bounds-badge");
    if (badge) badge.textContent = `${Math.round(spanX)} \u00d7 ${Math.round(spanY)} \u00d7 ${Math.round(spanZ)} m`;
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

function renderWorldEntities() {
    clearGroup(obstacleGroup);
    clearGroup(markerGroup);
    haloMeshes = [];
    if (!state.world) return;

    renderAirspaceCage();
    const margin = (state.world.params && state.world.params.obstacle_margin) ? state.world.params.obstacle_margin : 2.0;
    const showHalos = document.getElementById("chk-show-halos").checked;

    for (const rawObs of (state.world.obstacles || [])) {
        const obs = normalizeObstacleObj(rawObs);
        if (obs.enabled === false) continue;

        if (obs.type === "sphere") {
            const geom = new THREE.SphereGeometry(obs.radius, 28, 20);
            const mat = new THREE.MeshStandardMaterial({ color: 0xf43f5e, roughness: 0.45, metalness: 0.15, transparent: true, opacity: 0.52 });
            const mesh = new THREE.Mesh(geom, mat);
            mesh.position.copy(simToThree([obs.cx, obs.cy, obs.cz]));
            obstacleGroup.add(mesh);

            const hMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b, wireframe: true, transparent: true, opacity: showHalos ? 0.26 : 0.0 });
            const halo = new THREE.Mesh(new THREE.SphereGeometry(obs.radius + margin, 18, 14), hMat);
            halo.visible = showHalos;
            halo.position.copy(mesh.position);
            obstacleGroup.add(halo);
            haloMeshes.push(halo);
        } else {
            const zMin = obs.z_min ?? 0.0;
            const zMax = obs.z_max ?? obs.height;
            const h = Math.max(0.5, zMax - zMin);
            const geom = new THREE.CylinderGeometry(obs.radius, obs.radius, h, 28);
            const mat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.55, metalness: 0.15, transparent: true, opacity: 0.65 });
            const mesh = new THREE.Mesh(geom, mat);
            mesh.position.copy(simToThree([obs.cx, obs.cy, zMin + 0.5 * h]));
            obstacleGroup.add(mesh);

            const edgeLines = new THREE.LineSegments(
                new THREE.EdgesGeometry(geom, 24),
                new THREE.LineBasicMaterial({ color: 0x334155, transparent: true, opacity: 0.7 })
            );
            edgeLines.position.copy(mesh.position);
            obstacleGroup.add(edgeLines);

            const hMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b, wireframe: true, transparent: true, opacity: showHalos ? 0.24 : 0.0 });
            const halo = new THREE.Mesh(new THREE.CylinderGeometry(obs.radius + margin, obs.radius + margin, h, 20), hMat);
            halo.visible = showHalos;
            halo.position.copy(mesh.position);
            obstacleGroup.add(halo);
            haloMeshes.push(halo);
        }
    }

    const starts = state.world.starts || [];
    const goals = state.world.goals || [];
    const tol = (state.world.params && state.world.params.reach_tolerance) || state.world.reach_tolerance || 2.0;

    for (let j = 0; j < starts.length; j++) {
        const col = new THREE.Color(UAV_COLORS[j % UAV_COLORS.length]);
        const sMesh = new THREE.Mesh(
            new THREE.CylinderGeometry(2.1, 2.1, 0.8, 16),
            new THREE.MeshBasicMaterial({ color: col })
        );
        sMesh.position.copy(simToThree(starts[j]));
        markerGroup.add(sMesh);

        const sLbl = makeTextSprite(`S${j}`, { fontSize: 22, fontColor: UAV_COLORS[j % UAV_COLORS.length], fontWeight: "700", scale: [8, 3.5, 1] });
        sLbl.position.set(sMesh.position.x, sMesh.position.y + 4.2, sMesh.position.z);
        markerGroup.add(sLbl);

        if (goals[j]) {
            const gMesh = new THREE.Mesh(
                new THREE.OctahedronGeometry(2.6, 0),
                new THREE.MeshPhongMaterial({ color: col, emissive: col, emissiveIntensity: 0.25 })
            );
            gMesh.position.copy(simToThree(goals[j]));
            markerGroup.add(gMesh);

            const gTol = new THREE.Mesh(
                new THREE.SphereGeometry(tol, 14, 10),
                new THREE.MeshBasicMaterial({ color: col, wireframe: true, transparent: true, opacity: 0.30 })
            );
            gTol.position.copy(simToThree(goals[j]));
            markerGroup.add(gTol);

            const gLbl = makeTextSprite(`G${j}`, { fontSize: 22, fontColor: UAV_COLORS[j % UAV_COLORS.length], fontWeight: "700", scale: [8, 3.5, 1] });
            gLbl.position.set(gMesh.position.x, gMesh.position.y + 4.5, gMesh.position.z);
            markerGroup.add(gLbl);
        }
    }
}

// ---------------------------------------------------------------------------
// TRAJECTORIES, HPA* LAYERS & MULTI-ALGORITHM COMPARE OVERLAY
// ---------------------------------------------------------------------------
function renderMissionPaths() {
    clearGroup(pathGroup);
    clearGroup(exploredGroup);
    clearGroup(dynamicGroup);
    uavMeshes = [];
    if (!state.mission || !state.mission.uavs) return;

    const showExec = document.getElementById("lyrExecPath").checked;
    const showRef = document.getElementById("chk-show-path").checked;
    const showRegions = document.getElementById("lyrRegions").checked;
    const showPortals = document.getElementById("lyrPortals").checked;
    const showExplored = document.getElementById("chk-show-explored").checked;
    const useSpline = document.getElementById("chkSpline").checked;

    for (const uav of state.mission.uavs) {
        const col = new THREE.Color(uav.color || UAV_COLORS[uav.id % UAV_COLORS.length]);

        if (showExec && uav.trajectory && uav.trajectory.length >= 2) {
            const rawPts = uav.trajectory.map(simToThree);
            const pts = (useSpline && rawPts.length >= 3)
                ? new THREE.CatmullRomCurve3(rawPts).getPoints(rawPts.length * 4)
                : rawPts;
            const line = new THREE.Line(
                new THREE.BufferGeometry().setFromPoints(pts),
                new THREE.LineBasicMaterial({ color: col, linewidth: 2 })
            );
            pathGroup.add(line);
        }

        if (showRef && uav.global_path && uav.global_path.length >= 2) {
            const pts = uav.global_path.map(simToThree);
            const mat = new THREE.LineDashedMaterial({ color: col, dashSize: 3.0, gapSize: 2.0, transparent: true, opacity: 0.65 });
            const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat);
            line.computeLineDistances();
            pathGroup.add(line);
        }

        if (showRegions && uav.id === state.selectedUav && uav.region_boxes) {
            for (const box of uav.region_boxes) {
                const [bx0, bx1, by0, by1, bz0, bz1] = box;
                const wire = new THREE.LineSegments(
                    new THREE.EdgesGeometry(new THREE.BoxGeometry(bx1 - bx0, bz1 - bz0, by1 - by0)),
                    new THREE.LineBasicMaterial({ color: 0x0ea5e9, transparent: true, opacity: 0.35 })
                );
                wire.position.copy(simToThree([0.5 * (bx0 + bx1), 0.5 * (by0 + by1), 0.5 * (bz0 + bz1)]));
                pathGroup.add(wire);
            }
        }

        if (showPortals && uav.portals_used) {
            for (const pt of uav.portals_used) {
                const pm = new THREE.Mesh(
                    new THREE.SphereGeometry(1.1, 10, 10),
                    new THREE.MeshBasicMaterial({ color: 0x0284c7 })
                );
                pm.position.copy(simToThree(pt));
                pathGroup.add(pm);
            }
        }

        if (showExplored && uav.id === state.selectedUav && uav.explored_nodes && uav.explored_nodes.length > 0) {
            const coords = [];
            for (const pt of uav.explored_nodes) {
                const v = simToThree(pt);
                coords.push(v.x, v.y, v.z);
            }
            const pGeom = new THREE.BufferGeometry();
            pGeom.setAttribute("position", new THREE.Float32BufferAttribute(coords, 3));
            const cloud = new THREE.Points(
                pGeom,
                new THREE.PointsMaterial({ color: 0x64748b, size: 1.5, transparent: true, opacity: 0.45 })
            );
            exploredGroup.add(cloud);
        }

        const mesh = buildDroneMesh(uav.color || UAV_COLORS[uav.id % UAV_COLORS.length]);
        mesh.position.copy(simToThree(uav.start));
        dynamicGroup.add(mesh);
        uavMeshes.push(mesh);
    }
}

function renderCompareOverlays() {
    clearGroup(compareGroup);
    if (!state.compareMode || !state.comparisonResults || state.comparisonResults.length === 0) return;
    const useSpline = document.getElementById("chkSpline").checked;

    for (const item of state.comparisonResults) {
        if (state.visibleOverlayPlanners[item.planner] === false) continue;
        if (!item.uavs || item.uavs.length === 0) continue;

        const colHex = ALGO_COLOR_MAP[item.planner] || "#64748b";
        const mat = new THREE.LineBasicMaterial({ color: new THREE.Color(colHex), transparent: true, opacity: 0.72 });

        for (const u of item.uavs) {
            if (!u.trajectory || u.trajectory.length < 2) continue;
            const rawPts = u.trajectory.map(simToThree);
            const pts = (useSpline && rawPts.length >= 3)
                ? new THREE.CatmullRomCurve3(rawPts).getPoints(rawPts.length * 4)
                : rawPts;
            const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat);
            compareGroup.add(line);
        }
    }
}

function addVectorArrow(origin, vec, colorHex, scale = 1.0) {
    if (!vec || !Array.isArray(vec) || vec.length < 3) return;
    const v3 = simToThree(vec);
    const len = v3.length() * scale;
    if (len < 0.25) return;
    const dir = v3.clone().normalize();
    const arrow = new THREE.ArrowHelper(dir, origin, Math.min(25.0, len), colorHex, 2.0, 1.1);
    dynamicGroup.add(arrow);
}

// ---------------------------------------------------------------------------
// HONEST FORMATTING & PLAYBACK INSPECTOR
// ---------------------------------------------------------------------------
function fmtNum(v, suffix = "", digits = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "N/A";
    const s = digits === null ? `${v}` : Number(v).toFixed(digits);
    return suffix ? `${s} ${suffix}` : s;
}

function fmtSigned(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "N/A";
    const n = Number(v);
    return (n >= 0 ? "+" : "") + n.toFixed(2);
}

function fmtVec(v) {
    if (!v || !Array.isArray(v)) return "N/A";
    return `[${v.map(fmtSigned).join(", ")}]`;
}

function statusMeta(rawStatus) {
    const s = String(rawStatus || "READY").toUpperCase();
    if (s === "GOAL_REACHED") return { cls: "tag-success", text: s };
    if (s === "PARTIAL_ARRIVAL" || s === "TIMEOUT" || s === "STALLED") return { cls: "tag-warning", text: s };
    if (s === "READY") return { cls: "tag-neutral", text: s };
    return { cls: "tag-danger", text: s };
}

function updatePlaybackFrame() {
    if (!state.mission || !state.mission.steps_timeline || state.mission.steps_timeline.length === 0) {
        updateInspectorPanel(null);
        return;
    }

    const timeline = state.mission.steps_timeline;
    const idx = Math.max(0, Math.min(state.currentStep, timeline.length - 1));
    state.currentStep = idx;

    const frame = timeline[idx];
    const maxStep = timeline[timeline.length - 1].step;
    document.getElementById("step-counter").textContent = `Step ${frame.step} / ${maxStep}`;
    const slider = document.getElementById("timeline-slider");
    slider.max = timeline.length - 1;
    slider.value = idx;
    document.getElementById("inspStepNum").textContent = frame.step;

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
        if (mesh) mesh.position.copy(simToThree(st.pos));

        if (st.safety_intervened || st.collided) {
            const ring = new THREE.Mesh(
                new THREE.TorusGeometry(4.0, 0.35, 8, 24),
                new THREE.MeshBasicMaterial({ color: st.collided ? 0xdc2626 : 0xf59e0b })
            );
            ring.rotation.x = Math.PI / 2;
            ring.position.copy(simToThree(st.pos));
            dynamicGroup.add(ring);
        }

        if (st.id === state.selectedUav) {
            const origin = simToThree(st.pos);
            if (showSensing) {
                const sph = new THREE.Mesh(
                    new THREE.SphereGeometry(sensR, 20, 14),
                    new THREE.MeshBasicMaterial({ color: 0x0284c7, wireframe: true, transparent: true, opacity: 0.14 })
                );
                sph.position.copy(origin);
                dynamicGroup.add(sph);

                for (const peerId of (st.visible_peers || [])) {
                    const pState = frame.uav_states.find(u => u.id === peerId);
                    if (pState) {
                        const lg = new THREE.BufferGeometry().setFromPoints([origin, simToThree(pState.pos)]);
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
                wpRing.position.copy(simToThree(st.active_waypoint));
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
    const meta = statusMeta(status);

    const tag = document.getElementById("missionStatusTag");
    tag.className = `status-tag ${meta.cls}`;
    tag.innerHTML = `<span class="tag-bullet"></span>${meta.text}`;

    document.getElementById("badge-planner-name").textContent = `Planner: ${fleet.planner_label || state.activePlanner}`;
    document.getElementById("badge-mission-status").textContent = `Status: ${status}`;

    const errBox = document.getElementById("errorAlertBox");
    if (state.mission.error) {
        errBox.textContent = state.mission.error;
        errBox.classList.add("visible");
    } else {
        errBox.textContent = "";
        errBox.classList.remove("visible");
    }

    const uavs = state.mission.uavs || [];
    const arrivedCnt = uavs.filter(u => u.arrived).length;

    document.getElementById("mArrivals").textContent =
        fleet.arrival_rate_pct === null || fleet.arrival_rate_pct === undefined
            ? "N/A"
            : `${arrivedCnt}/${fleet.num_uavs} (${fleet.arrival_rate_pct}%)`;

    document.getElementById("mCollisions").textContent =
        fleet.actual_collisions === null || fleet.actual_collisions === undefined
            ? "N/A"
            : `${fleet.actual_collisions} (${fleet.actual_obstacle_collisions}/${fleet.actual_peer_collisions})`;

    document.getElementById("mInterventions").textContent =
        fleet.safety_interventions === null || fleet.safety_interventions === undefined
            ? "N/A"
            : `${fleet.safety_interventions} / ${fleet.safety_margin_violations ?? 0}`;

    document.getElementById("mMinObsClear").textContent =
        `${fmtNum(fleet.min_obstacle_clearance_m, "m", 2)} / ${fmtNum(fleet.min_inter_uav_separation_m, "m", 2)}`;

    document.getElementById("mLengths").textContent =
        `${fmtNum(fleet.total_executed_length_m, "m", 1)} / ${fmtNum(fleet.total_planned_length_m, "m", 1)}`;

    document.getElementById("mEnergy").textContent =
        fleet.total_energy_j === null || fleet.total_energy_j === undefined
            ? "N/A"
            : `${(fleet.total_energy_j / 1000.0).toFixed(2)} kJ`;

    document.getElementById("mTimings").textContent =
        fleet.cached_query_time_ms === null || fleet.cached_query_time_ms === undefined
            ? "N/A"
            : `${fmtNum(fleet.cold_start_prep_ms, "", 1)} / ${fmtNum(fleet.cached_query_time_ms, "ms", 1)} (${fleet.cache_source || "n/a"})`;

    const resWStr = fleet.effective_residual_weight === null || fleet.effective_residual_weight === undefined
        ? "N/A"
        : Number(fleet.effective_residual_weight).toFixed(2);
    document.getElementById("mCkptStatus").textContent = `${fleet.checkpoint_status || "N/A"} | w=${resWStr}`;

    const tabRow = document.getElementById("uavTabRow");
    tabRow.innerHTML = "";
    for (const u of uavs) {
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

    if (!frame) {
        ["telem-pos", "telem-speed", "telem-goal-dist", "telem-clearance", "uSensed", "uRegion", "uDevReplan", "uExpansions",
         "obs-target-rel", "obs-vel-rel", "obs-obs-rel", "act-delta-v", "act-speed-cmd", "uVecRef", "uVecCorr", "uVecExec",
         "uStatusFb", "astar-g", "astar-h", "astar-f", "val-apf-nom", "val-neural-out", "val-effective-cmd"].forEach(id => {
            const el = document.getElementById(id);
            if (el) el.textContent = "N/A";
        });
        document.getElementById("info-planner-name").textContent = fleet.planner_label || state.activePlanner;
        document.getElementById("info-step-count").textContent = "0 / 0";
        document.getElementById("info-safety-status").textContent = "N/A";
        return;
    }

    const uState = frame.uav_states.find(u => u.id === state.selectedUav);
    const uMeta = uavs.find(u => u.id === state.selectedUav);
    if (!uState || !uMeta) return;

    const exp = uState.explanation || {};
    document.getElementById("telem-pos").textContent = `(${uState.pos.map(x => x.toFixed(1)).join(", ")})`;
    document.getElementById("telem-speed").textContent = `${Number(uState.speed).toFixed(1)}`;
    document.getElementById("telem-goal-dist").textContent = `${Number(uState.dist_to_goal).toFixed(1)}`;
    document.getElementById("telem-clearance").textContent = `${Number(uState.min_clearance).toFixed(1)}`;

    document.getElementById("uSensed").textContent = `${uState.nearby_obstacles_count} obs | ${(uState.visible_peers || []).length} peers`;
    document.getElementById("uRegion").textContent = `(${uState.region_id.join(",")})`;
    document.getElementById("uDevReplan").textContent = `${uState.path_deviation} m | ${uMeta.replanning_count}x`;
    document.getElementById("uExpansions").textContent = `${uMeta.abstract_expansions} / ${uMeta.fine_expansions}`;

    document.getElementById("obs-target-rel").textContent = fmtVec(exp.observation_target_rel);
    document.getElementById("obs-vel-rel").textContent = fmtVec(exp.observation_vel_rel);
    document.getElementById("obs-obs-rel").textContent = fmtVec(exp.observation_obstacle_rel);

    document.getElementById("act-delta-v").textContent = fmtVec(exp.neural_action || exp.executed_control);
    document.getElementById("act-speed-cmd").textContent = `${Number(uState.speed).toFixed(1)}`;

    document.getElementById("uVecRef").textContent = fmtVec(uState.reference_vector);
    document.getElementById("uVecCorr").textContent = fmtVec(uState.weighted_correction_vector);
    document.getElementById("uVecExec").textContent = fmtVec(uState.executed_vector);

    const totalSteps = state.mission.steps_timeline ? state.mission.steps_timeline.length - 1 : 0;
    document.getElementById("info-planner-name").textContent = fleet.planner_label || fleet.planner;
    document.getElementById("info-step-count").textContent = `${frame.step} / ${totalSteps}`;
    document.getElementById("info-safety-status").innerHTML = uState.safety_intervened
        ? '<span class="status-badge-inline danger">INTERVENTION TRIGGERED</span>'
        : '<span class="status-badge-inline success">Not Active</span>';
    document.getElementById("uStatusFb").textContent = `${uState.arrived ? "ARRIVED" : uState.tracker_status} | fb=${uMeta.used_fallback}`;

    const isTreeSearch = ["hpa", "astar", "hpa_mappo", "astar_mappo", "rrt_star"].includes(fleet.planner);
    document.getElementById("inspector-astar-view").style.display = isTreeSearch ? "block" : "none";
    document.getElementById("inspector-rl-view").style.display = (isTreeSearch && !RL_IDS.has(fleet.planner)) ? "none" : "block";

    if (isTreeSearch) {
        document.getElementById("astar-g").textContent = fmtNum(exp.g_cost, "", 1);
        document.getElementById("astar-h").textContent = fmtNum(exp.h_cost, "", 1);
        document.getElementById("astar-f").textContent = fmtNum(exp.f_cost, "", 1);
        document.getElementById("astar-decision-note").textContent =
            `${exp.direction_chosen || "Graph guidance"} | Explored nodes: ${exp.explored_nodes_count ?? 0}`;
    }
    document.getElementById("val-apf-nom").textContent = fmtVec(exp.apf_nominal);
    document.getElementById("val-neural-out").textContent = fmtVec(exp.neural_action);
    document.getElementById("val-effective-cmd").textContent = fmtVec(exp.executed_control);
}

// ---------------------------------------------------------------------------
// LEFT PANEL: ENDPOINTS & OBSTACLE CATALOG EDITOR
// ---------------------------------------------------------------------------
function syncEndpointInputs() {
    if (!state.world) return;
    const n = (state.world.starts || []).length;
    if (state.endpointUav >= n) state.endpointUav = 0;

    const pillBox = document.getElementById("endpointUavPills");
    pillBox.innerHTML = "";
    for (let j = 0; j < n; j++) {
        const b = document.createElement("button");
        b.className = "btn-action-sm";
        b.style.padding = "0 6px";
        if (j === state.endpointUav) {
            b.style.background = UAV_COLORS[j % UAV_COLORS.length];
            b.style.color = "#ffffff";
            b.style.borderColor = UAV_COLORS[j % UAV_COLORS.length];
        }
        b.textContent = `U${j}`;
        b.onclick = () => {
            saveCurrentEndpointInputs();
            state.endpointUav = j;
            syncEndpointInputs();
        };
        pillBox.appendChild(b);
    }

    const s = (state.world.starts && state.world.starts[state.endpointUav]) || [20, 20, 15];
    const g = (state.world.goals && state.world.goals[state.endpointUav]) || [180, 180, 15];
    document.getElementById("src-x").value = s[0];
    document.getElementById("src-y").value = s[1];
    document.getElementById("src-z").value = s[2];
    document.getElementById("tgt-x").value = g[0];
    document.getElementById("tgt-y").value = g[1];
    document.getElementById("tgt-z").value = g[2];
}

function saveCurrentEndpointInputs() {
    if (!state.world) return;
    const j = state.endpointUav;
    if (state.world.starts && state.world.starts[j]) {
        state.world.starts[j] = [
            parseFloat(document.getElementById("src-x").value) || 0,
            parseFloat(document.getElementById("src-y").value) || 0,
            parseFloat(document.getElementById("src-z").value) || 10,
        ];
    }
    if (state.world.goals && state.world.goals[j]) {
        state.world.goals[j] = [
            parseFloat(document.getElementById("tgt-x").value) || 100,
            parseFloat(document.getElementById("tgt-y").value) || 100,
            parseFloat(document.getElementById("tgt-z").value) || 10,
        ];
    }
    state.world.bounds = [
        parseFloat(document.getElementById("env-x-min").value) || 0,
        parseFloat(document.getElementById("env-x-max").value) || 200,
        parseFloat(document.getElementById("env-y-min").value) || 0,
        parseFloat(document.getElementById("env-y-max").value) || 200,
        parseFloat(document.getElementById("env-z-min").value) || 0,
        parseFloat(document.getElementById("env-z-max").value) || 100,
    ];
}

function syncBoundsInputs() {
    if (!state.world || !state.world.bounds) return;
    const [x0, x1, y0, y1, z0, z1] = state.world.bounds;
    document.getElementById("env-x-min").value = x0;
    document.getElementById("env-x-max").value = x1;
    document.getElementById("env-y-min").value = y0;
    document.getElementById("env-y-max").value = y1;
    document.getElementById("env-z-min").value = z0;
    document.getElementById("env-z-max").value = z1;
}

function updateObstacleListUI() {
    const container = document.getElementById("obstacle-list-container");
    container.innerHTML = "";
    if (!state.world || !state.world.obstacles) return;

    state.world.obstacles = state.world.obstacles.map(normalizeObstacleObj);
    state.world.obstacles.forEach((obs, idx) => {
        const item = document.createElement("div");
        item.className = "obstacle-item";
        const isSphere = obs.type === "sphere";
        const thirdVal = isSphere ? obs.cz : obs.height;
        const thirdLbl = isSphere ? "cz" : "height";

        item.innerHTML = `
            <div class="obs-item-content">
                <input type="checkbox" class="obs-enable-chk" data-idx="${idx}" ${obs.enabled !== false ? "checked" : ""} title="Enable/Disable Obstacle">
                <div class="obs-info">
                    <span class="obs-title">${isSphere ? "Sphere" : "Cylinder"} #${idx + 1}</span>
                    <div class="obs-edit-row">
                        <input type="number" class="obs-mini-input" data-idx="${idx}" data-field="cx" value="${obs.cx.toFixed(0)}" title="Center X">
                        <input type="number" class="obs-mini-input" data-idx="${idx}" data-field="cy" value="${obs.cy.toFixed(0)}" title="Center Y">
                        <input type="number" class="obs-mini-input" data-idx="${idx}" data-field="radius" value="${obs.radius.toFixed(0)}" min="2" title="Radius (m)">
                        <input type="number" class="obs-mini-input" data-idx="${idx}" data-field="${thirdLbl}" value="${thirdVal.toFixed(0)}" min="2" title="${isSphere ? "Center Z (m)" : "Height (m)"}">
                    </div>
                </div>
            </div>
            <button class="obs-del-btn" data-idx="${idx}" title="Delete Obstacle"><i class="fa-solid fa-trash"></i></button>
        `;
        container.appendChild(item);
    });

    container.querySelectorAll(".obs-enable-chk").forEach(chk => {
        chk.addEventListener("change", e => {
            const idx = parseInt(e.target.dataset.idx, 10);
            state.world.obstacles[idx].enabled = e.target.checked;
            renderWorldEntities();
        });
    });

    container.querySelectorAll(".obs-mini-input").forEach(inp => {
        inp.addEventListener("change", e => {
            const idx = parseInt(e.target.dataset.idx, 10);
            const fld = e.target.dataset.field;
            state.world.obstacles[idx][fld] = parseFloat(e.target.value) || 0;
            renderWorldEntities();
        });
    });

    container.querySelectorAll(".obs-del-btn").forEach(btn => {
        btn.addEventListener("click", e => {
            const idx = parseInt(e.currentTarget.dataset.idx, 10);
            state.world.obstacles.splice(idx, 1);
            updateObstacleListUI();
            renderWorldEntities();
        });
    });
}

// ---------------------------------------------------------------------------
// COMPARE CHECKLIST & MODEL STATUS
// ---------------------------------------------------------------------------
function renderCompareChecklist() {
    const box = document.getElementById("compare-layer-checklist");
    if (!box) return;
    box.innerHTML = "";
    for (const algo of ALGO_META) {
        const ms = (state.modelStatus && state.modelStatus.planners) ? state.modelStatus.planners[algo.id] : null;
        let ckptBadge = `<span class="badge-ckpt classical">Classical</span>`;
        if (algo.isRL) {
            ckptBadge = (ms && ms.ready_4uav)
                ? `<span class="badge-ckpt ready">Trained</span>`
                : `<span class="badge-ckpt missing">No Ckpt</span>`;
        }
        const row = document.createElement("label");
        row.className = "comp-check-item";
        row.innerHTML = `
            <input type="checkbox" data-algo="${algo.id}" ${state.visibleOverlayPlanners[algo.id] !== false ? "checked" : ""}>
            <span class="comp-color-dot" style="background:${algo.color};"></span>
            <span class="comp-algo-name">${algo.label}</span>
            ${algo.ours ? '<span class="badge-ours">Ours</span>' : ""}
            ${ckptBadge}
        `;
        const chk = row.querySelector("input");
        chk.addEventListener("change", e => {
            state.visibleOverlayPlanners[algo.id] = e.target.checked;
            renderCompareOverlays();
        });
        box.appendChild(row);
    }
}

function renderCompareCards() {
    const cardsBox = document.getElementById("compare-cards-container");
    if (!cardsBox) return;
    cardsBox.innerHTML = "";
    for (const r of state.comparisonResults) {
        const fl = r.fleet || {};
        const col = ALGO_COLOR_MAP[r.planner] || "#64748b";
        const sm = statusMeta(r.status);
        const meta = ALGO_META.find(a => a.id === r.planner);
        const card = document.createElement("div");
        card.className = "comp-metrics-card";
        card.title = "Click to load this planner's 4-UAV playback";
        card.innerHTML = `
            <div class="comp-metrics-header" style="border-left:3px solid ${col};">
                <div class="comp-header-left">
                    <span class="comp-color-dot" style="background:${col};"></span>
                    <span class="comp-algo-title">${r.label}</span>
                    ${meta && meta.ours ? '<span class="badge-ours-pill">Ours</span>' : ""}
                </div>
                <span class="status-tag ${sm.cls}"><span class="tag-bullet"></span>${sm.text}</span>
            </div>
            <div class="comp-metrics-grid">
                <div class="comp-metric-cell"><span class="comp-metric-label">Arr%</span><span class="comp-metric-value">${fmtNum(fl.arrival_rate_pct, "%", 1)}</span></div>
                <div class="comp-metric-cell"><span class="comp-metric-label">Colls / Margin</span><span class="comp-metric-value">${fl.actual_collisions === null || fl.actual_collisions === undefined ? "N/A" : `${fl.actual_collisions} / ${fl.safety_margin_violations ?? 0}`}</span></div>
                <div class="comp-metric-cell"><span class="comp-metric-label">Exec Len</span><span class="comp-metric-value">${fmtNum(fl.total_executed_length_m, "m", 1)}</span></div>
                <div class="comp-metric-cell"><span class="comp-metric-label">Cold / Query</span><span class="comp-metric-value">${fl.cached_query_time_ms === null || fl.cached_query_time_ms === undefined ? "N/A" : `${fmtNum(fl.cold_start_prep_ms, "", 1)}/${fmtNum(fl.cached_query_time_ms, "ms", 1)}`}</span></div>
            </div>
        `;
        card.onclick = () => {
            if (r.uavs && r.uavs.length > 0) {
                state.mission = { status: r.status, error: r.error, world: r.world, fleet: r.fleet, uavs: r.uavs, steps_timeline: r.steps_timeline };
                state.currentStep = 0;
                renderMissionPaths();
                updatePlaybackFrame();
            }
        };
        cardsBox.appendChild(card);
    }
}

// ---------------------------------------------------------------------------
// API CLIENT CALLS
// ---------------------------------------------------------------------------
function setBackendStatus(online) {
    const el = document.getElementById("backend-status");
    if (!el) return;
    el.innerHTML = online
        ? '<span class="status-dot online"></span><span class="badge-label">Backend:</span><span class="badge-value">Connected</span>'
        : '<span class="status-dot offline"></span><span class="badge-label">Backend:</span><span class="badge-value">Offline</span>';
}

async function fetchPresetsAndWorld() {
    try {
        const res = await fetch("/api/presets");
        const data = await res.json();
        setBackendStatus(true);
        state.presets = data.presets || {};
        state.checkpoints = data.checkpoints || [];
        state.modelStatus = data.model_status || {};

        const pSel = document.getElementById("preset-selector");
        pSel.innerHTML = "";
        for (const [k, info] of Object.entries(state.presets)) {
            const opt = document.createElement("option");
            opt.value = k;
            opt.textContent = `${k} (${info.num_obstacles} obs)`;
            pSel.appendChild(opt);
        }

        const ckSel = document.getElementById("checkpointSelect");
        ckSel.innerHTML = '<option value="">Auto-Discover Ckpt</option>';
        for (const ck of state.checkpoints) {
            const opt = document.createElement("option");
            opt.value = ck.path;
            opt.textContent = `${ck.name} [${ck.algorithm}/${ck.policy_variant || "base"}, ${ck.num_uavs}u]`;
            ckSel.appendChild(opt);
        }
        renderCompareChecklist();
        await loadWorld(state.preset);
    } catch (err) {
        console.error("Failed loading backend presets:", err);
        setBackendStatus(false);
    }
}

async function loadWorld(presetName) {
    state.preset = presetName;
    state.diagnosticSingle = document.getElementById("diagSingleToggle").checked;
    const badge = document.getElementById("fleetModeBadge");
    badge.textContent = state.diagnosticSingle ? "1-UAV Diagnostic" : "4-UAV Fleet";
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
    state.endpointUav = 0;
    syncBoundsInputs();
    syncEndpointInputs();
    updateObstacleListUI();
    renderWorldEntities();
}

function buildPlanPayload(overridePlanner = null) {
    saveCurrentEndpointInputs();
    const selPlanner = overridePlanner || document.getElementById("planner-selector").value;
    const ckSel = document.getElementById("checkpointSelect").value || null;
    if (selPlanner !== "compare_all" && RL_IDS.has(selPlanner) && ckSel) {
        state.compareCheckpointPaths[selPlanner] = ckSel;
    }
    return {
        preset: state.preset,
        planner: selPlanner,
        checkpoint_path: ckSel,
        checkpoint_paths: { ...state.compareCheckpointPaths },
        diagnostic_single_uav: document.getElementById("diagSingleToggle").checked,
        bounds: state.world ? state.world.bounds : undefined,
        obstacles: state.world ? state.world.obstacles.filter(o => o.enabled !== false) : undefined,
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
    const selVal = document.getElementById("planner-selector").value;
    if (selVal === "compare_all") {
        return runCompareAll();
    }
    state.compareMode = false;
    state.activePlanner = selVal;
    document.getElementById("inspector-compare-view").style.display = "none";
    document.getElementById("btn-compare-all").classList.remove("active");
    clearGroup(compareGroup);

    stopPlayback();
    const res = await fetch("/api/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPlanPayload(selVal)),
    });
    state.mission = await res.json();
    if (state.mission.world) {
        state.world.bounds = state.mission.world.bounds;
        state.world.reach_tolerance = state.mission.world.reach_tolerance;
    }
    renderWorldEntities();
    state.currentStep = 0;
    renderMissionPaths();
    if (state.mission.steps_timeline && state.mission.steps_timeline.length > 0) {
        updatePlaybackFrame();
        startPlayback();
    } else {
        updatePlaybackFrame();
    }
}

async function runCompareAll(openModalToo = false) {
    stopPlayback();
    state.compareMode = true;
    document.getElementById("btn-compare-all").classList.add("active");
    document.getElementById("inspector-compare-view").style.display = "block";
    renderCompareChecklist();

    const payload = buildPlanPayload("hpa");
    payload.planners = ALGO_META.map(a => a.id);

    const tbody = document.getElementById("modal-table-body");
    if (openModalToo && tbody) {
        tbody.innerHTML = '<tr><td colspan="10" style="text-align:center; padding:16px;">Running synchronized 4-UAV planners...</td></tr>';
        document.getElementById("compare-modal").style.display = "flex";
    }

    const res = await fetch("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
    });
    const data = await res.json();
    state.comparisonResults = data.comparisons || [];

    renderCompareOverlays();
    renderCompareCards();

    const primary = state.comparisonResults.find(r => r.planner === "hpa_mappo" && r.uavs && r.uavs.length > 0)
        || state.comparisonResults.find(r => r.planner === "hpa" && r.uavs && r.uavs.length > 0)
        || state.comparisonResults.find(r => r.uavs && r.uavs.length > 0)
        || state.comparisonResults[0];
    if (primary) {
        state.mission = { status: primary.status, error: primary.error, world: primary.world, fleet: primary.fleet, uavs: primary.uavs, steps_timeline: primary.steps_timeline || [] };
        state.currentStep = 0;
        renderMissionPaths();
        updatePlaybackFrame();
    }

    if (tbody) populateBenchmarkTable(tbody, state.comparisonResults);
}

function populateBenchmarkTable(tbody, rows) {
    tbody.innerHTML = "";
    for (const item of rows) {
        const fl = item.fleet || {};
        const sm = statusMeta(item.status);
        const tr = document.createElement("tr");
        const timStr = fl.cached_query_time_ms === null || fl.cached_query_time_ms === undefined
            ? "N/A"
            : `${fmtNum(fl.cold_start_prep_ms, "", 1)} / ${fmtNum(fl.cached_query_time_ms, "", 1)} (${fl.cache_source || "n/a"})`;
        tr.innerHTML = `
            <td><strong>${item.label}</strong></td>
            <td><span class="status-tag ${sm.cls}"><span class="tag-bullet"></span>${sm.text}</span></td>
            <td class="mono">${fmtNum(fl.arrival_rate_pct, "%", 1)}</td>
            <td class="mono">${fl.actual_collisions === null || fl.actual_collisions === undefined ? "N/A" : fl.actual_collisions}</td>
            <td class="mono">${fl.safety_margin_violations === null || fl.safety_margin_violations === undefined ? "N/A" : fl.safety_margin_violations}</td>
            <td class="mono">${fl.safety_interventions === null || fl.safety_interventions === undefined ? "N/A" : fl.safety_interventions}</td>
            <td class="mono">${fmtNum(fl.min_obstacle_clearance_m, "m", 2)}</td>
            <td class="mono">${fmtNum(fl.total_planned_length_m, "", 1)} / ${fmtNum(fl.total_executed_length_m, "", 1)}</td>
            <td class="mono">${fl.total_energy_j === null || fl.total_energy_j === undefined ? "N/A" : (fl.total_energy_j / 1000.0).toFixed(2)}</td>
            <td class="mono">${timStr}</td>
        `;
        tbody.appendChild(tr);
    }
}

// ---------------------------------------------------------------------------
// PLAYBACK & CAMERA PRESETS
// ---------------------------------------------------------------------------
function startPlayback() {
    stopPlayback();
    if (!state.mission || !state.mission.steps_timeline || state.mission.steps_timeline.length <= 1) return;
    state.playing = true;
    document.getElementById("btn-play-pause").innerHTML = '<i class="fa-solid fa-pause"></i>';
    const delay = parseInt(document.getElementById("speedSelect").value, 10) || 180;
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
    document.getElementById("btn-play-pause").innerHTML = '<i class="fa-solid fa-play"></i>';
}

function setupCameraButtons() {
    const btnTop = document.getElementById("btn-camera-top");
    const btnSide = document.getElementById("btn-camera-side");
    const btn3D = document.getElementById("btn-camera-reset");
    const setActive = b => [btnTop, btnSide, btn3D].forEach(x => x.classList.toggle("active", x === b));

    const center = () => {
        const b = (state.world && state.world.bounds) || [0, 200, 0, 200, 0, 100];
        return [0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.35 * (b[4] + b[5]), b[1] - b[0]];
    };

    btnTop.addEventListener("click", () => {
        setActive(btnTop);
        const [cx, cy, , span] = center();
        camera.position.set(cx, span * 1.55, cy);
        controls.target.set(cx, 0, cy);
    });
    btnSide.addEventListener("click", () => {
        setActive(btnSide);
        const [cx, cy, cz, span] = center();
        camera.position.set(cx, cz, cy + span * 1.45);
        controls.target.set(cx, cz, cy);
    });
    btn3D.addEventListener("click", () => {
        setActive(btn3D);
        const [cx, cy, cz, span] = center();
        camera.position.set(cx - span * 0.95, span * 0.95, cy - span * 0.95);
        controls.target.set(cx, cz, cy);
    });
}

// ---------------------------------------------------------------------------
// EVENT BINDINGS
// ---------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", async () => {
    initThreeScene();
    setupCameraButtons();
    await fetchPresetsAndWorld();

    document.getElementById("preset-selector").addEventListener("change", async e => {
        await loadWorld(e.target.value);
        await runPlanAndSimulate();
    });
    document.getElementById("diagSingleToggle").addEventListener("change", async () => {
        await loadWorld(state.preset);
        await runPlanAndSimulate();
    });
    document.getElementById("inResidualWeight").addEventListener("input", e => {
        document.getElementById("resWLabel").textContent = Number(e.target.value).toFixed(2);
    });
    document.getElementById("planner-selector").addEventListener("change", runPlanAndSimulate);

    ["lyrExecPath", "lyrRegions", "lyrPortals", "chkSpline", "lyrSensing", "lyrVectors", "chk-show-path", "chk-show-explored"].forEach(id => {
        document.getElementById(id).addEventListener("change", () => {
            renderMissionPaths();
            if (state.compareMode) renderCompareOverlays();
            updatePlaybackFrame();
        });
    });

    document.getElementById("chk-show-halos").addEventListener("change", e => {
        for (const h of haloMeshes) {
            h.visible = e.target.checked;
            h.material.opacity = e.target.checked ? 0.25 : 0.0;
        }
    });

    document.getElementById("btn-plan-run").addEventListener("click", runPlanAndSimulate);
    document.getElementById("btn-compare-all").addEventListener("click", () => runCompareAll(false));
    document.getElementById("btn-open-compare").addEventListener("click", () => runCompareAll(true));
    document.getElementById("btn-run-all-benchmarks").addEventListener("click", () => runCompareAll(true));
    document.getElementById("btn-close-modal").addEventListener("click", () => { document.getElementById("compare-modal").style.display = "none"; });
    document.getElementById("btnCloseCompareFooter").addEventListener("click", () => { document.getElementById("compare-modal").style.display = "none"; });
    document.getElementById("btn-export-json").addEventListener("click", () => {
        if (!state.comparisonResults || state.comparisonResults.length === 0) return;
        const blob = new Blob([JSON.stringify(state.comparisonResults, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `aeroplan_4uav_benchmark_${new Date().toISOString().slice(0, 10)}.json`;
        a.click();
    });

    document.getElementById("btn-play-pause").addEventListener("click", () => state.playing ? stopPlayback() : startPlayback());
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
    document.getElementById("btn-reset-sim").addEventListener("click", () => {
        stopPlayback();
        state.currentStep = 0;
        updatePlaybackFrame();
    });
    document.getElementById("timeline-slider").addEventListener("input", e => {
        stopPlayback();
        state.currentStep = parseInt(e.target.value, 10) || 0;
        updatePlaybackFrame();
    });
    document.getElementById("speedSelect").addEventListener("change", () => {
        if (state.playing) startPlayback();
    });

    document.getElementById("btn-update-endpoints").addEventListener("click", () => {
        saveCurrentEndpointInputs();
        renderWorldEntities();
        runPlanAndSimulate();
    });

    document.getElementById("btn-random-endpoints").addEventListener("click", async () => {
        const res = await fetch("/api/random_endpoints", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(buildPlanPayload()),
        });
        const data = await res.json();
        if (data.starts && data.starts.length > 0) {
            state.world.starts = data.starts;
            state.world.goals = data.goals;
            syncEndpointInputs();
            renderWorldEntities();
            await runPlanAndSimulate();
        } else if (data.error) {
            const errBox = document.getElementById("errorAlertBox");
            errBox.textContent = data.error;
            errBox.classList.add("visible");
        }
    });

    document.getElementById("btn-reset-world").addEventListener("click", async () => {
        await loadWorld(state.preset);
        await runPlanAndSimulate();
    });

    document.getElementById("btn-add-cylinder").addEventListener("click", () => {
        if (!state.world) return;
        const [x0, x1, y0, y1] = state.world.bounds;
        const cx = Math.round(x0 + 0.25 * (x1 - x0) + Math.random() * 0.5 * (x1 - x0));
        const cy = Math.round(y0 + 0.25 * (y1 - y0) + Math.random() * 0.5 * (y1 - y0));
        state.world.obstacles.push({ type: "cylinder", cx, cy, radius: 10, height: 65, enabled: true });
        updateObstacleListUI();
        renderWorldEntities();
    });

    document.getElementById("btn-add-sphere").addEventListener("click", () => {
        if (!state.world) return;
        const [x0, x1, y0, y1, z0, z1] = state.world.bounds;
        const cx = Math.round(x0 + 0.25 * (x1 - x0) + Math.random() * 0.5 * (x1 - x0));
        const cy = Math.round(y0 + 0.25 * (y1 - y0) + Math.random() * 0.5 * (y1 - y0));
        const cz = Math.round(z0 + 0.35 * (z1 - z0) + Math.random() * 0.35 * (z1 - z0));
        state.world.obstacles.push({ type: "sphere", cx, cy, cz, radius: 11, enabled: true });
        updateObstacleListUI();
        renderWorldEntities();
    });

    await runPlanAndSimulate();
});
