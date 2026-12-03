/**
 * AEROPLAN 3D — Multi-UAV Navigation & Policy Inspector Frontend
 * Fixes applied:
 * - Recursive WebGL geometry/material/texture disposal (zero GPU leak across playback)
 * - Demand-driven rendering (zero idle 60fps spin) + ResizeObserver layout safety
 * - Non-blocking busy/spinner state + AbortController request cancellation + try/catch
 * - Progressive batched Compare All (instant results without 5s freeze)
 * - Immediate stale-trajectory clearing whenever obstacles/endpoints/bounds change
 * - Honest physical vs margin collisions, N/A metrics, and SMOKE checkpoint disclosure
 */

const UAV_COLORS = [
    "#0284c7", "#8b5cf6", "#f59e0b", "#10b981",
    "#ef4444", "#06b6d4", "#ec4899", "#84cc16",
    "#f97316", "#6366f1", "#14b8a6", "#a855f7",
];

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

const COMPARE_BATCHES = [
    ["hpa", "astar", "astar_orca", "sapf"],
    ["hpa_mappo", "astar_mappo", "mappo_pure", "ippo", "maddpg", "cppo"],
    ["rrt_star"],
];

const state = {
    preset: "benchmark",
    scenarioMode: "crossing",
    numUavs: 4,
    seed: 42,
    diagnosticSingle: false,
    cameraMode: "3d",
    activePlanner: "hpa",
    compareMode: false,
    world: null,
    mission: null,
    comparisonResults: [],
    selectedUav: 0,
    endpointUav: 0,
    currentStep: 0,
    playbackPos: 0.0,
    _syncedStepGuard: 0,
    playing: false,
    playRafId: null,
    playLastTs: null,
    lastAnimDt: 0.0,
    timerId: null,
    busy: false,
    worldAbort: null,
    planAbort: null,
    worldRequestSeq: 0,
    planRequestSeq: 0,
    checkpoints: [],
    modelStatus: {},
    presets: {},
    visibleOverlayPlanners: Object.fromEntries(ALGO_META.map(a => [a.id, true])),
    compareCheckpointPaths: {},
    uavTabBuiltForKey: "",
    compareCardsBuilt: false,
};

// Three.js Scene Objects
let scene, camera, renderer, controls;
let cageGroup, obstacleGroup, markerGroup, pathGroup, compareGroup, exploredGroup, dynamicGroup;
let haloMeshes = [];
let uavMeshes = [];
let execTrailObjects = {};
let conflictZoneMeshes = [];
let _renderScheduled = false;
let _dampingFrames = 0;

const BASE_PLAYBACK_STEPS_PER_SEC = 5.0;

// ---------------------------------------------------------------------------
// RESOURCE DISPOSAL & DEMAND-DRIVEN WEBGL RENDERING
// ---------------------------------------------------------------------------
function disposeObject3D(root) {
    if (!root) return;
    root.traverse(obj => {
        if (obj.geometry && typeof obj.geometry.dispose === "function") {
            obj.geometry.dispose();
        }
        if (obj.material) {
            const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
            for (const mat of mats) {
                if (!mat) continue;
                if (mat.map && typeof mat.map.dispose === "function") {
                    mat.map.dispose();
                }
                if (typeof mat.dispose === "function") {
                    mat.dispose();
                }
            }
        }
    });
}

function clearGroup(group) {
    if (!group) return;
    while (group.children.length > 0) {
        const obj = group.children.pop();
        disposeObject3D(obj);
    }
}

function renderNow() {
    if (!renderer || !scene || !camera) return;
    _renderScheduled = false;
    const moved = controls ? controls.update() : false;
    renderer.render(scene, camera);
    if (moved || _dampingFrames > 0) {
        if (_dampingFrames > 0) _dampingFrames -= 1;
        requestRender(0);
    }
}

function requestRender(dampingTailFrames = 0) {
    if (dampingTailFrames > _dampingFrames) _dampingFrames = dampingTailFrames;
    if (_renderScheduled || !renderer || !scene || !camera) return;
    _renderScheduled = true;
    requestAnimationFrame(_renderTick);
}

function _renderTick() {
    renderNow();
}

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

function syncPanelInsets() {
    const topNav = document.querySelector(".top-nav");
    const botBar = document.querySelector(".bottom-control-bar");
    const layout = document.querySelector(".main-layout");
    if (!layout || !topNav || !botBar) return;
    layout.style.top = `${topNav.offsetHeight + 18}px`;
    layout.style.bottom = `${botBar.offsetHeight + 18}px`;
}

function initThreeScene() {
    const container = document.getElementById("canvas-container");
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0xffffff);

    camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 1, 3000);
    camera.position.set(-90, 195, -90);

    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    container.appendChild(renderer.domElement);

    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(100, 35, 100);
    controls.addEventListener("change", () => requestRender(12));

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
        syncPanelInsets();
        requestRender(0);
    });

    if (typeof ResizeObserver !== "undefined") {
        const ro = new ResizeObserver(syncPanelInsets);
        const topNav = document.querySelector(".top-nav");
        const botBar = document.querySelector(".bottom-control-bar");
        if (topNav) ro.observe(topNav);
        if (botBar) ro.observe(botBar);
    }
    syncPanelInsets();
    requestRender(2);
}

// ---------------------------------------------------------------------------
// BUSY STATE, ERROR / WARNING DISPLAY & STALE-PATH INVALIDATION
// ---------------------------------------------------------------------------
function setBusy(busy, label = null) {
    state.busy = Boolean(busy);
    const btnPlan = document.getElementById("btn-plan-run");
    const btnCmp = document.getElementById("btn-compare-all");
    const btnBench = document.getElementById("btn-open-compare");
    const btnReRun = document.getElementById("btn-run-all-benchmarks");
    const btnRand = document.getElementById("btn-random-endpoints");
    const btnApply = document.getElementById("btn-update-endpoints");

    [btnPlan, btnCmp, btnBench, btnReRun, btnRand, btnApply].forEach(el => {
        if (el) el.disabled = state.busy;
    });
    if (btnPlan) {
        btnPlan.innerHTML = state.busy
            ? `<i class="fa-solid fa-spinner fa-spin"></i> ${label || "Running..."}`
            : `<i class="fa-solid fa-play"></i> Plan &amp; Fly`;
    }
    if (state.busy && label) {
        const badge = document.getElementById("badge-mission-status");
        if (badge) badge.textContent = `Status: ${label}`;
    }
}

function showMessages(errorMsg, warningMsg = null) {
    const errBox = document.getElementById("errorAlertBox");
    const warnBox = document.getElementById("warningAlertBox");
    if (errBox) {
        errBox.textContent = errorMsg || "";
        errBox.classList.toggle("visible", Boolean(errorMsg));
    }
    if (warnBox) {
        warnBox.textContent = warningMsg || "";
        warnBox.classList.toggle("visible", Boolean(warningMsg));
    }
}

function syncSensingLabels(overrideRadius = null) {
    const rawVal = overrideRadius !== null && overrideRadius !== undefined
        ? Number(overrideRadius)
        : ((state.mission && state.mission.world && state.mission.world.sensing_radius !== undefined)
            ? Number(state.mission.world.sensing_radius)
            : (parseFloat(document.getElementById("inSensingRadius")?.value) || 25.0));
    const sensR = Number.isFinite(rawVal) && rawVal > 0 ? Math.round(rawVal) : 25;
    const lyrLbl = document.getElementById("lyrSensingLabel");
    if (lyrLbl) lyrLbl.textContent = `${sensR}m Sensing`;
    const sensedLbl = document.getElementById("uSensedLabel");
    if (sensedLbl) sensedLbl.textContent = `Sensed Obs / Peers (${sensR}m)`;
    return rawVal;
}

function clearInspectorFields(plannerId = null) {
    const pId = plannerId || state.activePlanner;
    const pMeta = ALGO_META.find(a => a.id === pId);
    const pLabel = pMeta ? pMeta.label : (pId || "—");

    document.getElementById("step-counter").textContent = "Step 0 / 0 \u00b7 0.0s";
    const slider = document.getElementById("timeline-slider");
    slider.max = 0;
    slider.value = 0;
    document.getElementById("inspStepNum").textContent = "0";
    const tabRow = document.getElementById("uavTabRow");
    if (tabRow) tabRow.innerHTML = "";
    const diffBadge = document.getElementById("scenarioDiffBadge");
    if (diffBadge) diffBadge.textContent = "—";
    const liveStrip = document.getElementById("fleetLiveStrip");
    if (liveStrip) {
        liveStrip.className = "live-coop-strip neutral";
        liveStrip.textContent = "d_min(t): — \u00b7 Ready";
    }

    const bPlanner = document.getElementById("badge-planner-name");
    if (bPlanner) bPlanner.textContent = `Planner: ${pLabel}`;
    const iPlanner = document.getElementById("info-planner-name");
    if (iPlanner) iPlanner.textContent = pLabel;
    document.getElementById("info-step-count").textContent = "0 / 0 (0.0s)";
    document.getElementById("info-safety-status").textContent = "Not Active";

    [
        "mArrivals", "mSimTime", "mTimings", "mLocalLat", "mMinObsClear", "mCollisions",
        "mLengths", "mEnergy", "mCkptStatus",
        "telem-pos", "telem-speed", "telem-goal-dist", "telem-clearance",
        "uSensed", "uRegion", "uDevReplan", "uExpansions",
        "obs-target-rel", "obs-vel-rel", "obs-obs-rel",
        "act-delta-v", "act-speed-cmd", "uVecRef", "uVecCorr", "uVecExec",
        "uStatusFb", "astar-g", "astar-h", "astar-f",
        "val-apf-nom", "val-neural-out", "val-effective-cmd",
    ].forEach(id => {
        const el = document.getElementById(id);
        if (el) {
            el.textContent = "—";
            el.title = "";
        }
    });
}

function clearMissionState(
    statusWord = "PLANNING",
    statusCls = "tag-warning",
    bannerWarning = null,
    keepCompareState = false,
    plannerId = null
) {
    stopPlayback();
    state.mission = null;
    state.currentStep = 0;
    state.playbackPos = 0.0;
    state._syncedStepGuard = 0;
    state.lastAnimDt = 0.0;
    state.uavTabBuiltForKey = "";

    if (!keepCompareState) {
        state.comparisonResults = [];
        state.compareMode = false;
        const cmpView = document.getElementById("inspector-compare-view");
        if (cmpView) cmpView.style.display = "none";
        const btnCmp = document.getElementById("btn-compare-all");
        if (btnCmp) btnCmp.classList.remove("active");
        clearGroup(compareGroup);
    }

    clearGroup(pathGroup);
    clearGroup(exploredGroup);
    clearGroup(dynamicGroup);
    uavMeshes = [];
    state._uavMeshesMissionRef = null;
    execTrailObjects = {};
    conflictZoneMeshes = [];

    clearInspectorFields(plannerId || state.activePlanner);

    const tag = document.getElementById("missionStatusTag");
    tag.className = `status-tag ${statusCls}`;
    tag.innerHTML = `<span class="tag-bullet"></span>${statusWord}`;
    document.getElementById("badge-mission-status").textContent = `Status: ${statusWord}`;
    showMessages(null, bannerWarning);
    syncSensingLabels();
    requestRender(0);
}

function invalidateMission(reason = "World modified — click Plan & Fly to recompute honest routes.") {
    clearMissionState("MODIFIED", "tag-warning", reason, false, state.activePlanner);
    document.getElementById("badge-mission-status").textContent = "Status: World Modified";
}

function abortWorldRequest() {
    if (state.worldAbort) {
        state.worldAbort.abort();
        state.worldAbort = null;
    }
}

function abortPlanningRequest() {
    if (state.planAbort) {
        state.planAbort.abort();
        state.planAbort = null;
    }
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
    boxGeom.dispose();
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
    const frameMat = new THREE.MeshPhongMaterial({ color: 0x1e293b, shininess: 40 });
    const bodyMat = new THREE.MeshPhongMaterial({ color: col, emissive: col, emissiveIntensity: 0.14, shininess: 60 });

    // Central fuselage (+Z is local forward heading)
    const body = new THREE.Mesh(new THREE.BoxGeometry(1.45, 0.72, 2.4), bodyMat);
    grp.add(body);

    // Distinct directional nose cone & white beacon pointing strictly +Z
    const nose = new THREE.Mesh(
        new THREE.ConeGeometry(0.58, 1.35, 10),
        new THREE.MeshPhongMaterial({ color: col, emissive: col, emissiveIntensity: 0.28 })
    );
    nose.rotation.x = Math.PI / 2;
    nose.position.set(0, 0.05, 1.82);
    grp.add(nose);

    const headBeacon = new THREE.Mesh(
        new THREE.SphereGeometry(0.24, 8, 8),
        new THREE.MeshBasicMaterial({ color: 0xffffff })
    );
    headBeacon.position.set(0, 0.25, 1.3);
    grp.add(headBeacon);

    // Diagonal X-frame arms
    const armGeom = new THREE.BoxGeometry(4.2, 0.2, 0.26);
    const armA = new THREE.Mesh(armGeom, frameMat);
    armA.rotation.y = Math.PI / 4;
    grp.add(armA);
    const armB = new THREE.Mesh(armGeom, frameMat);
    armB.rotation.y = -Math.PI / 4;
    grp.add(armB);

    // 4 animated rotor assemblies + motor hubs
    const rotorRingGeom = new THREE.RingGeometry(0.58, 0.94, 18);
    const rotorRingMat = new THREE.MeshBasicMaterial({
        color: col,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.28,
    });
    const bladeGeomA = new THREE.BoxGeometry(1.72, 0.07, 0.2);
    const bladeGeomB = new THREE.BoxGeometry(0.2, 0.07, 1.72);
    const bladeMat = new THREE.MeshBasicMaterial({ color: 0x0f172a });
    const hubGeom = new THREE.CylinderGeometry(0.26, 0.26, 0.36, 10);

    const offsets = [[1.48, 0.28, 1.48], [-1.48, 0.28, 1.48], [1.48, 0.28, -1.48], [-1.48, 0.28, -1.48]];
    const rotors = [];
    for (let idx = 0; idx < offsets.length; idx++) {
        const [ox, oy, oz] = offsets[idx];
        const hub = new THREE.Mesh(hubGeom, frameMat);
        hub.position.set(ox, oy, oz);
        grp.add(hub);

        const disc = new THREE.Mesh(rotorRingGeom, rotorRingMat);
        disc.rotation.x = -Math.PI / 2;
        disc.position.set(ox, oy + 0.16, oz);
        grp.add(disc);

        const spinGrp = new THREE.Group();
        spinGrp.position.set(ox, oy + 0.18, oz);
        spinGrp.add(new THREE.Mesh(bladeGeomA, bladeMat));
        spinGrp.add(new THREE.Mesh(bladeGeomB, bladeMat));
        spinGrp.rotation.y = idx * 0.65;
        grp.add(spinGrp);
        rotors.push({ grp: spinGrp, dir: (idx === 0 || idx === 3) ? 1 : -1 });
    }

    grp.rotation.order = "YXZ";
    grp.userData = {
        rotors,
        yaw: 0.0,
        pitch: 0.0,
        roll: 0.0,
        hasHeading: false,
        colorHex,
    };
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
            const geom = new THREE.SphereGeometry(obs.radius, 24, 18);
            const mat = new THREE.MeshStandardMaterial({ color: 0xf43f5e, roughness: 0.45, metalness: 0.15, transparent: true, opacity: 0.52 });
            const mesh = new THREE.Mesh(geom, mat);
            mesh.position.copy(simToThree([obs.cx, obs.cy, obs.cz]));
            obstacleGroup.add(mesh);

            const hMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b, wireframe: true, transparent: true, opacity: showHalos ? 0.26 : 0.0 });
            const halo = new THREE.Mesh(new THREE.SphereGeometry(obs.radius + margin, 16, 12), hMat);
            halo.visible = showHalos;
            halo.position.copy(mesh.position);
            obstacleGroup.add(halo);
            haloMeshes.push(halo);
        } else {
            const zMin = obs.z_min ?? 0.0;
            const zMax = obs.z_max ?? obs.height;
            const h = Math.max(0.5, zMax - zMin);
            const geom = new THREE.CylinderGeometry(obs.radius, obs.radius, h, 24);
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
            const halo = new THREE.Mesh(new THREE.CylinderGeometry(obs.radius + margin, obs.radius + margin, h, 18), hMat);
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
    requestRender(0);
}

// ---------------------------------------------------------------------------
// TRAJECTORIES, HPA* LAYERS & MULTI-ALGORITHM COMPARE OVERLAY
// ---------------------------------------------------------------------------
function renderMissionPaths() {
    clearGroup(pathGroup);
    clearGroup(exploredGroup);
    execTrailObjects = {};
    conflictZoneMeshes = [];

    if (!state.mission || !state.mission.uavs) {
        clearGroup(dynamicGroup);
        uavMeshes = [];
        uavLabelSprites = [];
        state._uavMeshesMissionRef = null;
        requestRender(0);
        return;
    }

    const needRebuildDrones = (state._uavMeshesMissionRef !== state.mission) || (uavMeshes.length !== state.mission.uavs.length);
    if (needRebuildDrones) {
        clearGroup(dynamicGroup);
        uavMeshes = [];
        uavLabelSprites = [];
        for (const uav of state.mission.uavs) {
            const colStr = uav.color || UAV_COLORS[uav.id % UAV_COLORS.length];
            const mesh = buildDroneMesh(colStr);
            mesh.position.copy(simToThree(uav.start));
            if (uav.trajectory && uav.trajectory.length >= 2) {
                const p0 = simToThree(uav.trajectory[0]);
                const p1 = simToThree(uav.trajectory[1]);
                const dx = p1.x - p0.x;
                const dz = p1.z - p0.z;
                if (Math.hypot(dx, dz) > 1e-3) {
                    const y0 = Math.atan2(dx, dz);
                    mesh.userData.yaw = y0;
                    mesh.userData.hasHeading = true;
                    mesh.rotation.set(0, y0, 0, "YXZ");
                }
            }
            dynamicGroup.add(mesh);
            uavMeshes.push(mesh);
        }
        state._uavMeshesMissionRef = state.mission;
    }

    const showExec = document.getElementById("lyrExecPath").checked;
    const showRef = document.getElementById("chk-show-path").checked;
    const showRegions = document.getElementById("lyrRegions").checked;
    const showPortals = document.getElementById("lyrPortals").checked;
    const showExplored = document.getElementById("chk-show-explored").checked;
    const showConflicts = document.getElementById("lyrConflicts") ? document.getElementById("lyrConflicts").checked : false;
    const useSpline = document.getElementById("chkSpline").checked;

    if (showConflicts && state.mission.world && Array.isArray(state.mission.world.predicted_conflicts)) {
        for (const cz of state.mission.world.predicted_conflicts) {
            const cPos = simToThree(cz.pos);
            const mat = new THREE.MeshBasicMaterial({ color: 0xf59e0b, wireframe: true, transparent: true, opacity: 0.28 });
            const sph = new THREE.Mesh(
                new THREE.SphereGeometry(cz.radius || 5.0, 14, 10),
                mat
            );
            sph.position.copy(cPos);
            pathGroup.add(sph);
            conflictZoneMeshes.push({ mesh: sph, mat, step: Number.isFinite(Number(cz.step)) ? Number(cz.step) : null });
        }
    }

    for (const uav of state.mission.uavs) {
        const colStr = uav.color || UAV_COLORS[uav.id % UAV_COLORS.length];
        const col = new THREE.Color(colStr);

        if (showExec && uav.trajectory && uav.trajectory.length >= 2) {
            const rawPts = uav.trajectory.map(simToThree);
            const subSteps = (useSpline && rawPts.length >= 3) ? 4 : 1;
            const pts = subSteps > 1
                ? new THREE.CatmullRomCurve3(rawPts).getPoints((rawPts.length - 1) * subSteps)
                : rawPts;
            const baseCoords = new Float32Array(pts.length * 3);
            for (let i = 0; i < pts.length; i++) {
                baseCoords[i * 3] = pts[i].x;
                baseCoords[i * 3 + 1] = pts[i].y;
                baseCoords[i * 3 + 2] = pts[i].z;
            }
            const drawCoords = new Float32Array(baseCoords);
            const geom = new THREE.BufferGeometry();
            const posAttr = new THREE.BufferAttribute(drawCoords, 3);
            posAttr.setUsage(THREE.DynamicDrawUsage);
            geom.setAttribute("position", posAttr);
            const fullPrev = document.getElementById("chkFullPreview") ? document.getElementById("chkFullPreview").checked : false;
            geom.setDrawRange(0, fullPrev ? pts.length : 0);

            const line = new THREE.Line(
                geom,
                new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.94 })
            );
            line.frustumCulled = false;
            pathGroup.add(line);
            execTrailObjects[uav.id] = {
                uavId: uav.id,
                line,
                geom,
                posAttr,
                baseCoords,
                numPts: pts.length,
                subStepsPerSimStep: subSteps,
                useSpline: subSteps > 1,
                lastEditedIdx: -1,
            };
        }

        if (showRef && uav.global_path && uav.global_path.length >= 2) {
            const pts = uav.global_path.map(simToThree);
            const mat = new THREE.LineDashedMaterial({ color: col, dashSize: 2.8, gapSize: 2.2, transparent: true, opacity: 0.45 });
            const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat);
            line.computeLineDistances();
            pathGroup.add(line);
        }

        if (showRegions && uav.id === state.selectedUav && uav.region_boxes) {
            for (const box of uav.region_boxes) {
                const [bx0, bx1, by0, by1, bz0, bz1] = box;
                const boxG = new THREE.BoxGeometry(bx1 - bx0, bz1 - bz0, by1 - by0);
                const wire = new THREE.LineSegments(
                    new THREE.EdgesGeometry(boxG),
                    new THREE.LineBasicMaterial({ color: 0x0ea5e9, transparent: true, opacity: 0.35 })
                );
                boxG.dispose();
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
    }
    requestRender(0);
}

function renderCompareOverlays() {
    clearGroup(compareGroup);
    const overlayChk = document.getElementById("chkCompareOverlay3D");
    const allowOverlay = overlayChk ? overlayChk.checked : false;
    if (!allowOverlay || !state.compareMode || !state.comparisonResults || state.comparisonResults.length === 0) {
        requestRender(0);
        return;
    }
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
    requestRender(0);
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
    if (s === "PARTIAL_ARRIVAL" || s === "TIMEOUT" || s === "STALLED" || s === "MODIFIED") return { cls: "tag-warning", text: s };
    if (s === "READY") return { cls: "tag-neutral", text: s };
    return { cls: "tag-danger", text: s };
}

function renderUavTabs() {
    const uavs = (state.mission && state.mission.uavs) || [];
    const key = uavs.map(u => `${u.id}:${u.color}:${u.arrived ? 1 : 0}:${u.collided ? 1 : 0}`).join("|");
    const tabRow = document.getElementById("uavTabRow");
    if (!tabRow) return;

    if (key !== state.uavTabBuiltForKey) {
        state.uavTabBuiltForKey = key;
        tabRow.innerHTML = "";
        for (const u of uavs) {
            const stText = u.collided ? "COL" : (u.arrived ? "OK" : (u.safety_interventions > 0 ? `${u.safety_interventions}x` : "FLT"));
            const btn = document.createElement("button");
            btn.className = "uav-tab-btn" + (u.id === state.selectedUav ? " active" : "");
            btn.dataset.uavId = String(u.id);
            btn.innerHTML = `<span class="uav-dot" style="background:${u.color}"></span>U${u.id}<span class="uav-tab-status">${stText}</span>`;
            btn.onclick = () => {
                state.selectedUav = u.id;
                renderMissionPaths();
                updatePlaybackFrame(state.playbackPos);
            };
            tabRow.appendChild(btn);
        }
    } else {
        for (const btn of tabRow.querySelectorAll(".uav-tab-btn")) {
            btn.classList.toggle("active", Number(btn.dataset.uavId) === state.selectedUav);
        }
    }
}

let uavLabelSprites = [];
let _caliperResources = null;

function lerpScalar(a, b, t) {
    return a + (b - a) * t;
}

function lerpVec3(a, b, t) {
    return [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ];
}

function _getCaliperSprite(text, colorHex) {
    if (!_caliperResources) {
        const canvas = document.createElement("canvas");
        canvas.width = 220;
        canvas.height = 64;
        const ctx = canvas.getContext("2d");
        const tex = new THREE.CanvasTexture(canvas);
        const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
        const sprite = new THREE.Sprite(mat);
        sprite.scale.set(11.0, 3.2, 1.0);
        _caliperResources = { canvas, ctx, tex, mat, sprite, lastKey: "" };
    }
    const key = `${text}|${colorHex}`;
    if (_caliperResources.lastKey !== key) {
        const { canvas, ctx, tex } = _caliperResources;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "rgba(255, 255, 255, 0.90)";
        ctx.strokeStyle = colorHex;
        ctx.lineWidth = 3;
        ctx.beginPath();
        if (typeof ctx.roundRect === "function") {
            ctx.roundRect(8, 8, canvas.width - 16, canvas.height - 16, 12);
        } else {
            ctx.rect(8, 8, canvas.width - 16, canvas.height - 16);
        }
        ctx.fill();
        ctx.stroke();
        ctx.font = "700 22px JetBrains Mono, monospace";
        ctx.fillStyle = colorHex;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(text, canvas.width / 2, canvas.height / 2);
        tex.needsUpdate = true;
        _caliperResources.lastKey = key;
    }
    return _caliperResources.sprite;
}

function _restoreTrailVertex(trail) {
    if (!trail || trail.lastEditedIdx === -1) return;
    const base = trail.lastEditedIdx * 3;
    trail.posAttr.array[base] = trail.baseCoords[base];
    trail.posAttr.array[base + 1] = trail.baseCoords[base + 1];
    trail.posAttr.array[base + 2] = trail.baseCoords[base + 2];
    trail.lastEditedIdx = -1;
    trail.posAttr.needsUpdate = true;
}

function updateExecTrailProgress(posFloat, fullPreview, interpThreeByUav) {
    for (const trail of Object.values(execTrailObjects)) {
        if (!trail || !trail.geom || !trail.posAttr) continue;
        if (fullPreview) {
            _restoreTrailVertex(trail);
            trail.geom.setDrawRange(0, trail.numPts);
            continue;
        }
        const sFloat = Math.max(0, Math.min(posFloat * trail.subStepsPerSimStep, trail.numPts - 1));
        if (sFloat <= 1e-4) {
            _restoreTrailVertex(trail);
            trail.geom.setDrawRange(0, 0);
            continue;
        }
        const s0 = Math.floor(sFloat);
        const s1 = Math.min(s0 + 1, trail.numPts - 1);
        const sAlpha = sFloat - s0;
        if (trail.lastEditedIdx !== s1) {
            _restoreTrailVertex(trail);
        }
        if (sAlpha > 1e-4 && s1 > s0) {
            const tipThree = (!trail.useSpline && interpThreeByUav[trail.uavId])
                ? interpThreeByUav[trail.uavId]
                : new THREE.Vector3(
                    trail.baseCoords[s0 * 3] + sAlpha * (trail.baseCoords[s1 * 3] - trail.baseCoords[s0 * 3]),
                    trail.baseCoords[s0 * 3 + 1] + sAlpha * (trail.baseCoords[s1 * 3 + 1] - trail.baseCoords[s0 * 3 + 1]),
                    trail.baseCoords[s0 * 3 + 2] + sAlpha * (trail.baseCoords[s1 * 3 + 2] - trail.baseCoords[s0 * 3 + 2])
                );
            trail.posAttr.array[s1 * 3] = tipThree.x;
            trail.posAttr.array[s1 * 3 + 1] = tipThree.y;
            trail.posAttr.array[s1 * 3 + 2] = tipThree.z;
            trail.lastEditedIdx = s1;
            trail.posAttr.needsUpdate = true;
            trail.geom.setDrawRange(0, s1 + 1);
        } else {
            _restoreTrailVertex(trail);
            trail.geom.setDrawRange(0, s0 + 1);
        }
    }
}

function updateConflictZoneHighlights(posFloat) {
    for (const cz of conflictZoneMeshes) {
        if (!cz || !cz.mat || !cz.mesh) continue;
        if (cz.step === null) {
            cz.mat.opacity = 0.28;
            cz.mesh.scale.set(1, 1, 1);
            continue;
        }
        const distStep = Math.abs(posFloat - cz.step);
        const proximity = Math.max(0.0, 1.0 - distStep / 8.0);
        cz.mat.opacity = 0.20 + 0.42 * proximity;
        const sc = 1.0 + 0.14 * proximity;
        cz.mesh.scale.set(sc, sc, sc);
    }
}

function updateDroneKinematics(mesh, st0, st1, activeSt, dtSec, animDt, isPlaying, uavMeta) {
    if (!mesh || !mesh.userData) return;
    const ud = mesh.userData;
    const p0Three = simToThree(st0.pos);
    const p1Three = simToThree(st1.pos);
    const dxSeg = p1Three.x - p0Three.x;
    const dySeg = p1Three.y - p0Three.y;
    const dzSeg = p1Three.z - p0Three.z;
    const segHoriz = Math.hypot(dxSeg, dzSeg);

    let vxThree = dxSeg / dtSec;
    let vyThree = dySeg / dtSec;
    let vzThree = dzSeg / dtSec;
    if (segHoriz < 1e-3 && Math.abs(dySeg) < 1e-3) {
        const velFallback = simToThree(activeSt.vel || [0, 0, 0]);
        vxThree = velFallback.x;
        vyThree = velFallback.y;
        vzThree = velFallback.z;
    }
    let dirX = vxThree;
    let dirZ = vzThree;
    let horizSpeed = Math.hypot(dirX, dirZ);

    // At initial standstill before first motion, aim cleanly along reference trajectory direction
    if (horizSpeed < 0.08 && activeSt.reference_vector) {
        const refThree = simToThree(activeSt.reference_vector);
        if (Math.hypot(refThree.x, refThree.z) > 0.05) {
            dirX = refThree.x;
            dirZ = refThree.z;
        }
    } else if (horizSpeed < 0.08 && uavMeta && uavMeta.trajectory && uavMeta.trajectory.length >= 2 && !activeSt.arrived) {
        const a0 = simToThree(uavMeta.trajectory[0]);
        const a1 = simToThree(uavMeta.trajectory[1]);
        if (Math.hypot(a1.x - a0.x, a1.z - a0.z) > 1e-3) {
            dirX = a1.x - a0.x;
            dirZ = a1.z - a0.z;
        }
    }

    const dirHoriz = Math.hypot(dirX, dirZ);
    let dYaw = 0.0;
    if (dirHoriz > 0.05) {
        const targetYaw = Math.atan2(dirX, dirZ);
        if (!ud.hasHeading) {
            ud.yaw = targetYaw;
            ud.hasHeading = true;
        } else {
            dYaw = Math.atan2(Math.sin(targetYaw - ud.yaw), Math.cos(targetYaw - ud.yaw));
            const yawAlpha = (isPlaying && animDt > 0) ? (1.0 - Math.exp(-9.5 * animDt)) : 1.0;
            ud.yaw += dYaw * yawAlpha;
        }
    }

    const activeSpeed = activeSt.arrived ? 0.0 : horizSpeed;
    const climbPitch = activeSpeed > 0.25 ? -Math.atan2(vyThree, Math.max(1.0, horizSpeed)) * 0.35 : 0.0;
    const forwardTilt = Math.min(0.22, activeSpeed * 0.042);
    const targetPitch = activeSt.collided ? 0.0 : (forwardTilt + climbPitch);
    const targetRoll = (activeSpeed > 0.4 && !activeSt.collided)
        ? Math.max(-0.28, Math.min(0.28, -dYaw * 0.45))
        : 0.0;

    const attAlpha = (isPlaying && animDt > 0) ? (1.0 - Math.exp(-10.0 * animDt)) : 1.0;
    ud.pitch += (targetPitch - ud.pitch) * attAlpha;
    ud.roll += (targetRoll - ud.roll) * attAlpha;
    mesh.rotation.set(ud.pitch, ud.yaw, ud.roll, "YXZ");

    if (isPlaying && animDt > 0 && !activeSt.collided && Array.isArray(ud.rotors)) {
        const spinRate = activeSt.arrived ? 14.0 : (18.0 + Math.min(22.0, activeSpeed * 4.5));
        for (const r of ud.rotors) {
            r.grp.rotation.y += r.dir * spinRate * animDt;
        }
    }
}

function updatePlaybackFrame(internalPlaybackPos = null, deferRender = true) {
    if (!state.mission || !state.mission.steps_timeline || state.mission.steps_timeline.length === 0) {
        state.currentStep = 0;
        state.playbackPos = 0.0;
        state._syncedStepGuard = 0;
        document.getElementById("step-counter").textContent = "Step 0 / 0 \u00b7 0.0s";
        const slider = document.getElementById("timeline-slider");
        slider.max = 0;
        slider.value = 0;
        document.getElementById("inspStepNum").textContent = "0";
        clearGroup(dynamicGroup);
        uavMeshes = [];
        uavLabelSprites = [];
        state._uavMeshesMissionRef = null;
        updateInspectorPanel(null);
        requestRender(0);
        return;
    }

    const timeline = state.mission.steps_timeline;
    const maxIdx = timeline.length - 1;

    let posFloat;
    if (internalPlaybackPos !== null && internalPlaybackPos !== undefined) {
        posFloat = Math.max(0.0, Math.min(Number(internalPlaybackPos), maxIdx));
    } else if (state.currentStep !== state._syncedStepGuard) {
        posFloat = Math.max(0.0, Math.min(Number(state.currentStep) || 0, maxIdx));
    } else {
        posFloat = Math.max(0.0, Math.min(Number(state.playbackPos) || 0, maxIdx));
    }
    state.playbackPos = posFloat;

    const k0 = Math.min(maxIdx, Math.floor(posFloat));
    const k1 = Math.min(maxIdx, k0 + 1);
    const alpha = Math.max(0.0, Math.min(1.0, posFloat - k0));
    const nearestIdx = (alpha >= 0.5 && k1 > k0) ? k1 : k0;

    state.currentStep = nearestIdx;
    state._syncedStepGuard = nearestIdx;

    const frame0 = timeline[k0];
    const frame1 = timeline[k1];
    const activeFrame = timeline[nearestIdx];

    const maxStep = timeline[maxIdx].step;
    const dtSec = (state.mission.world && Number(state.mission.world.delta_t) > 0)
        ? Number(state.mission.world.delta_t)
        : 0.5;
    const simTimeNow = (frame0.step + alpha * (frame1.step - frame0.step)) * dtSec;
    document.getElementById("step-counter").textContent =
        `Step ${activeFrame.step}/${maxStep} \u00b7 ${simTimeNow.toFixed(1)}s/${(maxStep * dtSec).toFixed(1)}s`;
    const slider = document.getElementById("timeline-slider");
    slider.max = maxIdx;
    slider.value = posFloat.toFixed(2);
    document.getElementById("inspStepNum").textContent = activeFrame.step;

    if (uavLabelSprites.length !== (state.mission.uavs || []).length && state.mission.uavs) {
        uavLabelSprites = state.mission.uavs.map(u => {
            const lbl = makeTextSprite(`U${u.id}`, {
                fontSize: 22,
                fontColor: u.color || UAV_COLORS[u.id % UAV_COLORS.length],
                fontWeight: "700",
                scale: [6.8, 2.7, 1],
            });
            dynamicGroup.add(lbl);
            return lbl;
        });
    }

    const keepSet = new Set([...uavMeshes, ...uavLabelSprites]);
    for (let i = dynamicGroup.children.length - 1; i >= 0; i--) {
        const ch = dynamicGroup.children[i];
        if (!keepSet.has(ch)) {
            dynamicGroup.remove(ch);
            if (_caliperResources && ch === _caliperResources.sprite) continue;
            disposeObject3D(ch);
        }
    }

    const btnFollow = document.getElementById("btn-camera-follow");
    if (btnFollow) btnFollow.textContent = `Follow U${state.selectedUav}`;

    const showSensing = document.getElementById("lyrSensing").checked;
    const showSafeBubble = document.getElementById("lyrSafeBubble") ? document.getElementById("lyrSafeBubble").checked : true;
    const showVectors = document.getElementById("lyrVectors").checked;
    const showConflicts = document.getElementById("lyrConflicts") ? document.getElementById("lyrConflicts").checked : false;
    const fullPreview = document.getElementById("chkFullPreview") ? document.getElementById("chkFullPreview").checked : false;
    const sensR = syncSensingLabels((state.mission.world && state.mission.world.sensing_radius !== undefined) ? state.mission.world.sensing_radius : null) || 25.0;
    const dSafe = (state.mission.world && state.mission.world.d_safe) || 5.0;

    // Build synchronized interpolated per-UAV states along exact recorded segment [pos[k0], pos[k1]]
    const interpById = {};
    const interpThreeByUav = {};
    const uavsMeta = state.mission.uavs || [];
    const nUavs = activeFrame.uav_states.length;

    for (let idxU = 0; idxU < nUavs; idxU++) {
        const activeSt = activeFrame.uav_states[idxU];
        const st0 = frame0.uav_states.find(u => u.id === activeSt.id) || activeSt;
        const st1 = frame1.uav_states.find(u => u.id === activeSt.id) || activeSt;
        const pos = alpha > 1e-5 ? lerpVec3(st0.pos, st1.pos, alpha) : st0.pos;
        const vel = alpha > 1e-5 ? lerpVec3(st0.vel || [0, 0, 0], st1.vel || [0, 0, 0], alpha) : (st0.vel || [0, 0, 0]);
        const speed = alpha > 1e-5 ? lerpScalar(Number(st0.speed || 0), Number(st1.speed || 0), alpha) : Number(st0.speed || 0);
        const uMeta = uavsMeta.find(u => u.id === activeSt.id);
        let distGoal = Number(activeSt.dist_to_goal || 0);
        if (uMeta && uMeta.goal) {
            distGoal = Math.hypot(pos[0] - uMeta.goal[0], pos[1] - uMeta.goal[1], pos[2] - uMeta.goal[2]);
        }
        const threePos = simToThree(pos);
        interpById[activeSt.id] = { st0, st1, activeSt, pos, vel, speed, distGoal, threePos, uMeta };
        interpThreeByUav[activeSt.id] = threePos;

        const mesh = uavMeshes[activeSt.id];
        if (mesh) {
            mesh.position.copy(threePos);
            updateDroneKinematics(mesh, st0, st1, activeSt, dtSec, state.lastAnimDt, state.playing, uMeta);
        }
        const lbl = uavLabelSprites[activeSt.id];
        if (lbl) {
            lbl.position.set(threePos.x, threePos.y + 3.6, threePos.z);
        }
    }

    // Compute exact continuous live peer separations & closest pair at time t
    let dMinLive = null;
    let closestPair = null;
    const minPeerDistById = {};
    const liveIds = Object.keys(interpById).map(Number);
    if (liveIds.length >= 2) {
        dMinLive = Infinity;
        for (const id of liveIds) minPeerDistById[id] = Infinity;
        for (let a = 0; a < liveIds.length; a++) {
            for (let b = a + 1; b < liveIds.length; b++) {
                const ia = liveIds[a];
                const ib = liveIds[b];
                const pa = interpById[ia].pos;
                const pb = interpById[ib].pos;
                const d = Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
                if (d < minPeerDistById[ia]) minPeerDistById[ia] = d;
                if (d < minPeerDistById[ib]) minPeerDistById[ib] = d;
                if (d < dMinLive) {
                    dMinLive = d;
                    closestPair = [ia, ib];
                }
            }
        }
    }

    // Progressive executed trails & conflict pulse
    updateExecTrailProgress(posFloat, fullPreview, interpThreeByUav);
    updateConflictZoneHighlights(posFloat);

    // Per-UAV visual safety / intervention / sensing / vector overlays
    let yieldingCount = 0;
    let shieldCount = 0;
    let sensingCount = 0;
    let arrivedCountNow = 0;
    let collidedCountNow = 0;
    const drawnPairs = new Set();

    for (const id of liveIds) {
        const rec = interpById[id];
        const st = rec.activeSt;
        const origin = rec.threePos;
        const localMinPeer = minPeerDistById[id] ?? Infinity;
        const hasPeersNearby = (st.visible_peers && st.visible_peers.length > 0) || localMinPeer <= sensR;
        if (hasPeersNearby) sensingCount += 1;
        if (st.safety_intervened) shieldCount += 1;
        if (st.arrived) arrivedCountNow += 1;
        if (st.collided) collidedCountNow += 1;
        if (!st.arrived && !st.collided && hasPeersNearby && rec.speed < 4.1 && st.dist_to_goal > 6.0) {
            yieldingCount += 1;
        }

        if (st.safety_intervened || st.collided) {
            const ring = new THREE.Mesh(
                new THREE.TorusGeometry(4.0, 0.32, 8, 24),
                new THREE.MeshBasicMaterial({ color: st.collided ? 0xdc2626 : 0xf59e0b })
            );
            ring.rotation.x = Math.PI / 2;
            ring.position.copy(origin);
            dynamicGroup.add(ring);
        }

        if (showSafeBubble) {
            // Half-d_safe clearance envelope on every UAV: touching circles == exact d_safe separation
            const clearanceCol = (st.collided || localMinPeer < dSafe - 0.05)
                ? 0xdc2626
                : (localMinPeer < dSafe * 1.45 || st.safety_intervened ? 0xf59e0b : 0x10b981);
            const envRing = new THREE.Mesh(
                new THREE.TorusGeometry(0.5 * dSafe, 0.12, 6, 24),
                new THREE.MeshBasicMaterial({ color: clearanceCol, transparent: true, opacity: id === state.selectedUav ? 0.55 : 0.36 })
            );
            envRing.rotation.x = Math.PI / 2;
            envRing.position.copy(origin);
            dynamicGroup.add(envRing);
        }

        if (showSensing) {
            for (const peerId of (st.visible_peers || [])) {
                const pRec = interpById[peerId];
                if (!pRec) continue;
                const key = id < peerId ? `${id}-${peerId}` : `${peerId}-${id}`;
                if (drawnPairs.has(key) && id !== state.selectedUav && peerId !== state.selectedUav) continue;
                drawnPairs.add(key);
                const isSelPair = (id === state.selectedUav || peerId === state.selectedUav);
                const lg = new THREE.BufferGeometry().setFromPoints([origin, pRec.threePos]);
                dynamicGroup.add(new THREE.Line(
                    lg,
                    new THREE.LineBasicMaterial({ color: 0x06b6d4, transparent: true, opacity: isSelPair ? 0.72 : 0.25 })
                ));
            }
        }

        if (id === state.selectedUav) {
            if (state.cameraMode === "follow" && controls && camera) {
                const offset = camera.position.clone().sub(controls.target);
                controls.target.copy(origin);
                camera.position.copy(origin).add(offset);
            }
            if (showSafeBubble) {
                const safeBubble = new THREE.Mesh(
                    new THREE.TorusGeometry(dSafe, 0.16, 6, 30),
                    new THREE.MeshBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.48 })
                );
                safeBubble.rotation.x = Math.PI / 2;
                safeBubble.position.copy(origin);
                dynamicGroup.add(safeBubble);
            }
            if (showSensing) {
                const sph = new THREE.Mesh(
                    new THREE.SphereGeometry(sensR, 18, 12),
                    new THREE.MeshBasicMaterial({ color: 0x0284c7, wireframe: true, transparent: true, opacity: 0.14 })
                );
                sph.position.copy(origin);
                dynamicGroup.add(sph);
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

    // Closest-pair live separation caliper when fleet converges within sensing/approach horizon
    if ((showSafeBubble || showConflicts) && closestPair && dMinLive !== null && dMinLive <= Math.max(25.0, sensR)) {
        const pA = interpById[closestPair[0]].threePos;
        const pB = interpById[closestPair[1]].threePos;
        const calColor = dMinLive < dSafe - 0.05 ? "#dc2626" : (dMinLive < dSafe * 1.4 ? "#d97706" : "#059669");
        const calGeom = new THREE.BufferGeometry().setFromPoints([pA, pB]);
        const calMat = new THREE.LineDashedMaterial({ color: calColor, dashSize: 1.4, gapSize: 0.9, transparent: true, opacity: 0.85 });
        const calLine = new THREE.Line(calGeom, calMat);
        calLine.computeLineDistances();
        dynamicGroup.add(calLine);

        const calSprite = _getCaliperSprite(`${dMinLive.toFixed(1)}m`, calColor);
        calSprite.position.set(0.5 * (pA.x + pB.x), 0.5 * (pA.y + pB.y) + 2.4, 0.5 * (pA.z + pB.z));
        dynamicGroup.add(calSprite);
    }

    const liveSummary = {
        dMinLive,
        sensingCount,
        yieldingCount,
        shieldCount,
        arrivedCountNow,
        collidedCountNow,
        nUavs,
        simTimeNow,
        totalSteps: maxStep,
        dtSec,
        dSafe,
    };

    updateInspectorPanel(activeFrame, interpById, liveSummary);
    if (state.compareMode && state.comparisonResults.length > 0) {
        renderCompareMiniCanvases(posFloat);
    }
    if (deferRender) {
        requestRender(0);
    } else {
        renderNow();
    }
}

function updateInspectorPanel(frame, interpById = null, liveSummary = null) {
    if (!state.mission) return;
    const fleet = state.mission.fleet || {};
    const status = state.mission.status || "READY";
    const meta = statusMeta(status);

    const tag = document.getElementById("missionStatusTag");
    tag.className = `status-tag ${meta.cls}`;
    tag.innerHTML = `<span class="tag-bullet"></span>${meta.text}`;

    document.getElementById("badge-planner-name").textContent = `Planner: ${fleet.planner_label || state.activePlanner}`;
    document.getElementById("badge-mission-status").textContent = `Status: ${status}`;

    showMessages(state.mission.error, state.mission.warning || fleet.checkpoint_warning);

    const uavs = state.mission.uavs || [];
    const arrivedCnt = uavs.filter(u => u.arrived).length;
    const succStr = fleet.fleet_mission_success === true ? "YES" : (fleet.fleet_mission_success === false ? "NO" : "N/A");

    document.getElementById("mArrivals").textContent =
        fleet.arrival_rate_pct === null || fleet.arrival_rate_pct === undefined
            ? "N/A"
            : `${arrivedCnt}/${fleet.num_uavs} (${fleet.arrival_rate_pct}%) | ${succStr}`;

    const dtSec = (state.mission.world && Number(state.mission.world.delta_t) > 0)
        ? Number(state.mission.world.delta_t)
        : 0.5;
    const elSimTime = document.getElementById("mSimTime");
    if (elSimTime) {
        if (fleet.simulated_duration_s === null || fleet.simulated_duration_s === undefined) {
            elSimTime.textContent = "N/A";
            elSimTime.title = "";
        } else {
            const simS = Number(fleet.simulated_duration_s);
            const fltS = (fleet.fleet_completion_time_s !== null && fleet.fleet_completion_time_s !== undefined)
                ? Number(fleet.fleet_completion_time_s)
                : null;
            const statusTag = fltS === null
                ? "incomplete"
                : (Math.abs(fltS - simS) < 0.05 ? "all arrived" : `fleet ${fltS.toFixed(1)}s`);
            elSimTime.textContent = `${simS.toFixed(1)}s (${statusTag})`;
            elSimTime.title = `Simulated flight clock: ${simS.toFixed(1)}s (${fleet.steps_count ?? 0} steps × ${dtSec}s/step) | All-UAV completion: ${fltS === null ? "Incomplete (not all arrived)" : `${fltS.toFixed(1)}s`}`;
        }
    }

    const elTimings = document.getElementById("mTimings");
    if (fleet.cached_query_time_ms === null || fleet.cached_query_time_ms === undefined) {
        elTimings.textContent = "N/A";
        elTimings.title = "";
    } else {
        const cacheMap = { ram: "ram hit", disk: "disk hit", miss: "cold miss", precomputed: "precomp" };
        const cacheLabel = cacheMap[fleet.cache_source] || fleet.cache_source || "n/a";
        elTimings.textContent = `${fmtNum(fleet.cold_start_prep_ms, "", 1)} / ${fmtNum(fleet.cached_query_time_ms, "ms", 1)} (${cacheLabel})`;
        elTimings.title = `Cold graph build: ${fleet.cold_start_prep_ms ?? 0} ms | Route query: ${fleet.cached_query_time_ms} ms | Replans during flight: ${fleet.replanning_latency_ms ?? 0} ms | Cache: ${cacheLabel}`;
    }

    const elLocalLat = document.getElementById("mLocalLat");
    if (elLocalLat) {
        if (fleet.mean_inference_time_ms === null || fleet.mean_inference_time_ms === undefined) {
            elLocalLat.textContent = "N/A";
            elLocalLat.title = "";
        } else {
            const infMs = Number(fleet.mean_inference_time_ms);
            const stepMs = Number(fleet.mean_control_step_time_ms || 0);
            const sfMs = Number(fleet.mean_safety_filter_time_ms || 0);
            elLocalLat.textContent = `${infMs.toFixed(3)} / ${stepMs.toFixed(3)} ms`;
            elLocalLat.title = `Per-step compute latency: policy inference ${infMs.toFixed(3)} ms | safety filter ${sfMs.toFixed(3)} ms | total step ${stepMs.toFixed(3)} ms`;
        }
    }

    document.getElementById("mMinObsClear").textContent =
        `${fmtNum(fleet.min_inter_uav_separation_m, "m", 2)} / ${fmtNum(fleet.min_obstacle_clearance_m, "m", 2)}`;

    const elColls = document.getElementById("mCollisions");
    if (fleet.actual_collisions === null || fleet.actual_collisions === undefined) {
        elColls.textContent = "N/A";
        elColls.title = "";
    } else {
        const accV = fleet.acceleration_limit_violations ?? 0;
        const accTag = accV > 0 ? ` \u00b7 ${accV} brake` : "";
        elColls.textContent = `${fleet.physical_collisions ?? fleet.actual_collisions} cols \u00b7 ${fleet.safety_interventions ?? 0} shield${accTag}`;
        elColls.title = `Physical collisions: ${fleet.physical_collisions ?? fleet.actual_collisions} | Margin viol: ${fleet.safety_margin_violations ?? 0} | Shield interventions: ${fleet.safety_interventions ?? 0} | Vel viol: ${fleet.velocity_limit_violations ?? 0} | Accel viol: ${accV} | Emerg brake: ${fleet.emergency_braking_events ?? 0} | maxV=${fleet.max_executed_speed_mps ?? "N/A"} m/s | maxA=${fleet.max_executed_accel_mps2 ?? "N/A"} m/s²`;
    }

    document.getElementById("mLengths").textContent =
        `${fmtNum(fleet.total_executed_length_m, "m", 1)} / ${fmtNum(fleet.total_planned_length_m, "m", 1)}`;

    document.getElementById("mEnergy").textContent =
        fleet.total_energy_j === null || fleet.total_energy_j === undefined
            ? "N/A"
            : `${(fleet.total_energy_j / 1000.0).toFixed(2)} kJ`;

    const resWStr = fleet.effective_residual_weight === null || fleet.effective_residual_weight === undefined
        ? "N/A"
        : Number(fleet.effective_residual_weight).toFixed(2);
    const epTag = fleet.checkpoint_episodes ? ` (${fleet.checkpoint_episodes}ep)` : "";
    const smokeTag = fleet.checkpoint_is_smoke ? ` [SMOKE]` : "";
    const diffTag = fleet.interaction_difficulty ? ` | ${String(fleet.interaction_difficulty).toUpperCase()}` : "";
    document.getElementById("mCkptStatus").textContent = `${fleet.checkpoint_status || "N/A"}${epTag}${smokeTag} | w=${resWStr}${diffTag}`;
    const diffBadge = document.getElementById("scenarioDiffBadge");
    if (diffBadge) {
        diffBadge.textContent = fleet.interaction_difficulty
            ? `${String(fleet.interaction_difficulty).toUpperCase()} (${fleet.predicted_conflicting_pairs ?? 0}p)`
            : "—";
    }
    syncSensingLabels(
        (fleet.sensing_radius !== undefined && fleet.sensing_radius !== null)
            ? fleet.sensing_radius
            : ((state.mission.world && state.mission.world.sensing_radius !== undefined) ? state.mission.world.sensing_radius : null)
    );

    renderUavTabs();

    if (!frame) {
        const liveStrip = document.getElementById("fleetLiveStrip");
        if (liveStrip) {
            liveStrip.className = "live-coop-strip neutral";
            liveStrip.textContent = "d_min(t): N/A";
        }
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

    const liveStrip = document.getElementById("fleetLiveStrip");
    if (liveStrip && liveSummary) {
        if (liveSummary.dMinLive === null || liveSummary.dMinLive === undefined) {
            liveStrip.className = "live-coop-strip neutral";
            liveStrip.textContent = `T=${liveSummary.simTimeNow.toFixed(1)}s \u00b7 Single-UAV Diagnostic (${liveSummary.arrivedCountNow}/1 arrived)`;
        } else {
            const dMin = liveSummary.dMinLive;
            const dSafeVal = liveSummary.dSafe || 5.0;
            let cls = "safe";
            if (liveSummary.collidedCountNow > 0 || dMin < dSafeVal - 0.05) cls = "danger";
            else if (liveSummary.shieldCount > 0 || dMin < dSafeVal * 1.4 || liveSummary.yieldingCount > 0) cls = "caution";
            const parts = [
                `d_min ${dMin.toFixed(1)}m`,
                `${liveSummary.sensingCount}/${liveSummary.nUavs} sense`,
            ];
            if (liveSummary.yieldingCount > 0) parts.push(`${liveSummary.yieldingCount} yield`);
            if (liveSummary.shieldCount > 0) parts.push(`${liveSummary.shieldCount} shield`);
            if (liveSummary.collidedCountNow > 0) parts.push(`${liveSummary.collidedCountNow} COL`);
            if (liveSummary.arrivedCountNow > 0) parts.push(`${liveSummary.arrivedCountNow}/${liveSummary.nUavs} arr`);
            liveStrip.className = `live-coop-strip ${cls}`;
            liveStrip.textContent = parts.join(" \u00b7 ");
        }
    }

    const uState = frame.uav_states.find(u => u.id === state.selectedUav);
    const uMeta = uavs.find(u => u.id === state.selectedUav);
    if (!uState || !uMeta) return;

    const iRec = interpById ? interpById[state.selectedUav] : null;
    const dispPos = iRec ? iRec.pos : uState.pos;
    const dispSpeed = iRec ? iRec.speed : Number(uState.speed);
    const dispGoalDist = iRec ? iRec.distGoal : Number(uState.dist_to_goal);

    const exp = uState.explanation || {};
    document.getElementById("telem-pos").textContent = `(${dispPos.map(x => x.toFixed(1)).join(", ")})`;
    document.getElementById("telem-speed").textContent = `${Number(dispSpeed).toFixed(1)}`;
    document.getElementById("telem-goal-dist").textContent = `${Number(dispGoalDist).toFixed(1)}`;
    document.getElementById("telem-clearance").textContent = `${Number(uState.min_clearance).toFixed(1)}`;

    const actualSensR = syncSensingLabels(
        (uState.sensing_radius !== undefined && uState.sensing_radius !== null)
            ? uState.sensing_radius
            : ((state.mission.world && state.mission.world.sensing_radius !== undefined) ? state.mission.world.sensing_radius : null)
    ) || 25.0;
    const peerSepTxt = (uState.min_peer_sep !== null && uState.min_peer_sep !== undefined && Number.isFinite(Number(uState.min_peer_sep)))
        ? `d_min ${Number(uState.min_peer_sep).toFixed(1)}m`
        : "solo";
    const elSensed = document.getElementById("uSensed");
    elSensed.textContent = `${uState.nearby_obstacles_count} obs | ${(uState.visible_peers || []).length} peers (${peerSepTxt})`;
    elSensed.title = `Sensing radius: ${Number(actualSensR).toFixed(1)} m | Nearest peer distance: ${peerSepTxt}`;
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
    const infoTimeNow = liveSummary ? liveSummary.simTimeNow : (frame.step * dtSec);
    document.getElementById("info-planner-name").textContent = fleet.planner_label || fleet.planner;
    document.getElementById("info-step-count").textContent =
        `${frame.step} / ${totalSteps} (${infoTimeNow.toFixed(1)}s / ${(totalSteps * dtSec).toFixed(1)}s)`;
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
            invalidateMission("Obstacle toggled — click Plan & Fly to recompute.");
        });
    });

    container.querySelectorAll(".obs-mini-input").forEach(inp => {
        inp.addEventListener("change", e => {
            const idx = parseInt(e.target.dataset.idx, 10);
            const fld = e.target.dataset.field;
            state.world.obstacles[idx][fld] = parseFloat(e.target.value) || 0;
            renderWorldEntities();
            invalidateMission("Obstacle edited — click Plan & Fly to recompute.");
        });
    });

    container.querySelectorAll(".obs-del-btn").forEach(btn => {
        btn.addEventListener("click", e => {
            const idx = parseInt(e.currentTarget.dataset.idx, 10);
            state.world.obstacles.splice(idx, 1);
            updateObstacleListUI();
            renderWorldEntities();
            invalidateMission("Obstacle deleted — click Plan & Fly to recompute.");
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
            const readyForN = ms && ms.ready_by_uav ? Boolean(ms.ready_by_uav[String(state.numUavs)]) : Boolean(ms && ms.ready_4uav && state.numUavs === 4);
            if (readyForN) {
                const cks = (ms.checkpoints || []).filter(c => Number(c.num_uavs) === Number(state.numUavs));
                const allSmoke = cks.length > 0 && cks.every(c => c.is_smoke);
                ckptBadge = allSmoke
                    ? `<span class="badge-ckpt missing" style="background:#fffbeb;color:#b45309;border-color:#fde68a;">Smoke</span>`
                    : `<span class="badge-ckpt ready">Trained</span>`;
            } else {
                ckptBadge = `<span class="badge-ckpt missing">No ${state.numUavs}u Ckpt</span>`;
            }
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
            renderCompareCards();
        });
        box.appendChild(row);
    }
}

function renderCompareCards() {
    const cardsBox = document.getElementById("compare-cards-container");
    if (!cardsBox) return;
    cardsBox.innerHTML = "";
    const activeFocused = state.mission && state.mission.fleet ? state.mission.fleet.planner : "";
    for (const r of state.comparisonResults) {
        if (state.visibleOverlayPlanners[r.planner] === false) continue;
        const fl = r.fleet || {};
        const col = ALGO_COLOR_MAP[r.planner] || "#64748b";
        const sm = statusMeta(r.status);
        const meta = ALGO_META.find(a => a.id === r.planner);
        const card = document.createElement("div");
        card.className = "comp-metrics-card" + (r.planner === activeFocused ? " focused-replay" : "");
        card.title = "Click to inspect this algorithm in full 3D view";
        const smokeTxt = fl.checkpoint_is_smoke ? ` <span style="font-size:9px;color:#b45309;">[SMOKE]</span>` : "";
        const hasTraj = Boolean(r.uavs && r.uavs.length > 0);
        card.innerHTML = `
            <div class="comp-metrics-header" style="border-left:3px solid ${col};">
                <div class="comp-header-left">
                    <span class="comp-color-dot" style="background:${col};"></span>
                    <span class="comp-algo-title">${r.label}${smokeTxt}</span>
                    ${meta && meta.ours ? '<span class="badge-ours-pill">Ours</span>' : ""}
                </div>
                <span class="status-tag ${sm.cls}"><span class="tag-bullet"></span>${sm.text}</span>
            </div>
            <div class="comp-metrics-grid">
                <div class="comp-metric-cell"><span class="comp-metric-label" title="Arrived UAVs% | Simulated flight time (s)">Arrived / Flight T</span><span class="comp-metric-value">${fmtNum(fl.arrival_rate_pct, "%", 0)} | ${fmtNum(fl.simulated_duration_s, "s", 1)}</span></div>
                <div class="comp-metric-cell"><span class="comp-metric-label" title="Physical collisions / Safety-shield interventions">Cols / Shield</span><span class="comp-metric-value">${fl.actual_collisions === null || fl.actual_collisions === undefined ? "N/A" : `${fl.physical_collisions ?? fl.actual_collisions} / ${fl.safety_interventions ?? 0}`}</span></div>
                <div class="comp-metric-cell"><span class="comp-metric-label" title="Closest UAV separation / Total flown distance">Min Gap / Dist</span><span class="comp-metric-value">${fmtNum(fl.min_inter_uav_separation_m, "m", 1)} / ${fmtNum(fl.total_executed_length_m, "m", 0)}</span></div>
                <div class="comp-metric-cell"><span class="comp-metric-label" title="Cold graph build ms / Cached route query ms">Prep / Query ms</span><span class="comp-metric-value">${fl.cached_query_time_ms === null || fl.cached_query_time_ms === undefined ? "N/A" : `${fmtNum(fl.cold_start_prep_ms, "", 0)}/${fmtNum(fl.cached_query_time_ms, "ms", 1)}`}</span></div>
            </div>
            ${hasTraj ? `<div class="replay-canvas-wrap"><canvas class="replay-mini-canvas" data-replay-planner="${r.planner}" width="260" height="112"></canvas></div>` : ""}
        `;
        card.onclick = () => {
            focusComparisonResult(r, r.world || (state.mission ? state.mission.world : null));
        };
        cardsBox.appendChild(card);
    }
    renderCompareMiniCanvases(state.playbackPos || 0);
}

function renderCompareMiniCanvases(stepPosFloat) {
    const canvases = document.querySelectorAll("canvas.replay-mini-canvas");
    if (!canvases || canvases.length === 0) return;
    const world = (state.mission && state.mission.world) || state.world;
    if (!world || !world.bounds) return;
    const [x0, x1, y0, y1] = world.bounds;
    const spanX = Math.max(10, x1 - x0);
    const spanY = Math.max(10, y1 - y0);
    const obsList = (world.obstacles || []).map(normalizeObstacleObj).filter(o => o.enabled !== false);
    const fullPrev = document.getElementById("chkFullPreview") ? document.getElementById("chkFullPreview").checked : false;
    const posFloat = Math.max(0, Number(stepPosFloat) || 0);

    canvases.forEach(canvas => {
        const pId = canvas.dataset.replayPlanner;
        const item = state.comparisonResults.find(r => r.planner === pId);
        const ctx = canvas.getContext("2d");
        if (!ctx || !item || !item.uavs) return;
        const w = canvas.width;
        const h = canvas.height;
        const pad = 6;
        const scale = Math.min((w - 2 * pad) / spanX, (h - 2 * pad) / spanY);
        const ox = 0.5 * (w - spanX * scale);
        const oy = 0.5 * (h - spanY * scale);
        const toX = x => ox + (x - x0) * scale;
        const toY = y => oy + (y1 - y) * scale;

        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = "#f8fafc";
        ctx.fillRect(0, 0, w, h);
        ctx.strokeStyle = "#e2e8f0";
        ctx.strokeRect(ox, oy, spanX * scale, spanY * scale);

        for (const ob of obsList) {
            ctx.beginPath();
            ctx.arc(toX(ob.cx), toY(ob.cy), Math.max(1.5, ob.radius * scale), 0, Math.PI * 2);
            ctx.fillStyle = "rgba(244, 63, 94, 0.25)";
            ctx.fill();
            ctx.strokeStyle = "rgba(225, 29, 72, 0.55)";
            ctx.lineWidth = 0.8;
            ctx.stroke();
        }

        const tl = item.steps_timeline || [];
        const itemMaxIdx = Math.max(0, tl.length - 1);
        const itemPos = Math.min(posFloat, itemMaxIdx);
        const f0 = Math.floor(itemPos);
        const f1 = Math.min(itemMaxIdx, f0 + 1);
        const fAlpha = itemPos - f0;
        const frame0 = tl[f0];
        const frame1 = tl[f1];
        const frameNear = (fAlpha >= 0.5 && f1 > f0) ? frame1 : frame0;

        for (const u of item.uavs) {
            const col = u.color || UAV_COLORS[u.id % UAV_COLORS.length];
            if (u.global_path && u.global_path.length >= 2) {
                ctx.save();
                ctx.setLineDash([3, 2]);
                ctx.strokeStyle = col;
                ctx.globalAlpha = 0.4;
                ctx.lineWidth = 1.0;
                ctx.beginPath();
                ctx.moveTo(toX(u.global_path[0][0]), toY(u.global_path[0][1]));
                for (let i = 1; i < u.global_path.length; i++) {
                    ctx.lineTo(toX(u.global_path[i][0]), toY(u.global_path[i][1]));
                }
                ctx.stroke();
                ctx.restore();
            }

            const st0 = frame0 && frame0.uav_states ? frame0.uav_states.find(s => s.id === u.id) : null;
            const st1 = frame1 && frame1.uav_states ? frame1.uav_states.find(s => s.id === u.id) : null;
            const stNear = frameNear && frameNear.uav_states ? frameNear.uav_states.find(s => s.id === u.id) : null;
            let pos = u.start;
            if (st0 && st1) {
                pos = fAlpha > 1e-4 ? lerpVec3(st0.pos, st1.pos, fAlpha) : st0.pos;
            } else if (u.trajectory && u.trajectory.length > 0) {
                const tMax = u.trajectory.length - 1;
                const tPos = Math.min(itemPos, tMax);
                const t0 = Math.floor(tPos);
                const t1 = Math.min(tMax, t0 + 1);
                pos = lerpVec3(u.trajectory[t0], u.trajectory[t1], tPos - t0);
            }

            if (u.trajectory && u.trajectory.length >= 2) {
                ctx.strokeStyle = col;
                ctx.lineWidth = 1.6;
                if (fullPrev) {
                    ctx.beginPath();
                    ctx.moveTo(toX(u.trajectory[0][0]), toY(u.trajectory[0][1]));
                    for (let i = 1; i < u.trajectory.length; i++) {
                        ctx.lineTo(toX(u.trajectory[i][0]), toY(u.trajectory[i][1]));
                    }
                    ctx.stroke();
                } else if (itemPos > 1e-4) {
                    const maxPt = Math.min(u.trajectory.length - 1, f0);
                    ctx.beginPath();
                    ctx.moveTo(toX(u.trajectory[0][0]), toY(u.trajectory[0][1]));
                    for (let i = 1; i <= maxPt; i++) {
                        ctx.lineTo(toX(u.trajectory[i][0]), toY(u.trajectory[i][1]));
                    }
                    if (pos) ctx.lineTo(toX(pos[0]), toY(pos[1]));
                    ctx.stroke();
                }
            }
            if (pos) {
                ctx.beginPath();
                ctx.arc(toX(pos[0]), toY(pos[1]), 3.0, 0, Math.PI * 2);
                ctx.fillStyle = col;
                ctx.fill();
                if (stNear && (stNear.safety_intervened || stNear.collided)) {
                    ctx.strokeStyle = stNear.collided ? "#dc2626" : "#f59e0b";
                    ctx.lineWidth = 1.5;
                    ctx.stroke();
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// API CLIENT CALLS (WITH ABORT, TRY/CATCH & PROGRESS)
// ---------------------------------------------------------------------------
function setBackendStatus(online) {
    const el = document.getElementById("backend-status");
    if (!el) return;
    el.innerHTML = online
        ? '<span class="status-dot online"></span><span class="badge-label">Backend:</span><span class="badge-value">Connected</span>'
        : '<span class="status-dot offline"></span><span class="badge-label">Backend:</span><span class="badge-value">Offline</span>';
}

function getCompatibleCheckpointsFor(plannerId, numUavs = state.numUavs) {
    if (!RL_IDS.has(plannerId)) return [];
    const ms = (state.modelStatus && state.modelStatus.planners) ? state.modelStatus.planners[plannerId] : null;
    if (ms && Array.isArray(ms.checkpoints)) {
        return ms.checkpoints.filter(c => Number(c.num_uavs) === Number(numUavs));
    }
    const algoMap = { mappo_pure: "mappo", astar_mappo: "mappo", hpa_mappo: "mappo", ippo: "ippo", maddpg: "maddpg", cppo: "cppo" };
    const varMap = { mappo_pure: "pure", astar_mappo: "astar_residual", hpa_mappo: "hpa_residual" };
    const expAlgo = algoMap[plannerId];
    const expVar = varMap[plannerId] || null;
    return (state.checkpoints || []).filter(ck =>
        ck.algorithm === expAlgo
        && Number(ck.num_uavs) === Number(numUavs)
        && (!expVar || ck.policy_variant === expVar)
    );
}

function refreshCheckpointSelector(plannerId = state.activePlanner, preferredPath = null) {
    const ckSel = document.getElementById("checkpointSelect");
    if (!ckSel) return;
    ckSel.innerHTML = "";
    if (plannerId === "compare_all") {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "Per-Planner Auto-Discover";
        ckSel.appendChild(opt);
        ckSel.value = "";
        ckSel.disabled = true;
        return;
    }
    if (!RL_IDS.has(plannerId)) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "None (Classical Planner)";
        ckSel.appendChild(opt);
        ckSel.value = "";
        ckSel.disabled = true;
        return;
    }
    const compatible = getCompatibleCheckpointsFor(plannerId, state.numUavs);
    if (compatible.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = `No ${state.numUavs}u Ckpt (CHECKPOINT_NOT_LOADED)`;
        ckSel.appendChild(opt);
        ckSel.value = "";
        ckSel.disabled = true;
        return;
    }
    ckSel.disabled = false;
    const autoOpt = document.createElement("option");
    autoOpt.value = "";
    autoOpt.textContent = `Auto-Discover Best (${compatible.length})`;
    ckSel.appendChild(autoOpt);
    for (const ck of compatible) {
        const opt = document.createElement("option");
        opt.value = ck.path;
        const epTag = ck.is_smoke ? `, SMOKE ${ck.train_episodes ?? "?"}ep` : (ck.train_episodes ? `, ${ck.train_episodes}ep` : "");
        const srTag = ck.sensing_radius ? `, ${Math.round(ck.sensing_radius)}m` : "";
        opt.textContent = `${ck.name} [${ck.algorithm}/${ck.policy_variant || "base"}, ${ck.num_uavs}u${epTag}${srTag}]`;
        ckSel.appendChild(opt);
    }
    const target = preferredPath !== null && preferredPath !== undefined ? preferredPath : (state.compareCheckpointPaths[plannerId] || "");
    const hasTarget = Boolean(target && compatible.some(ck => ck.path === target));
    ckSel.value = hasTarget ? target : "";
    if (!hasTarget && state.compareCheckpointPaths[plannerId]) {
        delete state.compareCheckpointPaths[plannerId];
    }
}

function focusComparisonResult(item, sharedWorld = null) {
    if (!item) return;
    stopPlayback();
    const targetPlanner = item.planner;
    state.activePlanner = targetPlanner;
    const pSelAlg = document.getElementById("planner-selector");
    if (pSelAlg && Array.from(pSelAlg.options).some(o => o.value === targetPlanner)) {
        pSelAlg.value = targetPlanner;
    }
    refreshCheckpointSelector(targetPlanner, item.fleet ? item.fleet.checkpoint_path : null);
    state.uavTabBuiltForKey = "";
    state.currentStep = 0;
    state.playbackPos = 0.0;
    state._syncedStepGuard = 0;
    state._uavMeshesMissionRef = null;
    state.mission = {
        status: item.status,
        error: item.error,
        warning: item.warning,
        world: item.world || sharedWorld || (state.mission ? state.mission.world : null),
        fleet: item.fleet,
        uavs: item.uavs || [],
        steps_timeline: item.steps_timeline || [],
    };
    renderCompareCards();
    renderMissionPaths();
    updatePlaybackFrame();
}

async function fetchPresetsAndWorld() {
    try {
        const res = await fetch("/api/presets");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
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
        if (state.presets[state.preset]) pSel.value = state.preset;

        renderCompareChecklist();
        const pStatus = (state.modelStatus && state.modelStatus.planners) ? state.modelStatus.planners.hpa_mappo : null;
        if (pStatus && pStatus.ready_4uav) {
            const pSelAlg = document.getElementById("planner-selector");
            if (pSelAlg) pSelAlg.value = "hpa_mappo";
            state.activePlanner = "hpa_mappo";
        }
        refreshCheckpointSelector(state.activePlanner);
        await loadWorld(state.preset);
    } catch (err) {
        console.error("Failed loading backend presets:", err);
        setBackendStatus(false);
        showMessages(`Failed connecting to backend: ${err.message || err}`);
    }
}

async function loadWorld(presetName) {
    abortPlanningRequest();
    abortWorldRequest();
    const myAbort = new AbortController();
    state.worldAbort = myAbort;
    const reqSeq = ++state.worldRequestSeq;

    state.preset = presetName;
    state.scenarioMode = document.getElementById("scenario-mode-selector").value || "crossing";
    const seedEl = document.getElementById("inSeed");
    state.seed = seedEl ? (parseInt(seedEl.value, 10) || 42) : 42;
    const uavSel = document.getElementById("uavCountSelector");
    const reqVal = uavSel ? parseInt(uavSel.value, 10) : (document.getElementById("diagSingleToggle").checked ? 1 : 4);
    state.diagnosticSingle = (reqVal === 1);
    document.getElementById("diagSingleToggle").checked = state.diagnosticSingle;
    state.numUavs = state.diagnosticSingle ? 1 : reqVal;
    const badge = document.getElementById("fleetModeBadge");
    badge.textContent = state.diagnosticSingle ? "1-UAV Diagnostic" : `${state.numUavs}-UAV Fleet`;
    badge.className = "diag-badge" + (state.diagnosticSingle ? " single" : "");
    renderCompareChecklist();
    refreshCheckpointSelector(state.activePlanner);

    try {
        const url = `/api/world?preset=${encodeURIComponent(presetName)}&diagnostic_single_uav=${state.diagnosticSingle}&scenario_mode=${encodeURIComponent(state.scenarioMode)}&num_uavs=${state.numUavs}&seed=${state.seed}`;
        const res = await fetch(url, { signal: myAbort.signal });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const wData = await res.json();
        if (reqSeq !== state.worldRequestSeq || state.worldAbort !== myAbort) return false;

        state.world = wData;
        setBackendStatus(true);
        if (state.world.params) {
            document.getElementById("inRegionSize").value = state.world.params.region_size;
            document.getElementById("inVoxelRes").value = state.world.params.voxel_resolution;
            document.getElementById("inSensingRadius").value = state.world.params.sensing_radius;
            document.getElementById("inResidualWeight").value = state.world.params.residual_weight;
            document.getElementById("resWLabel").textContent = Number(state.world.params.residual_weight).toFixed(2);
            syncSensingLabels(state.world.params.sensing_radius);
        }
        state.selectedUav = 0;
        state.endpointUav = 0;
        syncBoundsInputs();
        syncEndpointInputs();
        updateObstacleListUI();
        renderWorldEntities();
        return true;
    } catch (err) {
        if (err.name === "AbortError" || reqSeq !== state.worldRequestSeq) return false;
        setBackendStatus(false);
        showMessages(`Error loading world: ${err.message || err}`);
        return false;
    } finally {
        if (state.worldAbort === myAbort) state.worldAbort = null;
    }
}

function buildPlanPayload(overridePlanner = null) {
    saveCurrentEndpointInputs();
    const selPlanner = overridePlanner || document.getElementById("planner-selector").value;
    const isRlSingle = RL_IDS.has(selPlanner);
    let ckSel = null;
    if (isRlSingle) {
        const compatible = getCompatibleCheckpointsFor(selPlanner, state.numUavs);
        const domCk = document.getElementById("checkpointSelect").value || null;
        if (domCk && compatible.some(c => c.path === domCk)) {
            ckSel = domCk;
            state.compareCheckpointPaths[selPlanner] = ckSel;
        } else if (!domCk) {
            delete state.compareCheckpointPaths[selPlanner];
        }
    }
    const cleanComparePaths = {};
    for (const [pId, ckPath] of Object.entries(state.compareCheckpointPaths)) {
        if (!RL_IDS.has(pId) || !ckPath) continue;
        const compat = getCompatibleCheckpointsFor(pId, state.numUavs);
        if (compat.some(c => c.path === ckPath)) {
            cleanComparePaths[pId] = ckPath;
        }
    }
    state.compareCheckpointPaths = cleanComparePaths;

    const seedEl = document.getElementById("inSeed");
    const parsedSeed = seedEl ? parseInt(seedEl.value, 10) : 42;
    const seedVal = Number.isFinite(parsedSeed) ? parsedSeed : 42;
    const rwParsed = parseFloat(document.getElementById("inResidualWeight").value);
    const rwVal = Number.isFinite(rwParsed) ? rwParsed : 1.0;

    return {
        preset: state.preset,
        scenario_mode: state.scenarioMode,
        planner: selPlanner,
        checkpoint_path: ckSel,
        checkpoint_paths: { ...cleanComparePaths },
        num_uavs: state.numUavs,
        diagnostic_single_uav: state.diagnosticSingle,
        bounds: state.world ? state.world.bounds : undefined,
        obstacles: state.world ? state.world.obstacles.filter(o => o.enabled !== false) : undefined,
        starts: state.world ? state.world.starts : undefined,
        goals: state.world ? state.world.goals : undefined,
        region_size: parseFloat(document.getElementById("inRegionSize").value) || 25.0,
        voxel_resolution: parseFloat(document.getElementById("inVoxelRes").value) || 5.0,
        sensing_radius: parseFloat(document.getElementById("inSensingRadius").value) || 25.0,
        residual_weight: rwVal,
        enable_safety_filter: document.getElementById("chkSafetyFilter").checked,
        seed: seedVal,
    };
}

async function runPlanAndSimulate() {
    const selVal = document.getElementById("planner-selector").value;
    if (selVal === "compare_all") {
        return runCompareAll(false);
    }
    abortPlanningRequest();
    const myAbort = new AbortController();
    state.planAbort = myAbort;
    const reqSeq = ++state.planRequestSeq;

    state.activePlanner = selVal;
    refreshCheckpointSelector(selVal);
    clearMissionState("PLANNING", "tag-neutral", null, false, selVal);
    setBusy(true, "Planning...");

    const payload = buildPlanPayload(selVal);
    try {
        const res = await fetch("/api/plan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
            signal: myAbort.signal,
        });
        let data = null;
        try {
            data = await res.json();
        } catch (_jsonErr) {
            throw new Error(`Invalid JSON response (HTTP ${res.status})`);
        }
        if (reqSeq !== state.planRequestSeq || state.planAbort !== myAbort) return;

        setBackendStatus(true);
        const returnedPlanner = data && data.fleet ? data.fleet.planner : null;
        if (returnedPlanner && returnedPlanner !== selVal) {
            clearMissionState("MISMATCH", "tag-danger", null, false, selVal);
            showMessages(`Planner mismatch: requested '${selVal}', backend returned '${returnedPlanner}'. Stale result discarded.`);
            return;
        }

        state.mission = data;
        if (!res.ok) {
            state.currentStep = 0;
            state.playbackPos = 0.0;
            state._syncedStepGuard = 0;
            renderMissionPaths();
            updatePlaybackFrame(0.0);
            if (data && data.error) showMessages(data.error);
            return;
        }
        if (state.mission.world && state.world) {
            state.world.bounds = state.mission.world.bounds;
            state.world.reach_tolerance = state.mission.world.reach_tolerance;
        }
        renderWorldEntities();
        state.currentStep = 0;
        state.playbackPos = 0.0;
        state._syncedStepGuard = 0;
        renderMissionPaths();
        if (state.mission.steps_timeline && state.mission.steps_timeline.length > 0) {
            updatePlaybackFrame(0.0);
            startPlayback();
        } else {
            updatePlaybackFrame(0.0);
        }
    } catch (err) {
        if (err.name === "AbortError" || reqSeq !== state.planRequestSeq) return;
        console.error("Plan error:", err);
        clearMissionState("ERROR", "tag-danger", null, false, selVal);
        setBackendStatus(false);
        showMessages(`Simulation request failed: ${err.message || err}`);
    } finally {
        if (reqSeq === state.planRequestSeq) {
            if (state.planAbort === myAbort) state.planAbort = null;
            setBusy(false);
        }
    }
}

async function runCompareAll(openModalToo = false) {
    const selNow = document.getElementById("planner-selector").value || state.activePlanner || "hpa";
    const preferredPlanner = (selNow && selNow !== "compare_all") ? selNow : null;

    abortPlanningRequest();
    const myAbort = new AbortController();
    state.planAbort = myAbort;
    const reqSeq = ++state.planRequestSeq;

    clearMissionState("COMPARING", "tag-neutral", null, false, preferredPlanner || "compare_all");
    state.compareMode = true;
    state.comparisonResults = [];
    document.getElementById("btn-compare-all").classList.add("active");
    document.getElementById("inspector-compare-view").style.display = "block";
    renderCompareChecklist();
    if (!preferredPlanner) {
        refreshCheckpointSelector("compare_all");
    }

    const tbody = document.getElementById("modal-table-body");
    if (openModalToo && tbody) {
        tbody.innerHTML = '<tr><td colspan="10" style="text-align:center; padding:16px;"><i class="fa-solid fa-spinner fa-spin"></i> Running synchronized fleet planners...</td></tr>';
        document.getElementById("compare-modal").style.display = "flex";
    }

    const basePayload = buildPlanPayload(preferredPlanner || "compare_all");
    setBusy(true, "Comparing (0/3)...");
    let sharedWorld = null;

    try {
        for (let bIdx = 0; bIdx < COMPARE_BATCHES.length; bIdx++) {
            if (reqSeq !== state.planRequestSeq || state.planAbort !== myAbort) return;
            setBusy(true, `Comparing (${bIdx + 1}/${COMPARE_BATCHES.length})...`);
            const batchPayload = { ...basePayload, planners: COMPARE_BATCHES[bIdx] };
            const res = await fetch("/api/compare", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(batchPayload),
                signal: myAbort.signal,
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            if (reqSeq !== state.planRequestSeq || state.planAbort !== myAbort) return;

            if (data.world && !sharedWorld) sharedWorld = data.world;
            for (const row of (data.comparisons || [])) {
                row.world = row.world || sharedWorld;
                state.comparisonResults.push(row);
            }

            renderCompareOverlays();
            renderCompareCards();
            if (tbody) populateBenchmarkTable(tbody, state.comparisonResults);

            if (preferredPlanner) {
                const prefRow = state.comparisonResults.find(r => r.planner === preferredPlanner);
                if (prefRow && (!state.mission || (state.mission.fleet && state.mission.fleet.planner !== preferredPlanner))) {
                    focusComparisonResult(prefRow, sharedWorld);
                }
            } else if (!state.mission && state.comparisonResults.length > 0) {
                const firstRow = state.comparisonResults.find(r => r.uavs && r.uavs.length > 0) || state.comparisonResults[0];
                focusComparisonResult(firstRow, sharedWorld);
            }
        }

        if (reqSeq !== state.planRequestSeq || state.planAbort !== myAbort) return;
        const chosenPrimary = (preferredPlanner && state.comparisonResults.find(r => r.planner === preferredPlanner))
            || state.comparisonResults.find(r => r.uavs && r.uavs.length > 0)
            || state.comparisonResults[0];
        if (chosenPrimary) {
            focusComparisonResult(chosenPrimary, sharedWorld);
        }
        setBackendStatus(true);
    } catch (err) {
        if (err.name === "AbortError" || reqSeq !== state.planRequestSeq) return;
        console.error("Compare error:", err);
        setBackendStatus(false);
        showMessages(`Benchmark comparison failed: ${err.message || err}`);
        if (tbody && state.comparisonResults.length === 0) {
            tbody.innerHTML = `<tr><td colspan="10" style="color:#dc2626;text-align:center;padding:16px;">Comparison failed: ${err.message || err}</td></tr>`;
        }
    } finally {
        if (reqSeq === state.planRequestSeq) {
            if (state.planAbort === myAbort) state.planAbort = null;
            setBusy(false);
        }
    }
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
        const smokeBadge = fl.checkpoint_is_smoke ? ' <span class="badge-ckpt missing" style="background:#fffbeb;color:#b45309;border-color:#fde68a;">Smoke</span>' : "";
        tr.innerHTML = `
            <td><strong>${item.label}</strong>${smokeBadge}</td>
            <td><span class="status-tag ${sm.cls}"><span class="tag-bullet"></span>${sm.text}</span></td>
            <td class="mono">${fmtNum(fl.arrival_rate_pct, "%", 1)}</td>
            <td class="mono">${fl.actual_collisions === null || fl.actual_collisions === undefined ? "N/A" : (fl.physical_collisions ?? fl.actual_collisions)}</td>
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
function _playbackLoop(ts) {
    if (!state.playing) return;
    if (!state.mission || !state.mission.steps_timeline || state.mission.steps_timeline.length <= 1) {
        stopPlayback();
        return;
    }
    const maxIdx = state.mission.steps_timeline.length - 1;
    const nowTs = typeof ts === "number" ? ts : performance.now();
    if (state.playLastTs === null) state.playLastTs = nowTs;
    const rawDtSec = Math.max(0.0, (nowTs - state.playLastTs) / 1000.0);
    state.playLastTs = nowTs;
    const animDt = Math.min(rawDtSec, 0.25);
    state.lastAnimDt = animDt;

    const speedMult = parseFloat(document.getElementById("speedSelect")?.value) || 1.0;
    const nextPos = state.playbackPos + animDt * BASE_PLAYBACK_STEPS_PER_SEC * speedMult;
    if (nextPos >= maxIdx) {
        state.playbackPos = maxIdx;
        updatePlaybackFrame(maxIdx, false);
        stopPlayback();
        return;
    }
    state.playbackPos = nextPos;
    updatePlaybackFrame(nextPos, false);
    if (state.playing) {
        state.playRafId = requestAnimationFrame(_playbackLoop);
    }
}

function startPlayback() {
    stopPlayback();
    if (!state.mission || !state.mission.steps_timeline || state.mission.steps_timeline.length <= 1) return;
    const maxIdx = state.mission.steps_timeline.length - 1;
    if (state.playbackPos >= maxIdx - 1e-4) {
        state.playbackPos = 0.0;
        state.currentStep = 0;
        state._syncedStepGuard = 0;
        updatePlaybackFrame(0.0, true);
    }
    state.playing = true;
    state.playLastTs = performance.now();
    state.lastAnimDt = 0.0;
    document.getElementById("btn-play-pause").innerHTML = '<i class="fa-solid fa-pause"></i>';
    state.playRafId = requestAnimationFrame(_playbackLoop);
}

function stopPlayback() {
    state.playing = false;
    state.playLastTs = null;
    state.lastAnimDt = 0.0;
    if (state.playRafId !== null) {
        cancelAnimationFrame(state.playRafId);
        state.playRafId = null;
    }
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
    const btnFollow = document.getElementById("btn-camera-follow");
    const allBtns = [btnTop, btnSide, btn3D, btnFollow].filter(Boolean);
    const setActive = b => allBtns.forEach(x => x.classList.toggle("active", x === b));

    const center = () => {
        const b = (state.world && state.world.bounds) || [0, 200, 0, 200, 0, 100];
        return [0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.35 * (b[4] + b[5]), b[1] - b[0]];
    };

    btnTop.addEventListener("click", () => {
        state.cameraMode = "top";
        setActive(btnTop);
        const [cx, cy, , span] = center();
        camera.position.set(cx, span * 1.55, cy);
        controls.target.set(cx, 0, cy);
        requestRender(10);
    });
    btnSide.addEventListener("click", () => {
        state.cameraMode = "side";
        setActive(btnSide);
        const [cx, cy, cz, span] = center();
        camera.position.set(cx, cz, cy + span * 1.45);
        controls.target.set(cx, cz, cy);
        requestRender(10);
    });
    btn3D.addEventListener("click", () => {
        state.cameraMode = "3d";
        setActive(btn3D);
        const [cx, cy, cz, span] = center();
        camera.position.set(cx - span * 0.95, span * 0.95, cy - span * 0.95);
        controls.target.set(cx, cz, cy);
        requestRender(10);
    });
    if (btnFollow) {
        btnFollow.addEventListener("click", () => {
            state.cameraMode = "follow";
            setActive(btnFollow);
            updatePlaybackFrame();
            requestRender(10);
        });
    }
}

function exportActiveJson() {
    const payload = (state.compareMode && state.comparisonResults && state.comparisonResults.length > 0)
        ? { exported_mode: "compare", preset: state.preset, scenario_mode: state.scenarioMode, seed: state.seed, comparisons: state.comparisonResults }
        : (state.mission ? { exported_mode: "single_mission", preset: state.preset, scenario_mode: state.scenarioMode, seed: state.seed, mission: state.mission } : null);
    if (!payload) return;
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `aeroplan_${state.numUavs}uav_${state.scenarioMode}_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------------------------------------------------------------------
// EVENT BINDINGS
// ---------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", async () => {
    initThreeScene();
    setupCameraButtons();
    await fetchPresetsAndWorld();

    document.getElementById("preset-selector").addEventListener("change", async e => {
        if (await loadWorld(e.target.value)) await runPlanAndSimulate();
    });
    document.getElementById("scenario-mode-selector").addEventListener("change", async () => {
        const curPreset = document.getElementById("preset-selector")?.value || state.preset;
        if (await loadWorld(curPreset)) await runPlanAndSimulate();
    });
    const uavCntEl = document.getElementById("uavCountSelector");
    if (uavCntEl) {
        uavCntEl.addEventListener("change", async () => {
            const curPreset = document.getElementById("preset-selector")?.value || state.preset;
            if (await loadWorld(curPreset)) await runPlanAndSimulate();
        });
    }
    const seedInputEl = document.getElementById("inSeed");
    if (seedInputEl) {
        seedInputEl.addEventListener("change", async () => {
            const curPreset = document.getElementById("preset-selector")?.value || state.preset;
            if (await loadWorld(curPreset)) await runPlanAndSimulate();
        });
    }
    document.getElementById("diagSingleToggle").addEventListener("change", async () => {
        const curPreset = document.getElementById("preset-selector")?.value || state.preset;
        if (await loadWorld(curPreset)) await runPlanAndSimulate();
    });
    document.getElementById("inResidualWeight").addEventListener("input", e => {
        document.getElementById("resWLabel").textContent = Number(e.target.value).toFixed(2);
    });
    document.getElementById("planner-selector").addEventListener("change", async e => {
        const chosen = e.target.value;
        state.activePlanner = chosen;
        refreshCheckpointSelector(chosen);
        await runPlanAndSimulate();
    });
    document.getElementById("checkpointSelect").addEventListener("change", async e => {
        const curPlanner = document.getElementById("planner-selector").value;
        if (RL_IDS.has(curPlanner)) {
            if (e.target.value) state.compareCheckpointPaths[curPlanner] = e.target.value;
            else delete state.compareCheckpointPaths[curPlanner];
        }
        await runPlanAndSimulate();
    });

    ["chkSafetyFilter", "env-x-min", "env-x-max", "env-y-min", "env-y-max", "env-z-min", "env-z-max",
     "inRegionSize", "inVoxelRes", "inSensingRadius"].forEach(id => {
        document.getElementById(id).addEventListener("change", () => {
            saveCurrentEndpointInputs();
            if (id === "inSensingRadius") {
                syncSensingLabels(parseFloat(document.getElementById("inSensingRadius").value) || 25.0);
            }
            renderWorldEntities();
            invalidateMission("Parameter edited — click Plan & Fly to recompute.");
        });
    });

    ["lyrExecPath", "chkFullPreview", "lyrRegions", "lyrPortals", "chkSpline", "lyrSensing", "lyrSafeBubble", "lyrConflicts", "lyrVectors", "chk-show-path", "chk-show-explored"].forEach(id => {
        const el = document.getElementById(id);
        if (el) {
            el.addEventListener("change", () => {
                renderMissionPaths();
                if (state.compareMode) renderCompareOverlays();
                updatePlaybackFrame(state.playbackPos);
            });
        }
    });
    const chkOverlay = document.getElementById("chkCompareOverlay3D");
    if (chkOverlay) {
        chkOverlay.addEventListener("change", () => renderCompareOverlays());
    }

    document.getElementById("chk-show-halos").addEventListener("change", e => {
        for (const h of haloMeshes) {
            h.visible = e.target.checked;
            h.material.opacity = e.target.checked ? 0.25 : 0.0;
        }
        requestRender(0);
    });

    document.getElementById("btn-plan-run").addEventListener("click", runPlanAndSimulate);
    document.getElementById("btn-compare-all").addEventListener("click", () => runCompareAll(false));
    document.getElementById("btn-open-compare").addEventListener("click", () => runCompareAll(true));
    document.getElementById("btn-run-all-benchmarks").addEventListener("click", () => runCompareAll(true));
    document.getElementById("btn-close-modal").addEventListener("click", () => { document.getElementById("compare-modal").style.display = "none"; });
    document.getElementById("btnCloseCompareFooter").addEventListener("click", () => { document.getElementById("compare-modal").style.display = "none"; });
    document.getElementById("btn-export-json").addEventListener("click", exportActiveJson);
    const btnExportTop = document.getElementById("btn-export-mission");
    if (btnExportTop) btnExportTop.addEventListener("click", exportActiveJson);

    document.getElementById("btn-play-pause").addEventListener("click", () => state.playing ? stopPlayback() : startPlayback());
    document.getElementById("btnStepBack").addEventListener("click", () => {
        stopPlayback();
        const cur = Number(state.playbackPos) || 0;
        const frac = cur - Math.floor(cur);
        const prev = frac > 0.05 ? Math.floor(cur) : Math.max(0, Math.floor(cur) - 1);
        state.playbackPos = prev;
        updatePlaybackFrame(prev);
    });
    document.getElementById("btnStepFwd").addEventListener("click", () => {
        stopPlayback();
        const maxIdx = (state.mission && state.mission.steps_timeline) ? Math.max(0, state.mission.steps_timeline.length - 1) : 0;
        const cur = Number(state.playbackPos) || 0;
        const next = Math.min(maxIdx, Math.floor(cur + 1e-6) + 1);
        state.playbackPos = next;
        updatePlaybackFrame(next);
    });
    document.getElementById("btn-reset-sim").addEventListener("click", () => {
        stopPlayback();
        state.playbackPos = 0.0;
        updatePlaybackFrame(0.0);
    });
    document.getElementById("timeline-slider").addEventListener("input", e => {
        stopPlayback();
        const val = parseFloat(e.target.value) || 0;
        state.playbackPos = val;
        updatePlaybackFrame(val);
    });
    document.getElementById("speedSelect").addEventListener("change", () => {
        if (state.playing) {
            state.playLastTs = null;
        }
    });

    document.getElementById("btn-update-endpoints").addEventListener("click", () => {
        saveCurrentEndpointInputs();
        renderWorldEntities();
        runPlanAndSimulate();
    });

    document.getElementById("btn-random-endpoints").addEventListener("click", async () => {
        abortPlanningRequest();
        const reqSeq = ++state.planRequestSeq;
        const seedEl = document.getElementById("inSeed");
        if (seedEl) {
            state.seed = (parseInt(seedEl.value, 10) || 42) + 7;
            seedEl.value = state.seed;
        }
        setBusy(true, "Randomizing...");
        let triggeredRun = false;
        try {
            const res = await fetch("/api/random_endpoints", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(buildPlanPayload()),
            });
            const data = await res.json();
            if (reqSeq !== state.planRequestSeq) return;
            if (data.starts && data.starts.length > 0) {
                state.world.starts = data.starts;
                state.world.goals = data.goals;
                syncEndpointInputs();
                renderWorldEntities();
                triggeredRun = true;
                await runPlanAndSimulate();
            } else if (data.error) {
                clearMissionState("ERROR", "tag-danger", null, false, state.activePlanner);
                showMessages(data.error);
            }
        } catch (err) {
            clearMissionState("ERROR", "tag-danger", null, false, state.activePlanner);
            showMessages(`Randomize failed: ${err.message || err}`);
        } finally {
            if (!triggeredRun && reqSeq === state.planRequestSeq) {
                setBusy(false);
            }
        }
    });

    document.getElementById("btn-reset-world").addEventListener("click", async () => {
        if (await loadWorld(state.preset)) await runPlanAndSimulate();
    });

    document.getElementById("btn-add-cylinder").addEventListener("click", () => {
        if (!state.world) return;
        const [x0, x1, y0, y1] = state.world.bounds;
        const cx = Math.round(x0 + 0.25 * (x1 - x0) + Math.random() * 0.5 * (x1 - x0));
        const cy = Math.round(y0 + 0.25 * (y1 - y0) + Math.random() * 0.5 * (y1 - y0));
        state.world.obstacles.push({ type: "cylinder", cx, cy, radius: 10, height: 65, enabled: true });
        updateObstacleListUI();
        renderWorldEntities();
        invalidateMission("Cylinder added — click Plan & Fly to recompute.");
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
        invalidateMission("Sphere added — click Plan & Fly to recompute.");
    });

    await runPlanAndSimulate();
});
