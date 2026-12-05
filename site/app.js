import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const LEGS = ["FL", "FR", "RL", "RR"];
const COLORS = ["#e4572e", "#3fa7ff", "#f3a712", "#17bebb"];
const FOOT_R = 0.02;
const state = { data: null, k: 0, playing: true, speed: 1, simTime: 0, last: performance.now(), charts: {}, results: null };

// ------------------------------------------------------------------ three.js scene
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const viewer = $("viewer");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
viewer.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xcfd8e3);
scene.fog = new THREE.Fog(0xcfd8e3, 6, 16);
const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
camera.position.set(0.9, -1.4, 0.75);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 0.25);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8899aa, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(2, -2, 4);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3, near: 0.1, far: 12 });
scene.add(sun, sun.target);

const groundTex = (() => {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const g = c.getContext("2d");
  g.fillStyle = "#d4d9df"; g.fillRect(0, 0, 256, 256);
  g.fillStyle = "#c2c8d0"; g.fillRect(0, 0, 128, 128); g.fillRect(128, 128, 128, 128);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(40, 40);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
})();
const ground = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshStandardMaterial({ map: groundTex, roughness: 0.95 }));
ground.receiveShadow = true;
scene.add(ground);

const mat = (c, o = {}) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.55, metalness: 0.15, ...o });
const robot = new THREE.Group();
scene.add(robot);
const trunk = new THREE.Group();
const body = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.12, 0.1), mat(0xf2711c));
body.castShadow = true;
const lid = new THREE.Mesh(new THREE.BoxGeometry(0.21, 0.1, 0.02), mat(0x1d1f26));
lid.position.z = 0.055;
const eye = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.085, 0.04), mat(0x1aa0e6, { emissive: 0x0a4d70 }));
eye.position.set(0.19, 0, 0.01);
trunk.add(body, lid, eye);
robot.add(trunk);

const unitCyl = new THREE.CylinderGeometry(1, 1, 1, 16);
unitCyl.rotateX(Math.PI / 2); // axis along z
const segs = [], joints = [], feet = [];
for (let i = 0; i < 4; i++) {
  const radii = [0.03, 0.022, 0.014];
  const cols = [0x1d1f26, 0x2e3440, 0x4c566a];
  segs.push(radii.map((r, j) => {
    const m = new THREE.Mesh(unitCyl, mat(cols[j]));
    m.scale.set(r, r, 1);
    m.castShadow = true;
    robot.add(m);
    return m;
  }));
  joints.push([0, 1, 2].map((j) => {
    const m = new THREE.Mesh(new THREE.SphereGeometry(j === 0 ? 0.04 : 0.032, 16, 12), mat(0x16181d));
    robot.add(m);
    return m;
  }));
  const f = new THREE.Mesh(new THREE.SphereGeometry(FOOT_R, 16, 12), mat(0x111111));
  f.castShadow = true;
  robot.add(f);
  feet.push(f);
}
const zAxis = new THREE.Vector3(0, 0, 1);
function placeSegment(mesh, a, b) {
  const d = new THREE.Vector3().subVectors(b, a);
  const len = d.length();
  mesh.position.copy(a).addScaledVector(d, 0.5);
  mesh.scale.z = Math.max(len, 1e-4);
  mesh.quaternion.setFromUnitVectors(zAxis, d.normalize());
}

const arrows = COLORS.map((c) => {
  const a = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 0.1, c, 0.04, 0.025);
  scene.add(a);
  return a;
});
const polyLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x0c7c59, linewidth: 2 }));
const polyFill = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color: 0x17bebb, transparent: true, opacity: 0.25, side: THREE.DoubleSide }));
const comDot = new THREE.Mesh(new THREE.SphereGeometry(0.018, 12, 8), new THREE.MeshBasicMaterial({ color: 0xd7263d }));
const comLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineDashedMaterial({ color: 0xd7263d, dashSize: 0.02, gapSize: 0.015 }));
scene.add(polyLine, polyFill, comDot, comLine);
const footholdMarks = COLORS.map((c) => {
  const m = new THREE.Mesh(new THREE.RingGeometry(0.018, 0.03, 20), new THREE.MeshBasicMaterial({ color: c, side: THREE.DoubleSide }));
  scene.add(m);
  return m;
});
const trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x29335c }));
scene.add(trail);
const pushArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.4, 0xd7263d, 0.1, 0.06);
scene.add(pushArrow);
let worldExtras = new THREE.Group();
scene.add(worldExtras);

function resize() {
  const w = viewer.clientWidth, h = viewer.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();

// ------------------------------------------------------------------ data loading
async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

function buildWorld(d) {
  scene.remove(worldExtras);
  worldExtras = new THREE.Group();
  for (const b of d.obstacles) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(2 * b.hx, 2 * b.hy, 2 * b.hz), mat(d.scene === "nav" ? 0x5a6b7d : 0x8e9aab, { roughness: 0.9 }));
    m.position.set(b.x, b.y, b.z);
    m.rotation.set(0, b.pitch || 0, b.yaw || 0);
    m.castShadow = m.receiveShadow = true;
    worldExtras.add(m);
  }
  if (d.extra && d.extra.path) {
    const pts = d.extra.path.map((p) => new THREE.Vector3(p[0], p[1], 0.005));
    worldExtras.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0xe4572e })));
    const g = d.extra.goal;
    const goal = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 0.01, 24).rotateX(Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xe4572e }));
    goal.position.set(g[0], g[1], 0.006);
    worldExtras.add(goal);
  }
  scene.add(worldExtras);
}

const V = (a) => new THREE.Vector3(a[0], a[1], a[2]);

// three.js r170 cannot resize an existing position buffer in setFromPoints (it warns, then
// throws when the point count changes), so line geometries get a fresh buffer every update.
function setLinePoints(obj, pts) {
  obj.geometry.dispose();
  obj.geometry = new THREE.BufferGeometry().setFromPoints(pts);
}

function hull(pts) {
  const p = pts.map((q) => [q[0], q[1]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (const q of p.slice().reverse()) { while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

function setFrame(k) {
  const d = state.data;
  if (!d) return;
  k = Math.max(0, Math.min(d.t.length - 1, k));
  state.k = k;
  const q = d.quat[k];
  trunk.position.set(...d.pos[k]);
  trunk.quaternion.set(q[1], q[2], q[3], q[0]);
  const P = d.points[k];
  for (let i = 0; i < 4; i++) {
    const pts = [0, 1, 2, 3].map((j) => V(P[4 * i + j]));
    for (let j = 0; j < 3; j++) placeSegment(segs[i][j], pts[j], pts[j + 1]);
    for (let j = 0; j < 3; j++) joints[i][j].position.copy(pts[j]);
    feet[i].position.copy(pts[3]);
  }
  const show = (id) => $(id).checked;
  const groundZ = [];
  const stance = [];
  for (let i = 0; i < 4; i++) {
    const f = d.grf[k][i];
    const mag = Math.hypot(...f);
    const foot = V(P[4 * i + 3]);
    arrows[i].visible = show("t-forces") && mag > 2;
    if (arrows[i].visible) {
      arrows[i].position.copy(foot).add(new THREE.Vector3(0, 0, -FOOT_R));
      arrows[i].setDirection(V(f).normalize());
      arrows[i].setLength(Math.max(mag * 0.0025, 0.05), 0.04, 0.025);
    }
    if (d.contact[k][i]) { stance.push(P[4 * i + 3]); groundZ.push(P[4 * i + 3][2] - FOOT_R); }
    const fh = d.foothold[k][i];
    footholdMarks[i].visible = show("t-foothold") && !d.contact[k][i] && fh[0] !== 0;
    footholdMarks[i].position.set(fh[0], fh[1], fh[2] - FOOT_R + 0.004);
  }
  const gz = groundZ.length ? groundZ.reduce((a, b) => a + b, 0) / groundZ.length + 0.004 : 0.004;
  const h = hull(stance);
  const polyOn = show("t-poly") && h.length >= 2;
  polyLine.visible = polyFill.visible = comDot.visible = comLine.visible = polyOn;
  if (polyOn) {
    const ring = h.concat([h[0]]).map((p) => new THREE.Vector3(p[0], p[1], gz));
    setLinePoints(polyLine, ring);
    if (h.length >= 3) {
      const shape = new THREE.Shape(h.map((p) => new THREE.Vector2(p[0], p[1])));
      polyFill.geometry.dispose();
      polyFill.geometry = new THREE.ShapeGeometry(shape);
      polyFill.position.z = gz - 0.001;
      polyFill.visible = true;
    } else polyFill.visible = false;
    const c = d.com[k];
    comDot.position.set(c[0], c[1], gz);
    setLinePoints(comLine, [new THREE.Vector3(c[0], c[1], c[2]), new THREE.Vector3(c[0], c[1], gz)]);
    comLine.computeLineDistances();
  }
  trail.visible = show("t-trail");
  if (trail.visible) setLinePoints(trail, d.pos.slice(0, k + 1).filter((_, j) => j % 2 === 0).map((p) => new THREE.Vector3(p[0], p[1], 0.003)));
  const pu = d.push[k];
  const pm = Math.hypot(...pu);
  pushArrow.visible = pm > 1;
  if (pushArrow.visible) {
    const dir = V(pu).normalize();
    pushArrow.position.copy(V(d.pos[k])).addScaledVector(dir, -0.55);
    pushArrow.setDirection(dir);
  }
  if (show("t-follow")) {
    const target = V(d.pos[k]);
    const delta = new THREE.Vector3().subVectors(target, controls.target);
    controls.target.add(delta);
    camera.position.add(delta);
  }
  const t = d.t[k];
  $("clock").textContent = `${t.toFixed(2)} s`;
  $("timeline").value = Math.round((1000 * k) / (d.t.length - 1));
  const c = d.cmd[k], v = d.vel_body[k];
  const nst = d.contact[k].reduce((a, b) => a + b, 0);
  $("hud").innerHTML = `<b>${d.name}</b> &nbsp; t = ${t.toFixed(2)} s<br>` +
    `cmd v<sub>x</sub> ${c[0].toFixed(2)} &middot; actual ${v[0].toFixed(2)} m/s<br>` +
    `cmd v<sub>y</sub> ${c[1].toFixed(2)} &middot; actual ${v[1].toFixed(2)} m/s<br>` +
    `yaw rate ${c[2].toFixed(2)} &middot; ${d.omega_z[k].toFixed(2)} rad/s<br>` +
    `height ${d.z[k].toFixed(3)} m &middot; feet down ${nst}<br>` +
    `contacts ${LEGS.map((n, i) => `<span style="color:${d.contact[k][i] ? COLORS[i] : "#555"}">${n}</span>`).join(" ")}`;
}

// ------------------------------------------------------------------ charts
const cursorPlugin = {
  id: "cursor",
  afterDatasetsDraw(chart) {
    if (!state.data || chart.config.options.noCursor) return;
    const x = chart.scales.x.getPixelForValue(state.data.t[state.k]);
    const { top, bottom } = chart.chartArea;
    const g = chart.ctx;
    g.save(); g.strokeStyle = "#f2711c"; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, top); g.lineTo(x, bottom); g.stroke(); g.restore();
  },
};
Chart.register(cursorPlugin);
Chart.defaults.color = "#9aa6bd";
Chart.defaults.borderColor = "rgba(255,255,255,0.07)";
Chart.defaults.font.size = 10;

function lineChart(id, datasets, opts = {}) {
  if (state.charts[id]) state.charts[id].destroy();
  const scales = { x: { type: "linear", title: { display: true, text: "time [s]" }, ticks: { maxTicksLimit: 8 } }, y: { title: { display: !!opts.y, text: opts.y } } };
  if (opts.y2) scales.y2 = { position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: opts.y2 } };
  state.charts[id] = new Chart($(id), {
    type: "line",
    data: { datasets },
    options: { animation: false, parsing: false, normalized: true, responsive: true, maintainAspectRatio: false,
      elements: { point: { radius: 0 }, line: { borderWidth: 1.4 } }, plugins: { legend: { labels: { boxWidth: 10 } }, tooltip: { enabled: false } }, scales,
      onClick: (e, _, chart) => { const t = chart.scales.x.getValueForPixel(e.x); seekTime(t); } },
  });
}
const series = (t, arr, label, color, extra = {}) => ({ label, borderColor: color, backgroundColor: color, data: t.map((x, i) => ({ x, y: arr[i] })), ...extra });

function buildCharts(d) {
  const t = d.t;
  lineChart("c-vel", [
    series(t, d.cmd.map((c) => c[0]), "cmd v_x", "#f2711c", { borderDash: [5, 3] }),
    series(t, d.vel_body.map((v) => v[0]), "v_x", "#3fa7ff"),
    series(t, d.cmd.map((c) => c[1]), "cmd v_y", "#c9a227", { borderDash: [5, 3] }),
    series(t, d.vel_body.map((v) => v[1]), "v_y", "#17bebb"),
    series(t, d.cmd.map((c) => c[2]), "cmd yaw rate", "#d7263d", { borderDash: [5, 3], yAxisID: "y2" }),
    series(t, d.omega_z, "yaw rate", "#ff8fa3", { yAxisID: "y2" }),
  ], { y: "m/s", y2: "rad/s" });
  lineChart("c-grf", LEGS.map((n, i) => series(t, d.grf.map((g) => g[i][2]), n, COLORS[i])), { y: "F_z [N]" });
  buildTau(d);
  lineChart("c-body", [
    series(t, d.rpy.map((r) => r[0]), "roll", "#3fa7ff"),
    series(t, d.rpy.map((r) => r[1]), "pitch", "#f3a712"),
    series(t, d.z, "height", "#e8ecf3", { yAxisID: "y2" }),
  ], { y: "deg", y2: "m" });
  lineChart("c-est", [
    series(t, d.vel.map((v) => v[0]), "true v_x", "#3fa7ff"),
    series(t, d.est_vel.map((v) => v[0]), "KF v_x", "#f2711c", { borderDash: [4, 3] }),
    series(t, d.vel.map((v) => v[1]), "true v_y", "#17bebb"),
    series(t, d.est_vel.map((v) => v[1]), "KF v_y", "#f3a712", { borderDash: [4, 3] }),
    series(t, d.z, "true z", "#e8ecf3", { yAxisID: "y2" }),
    series(t, d.est_z, "KF z", "#d7263d", { borderDash: [4, 3], yAxisID: "y2" }),
  ], { y: "m/s (world)", y2: "m" });
  buildTop(d);
}
function buildTau(d) {
  const i = Number($("leg").value);
  lineChart("c-tau", ["abd", "hip", "knee"].map((j, n) => series(d.t, d.tau.map((tt) => tt[3 * i + n]), `${LEGS[i]} ${j}`, ["#3fa7ff", "#f3a712", "#e4572e"][n])), { y: "N m" });
}
function buildTop(d) {
  if (state.charts["c-top"]) state.charts["c-top"].destroy();
  state.charts["c-top"] = new Chart($("c-top"), {
    type: "scatter",
    data: { datasets: [
      { label: "CoM path", data: d.com.map((c) => ({ x: c[0], y: c[1] })), showLine: true, borderColor: "#d7263d", pointRadius: 0, borderWidth: 1.2 },
      { label: "support polygon", data: [], showLine: true, borderColor: "#17bebb", backgroundColor: "rgba(23,190,187,.2)", fill: true, pointRadius: 3 },
      { label: "CoM now", data: [], pointRadius: 5, backgroundColor: "#f2711c" },
    ] },
    options: { animation: false, responsive: true, maintainAspectRatio: false, noCursor: true, plugins: { tooltip: { enabled: false } },
      scales: { x: { title: { display: true, text: "x [m]" } }, y: { title: { display: true, text: "y [m]" } } } },
  });
}
function updateTop() {
  const d = state.data, ch = state.charts["c-top"];
  if (!d || !ch) return;
  const k = state.k;
  const st = [];
  for (let i = 0; i < 4; i++) if (d.contact[k][i]) st.push(d.points[k][4 * i + 3]);
  const h = hull(st);
  ch.data.datasets[1].data = h.concat(h.length ? [h[0]] : []).map((p) => ({ x: p[0], y: p[1] }));
  ch.data.datasets[2].data = [{ x: d.com[k][0], y: d.com[k][1] }];
  const c = d.com[k];
  ch.options.scales.x.min = c[0] - 0.45; ch.options.scales.x.max = c[0] + 0.45;
  ch.options.scales.y.min = c[1] - 0.3; ch.options.scales.y.max = c[1] + 0.3;
  ch.update("none");
}

// ------------------------------------------------------------------ UI
function fmt(v, u = "", nd = 2) { return v === null || v === undefined ? "-" : `${Number(v).toFixed(nd)}${u}`; }
function showMetrics(m) {
  const items = [
    ["distance travelled", fmt(m.distance, " m")],
    ["velocity tracking RMSE", fmt(m.vel_rmse, " m/s", 3)],
    ["estimator velocity RMSE", fmt(m.est_vel_rmse, " m/s", 3)],
    ["estimator height RMSE", fmt(m.est_height_rmse * 1000, " mm", 1)],
    ["roll / pitch std", `${fmt(m.roll_std_deg, "", 1)} / ${fmt(m.pitch_std_deg, "°", 1)}`],
    ["peak joint torque", fmt(m.peak_torque, " N m", 1)],
    ["mean positive power", fmt(m.mean_power, " W", 1)],
    ["result", m.fallen ? "fell" : "stayed up"],
  ];
  if (m.reached_time) items.splice(1, 0, ["goal reached at", fmt(m.reached_time, " s", 1)]);
  $("metrics").innerHTML = items.map(([k, v]) => `<div class="metric"><b>${v}</b><span>${k}</span></div>`).join("");
}

async function loadScenario(name) {
  $("loading").style.display = "flex";
  const d = await getJSON(`data/${name}.json`);
  state.data = d;
  state.simTime = 0;
  buildWorld(d);
  buildCharts(d);
  showMetrics(d.metrics);
  $("desc").textContent = d.title;
  const vid = $("video");
  const media = state.results && state.results.media && state.results.media[name];
  if (media && media.mp4) { vid.src = `media/${media.mp4}`; vid.style.display = "block"; } else vid.style.display = "none";
  const p0 = V(d.pos[0]);
  controls.target.copy(p0);
  camera.position.copy(p0).add(d.scene === "nav" ? new THREE.Vector3(-1.2, -2.6, 2.2) : new THREE.Vector3(0.8, -1.3, 0.55));
  setFrame(0);
  $("loading").style.display = "none";
}

function seekTime(t) {
  const d = state.data;
  if (!d) return;
  state.simTime = Math.max(0, Math.min(t, d.t[d.t.length - 1]));
  setFrame(Math.round(state.simTime * d.hz));
  updateTop();
  Object.values(state.charts).forEach((c) => c.draw());
}

let lastChart = 0;
function loop(now) {
  // schedule first: an exception in one frame must never freeze playback
  requestAnimationFrame(loop);
  const dt = Math.min(0.1, (now - state.last) / 1000);
  state.last = now;
  const d = state.data;
  try {
  if (d && state.playing) {
    state.simTime += dt * state.speed;
    const tEnd = d.t[d.t.length - 1];
    if (state.simTime > tEnd) state.simTime = 0;
    setFrame(Math.round(state.simTime * d.hz));
    if (now - lastChart > 90) {
      lastChart = now;
      updateTop();
      for (const [id, c] of Object.entries(state.charts)) if (id !== "c-top") c.draw();
    }
  }
  controls.update();
  renderer.render(scene, camera);
  } catch (e) {
    state.errors = (state.errors || 0) + 1;
    if (state.errors < 5) console.error("frame error", e);
  }
}

function renderCalc(calc) {
  const order = ["params", "statics", "gait", "stability", "cycle", "validation", "actuator"];
  const cell = (v) => (typeof v === "number" ? (Math.abs(v) >= 100 ? v.toFixed(1) : Number(v.toPrecision(4))) : v === true ? "yes" : v === false ? "no" : v);
  $("calc-tables").innerHTML = order.filter((k) => calc.tables[k]).map((k) => {
    const t = calc.tables[k];
    const head = `<tr>${t.header.map((h) => `<th>${h}</th>`).join("")}</tr>`;
    const rows = t.rows.map((r) => `<tr>${r.map((v) => `<td>${cell(v)}</td>`).join("")}</tr>`).join("");
    const note = t.note ? `<p class="note">${t.note.replace(/\*\*/g, "").replace(/```[\s\S]*?```/g, "")}</p>` : "";
    return `<h3>${t.title}</h3><div class="tbl"><table>${head}${rows}</table></div>${note}`;
  }).join("");
}

function htmlTable(cols, rows) {
  const esc = (v) => String(v).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
  const head = `<tr>${cols.map((c) => `<th>${c[1]}</th>`).join("")}</tr>`;
  const body = rows.map((r) => `<tr>${cols.map(([k, , f]) => {
    const v = r[k];
    if (typeof f === "function") return f(v, r);
    if (v === true) return "<td>yes</td>";
    if (v === false) return '<td class="bad">no</td>';
    if (typeof v === "number") return `<td class="num">${f !== undefined ? v.toFixed(f) : Number(v.toPrecision(4))}</td>`;
    return `<td>${v === null || v === undefined ? "-" : esc(v)}</td>`;
  }).join("")}</tr>`).join("");
  return `<div class="tbl"><table>${head}${body}</table></div>`;
}

function renderHardware(hw) {
  const a = hw.actuator, p = hw.power, t = hw.bom_totals;
  const card = (v, l) => `<div class="metric"><b>${v}</b><span>${l}</span></div>`;
  $("hw-key").innerHTML = [
    card("RO80 KV105 + 9:1", "actuator: CubeMars frameless motor, 2-stage planetary, moteus r4.11"),
    card(`${a.peak_torque.toFixed(1)} Nm`, `joint peak (${a.phase_current_for_sim_peak.toFixed(0)} A phase for 33.5 Nm)`),
    card(`${a.no_load_speed_min.toFixed(1)} rad/s`, "joint no-load speed at the 24 V empty pack"),
    card("8S 5000 mAh", "HRB LiPo, 148 Wh, 24.0-33.6 V"),
    card(`${p.runtime_mission_min.toFixed(0)} min`, `runtime at ${p.p_mission_avg.toFixed(0)} W mission average`),
    card(`${p.i_bus_peak.toFixed(0)} A`, `peak battery current (${p.p_peak.toFixed(0)} W at 24 V)`),
    card(`${(100 * hw.can.load_1khz).toFixed(0)} %`, "CAN-FD load per leg bus at 1 kHz"),
    card(`$${Math.round(t.usd).toLocaleString("en-US")}`, `BOM total = INR ${Math.round(t.inr).toLocaleString("en-IN")} (${t.fx_date})`),
  ].join("");
  const sims = Object.entries(hw.hw_sim ? hw.hw_sim.metrics : {}).map(([k, v]) => ({ scenario: k, ...v }));
  const bomRows = hw.bom.map((r) => ({ ...r, link: r.url }));
  $("hw-tables").innerHTML =
    "<h3>Integrated actuator vs DIY (8S bus)</h3>" +
    htmlTable([["option", "Option"], ["price_usd", "USD/joint", 0], ["mass_kg", "kg", 3], ["peak_torque", "Peak Nm", 1],
      ["no_load_speed_8s", "No-load rad/s", 1], ["reflected_inertia", "Refl. inertia kg m²", 4], ["meets_torque", "Torque ok"], ["meets_speed", "Speed ok"]], hw.trade) +
    "<h3>Closed-loop check: every scenario re-run with the real motor inertia, torque-speed limit at 24 V and retuned swing gains</h3>" +
    htmlTable([["scenario", "Scenario"], ["fallen", "Fell", (v) => `<td${v ? ' class="bad"' : ""}>${v ? "yes" : "no"}</td>`], ["distance", "Distance m", 2],
      ["peak_torque", "Peak Nm", 1], ["peak_joint_speed", "Peak rad/s", 1]], sims) +
    "<h3>Power budget from the simulation logs</h3>" +
    htmlTable([["scenario", "Scenario"], ["p_avg", "Avg W", 0], ["p_peak", "Peak W", 0], ["i_bus_peak_min_v", "Peak A at 24 V", 1],
      ["i_leg_peak_min_v", "Leg peak A", 1], ["i_phase_peak", "Phase peak A", 1], ["peak_regen_w", "Regen peak W", 0], ["runtime_min", "Runtime min", 0]], hw.power_rows || []) +
    "<h3>Wire sizing (2 % drop at peak, ampacity ≥ 1.25 × continuous)</h3>" +
    htmlTable([["segment", "Segment"], ["length_m", "m", 2], ["i_cont", "Cont. A", 1], ["i_peak", "Peak A", 1], ["awg", "AWG", 0], ["drop_pct", "Drop %", 2]], Object.values(hw.wires)) +
    "<h3>CAN-FD bus load (24-byte command + reply per servo per cycle)</h3>" +
    htmlTable([["buses", "Buses", 0], ["servos_per_bus", "Servos/bus", 0], ["rate_hz", "Hz", 0], ["load", "Load", (v) => `<td class="num">${(100 * v).toFixed(1)} %</td>`], ["ok", "≤ 70 %"]], hw.can_table) +
    `<h3>Bill of materials (approximate prices, ${t.fx_date}; INR at ${t.usd_inr.toFixed(2)}/USD)</h3>` +
    htmlTable([["group", "Group"], ["part", "Part"], ["qty", "Qty", 0], ["unit_usd", "Unit USD", 2], ["total_usd", "Total USD", 2],
      ["link", "Vendor", (v, r) => `<td>${v ? `<a href="${v}" target="_blank" rel="noopener">${r.vendor}</a>` : r.vendor}</td>`], ["price_basis", "Basis"]], bomRows) +
    `<p class="note">Total $${t.usd.toFixed(2)} = INR ${Math.round(t.inr).toLocaleString("en-IN")}; $${t.estimated_usd.toFixed(0)} of it is estimated (custom-machined parts).
     Download: <a href="hardware/bom.csv">bom.csv</a> &middot; <a href="hardware/harness.csv">harness.csv</a> &middot; <a href="hardware/hardware.json">hardware.json</a></p>`;
}

function renderGallery() {
  const imgs = ["tour_velocity", "trot_velocity", "trot_gait", "estimator_estimator", "walk_support", "push_attitude", "navigate_map", "torque_speed", "calc_trot_cycle", "slope_attitude", "turn_velocity", "trot_torques"];
  $("gallery").innerHTML = imgs.map((n) => `<a href="plots/${n}.png" target="_blank"><img loading="lazy" src="plots/${n}.png" alt="${n}" onerror="this.parentElement.remove()"></a>`).join("");
}

async function init() {
  try {
    state.results = await getJSON("results.json");
  } catch (e) {
    $("loading").textContent = "No simulation data found. Run `quadlab build-site`.";
    return;
  }
  const sel = $("scenario");
  for (const s of state.results.scenarios) sel.add(new Option(`${s.name}: ${s.title.split(":")[0]}`, s.name));
  const want = new URLSearchParams(location.search).get("s");
  if (want && state.results.scenarios.some((s) => s.name === want)) sel.value = want;
  $("gen").textContent = state.results.generated ? `(${state.results.generated})` : "";
  sel.onchange = () => loadScenario(sel.value);
  $("play").onclick = () => { state.playing = !state.playing; $("play").textContent = state.playing ? "Pause" : "Play"; };
  $("speed").onchange = (e) => { state.speed = Number(e.target.value); };
  $("timeline").oninput = (e) => { const d = state.data; if (d) seekTime((Number(e.target.value) / 1000) * d.t[d.t.length - 1]); };
  $("leg").onchange = () => state.data && buildTau(state.data);
  window.addEventListener("keydown", (e) => { if (e.code === "Space" && e.target === document.body) { e.preventDefault(); $("play").click(); } });
  renderGallery();
  getJSON("calc.json").then(renderCalc).catch(() => {});
  getJSON("hardware/hardware.json").then(renderHardware).catch((e) => { $("hw-tables").textContent = "Hardware data not built."; console.warn(e); });
  await loadScenario(sel.value);
}

requestAnimationFrame(loop);
init();
