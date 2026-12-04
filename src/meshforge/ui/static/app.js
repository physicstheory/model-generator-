import * as THREE from "three";
import { OrbitControls } from "/static/vendor/OrbitControls.js";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const api = async (path, opts) => {
  const r = await fetch("/api" + path, opts && opts.body ? { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(opts.body) } : undefined);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
};
const toast = (msg, kind = "") => { const t = Object.assign(document.createElement("div"), { className: "toast " + kind, textContent: msg }); $("#toasts").append(t); setTimeout(() => t.remove(), 5200); };
const busy = (msg) => { $("#busy").classList.toggle("on", !!msg); if (msg) $("#busyMsg").textContent = msg; };
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const S = { info: null, assets: [], id: null, st: null, geo: null, rig: null, heat: null, hmCh: "ao", mode: "shaded", plan: null, tab: "overview", profile: "game_prop", stamp: Date.now() };
const ZONES = [["base", "Base"], ["exposed_top", "Exposed top"], ["crevice", "Crevice"], ["edge_wear", "Edge wear"], ["flat_body", "Flat body"]];
const rgb2hex = (c) => "#" + c.map((x) => Math.round(x).toString(16).padStart(2, "0")).join("");
const hex2rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

// ---------------------------------------------------------------- 3D viewport
const vp = $("#viewport");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
vp.append(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(38, 1, 0.01, 100);
camera.position.set(1.6, 1.2, 2.2);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.dampingFactor = 0.08;
scene.add(new THREE.HemisphereLight(0xcfd6ff, 0x1a1530, 0.9));
const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(2, 3, 2.5); scene.add(key);
const rim = new THREE.DirectionalLight(0x7c6cff, 1.4); rim.position.set(-3, 1.5, -2); scene.add(rim);
{ // soft studio environment so metals read as metal
  const c = document.createElement("canvas"); c.width = 4; c.height = 256;
  const g = c.getContext("2d"), gr = g.createLinearGradient(0, 0, 0, 256);
  gr.addColorStop(0, "#9aa6ff"); gr.addColorStop(0.5, "#3b4060"); gr.addColorStop(1, "#14161f"); g.fillStyle = gr; g.fillRect(0, 0, 4, 256);
  const env = new THREE.Scene(); env.add(new THREE.Mesh(new THREE.SphereGeometry(10, 32, 16), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), side: THREE.BackSide })));
  const l = new THREE.Mesh(new THREE.PlaneGeometry(6, 3), new THREE.MeshBasicMaterial({ color: 0xffffff })); l.position.set(0, 7, 3); l.lookAt(0, 0, 0); env.add(l);
  const pm = new THREE.PMREMGenerator(renderer); scene.environment = pm.fromScene(env, 0.04).texture;
}
const grid = new THREE.GridHelper(4, 40, 0x3a4060, 0x20253a); grid.material.transparent = true; grid.material.opacity = 0.55; scene.add(grid);
const disc = new THREE.Mesh(new THREE.CircleGeometry(1.2, 64).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0x7c6cff, transparent: true, opacity: 0.06 })); disc.position.y = 0.001; scene.add(disc);
const holder = new THREE.Group(); scene.add(holder);
const skel = new THREE.Group(); scene.add(skel); skel.visible = false;
let meshObj = null, wireObj = null;

function resize() { const { clientWidth: w, clientHeight: h } = vp; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
new ResizeObserver(resize).observe(vp); resize();
(function loop() { controls.update(); renderer.render(scene, camera); requestAnimationFrame(loop); })();
window.__mf = { renderer, scene, camera, S }; // handy for debugging / tests

const b64f32 = (s) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); };
function buildGeometry(m) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(b64f32(m.pos), 3));
  g.setAttribute("normal", new THREE.BufferAttribute(b64f32(m.nrm), 3));
  g.setAttribute("uv", new THREE.BufferAttribute(b64f32(m.uv), 2));
  g.computeBoundingSphere(); return g;
}
function frame(bounds, instant) {
  const [lo, hi] = bounds, c = lo.map((v, i) => (v + hi[i]) / 2), r = Math.max(...hi.map((v, i) => v - lo[i])) * 0.5;
  controls.target.set(...c);
  const d = r / Math.tan((camera.fov * Math.PI) / 360) * 1.9;
  const dir = instant ? new THREE.Vector3(0.65, 0.4, 0.9).normalize() : camera.position.clone().sub(controls.target).normalize();
  camera.position.copy(controls.target).addScaledVector(dir, d);
}
const loadTex = (url, srgb) => new Promise((res) => new THREE.TextureLoader().load(url, (t) => { if (srgb) t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; res(t); }, undefined, () => res(null)));
const checker = (() => { const c = document.createElement("canvas"); c.width = c.height = 512; const g = c.getContext("2d");
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) { g.fillStyle = (x + y) & 1 ? "#6e63ff" : "#22d3ee"; g.fillRect(x * 32, y * 32, 32, 32); }
  g.fillStyle = "#fff"; g.font = "bold 40px sans-serif"; for (let i = 0; i < 3; i++) for (let j = 0; j < 2; j++) g.fillText("+XYZ"[i + 1] + (j ? "-" : "+"), 512 / 3 * i + 20, 512 / 2 * (1 - j) - 20 * 0 + 60 * (1 - j) + 0);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t; })();
const RAMP = ["#0d0887", "#46039f", "#7201a8", "#9c179e", "#bd3786", "#d8576b", "#ed7953", "#fb9f3a", "#fdca26", "#f0f921"];
function heatCanvas(ascii) {
  const rows = ascii.split("\n"), n = rows.length, c = document.createElement("canvas"); c.width = c.height = n; const g = c.getContext("2d");
  g.fillStyle = "#07080d"; g.fillRect(0, 0, n, n);
  rows.forEach((r, y) => [...r].forEach((ch, x) => { const i = " .:-=+*#%@".indexOf(ch); if (i >= 0) { g.fillStyle = RAMP[i]; g.fillRect(x, y, 1, 1); } }));
  return c;
}

async function applyMode() {
  if (!meshObj) return;
  const st = S.st, flags = st?.flags || {}, t = `?t=${S.stamp}`;
  const mat = meshObj.material; ["map", "roughnessMap", "metalnessMap", "normalMap"].forEach((k) => { mat[k] = null; });
  mat.wireframe = false; mat.color.set(0xffffff); mat.roughness = 0.6; mat.metalness = 0; mat.emissive.set(0x000000); mat.emissiveMap = null;
  if (S.mode === "shaded" || S.mode === "wire") {
    if (flags.textured) {
      const [a, r, m, nrm] = await Promise.all(["albedo", "roughness", "metallic", "normal"].map((n, i) => loadTex(`/api/assets/${S.id}/files/${n}.png${t}`, i === 0)));
      if (a) { mat.map = a; mat.roughnessMap = r; mat.metalnessMap = m; mat.normalMap = nrm; mat.roughness = 1; mat.metalness = 1; if (nrm) mat.normalScale.set(1, 1); }
    } else { mat.color.set(0xb9bfd8); mat.roughness = 0.55; }
    wireObj.visible = S.mode === "wire";
  } else if (S.mode === "heat") {
    if (!S.heat) S.heat = await api(`/assets/${S.id}/heatmap?res=64`);
    const tx = new THREE.CanvasTexture(heatCanvas(S.heat.channels[S.hmCh].ascii)); tx.magFilter = THREE.NearestFilter; tx.colorSpace = THREE.SRGBColorSpace;
    mat.map = tx; mat.roughness = 1; wireObj.visible = false;
  } else { mat.map = checker; mat.roughness = 0.9; wireObj.visible = false; }
  mat.needsUpdate = true;
  $$("#toolbar [data-mode]").forEach((b) => b.classList.toggle("on", b.dataset.mode === S.mode));
}

async function showAsset(geoOnly) {
  const st = S.st;
  $("#empty").style.display = st ? "none" : "flex";
  if (!st || st.state !== "done") { holder.clear(); meshObj = wireObj = null; return; }
  if (!S.geo || S.geoId !== S.id) {
    S.geo = await api(`/assets/${S.id}/mesh`); S.geoId = S.id;
    holder.clear();
    const g = buildGeometry(S.geo);
    meshObj = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ side: THREE.DoubleSide }));
    wireObj = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0x22d3ee, wireframe: true, transparent: true, opacity: 0.35, depthTest: true })); wireObj.visible = false;
    holder.add(meshObj, wireObj); frame(S.geo.bounds, true);
    S.heat = null; S.rig = null; await loadRig();
  }
  await applyMode();
  const s = S.geo.stats;
  $("#hud").innerHTML = `<span><b>${s.triangles.toLocaleString()}</b> tris</span><span><b>${s.vertices.toLocaleString()}</b> verts</span><span>${s.watertight ? "<b>watertight</b>" : "open mesh"}</span><span>${esc(st.profile)}</span>`;
}

// ---------------------------------------------------------------- skeleton
const SIDE = { L: 0x22d3ee, R: 0xf472b6, C: 0xa99dff };
function recomputeTails(js) {
  const kids = {}; js.forEach((j) => j.parent && (kids[j.parent] ||= []).push(j));
  js.forEach((j) => { const c = kids[j.name]; if (c) { const n = c.find((k) => k.side === j.side) || c[0]; j.tail = [...n.head]; } });
}
function drawSkeleton() {
  skel.clear(); if (!S.rig?.joints) return;
  const pts = [], cols = [], js = S.rig.joints, by = Object.fromEntries(js.map((j) => [j.name, j]));
  js.forEach((j) => { const c = new THREE.Color(SIDE[j.side] || SIDE.C); pts.push(...j.head, ...j.tail); cols.push(c.r, c.g, c.b, c.r, c.g, c.b); });
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3)); g.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
  const ls = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, depthTest: false, transparent: true })); ls.renderOrder = 10; skel.add(ls);
  const sz = 0.014;
  js.forEach((j) => { const m = new THREE.Mesh(new THREE.SphereGeometry(sz, 12, 8), new THREE.MeshBasicMaterial({ color: SIDE[j.side] || SIDE.C, depthTest: false })); m.position.set(...j.head); m.renderOrder = 11; skel.add(m); });
}
async function loadRig() { try { const r = await api(`/assets/${S.id}/rig`); S.rig = r.joints ? r : null; } catch { S.rig = null; } drawSkeleton(); renderRig(); }

// ---------------------------------------------------------------- panels
function renderOverview() {
  const el = $("#tab-overview"), st = S.st;
  if (!st) { el.innerHTML = `<div class="card"><p class="note">No asset selected.</p></div>`; return; }
  const f = st.flags || {}, s = st.stats || {};
  const step = (ok, label, hint) => `<div class="step ${ok ? "ok" : ""}"><div class="dot">${ok ? "✓" : ""}</div><span>${label}</span><small>${hint}</small></div>`;
  el.innerHTML = `
  <div class="card"><h3>Asset</h3><p style="margin-bottom:12px;line-height:1.4">${esc(st.prompt)}</p>
    <div class="kv"><span>State</span><b>${esc(st.state)}</b><span>Profile</span><b>${esc(st.profile)}</b><span>Optimizer</span><b>${esc(st.optimizer || "-")}</b>
    <span>Triangles</span><b>${s.triangles?.toLocaleString() ?? "-"}</b><span>Size</span><b>${(s.size || []).map((v) => v.toFixed(2)).join(" × ") || "-"}</b>
    <span>Watertight</span><b>${s.watertight ? "yes" : "no"}</b></div></div>
  <div class="card"><h3>Pipeline</h3><div class="steps">
    ${step(st.state === "done", "Generated", st.raw_triangles ? st.raw_triangles + " raw tris" : "")}
    ${step(f.textured, "Textured", f.textured ? (st.texture_style || "custom plan") : "Texture tab")}
    ${step(f.rigged, "Rigged", st.rig_archetype || "Rig tab")}
    ${step(f.finalized, "Final GLB", f.finalized ? "ready" : (st.finalize_error ? "needs Blender" : "Export tab"))}</div>
    <button class="btn primary wide" id="finish" ${st.state !== "done" ? "disabled" : ""}>Finish automatically</button>
    <p class="note" style="margin-top:8px">Applies a preset texture, proposes a rig and builds the GLB. Everything stays editable.</p></div>
  ${st.error ? `<div class="card"><h3>Error</h3><p class="note">${esc(st.error)}</p></div>` : ""}`;
  $("#finish")?.addEventListener("click", finishAuto);
}
function renderTexture() {
  const el = $("#styles"); if (!S.info) return;
  el.innerHTML = S.info.styles.map((s) => `<button class="pill" data-style="${s}">${s}</button>`).join("");
  $$("button", el).forEach((b) => b.onclick = () => bake({ style: b.dataset.style }, true));
  const plan = S.plan || { base: { color: [180, 140, 100], roughness: 0.6, metallic: 0 }, zones: {} };
  $("#zones").innerHTML = ZONES.map(([k, label]) => {
    const z = k === "base" ? plan.base : plan.zones?.[k] || {}, b = plan.base;
    return `<div class="zone" data-z="${k}"><label>${label}</label><input type="color" value="${rgb2hex(z.color || b.color)}">
      <div><small>rough</small><input type="range" min="0" max="1" step="0.01" value="${z.roughness ?? b.roughness}"></div>
      <div><small>metal</small><input type="range" min="0" max="1" step="0.01" value="${z.metallic ?? b.metallic}"></div></div>`;
  }).join("");
  $("#hmCh").innerHTML = ["ao", "curvature", "up_facing", "edge_wear"].map((c) => `<button data-c="${c}" class="${c === S.hmCh ? "on" : ""}">${c.replace("_", " ")}</button>`).join("");
  $$("#hmCh button").forEach((b) => b.onclick = async () => { S.hmCh = b.dataset.c; renderTexture(); if (S.mode === "heat") applyMode(); });
  drawHeat();
}
async function drawHeat() {
  if (!S.id || S.st?.state !== "done") return;
  S.heat ||= await api(`/assets/${S.id}/heatmap?res=64`);
  const c = heatCanvas(S.heat.channels[S.hmCh].ascii), cv = $("#hmCanvas"); cv.width = cv.height = c.width; cv.getContext("2d").drawImage(c, 0, 0);
}
function readPlan() {
  const plan = { base: {}, zones: {} };
  $$("#zones .zone").forEach((row) => {
    const [col, rough, metal] = $$("input", row), v = { color: hex2rgb(col.value), roughness: +rough.value, metallic: +metal.value };
    if (row.dataset.z === "base") plan.base = v; else plan.zones[row.dataset.z] = v;
  });
  return plan;
}
async function bake(body, fromPreset) {
  if (!S.id) return; busy("Baking texture…");
  try {
    const r = await api(`/assets/${S.id}/texture`, { body: body || { plan: readPlan() } });
    S.plan = r.plan; S.stamp = Date.now(); await refreshAsset(); S.mode = "shaded"; await applyMode(); renderTexture(); toast("Texture baked", "ok");
  } catch (e) { toast(e.message, "bad"); } finally { busy(); }
}
function renderRig() {
  const box = $("#joints"), r = S.rig;
  $("#applyRig").disabled = !r;
  if (!r) { box.innerHTML = `<p class="note">No rig yet. Pick an archetype and press Propose.</p>`; return; }
  $("#rigNote").textContent = `${r.archetype} · ${r.joints.length} bones · guess confidence ${r.archetype_guess?.confidence ?? "?"}${r.pose_assumption ? " · " + r.pose_assumption : ""}`;
  box.innerHTML = r.joints.map((j, i) => `<div class="joint" data-i="${i}"><span title="${esc(j.role)}">${esc(j.name)}</span>${[0, 1, 2].map((a) => `<input type="number" step="0.005" value="${j.head[a].toFixed(3)}" data-a="${a}">`).join("")}</div>`).join("");
  $$("#joints .joint").forEach((row) => $$("input", row).forEach((inp) => inp.oninput = () => {
    const j = S.rig.joints[+row.dataset.i]; j.head[+inp.dataset.a] = +inp.value; recomputeTails(S.rig.joints); drawSkeleton(); skel.visible = true; $("#tSkel").classList.add("on");
  }));
}
async function rigCall(body, msg) {
  if (!S.id) return; busy(msg);
  try {
    const r = await api(`/assets/${S.id}/rig`, { body });
    S.rig = r.blueprint; drawSkeleton(); renderRig(); skel.visible = true; $("#tSkel").classList.add("on");
    toast(r.applied ? `Rig applied · ${r.skin.bones} bones, ${r.skin.mean_influences.toFixed(1)} influences/vertex` : "Rig proposed (saved). Adjust joints, then Apply.", "ok");
    await refreshAsset();
  } catch (e) { toast(e.message, "bad"); } finally { busy(); }
}
async function renderExport() {
  const el = $("#files"); if (!S.id || S.st?.state !== "done") { el.innerHTML = `<p class="note">Nothing yet.</p>`; return; }
  try { const p = await api(`/assets/${S.id}/package`); S.pkg = p;
    const names = Object.keys(p.files).concat(["bundle.zip"]).filter((n, i, a) => a.indexOf(n) === i && !/^(status|heatmap)\./.test(n));
    el.innerHTML = names.map((n) => `<a href="/api/assets/${S.id}/files/${n}" download>${esc(n)}<small>${n === "final.glb" ? "textured + rigged" : n === "bundle.zip" ? "everything" : n.split(".").pop()}</small></a>`).join("");
  } catch (e) { el.innerHTML = `<p class="note">${esc(e.message)}</p>`; }
}
async function finalize() { if (!S.id) return; busy("Assembling textured + rigged GLB with Blender…");
  try { await api(`/assets/${S.id}/finalize`, { body: {} }); toast("final.glb built", "ok"); await refreshAsset(); renderExport(); } catch (e) { toast(e.message, "bad"); } finally { busy(); } }
async function finishAuto() {
  if (!S.id) return; busy("Texturing…");
  try {
    await api(`/assets/${S.id}/texture`, { body: { style: $("#genStyle").value || "painted" } }); S.stamp = Date.now();
    if (S.st.profile !== "print_3d") { $("#busyMsg").textContent = "Proposing rig…"; const r = await api(`/assets/${S.id}/rig`, { body: { archetype: $("#genRig").value === "auto" || $("#genRig").value === "none" ? "" : $("#genRig").value } }); S.rig = r.blueprint; }
    $("#busyMsg").textContent = "Assembling GLB…";
    try { await api(`/assets/${S.id}/finalize`, { body: {} }); toast("Done: textured, rigged, exported", "ok"); } catch (e) { toast("Textured and rigged. GLB needs Blender: " + e.message.slice(0, 80)); }
    await refreshAsset(); await showAsset(); drawSkeleton(); renderRig(); renderTexture();
  } catch (e) { toast(e.message, "bad"); } finally { busy(); }
}

// ---------------------------------------------------------------- data flow
function badge(s) { const f = s.state === "done" ? "ok" : s.state === "failed" ? "bad" : "run"; return `<span class="badge ${f}">${s.state}</span>`; }
async function refreshList() {
  S.assets = await api("/assets"); $("#count").textContent = S.assets.length;
  $("#list").innerHTML = S.assets.map((a) => `<div class="item ${a.asset_id === S.id ? "on" : ""}" data-id="${a.asset_id}"><b>${esc(a.prompt)}</b><small>${a.stats?.triangles ? a.stats.triangles.toLocaleString() + " tris" : ""}</small><div class="badges">${badge(a)}<span class="badge">${esc(a.profile)}</span></div></div>`).join("") || `<p class="note">Nothing generated yet.</p>`;
  $$("#list .item").forEach((i) => i.onclick = () => select(i.dataset.id));
}
async function refreshAsset() { if (!S.id) return; S.st = await api(`/assets/${S.id}`); renderOverview(); }
async function select(id) {
  S.id = id; S.geo = null; S.plan = null; S.heat = null; S.rig = null; skel.clear(); await refreshAsset();
  if (S.st?.state === "done") { try { const p = await api(`/assets/${id}/package`); S.plan = p?.texture_plan || null; } catch {} }
  await showAsset(); renderTexture(); renderRig(); refreshList(); if (S.tab === "export") renderExport();
}
async function generate() {
  const prompt = $("#prompt").value.trim(); if (!prompt) { toast("Describe what you want first", "bad"); return; }
  busy("Generating…");
  try {
    const { asset_id } = await api("/generate", { body: { prompt, profile: S.profile, autopilot: $("#auto").checked, style: $("#genStyle").value, rig: $("#genRig").value } });
    await select(asset_id);
    for (let i = 0; i < 1200; i++) {
      await new Promise((r) => setTimeout(r, 700)); await refreshAsset();
      const st = S.st, f = st.flags || {};
      $("#busyMsg").textContent = { queued: "Queued…", generating: "Generating shape…", optimizing: "Optimizing topology…" }[st.state] || (st.state === "done" && $("#auto").checked ? (f.finalized ? "Finishing…" : f.rigged ? "Assembling GLB…" : f.textured ? "Rigging…" : "Texturing…") : "Working…");
      if (st.state === "failed") throw new Error(st.error || "generation failed");
      if (st.state === "done" && (!$("#auto").checked || st.autopilot_error || (f.textured && (f.finalized || st.finalize_error)))) break;
    }
    S.geo = null; S.plan = null; await select(asset_id); toast("Asset ready", "ok");
  } catch (e) { toast(e.message, "bad"); } finally { busy(); refreshList(); }
}

// ---------------------------------------------------------------- character
const CHR = [["sex", "Masculine", -1, 1, 0.05], ["age", "Age", -2, 2, 0.1], ["weight", "Weight", -2.5, 2.5, 0.1], ["muscle", "Muscle", -2, 2.5, 0.1], ["height", "Height", -2.5, 2.5, 0.1], ["melanin", "Skin tone", 0, 1, 0.01], ["stubble", "Stubble", 0, 1, 0.05], ["freckles", "Freckles", 0, 1, 0.05]];
const CHR_APP = new Set(["melanin", "stubble", "freckles"]);
(function () {
  const box = $("#chrSliders"); if (!box) return;
  box.innerHTML = CHR.map(([k, l, a, b, st]) => `<label class="sl"><span>${l}</span><input type="range" id="chr_${k}" min="${a}" max="${b}" step="${st}" value="${k === "melanin" ? 0.4 : 0}" data-touched="0"></label>`).join("");
  box.querySelectorAll("input").forEach((i) => i.oninput = () => { i.dataset.touched = "1"; });
})();
async function buildCharacter() {
  const description = $("#chrText").value.trim(), touched = {}, app = {};
  CHR.forEach(([k]) => { const el = $("#chr_" + k); if (el.dataset.touched === "1") touched[k] = parseFloat(el.value); });
  if (!description && !Object.keys(touched).length) { toast("Describe the character or move a slider", "bad"); return; }
  // sliders are macro controls: expand them to DNA params client-side via the server's linear macro map would be ideal; here we send macros as dna hints
  const macros = {}; Object.entries(touched).forEach(([k, v]) => { if (CHR_APP.has(k)) app[k] = v; else macros[k] = v; });
  busy("Building character…");
  try {
    const r = await api("/character", { body: { description, macros, appearance: app, quality: $("#chrQuality").value } });
    await select(r.asset_id);
    for (let i = 0; i < 1800; i++) {
      await new Promise((x) => setTimeout(x, 800)); await refreshAsset();
      const st = S.st; $("#busyMsg").textContent = { queued: "Queued…", generating: "Deforming template…", texturing: "Baking skin (pores, stubble, brows)…" }[st.state] || "Working…";
      if (st.state === "failed") throw new Error(st.error || "character failed");
      if (st.state === "done") break;
    }
    S.geo = null; S.plan = null; await select(r.asset_id); toast("Character ready: Rig tab shows the skeleton, Export builds the GLB with morph targets", "ok");
  } catch (e) { toast(e.message, "bad"); } finally { busy(); refreshList(); }
}
$("#chrGo") && ($("#chrGo").onclick = buildCharacter);

// ---------------------------------------------------------------- wiring
$$("#profile button").forEach((b) => b.onclick = () => { S.profile = b.dataset.v; $$("#profile button").forEach((x) => x.classList.toggle("on", x === b)); });
$("#go").onclick = generate;
$("#prompt").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) generate(); });
$("#auto").onchange = () => { $("#autoOpts").style.display = $("#auto").checked ? "flex" : "none"; };
$$("#tabs button").forEach((b) => b.onclick = () => { S.tab = b.dataset.tab; $$("#tabs button").forEach((x) => x.classList.toggle("on", x === b)); $$(".tab").forEach((t) => t.classList.toggle("on", t.id === "tab-" + S.tab)); if (S.tab === "export") renderExport(); if (S.tab === "texture") drawHeat(); });
$$("#toolbar [data-mode]").forEach((b) => b.onclick = () => { S.mode = b.dataset.mode; applyMode(); });
$("#tSkel").onclick = () => { skel.visible = !skel.visible; $("#tSkel").classList.toggle("on", skel.visible); };
$("#tReset").onclick = () => S.geo && frame(S.geo.bounds, true);
$("#bake").onclick = () => bake(null);
$("#propose").onclick = () => rigCall({ archetype: $("#archetype").value }, "Proposing rig…");
$("#applyRig").onclick = () => rigCall({ blueprint: S.rig }, "Computing skin weights…");
$("#finalize").onclick = finalize;
$("#copyPkg").onclick = async () => {
  if (!S.id) return toast("Select an asset first", "bad");
  try { const p = await api(`/assets/${S.id}/package`); const t = JSON.stringify(p, null, 1); await navigator.clipboard.writeText(t);
    toast(`Copied the full file (${(t.length / 1024).toFixed(0)} KB): paste it to Claude, or let Claude use the MCP tools`, "ok"); } catch (e) { toast("Copy failed: " + e.message, "bad"); }
};

(async function init() {
  S.info = await api("/info");
  $("#genStyle").innerHTML = S.info.styles.map((s) => `<option value="${s}" ${s === "painted" ? "selected" : ""}>Style: ${s}</option>`).join("");
  $("#chips").innerHTML = `<span class="chip ${S.info.blender ? "ok" : "warn"}"><i></i>Blender ${S.info.blender ? "ready" : "not found"}</span><span class="chip ${S.info.backend === "remote" ? "ok" : "warn"}"><i></i>${S.info.backend === "remote" ? "GPU model" : "placeholder generator"}</span>`;
  renderOverview(); renderTexture(); renderRig(); await refreshList();
  setInterval(async () => { if (S.assets.some((a) => !["done", "failed"].includes(a.state))) refreshList(); }, 2500);
  if (S.assets[0]) select(S.assets[0].asset_id);
})();
