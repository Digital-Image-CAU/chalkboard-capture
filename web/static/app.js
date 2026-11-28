"use strict";

// ------------------------------------------------------------------ helpers

const $app = document.getElementById("app");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
let me = null;
let timer = null;

async function api(path, options = {}) {
  const init = { ...options, headers: { ...(options.headers || {}) } };
  if (options.json !== undefined) {
    init.method = init.method || "POST";
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(options.json);
  }
  const r = await fetch(path, init);
  if (r.status === 401 && !path.startsWith("/api/auth")) { me = null; go("/login"); throw new Error("Please sign in"); }
  const data = r.headers.get("content-type")?.includes("json") ? await r.json() : null;
  if (!r.ok) throw new Error(data?.detail ? (typeof data.detail === "string" ? data.detail : "Invalid request") : `Error ${r.status}`);
  return data;
}

function go(path) { history.pushState(null, "", path); route(); }
document.addEventListener("click", (e) => {
  const a = e.target.closest("a[data-link]");
  if (a && !e.metaKey && !e.ctrlKey) { e.preventDefault(); go(a.getAttribute("href")); }
});
window.addEventListener("popstate", route);

const fmtDate = (t) => t ? new Date(t * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "—";
const fmtDuration = (s) => s == null ? "—" : s < 60 ? `${s.toFixed(s < 10 ? 1 : 0)} s` : s < 3600 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${(s / 3600).toFixed(1)} h`;
const fmtBytes = (b) => { if (b == null) return "—"; const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0; while (b >= 1024 && i < 4) { b /= 1024; i++; } return `${b.toFixed(i ? 1 : 0)} ${u[i]}`; };
const fmtClock = (s) => s == null ? "" : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

const ICONS = {
  slides: '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="13" rx="2"/><path d="M8 21h8M12 17v4M7 9h6M7 12h9"/></svg>',
  board: '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7l6-3 10 3v11l-10-3-6 3z"/><path d="M8 10c2-1 3 1 5 0"/></svg>',
  video: '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="6" width="13" height="12" rx="2"/><path d="M16 10l5-3v10l-5-3z"/></svg>',
  upload: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>',
  download: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v12M7 11l5 5 5-5M4 20h16"/></svg>',
};

const TOOLS = {
  slides: { stage: "Stage 1", title: "Annotated slides", accept: "video/*", input: "video",
    text: "A screen recording of slides annotated live. You get one image per slide, in its final annotated state, and a PDF.",
    meta: "Video · MP4, MOV, MKV, WebM" },
  board: { stage: "Stage 2", title: "Board photo", accept: "image/*", input: "photo",
    text: "A photo of a chalkboard or whiteboard, even taken at an angle. The board is straightened, the lighting evened out and the writing made readable.",
    meta: "Photo · JPG, PNG" },
  video: { stage: "Stage 3", title: "Lecture video", accept: "video/*", input: "video",
    text: "A tripod video with the instructor in front of the board. The instructor is removed and you get the board each time it was full, before it was erased.",
    meta: "Video · best with a fixed camera" },
};
const STATUS = { uploading: "Uploading", needs_corners: "Check corners", queued: "Queued", running: "Processing", done: "Done", error: "Error", expired: "Expired" };
const badge = (status) => `<span class="badge ${esc(status)}">${esc(STATUS[status] || status)}</span>`;

// ------------------------------------------------------------------ shell

function shell(active, content) {
  const link = (href, label, key) => `<a href="${href}" data-link class="${active === key ? "active" : ""}">${label}</a>`;
  $app.innerHTML = `
    <header class="topbar"><div class="topbar-inner">
      <a class="brand" href="/" data-link><span class="brand-mark">CC</span><span>Chalkboard Capture</span></a>
      <nav class="nav">
        ${link("/", "New", "home")}
        ${link("/history", "My captures", "history")}
        ${me.role === "dev" ? link("/dev", "Dev", "dev") : ""}
      </nav>
      <div class="user">
        <span class="name muted small">${esc(me.username)}</span>
        ${me.role === "dev" ? '<span class="badge dev">dev</span>' : ""}
        <button class="btn ghost small" id="logout">Sign out</button>
      </div>
    </div></header>
    <main>${content}</main>`;
  document.getElementById("logout").onclick = async () => { await api("/api/auth/logout", { method: "POST" }); me = null; go("/login"); };
}

async function route() {
  clearTimeout(timer);
  const path = location.pathname;
  if (path === "/login" || path === "/signup") return authPage(path === "/signup");
  if (!me) {
    try { me = await api("/api/me"); } catch { return; }
  }
  if (path === "/") return homePage();
  if (path === "/history") return historyPage();
  if (path.startsWith("/new/") && TOOLS[path.slice(5)]) return newJobPage(path.slice(5));
  if (path.startsWith("/job/")) return jobPage(path.slice(5));
  if (path.startsWith("/dev")) return me.role === "dev" ? devPage(path.split("/")[2] || "usage") : go("/");
  go("/");
}

// ------------------------------------------------------------------ auth

async function authPage(signup) {
  let open = false;
  try { open = (await api("/api/signup-open")).open; } catch { /* closed */ }
  $app.innerHTML = `
    <div class="auth"><div class="card auth-card">
      <div class="brand"><span class="brand-mark">CC</span><span>Chalkboard Capture</span></div>
      <div class="tabs">
        <button data-tab="login" class="${signup ? "" : "active"}">Sign in</button>
        <button data-tab="signup" class="${signup ? "active" : ""}">Create account</button>
      </div>
      <form id="auth" class="stack">
        ${signup && !open ? '<div class="note">Account creation is closed. Ask the team for an account.</div>' : ""}
        <label class="field"><span>User name</span><input type="text" name="username" autocomplete="username" required autofocus></label>
        <label class="field"><span>Password</span><input type="password" name="password" autocomplete="${signup ? "new-password" : "current-password"}" required></label>
        ${signup ? `<label class="field"><span>Invitation code</span><input type="text" name="invite_code" required></label>
          <p class="muted small" style="margin:0">User name: 3 to 32 lowercase letters, digits, <code>. _ -</code>. Password: at least 8 characters.</p>` : ""}
        <div id="auth-error" class="error-box hidden"></div>
        <button class="btn primary" style="width:100%" ${signup && !open ? "disabled" : ""}>${signup ? "Create account" : "Sign in"}</button>
      </form>
    </div></div>`;
  $app.querySelectorAll("[data-tab]").forEach((b) => b.onclick = () => go(b.dataset.tab === "signup" ? "/signup" : "/login"));
  document.getElementById("auth").onsubmit = async (e) => {
    e.preventDefault();
    const body = Object.fromEntries(new FormData(e.target));
    const box = document.getElementById("auth-error");
    try {
      await api(signup ? "/api/auth/signup" : "/api/auth/login", { json: body });
      me = await api("/api/me");
      go("/");
    } catch (err) { box.textContent = err.message; box.classList.remove("hidden"); }
  };
}

// ------------------------------------------------------------------ home

function jobsTable(jobs, withUser = false) {
  if (!jobs.length) return '<div class="card empty">Nothing yet. Pick a tool above to start.</div>';
  return `<div class="card" style="padding:0"><div class="table-wrap"><table>
    <thead><tr><th>File</th><th>Tool</th>${withUser ? "<th>User</th>" : ""}<th>Status</th><th>Date</th><th>Results</th></tr></thead>
    <tbody>${jobs.map((j) => `
      <tr class="clickable" data-job="${esc(j.id)}">
        <td>${esc(j.filename)}</td>
        <td>${esc(TOOLS[j.kind]?.title || j.kind)}</td>
        ${withUser ? `<td>${esc(j.username)}</td>` : ""}
        <td>${badge(j.status)}</td>
        <td class="muted num">${fmtDate(j.created)}</td>
        <td class="num">${j.items ? `${j.items.length} image${j.items.length > 1 ? "s" : ""}` : "—"}</td>
      </tr>`).join("")}</tbody></table></div></div>`;
}
function bindRows() { $app.querySelectorAll("[data-job]").forEach((r) => r.onclick = () => go(`/job/${r.dataset.job}`)); }

async function homePage() {
  shell("home", `
    <h1>What do you want to capture?</h1>
    <p class="lead">Turn lecture recordings and board photos into clean, readable notes.</p>
    <div class="tools">${Object.entries(TOOLS).map(([k, t]) => `
      <a class="card tool" href="/new/${k}" data-link>
        <div class="tool-icon">${ICONS[k]}</div>
        <div class="stage">${t.stage}</div>
        <h2>${t.title}</h2>
        <p>${t.text}</p>
        <div class="meta">${t.meta}</div>
      </a>`).join("")}
    </div>
    <div class="section"><div class="spread" style="margin-bottom:12px"><h2 style="margin:0">Recent captures</h2>
      <a href="/history" data-link class="small">See all</a></div><div id="recent"><div class="card empty">Loading…</div></div></div>`);
  const jobs = await api("/api/jobs");
  document.getElementById("recent").innerHTML = jobsTable(jobs.slice(0, 5));
  bindRows();
}

async function historyPage() {
  shell("history", `<div class="page-head"><div><h1>My captures</h1>
    <p class="lead">Result files are kept ${Math.round(me.limits.retention_hours)} hours, then deleted. Uploaded videos and photos are deleted as soon as they are processed.</p></div></div>
    <div id="list"><div class="card empty">Loading…</div></div>`);
  document.getElementById("list").innerHTML = jobsTable(await api("/api/jobs"));
  bindRows();
}

// ------------------------------------------------------------------ new job

function newJobPage(kind) {
  const t = TOOLS[kind];
  const limit = t.input === "photo" ? me.limits.max_photo_mb : me.limits.max_upload_mb;
  shell("home", `
    <a href="/" data-link class="small">← All tools</a>
    <div class="page-head" style="margin-top:12px"><div><div class="stage">${t.stage}</div><h1>${t.title}</h1><p class="lead">${t.text}</p></div></div>
    <div class="card stack">
      <label class="drop" id="drop">
        ${ICONS.upload}
        <strong>Drop a ${t.input} here or click to choose</strong>
        <span class="muted small">${t.meta} · up to ${limit >= 1000 ? (limit / 1000).toFixed(1) + " GB" : limit + " MB"}</span>
        <input id="file" type="file" accept="${t.accept}" class="hidden">
      </label>
      <div class="options">
        ${kind === "video" ? `<label class="field"><span>Instructor mask</span><select id="mask">
          <option value="offline|P1">Standard (recommended)</option>
          <option value="offline|P3">Instructor often standing still (uses more memory)</option>
          <option value="rolling|P1">Past frames only (needs about a minute of video to start)</option></select></label>
          <div class="note">Long videos are processed on fewer frames (at most ${me.limits.stage3_max_frames}): a one-hour lecture takes a while on our small server.</div>` : ""}
        ${kind === "board" ? '<div class="note">After the upload you can check the 4 board corners before the board is straightened.</div>' : ""}
        <label class="check"><input type="checkbox" id="ocr" ${me.ocr_available ? "" : "disabled"}>
          <span><b>Also extract the text</b> (OCR, experimental)<br><span class="muted small">${me.ocr_available
            ? "A vision model reads the clean result. This adds time per image."
            : me.ocr_configured
              ? "Not available right now: the text model is offline (the computer running it is off). Try again later."
              : "Not available: no text model is connected to the server."}</span></span></label>
      </div>
      <div id="up" class="hidden stack"><div class="spread"><b id="up-name"></b><span class="muted num" id="up-pct"></span></div><div class="bar"><div id="up-bar"></div></div></div>
      <div id="new-error" class="error-box hidden"></div>
    </div>`);
  const drop = document.getElementById("drop");
  const input = document.getElementById("file");
  input.onchange = () => input.files[0] && upload(kind, input.files[0]);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); e.dataTransfer.files[0] && upload(kind, e.dataTransfer.files[0]); };
}

function upload(kind, file) {
  const form = new FormData();
  form.append("file", file);
  form.append("ocr", document.getElementById("ocr").checked ? "true" : "false");
  if (kind === "video") {
    const [mask, preset] = document.getElementById("mask").value.split("|");
    form.append("mask", mask);
    form.append("preset", preset);
  }
  document.getElementById("drop").classList.add("hidden");
  document.getElementById("up").classList.remove("hidden");
  document.getElementById("up-name").textContent = file.name;
  const err = document.getElementById("new-error");
  err.classList.add("hidden");
  const xhr = new XMLHttpRequest();
  xhr.open("POST", `/api/jobs/${kind}`);
  xhr.upload.onprogress = (e) => {
    if (!e.lengthComputable) return;
    const p = Math.round(100 * e.loaded / e.total);
    document.getElementById("up-bar").style.width = p + "%";
    document.getElementById("up-pct").textContent = p < 100 ? `Uploading ${p} %` : (kind === "board" ? "Finding the board…" : "Starting…");
  };
  xhr.onload = () => {
    let data = null;
    try { data = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
    if (xhr.status === 200) return go(`/job/${data.id}`);
    if (xhr.status === 401) return go("/login");
    err.textContent = data?.detail || `Upload failed (${xhr.status})`;
    err.classList.remove("hidden");
    document.getElementById("drop").classList.remove("hidden");
    document.getElementById("up").classList.add("hidden");
  };
  xhr.onerror = () => { err.textContent = "Upload failed: network error"; err.classList.remove("hidden"); };
  xhr.send(form);
}

// ------------------------------------------------------------------ job

async function jobPage(id) {
  let job;
  try { job = await api(`/api/jobs/${id}`); } catch (e) {
    shell("history", `<div class="card empty">${esc(e.message)}</div>`); return;
  }
  const t = TOOLS[job.kind] || { title: job.kind, stage: "" };
  const owner = job.username !== me.username ? ` · by ${esc(job.username)}` : "";
  const head = `<a href="/history" data-link class="small">← My captures</a>
    <div class="page-head" style="margin-top:12px"><div>
      <div class="stage">${t.stage} · ${t.title}</div>
      <h1 style="word-break:break-all">${esc(job.filename)}</h1>
      <div class="row muted small">${badge(job.status)} <span>${fmtDate(job.created)}${owner}</span></div>
    </div><div class="row" id="actions"></div></div>`;

  if (job.status === "needs_corners") return cornersPage(job, head);
  if (job.status === "queued" || job.status === "running" || job.status === "uploading") {
    const pct = Math.round(100 * job.progress);
    shell("history", `${head}<div class="card stack">
      <div class="spread"><b>${job.status === "queued" ? "Waiting for the server" : "Processing"}</b><span class="muted num">${job.status === "running" ? pct + " %" : ""}</span></div>
      <div class="bar ${job.status === "running" ? "" : "indeterminate"}"><div style="width:${job.status === "running" ? pct : 30}%"></div></div>
      <p class="muted small" style="margin:0">${job.status === "queued"
        ? (job.queue_position ? `${job.queue_position} job${job.queue_position > 1 ? "s" : ""} before yours. ` : "Starting soon. ") + "You can leave this page: the result will be in My captures."
        : "You can leave this page: the result will be in My captures."}</p></div>`);
    timer = setTimeout(() => location.pathname === `/job/${id}` && jobPage(id), 1500);
    return;
  }
  if (job.status === "error" || job.status === "expired") {
    shell("history", `${head}<div class="card stack">
      ${job.status === "error" ? `<div class="error-box">${esc(job.message)}</div>` : '<div class="note">The result files of this capture were deleted.</div>'}
      <div><a class="btn" href="/new/${esc(job.kind)}" data-link>Try another file</a></div></div>`);
    return;
  }
  shell("history", `${head}
    ${statsLine(job)}
    <div class="grid" style="margin-top:16px">${job.items.map((it) => `
      <div class="item">
        <img src="${esc(it.url)}" alt="${esc(it.label)}" loading="lazy" data-zoom>
        <div class="item-body">
          <div class="spread"><b>${esc(it.label)}</b><span class="muted small num">${it.start_s != null ? fmtClock(it.start_s) + (it.end_s != null ? " – " + fmtClock(it.end_s) : "") : ""}</span></div>
          <div class="row" style="margin-top:8px"><a class="btn small" href="${esc(it.url)}" download="${esc(it.label)}.png">${ICONS.download} PNG</a>
          ${it.text ? '<button class="btn small" data-copy>Copy text</button>' : ""}</div>
          ${it.text ? `<div class="item-text">${esc(it.text)}</div>` : ""}
        </div>
      </div>`).join("")}</div>`);
  const actions = document.getElementById("actions");
  actions.innerHTML = `${job.pdf_url ? `<a class="btn primary" href="${esc(job.pdf_url)}">${ICONS.download} Download PDF</a>` : ""}
    <a class="btn" href="/new/${esc(job.kind)}" data-link>New capture</a>
    <button class="btn ghost danger" id="del">Delete</button>`;
  document.getElementById("del").onclick = async () => {
    if (!confirm("Delete the result files of this capture?")) return;
    await api(`/api/jobs/${id}`, { method: "DELETE" }); go("/history");
  };
  $app.querySelectorAll("[data-zoom]").forEach((img) => img.onclick = () => {
    const box = document.createElement("div");
    box.className = "lightbox";
    box.innerHTML = `<img src="${img.src}" alt="">`;
    box.onclick = () => box.remove();
    document.body.appendChild(box);
  });
  $app.querySelectorAll("[data-copy]").forEach((b) => b.onclick = () => {
    navigator.clipboard.writeText(b.closest(".item-body").querySelector(".item-text").textContent);
    b.textContent = "Copied";
  });
}

function statsLine(job) {
  const s = job.stats || {};
  const parts = [];
  if (job.started && job.finished) parts.push(["Processing", fmtDuration(job.finished - job.started)]);
  if (s.duration_s != null) parts.push(["Video", fmtDuration(s.duration_s)]);
  if (s.resolution) parts.push(["Size", s.resolution]);
  if (s.rectified != null) parts.push(["Straightened", s.rectified ? "yes" : "no"]);
  if (s.ocr && s.ocr !== "off") parts.push(["Text", s.ocr]);
  return parts.length ? `<div class="stats">${parts.map(([k, v]) => `<span>${k} <b>${esc(v)}</b></span>`).join("")}</div>` : "";
}

// ------------------------------------------------------------------ board corners

function cornersPage(job, head) {
  const det = job.detection || {};
  const W = det.width, H = det.height;
  const inset = (fx, fy) => [W * fx, H * fy];
  const fallback = [inset(0.1, 0.1), inset(0.9, 0.1), inset(0.9, 0.9), inset(0.1, 0.9)];
  let pts = (det.corners || fallback).map((p) => [...p]);
  shell("history", `${head}
    <div class="card stack">
      ${det.corners
        ? '<div class="note"><b>Board found.</b> Check that the 4 handles sit on the corners of the board, drag them if needed, then straighten.</div>'
        : '<div class="note"><b>The board was not found automatically</b> (it is often cut by the photo edges). Drag the 4 handles onto the corners of the board, even outside the photo if a corner is cut.</div>'}
      <div style="text-align:center"><div class="editor" id="editor">
        <img src="${esc(job.photo_url)}" alt="Board photo" id="photo" draggable="false">
        <svg><polygon id="poly"></polygon></svg>
      </div></div>
      <div class="row">
        <button class="btn primary" id="go">Straighten the board</button>
        ${det.corners ? '<button class="btn" id="reset">Back to the detected corners</button>' : ""}
        <button class="btn" id="full">Whole photo</button>
        <button class="btn ghost" id="asis">Don't straighten, just enhance</button>
      </div>
      <div id="c-error" class="error-box hidden"></div>
    </div>`);
  const editor = document.getElementById("editor");
  const img = document.getElementById("photo");
  const poly = document.getElementById("poly");
  const handles = pts.map((_, k) => {
    const h = document.createElement("div");
    h.className = "handle";
    h.innerHTML = `<span>${k + 1}</span>`;
    editor.appendChild(h);
    return h;
  });
  const scale = () => img.clientWidth / W;
  function draw() {
    const s = scale();
    poly.setAttribute("points", pts.map(([x, y]) => `${x * s},${y * s}`).join(" "));
    handles.forEach((h, k) => { h.style.left = pts[k][0] * s + "px"; h.style.top = pts[k][1] * s + "px"; });
  }
  handles.forEach((h, k) => {
    h.onpointerdown = (e) => {
      e.preventDefault();
      h.setPointerCapture(e.pointerId);
      h.onpointermove = (m) => {
        const r = img.getBoundingClientRect(), s = scale();
        // A corner may lie a little outside the photo when the board is cut.
        pts[k] = [Math.max(-0.25 * W, Math.min(1.25 * W, (m.clientX - r.left) / s)),
                  Math.max(-0.25 * H, Math.min(1.25 * H, (m.clientY - r.top) / s))];
        draw();
      };
      h.onpointerup = () => { h.onpointermove = null; };
    };
  });
  img.onload = draw;
  window.onresize = draw;
  if (img.complete) draw();
  let source = det.corners ? "detected" : "manual";
  handles.forEach((h) => h.addEventListener("pointerdown", () => { source = "manual"; }));
  const send = async (corners, src) => {
    try {
      await api(`/api/jobs/${job.id}/corners`, { json: { corners, source: src } });
      jobPage(job.id);
    } catch (e) {
      const box = document.getElementById("c-error"); box.textContent = e.message; box.classList.remove("hidden");
    }
  };
  document.getElementById("go").onclick = () => send(pts.map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10]), source);
  document.getElementById("asis").onclick = () => send(null, "none");
  document.getElementById("full").onclick = () => { pts = [[0, 0], [W, 0], [W, H], [0, H]]; source = "manual"; draw(); };
  const reset = document.getElementById("reset");
  if (reset) reset.onclick = () => { pts = det.corners.map((p) => [...p]); source = "detected"; draw(); };
}

// ------------------------------------------------------------------ dev

async function devPage(tab) {
  const tabs = [["usage", "Usage"], ["jobs", "All captures"], ["results", "Evaluation"]];
  shell("dev", `<div class="page-head"><div><h1>Developer</h1><p class="lead">Site usage, every capture, and the project's evaluation results.</p></div></div>
    <div class="tabs" style="max-width:480px">${tabs.map(([k, l]) => `<button data-dev="${k}" class="${k === tab ? "active" : ""}">${l}</button>`).join("")}</div>
    <div id="dev"><div class="card empty">Loading…</div></div>`);
  $app.querySelectorAll("[data-dev]").forEach((b) => b.onclick = () => go(`/dev/${b.dataset.dev}`));
  const box = document.getElementById("dev");
  try {
    if (tab === "jobs") box.innerHTML = devJobs(await api("/api/jobs?all=1"));
    else if (tab === "results") box.innerHTML = devResults(await api("/api/dev/results"));
    else box.innerHTML = devUsage(await api("/api/dev/stats"));
  } catch (e) { box.innerHTML = `<div class="error-box">${esc(e.message)}</div>`; }
  bindRows();
}

function devUsage(s) {
  const kinds = Object.fromEntries(s.by_kind.map((k) => [k.kind, k]));
  const total = s.by_kind.reduce((a, k) => a + k.jobs, 0);
  const errors = s.by_kind.reduce((a, k) => a + (k.errors || 0), 0);
  const users = (s.users.user || 0) + (s.users.dev || 0);
  const kpi = (label, value, sub = "") => `<div class="card kpi"><div class="label">${label}</div><div class="value">${value}</div><div class="sub">${sub}</div></div>`;
  const max = Math.max(1, ...s.per_day.map((d) => d.n));
  const days = [...Array(7)].map((_, i) => { const d = new Date(Date.now() - (6 - i) * 86400000); return d.toISOString().slice(0, 10); });
  const perDay = Object.fromEntries(s.per_day.map((d) => [d.day, d.n]));
  return `
    <div class="kpis">
      ${kpi("Accounts", users, `${s.users.dev || 0} dev · ${s.users.user || 0} users`)}
      ${kpi("Captures", total, `${errors} error${errors === 1 ? "" : "s"}`)}
      ${kpi("In progress", (s.queue.running || 0) + (s.queue.queued || 0), `${s.queue.running || 0} running · ${s.queue.queued || 0} queued`)}
      ${kpi("Stored results", fmtBytes(s.disk.jobs_bytes), `${fmtBytes(s.disk.free_bytes)} free on disk`)}
    </div>
    <div class="results-grid section" style="margin-top:16px">
      <div class="card"><h3>Captures per tool</h3><div class="table-wrap"><table>
        <thead><tr><th>Tool</th><th>Total</th><th>Done</th><th>Errors</th><th>Avg time</th><th>Uploaded</th></tr></thead>
        <tbody>${Object.keys(TOOLS).map((k) => { const r = kinds[k] || {}; return `<tr><td>${TOOLS[k].title}</td>
          <td class="num">${r.jobs || 0}</td><td class="num">${r.done || 0}</td><td class="num">${r.errors || 0}</td>
          <td class="num">${fmtDuration(r.avg_seconds)}</td><td class="num">${fmtBytes(r.bytes || 0)}</td></tr>`; }).join("")}</tbody></table></div></div>
      <div class="card"><h3>Last 7 days</h3><div class="bars">${days.map((d) => `<div class="col" title="${d}: ${perDay[d] || 0}">
        <div style="height:${100 * (perDay[d] || 0) / max}%"></div><span>${d.slice(8)}</span></div>`).join("")}</div></div>
    </div>
    <div class="card section" style="margin-top:16px;padding:0"><div style="padding:16px 16px 0"><h3>Accounts</h3></div><div class="table-wrap"><table>
      <thead><tr><th>User</th><th>Role</th><th>Captures</th><th>Last capture</th><th>Last sign-in</th><th>Created</th></tr></thead>
      <tbody>${s.per_user.map((u) => `<tr><td>${esc(u.username)}</td><td>${u.role === "dev" ? '<span class="badge dev">dev</span>' : "user"}</td>
        <td class="num">${u.jobs}</td><td class="muted num">${fmtDate(u.last_job)}</td><td class="muted num">${fmtDate(u.last_login)}</td><td class="muted num">${fmtDate(u.created)}</td></tr>`).join("")}</tbody></table></div></div>
    <div class="card section" style="margin-top:16px;padding:0"><div style="padding:16px 16px 0"><h3>Recent errors</h3></div>
      ${s.errors.length ? `<div class="table-wrap"><table><thead><tr><th>File</th><th>Tool</th><th>User</th><th>Message</th><th>Date</th></tr></thead>
      <tbody>${s.errors.map((e) => `<tr class="clickable" data-job="${esc(e.id)}"><td>${esc(e.filename)}</td><td>${esc(TOOLS[e.kind]?.title || e.kind)}</td>
        <td>${esc(e.username)}</td><td>${esc(e.message)}</td><td class="muted num">${fmtDate(e.created)}</td></tr>`).join("")}</tbody></table></div>`
        : '<div class="empty">No errors.</div>'}</div>
    <p class="muted small">Results kept ${s.settings.retention_hours} h · Stage 3 limited to ${s.settings.stage3_max_frames} frames per video · sign-up ${s.settings.signup_open ? "open with the invitation code" : "closed"}.</p>`;
}

function devJobs(jobs) {
  if (!jobs.length) return '<div class="card empty">No capture yet.</div>';
  return `<div class="card" style="padding:0"><div class="table-wrap"><table>
    <thead><tr><th>File</th><th>Tool</th><th>User</th><th>Status</th><th>Date</th><th>Time</th><th>Details</th></tr></thead>
    <tbody>${jobs.map((j) => {
      const s = j.stats || {};
      const details = [
        j.items ? `${j.items.length} output${j.items.length > 1 ? "s" : ""}` : "",
        s.duration_s != null ? `video ${fmtDuration(s.duration_s)}` : "",
        s.resolution || "", s.mask ? `mask ${s.mask}` : "", s.step ? `step ${s.step}` : "",
        s.seconds_per_frame ? `${s.seconds_per_frame} s/frame` : "",
        s.rectified != null ? (s.rectified ? `straightened (${s.corners_source})` : "not straightened") : "",
        s.ocr && s.ocr !== "off" ? `OCR ${s.ocr}` : "", j.status === "error" ? j.message : "",
      ].filter(Boolean).join(" · ");
      return `<tr class="clickable" data-job="${esc(j.id)}"><td>${esc(j.filename)}</td><td>${esc(TOOLS[j.kind]?.title || j.kind)}</td>
        <td>${esc(j.username)}</td><td>${badge(j.status)}</td><td class="muted num">${fmtDate(j.created)}</td>
        <td class="num">${j.started && j.finished ? fmtDuration(j.finished - j.started) : "—"}</td><td class="muted small">${esc(details)}</td></tr>`;
    }).join("")}</tbody></table></div></div>`;
}

function devResults(data) {
  const r = data.results || {};
  const sections = (r.sections || []).map((sec) => `
    <div class="card"><div class="stage">${esc(sec.stage || "")}</div><h3>${esc(sec.title)}</h3>
      ${(sec.metrics || []).map((m) => `<div class="metric"><span>${esc(m.name)}${m.note ? `<br><span class="muted small">${esc(m.note)}</span>` : ""}</span><b>${esc(m.value)}</b></div>`).join("")}
      ${sec.source ? `<p class="muted small" style="margin:10px 0 0">Source: ${esc(sec.source)}</p>` : ""}
    </div>`).join("");
  const reports = data.reports.length
    ? data.reports.map((p) => `<a class="btn" href="${esc(p.url)}" target="_blank" rel="noopener">${esc(p.name)}</a>`).join("")
    : '<span class="muted">No report page yet. Put HTML pages (and their images) in <code>web/reports/</code> and redeploy.</span>';
  return `
    ${r.updated ? `<p class="muted small">Numbers as of ${esc(r.updated)}.</p>` : ""}
    <div class="results-grid">${sections || '<div class="card empty">No results file (web/reports/results.json).</div>'}</div>
    <div class="card section" style="margin-top:16px"><h3>Detailed reports</h3><div class="row">${reports}</div></div>`;
}

route();
