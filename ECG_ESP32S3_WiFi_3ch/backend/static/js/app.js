const socket = io();

const cardsEl = document.getElementById("lead-cards");
const startBtn = document.getElementById("start-btn");
const stopBtn = document.getElementById("stop-btn");
const deviceStatusIndicator = document.getElementById("device-status-indicator");
const deviceIpLabel = document.getElementById("device-ip-label");
const searchInfoEl = document.getElementById("search-info");
const espHostInput = document.getElementById("esp-host");
const espConnectBtn = document.getElementById("esp-connect-btn");
const heartRateValueEl = document.getElementById("heart-rate-value");
const downloadLink = document.getElementById("download-link");
const rawLink = document.getElementById("raw-link");
const labelSelect = document.getElementById("label-select");
const startIdInput = document.getElementById("start-id");
const liveChannelWrap = document.getElementById("live-channel-wrap");
const liveChannelSelect = document.getElementById("live-channel");
const recInfo = document.getElementById("rec-info");
const formatHint = document.getElementById("format-hint");
const resultRow = document.getElementById("result-row");
const resultText = document.getElementById("result-text");
const linksRow = document.getElementById("links-row");

let cfg = null;
let channelsSeen = 0;

// ---- ECG screens: one monitor per channel (paper grid, 25 mm/s, calibrated gain, sweep or scroll) ----
const WINDOW_SEC = 6;          // 6 s on screen = 150 mm at 25 mm/s
const PAPER_SPEED = 25;        // mm/s
const AUTO_TARGET = 0.7;       // auto gain: the R peaks reach 70% of half the screen height
const CARD_HEIGHT_PX = 250;    // height of one channel monitor
const GPIO_PINS = [4, 5, 6];
const THEMES = {
  glow:    { glow: true, base: 0.56, bg: "#06304a", minor: "rgba(90,210,240,0.10)", major: "rgba(110,220,245,0.38)",
             trace: "#f2feff", halo: "#19d3ff", text: "rgba(150,225,245,0.8)" },
  paper:   { base: 0.5, bg: "#fff8f8", minor: "#f7d3d3", major: "#eba0a0", trace: "#101010", text: "#8a4a4a" },
  monitor: { base: 0.5, bg: "#050a07", minor: "#0f2216", major: "#1d4a2e", trace: "#39ff88", text: "#6fbf8f" },
};
const display = { style: "glow", mode: "sweep", gain: "auto", invert: false, paused: false,
                  view: "all", trace: "filtered" };

let fs = 500;
let ringLen = WINDOW_SEC * fs;
let rings = [];                // filtered signal: one Float32Array per channel (NaN = no data yet)
let rawRings = [];             // raw sensor signal (DC removed, mV): one Float32Array per channel
let voltRings = [];            // last 1 s of raw sensor volts per channel (signal-status chip)
let rawDc = [];                // slow DC estimate (volts) per channel
let head = 0;                  // next write position
let voltHead = 0;
let autoScale = [];            // smoothed px/mV for auto gain, per channel
let lastAutoCalc = 0;
let lastChip = 0;
let cards = [];                // {box, canvas, ctx, volt, chip, w, h}

function ensureRings(nCh, newFs) {
  if (newFs !== fs || rings.length !== nCh) {
    fs = newFs;
    ringLen = Math.round(WINDOW_SEC * fs);
    rings = Array.from({ length: nCh }, () => new Float32Array(ringLen).fill(NaN));
    rawRings = Array.from({ length: nCh }, () => new Float32Array(ringLen).fill(NaN));
    voltRings = Array.from({ length: nCh }, () => new Float32Array(Math.round(fs)).fill(NaN));
    rawDc = new Array(nCh).fill(null);
    autoScale = new Array(nCh).fill(0);
    head = 0;
    voltHead = 0;
  }
}

function channelName(c) {
  const names = cfg ? cfg.leads : [];
  return `CH${c + 1}` + (names[c] ? ` (${names[c]})` : "");
}

// one monitor (title bar + canvas) per channel
function buildCards(n) {
  if (cards.length === n) return;
  cardsEl.innerHTML = "";
  cards = [];
  for (let c = 0; c < n; c++) {
    const box = document.createElement("div");
    box.className = "lead-card";
    box.innerHTML =
      `<div class="lead-head"><span class="lead-title"></span>` +
      `<span class="lead-meta"><span class="lead-chip">--</span> ` +
      `<span class="lead-volt"><strong>0.000</strong> V</span></span></div>` +
      `<canvas class="lead-canvas"></canvas>`;
    cardsEl.appendChild(box);
    const canvas = box.querySelector("canvas");
    canvas.style.height = CARD_HEIGHT_PX + "px";
    box.querySelector(".lead-title").textContent =
      `${channelName(c)} - GPIO${GPIO_PINS[c] !== undefined ? GPIO_PINS[c] : "?"}`;
    cards.push({ box, canvas, ctx: canvas.getContext("2d"),
                 volt: box.querySelector(".lead-volt strong"), chip: box.querySelector(".lead-chip"),
                 title: box.querySelector(".lead-title"), w: 0, h: 0 });
  }
  applyView();
}

function applyView() {
  cards.forEach((k, c) => { k.box.style.display = (display.view === "all" || parseInt(display.view, 10) === c) ? "block" : "none"; });
  cards.forEach((k) => { k.canvas.style.height = (display.view === "all" ? CARD_HEIGHT_PX : CARD_HEIGHT_PX * 2) + "px"; });
}

function refreshTitles() {
  cards.forEach((k, c) => { k.title.textContent = `${channelName(c)} - GPIO${GPIO_PINS[c] !== undefined ? GPIO_PINS[c] : "?"}`; });
}

function sizeCard(k) {
  const dpr = window.devicePixelRatio || 1;
  const w = k.canvas.clientWidth, h = k.canvas.clientHeight;
  if (w !== k.w || h !== k.h) {
    k.w = w; k.h = h;
    k.canvas.width = Math.max(1, Math.round(w * dpr));
    k.canvas.height = Math.max(1, Math.round(h * dpr));
    k.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
}

function drawBackground(ctx, w, h, th) {
  if (th.glow) {                      // deep blue background with a soft light in the middle
    const g = ctx.createRadialGradient(w / 2, h * 0.5, 0, w / 2, h * 0.5, Math.max(w, h) * 0.62);
    g.addColorStop(0, "#0d5a7c");
    g.addColorStop(0.55, "#07405e");
    g.addColorStop(1, "#031a2c");
    ctx.fillStyle = g;
  } else {
    ctx.fillStyle = th.bg;
  }
  ctx.fillRect(0, 0, w, h);
}

// lines are anchored at the baseline cy so it always sits on a major line
function drawGrid(ctx, w, h, pxmm, th, cy) {
  for (let k = 0, x = 0; x <= w; k++, x = k * pxmm) {
    ctx.strokeStyle = k % 5 === 0 ? th.major : th.minor;
    ctx.lineWidth = k % 5 === 0 ? 1 : 0.6;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }
  for (let k = 0; cy - k * pxmm >= 0 || cy + k * pxmm <= h; k++) {
    ctx.strokeStyle = k % 5 === 0 ? th.major : th.minor;
    ctx.lineWidth = k % 5 === 0 ? 1 : 0.6;
    ctx.beginPath();
    ctx.moveTo(0, cy - k * pxmm); ctx.lineTo(w, cy - k * pxmm);
    ctx.moveTo(0, cy + k * pxmm); ctx.lineTo(w, cy + k * pxmm);
    ctx.stroke();
  }
}

function pxPerMv(c, buf, h, pxmm, recalc) {
  if (display.gain !== "auto") return pxmm * parseFloat(display.gain);   // mm/mV * px/mm
  if (recalc) {                            // recomputed 4x per second
    const vals = [];
    for (let i = 0; i < buf.length; i += 3) { const v = buf[i]; if (!Number.isNaN(v)) vals.push(Math.abs(v)); }
    if (vals.length > 200) {
      vals.sort((a, b) => a - b);
      const peak = Math.max(vals[Math.floor(vals.length * 0.995)], 0.02);   // ignore rare outliers
      const target = (h / 2) * AUTO_TARGET / peak;
      autoScale[c] = autoScale[c] ? autoScale[c] * 0.7 + target * 0.3 : target;
    }
  }
  return autoScale[c] || pxmm * 10;
}

function tracePath(ctx, buf, w, cy, scale, sign, gap, step) {
  const N = ringLen;
  ctx.beginPath();
  let pen = false, last = null;
  for (let i = 0; i < N; i += step) {
    // sweep: fixed screen position = ring index; scroll: oldest sample at the left
    const idx = display.mode === "sweep" ? i : (head + i) % N;
    if (display.mode === "sweep" && ((i - head + N) % N) < gap) { pen = false; continue; }   // erase bar
    const v = buf[idx];
    if (Number.isNaN(v)) { pen = false; continue; }
    const x = (i / (N - 1)) * w;
    const y = cy - sign * v * scale;
    if (pen) ctx.lineTo(x, y); else { ctx.moveTo(x, y); pen = true; }
    last = [x, y];
  }
  return last;
}

function drawCard(c, now, recalc) {
  const k = cards[c];
  if (!k || k.box.style.display === "none") return;
  sizeCard(k);
  const ctx = k.ctx, w = k.w, h = k.h;
  const th = THEMES[display.style];
  const pxmm = w / (WINDOW_SEC * PAPER_SPEED);
  const cy = Math.round(h * th.base);
  drawBackground(ctx, w, h, th);
  drawGrid(ctx, w, h, pxmm, th, cy);

  const buf = display.trace === "raw" ? rawRings[c] : rings[c];
  if (!buf) return;
  const scale = pxPerMv(c, buf, h, pxmm, recalc);
  const sign = display.invert ? -1 : 1;
  const gap = display.mode === "sweep" ? Math.round(fs * 0.25) : 0;
  const step = Math.max(1, Math.floor(ringLen / (w * 1.5)));   // max 1.5 points per pixel
  ctx.save();
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  if (th.glow) {                    // soft cyan halo, then a bright white core
    ctx.save();
    ctx.shadowColor = th.halo; ctx.shadowBlur = 18;
    ctx.strokeStyle = "rgba(25,211,255,0.55)"; ctx.lineWidth = 4.5;
    tracePath(ctx, buf, w, cy, scale, sign, gap, step); ctx.stroke();
    ctx.restore();
    ctx.save();
    ctx.shadowColor = th.halo; ctx.shadowBlur = 8;
    ctx.strokeStyle = th.trace; ctx.lineWidth = 1.8;
    const last = tracePath(ctx, buf, w, cy, scale, sign, gap, step); ctx.stroke();
    if (last && display.mode === "sweep") {           // glowing dot at the writing position
      ctx.fillStyle = "#ffffff"; ctx.shadowBlur = 16;
      ctx.beginPath(); ctx.arc(last[0], last[1], 3, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
  } else {
    ctx.strokeStyle = th.trace; ctx.lineWidth = 1.7;
    tracePath(ctx, buf, w, cy, scale, sign, gap, step); ctx.stroke();
  }
  ctx.restore();

  ctx.fillStyle = th.text;
  ctx.font = "12px Segoe UI, Arial, sans-serif";
  const gainTxt = display.gain === "auto" ? "auto gain" : `${display.gain} mm/mV`;
  const kind = display.trace === "raw" ? "raw" : "filtered";
  ctx.fillText(`${kind}   ${PAPER_SPEED} mm/s   ${gainTxt}${display.invert ? "   inverted" : ""}`, 10, 16);
}

// signal-status chip: tells at a glance whether a Candy is connected / saturated / flat
function updateChips() {
  cards.forEach((k, c) => {
    const vr = voltRings[c];
    if (!vr) return;
    let mn = Infinity, mx = -Infinity, n = 0;
    for (let i = 0; i < vr.length; i++) { const v = vr[i]; if (!Number.isNaN(v)) { n++; if (v < mn) mn = v; if (v > mx) mx = v; } }
    let text = "waiting", cls = "";
    if (n > fs * 0.5) {
      if (mx > 3.25 || mn < 0.05) { text = "saturated / check wiring"; cls = "bad"; }
      else if (mx - mn < 0.004) { text = "flat - no signal"; cls = "warn"; }
      else { text = "signal OK"; cls = "ok"; }
    }
    k.chip.textContent = text;
    k.chip.className = "lead-chip " + cls;
  });
}

function drawWaveform(now) {
  const recalc = now - lastAutoCalc > 250;
  if (recalc) lastAutoCalc = now;
  for (let c = 0; c < cards.length; c++) drawCard(c, now, recalc);
  if (now - lastChip > 500) { lastChip = now; updateChips(); }
  requestAnimationFrame(drawWaveform);
}
requestAnimationFrame(drawWaveform);
window.addEventListener("resize", () => { cards.forEach((k) => { k.w = 0; }); });

function pushChunk(data) {
  ensureRings(data.ch.length, data.fs);
  buildCards(data.ch.length);
  if (!display.paused) {
    const n = data.ch[0].length;
    const gain = cfg && cfg.amp_gain ? cfg.amp_gain : 1000;
    for (let c = 0; c < rings.length; c++) {
      const r = rings[c], src = data.ch[c];
      for (let i = 0; i < n; i++) r[(head + i) % ringLen] = src[i];
      // raw sensor trace: volts -> DC removed (slow average) -> mV at the body
      const rr = rawRings[c], rv = data.rawv ? data.rawv[c] : null;
      if (rv) {
        if (rawDc[c] === null) rawDc[c] = rv[0];
        const vr = voltRings[c], vl = vr.length;
        for (let i = 0; i < n; i++) {
          rawDc[c] = rawDc[c] * 0.998 + rv[i] * 0.002;
          rr[(head + i) % ringLen] = (rv[i] - rawDc[c]) * 1000.0 / gain;
          vr[(voltHead + i) % vl] = rv[i];
        }
      }
    }
    head = (head + n) % ringLen;
    voltHead = (voltHead + n) % (voltRings[0] ? voltRings[0].length : 1);
  }
  cards.forEach((k, c) => {             // raw sensor voltage of every channel
    k.volt.textContent = data.raw[c] !== undefined ? data.raw[c].toFixed(3) : "--";
  });
}

function setDeviceConnected(connected, espIp) {
  if (connected) {
    deviceStatusIndicator.textContent = "ESP32-S3 Connected";
    deviceStatusIndicator.className = "status connected";
    deviceIpLabel.textContent = espIp ? `(device IP: ${espIp})` : "";
    startBtn.disabled = false;
  } else {
    deviceStatusIndicator.textContent = "Waiting for ESP32-S3...";
    deviceStatusIndicator.className = "status stopped";
    deviceIpLabel.textContent = "";
    startBtn.disabled = true;
    stopBtn.disabled = true;
  }
}

// ---- Socket events ----
socket.on("ecg_chunk", (data) => {
  const nCh = data.ch.length;
  if (nCh !== channelsSeen) {
    channelsSeen = nCh;
    liveChannelSelect.innerHTML = "";
    const all = document.createElement("option");
    all.value = "all"; all.textContent = `All ${channelsSeen} channels`;
    liveChannelSelect.appendChild(all);
    for (let c = 0; c < channelsSeen; c++) {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = channelName(c);
      liveChannelSelect.appendChild(opt);
    }
    liveChannelWrap.style.display = channelsSeen > 1 ? "inline" : "none";
    display.view = "all";
    liveChannelSelect.value = "all";
  }
  pushChunk(data);
});
liveChannelSelect.addEventListener("change", () => { display.view = liveChannelSelect.value; autoScale = autoScale.map(() => 0); applyView(); });

socket.on("device_status", (data) => {
  setDeviceConnected(data.connected, data.esp_ip);
});

socket.on("heart_rate", (data) => {
  if (data.status === "ok" && data.bpm !== null) {
    heartRateValueEl.textContent = `${data.bpm} BPM`;
  } else {
    heartRateValueEl.textContent = "Calculating...";
  }
});

// ---- Status polling (also covers the case the page loads after the ESP32 connected) ----
async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    if (data.connected) {
      searchInfoEl.textContent = "";
    } else {
      const where = data.manual_host ? data.manual_host + ", " : "";
      searchInfoEl.textContent = `Searching ${where}${(data.scan_networks || []).join(", ")} and ${data.mdns_name} ...`;
    }
    setDeviceConnected(data.connected, data.esp_ip);
    if (data.recording) {
      startBtn.disabled = true;
      stopBtn.disabled = false;
      recInfo.textContent = `Recording ${data.recorded_seconds}s - ${data.segments_ready} row(s) ready`;
    } else {
      recInfo.textContent = "";
    }
  } catch (err) {
    // backend not reachable yet; ignore and retry
  }
}
pollStatus();
setInterval(pollStatus, 1000);

// ---- Dataset config (labels, lead names) ----
async function loadConfig() {
  const res = await fetch("/api/config");
  cfg = await res.json();
  refreshTitles();
  labelSelect.innerHTML = "";
  cfg.labels.forEach((l) => {
    const opt = document.createElement("option");
    opt.value = l;
    opt.textContent = l;
    labelSelect.appendChild(opt);
  });
  startIdInput.value = cfg.next_ecg_id;
  formatHint.textContent =
    `CSV format: ecg_id, label, then ${cfg.leads.join("/")} interleaved per sample ` +
    `(${cfg.segment_seconds * cfg.target_fs} samples @ ${cfg.target_fs} Hz, mV). ` +
    `One row per ${cfg.segment_seconds} s; the first ${cfg.skip_seconds} s are skipped, ` +
    `so record at least ${cfg.segment_seconds + cfg.skip_seconds} s per row.`;
}
loadConfig();

// ---- Start / Stop ----
startBtn.addEventListener("click", async () => {
  const res = await fetch("/api/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label: labelSelect.value, start_id: startIdInput.value }),
  });
  const data = await res.json();
  if (data.ok) {
    startBtn.disabled = true;
    stopBtn.disabled = false;
    labelSelect.disabled = true;
    startIdInput.disabled = true;
    resultRow.style.display = "none";
    linksRow.style.display = "none";
  } else {
    alert("Could not start: " + data.error);
  }
});

stopBtn.addEventListener("click", async () => {
  stopBtn.disabled = true;
  const res = await fetch("/api/stop", { method: "POST" });
  const data = await res.json();
  startBtn.disabled = false;
  labelSelect.disabled = false;
  startIdInput.disabled = false;
  recInfo.textContent = "";
  resultRow.style.display = "block";
  if (!data.ok) {
    resultText.textContent = data.error;
    return;
  }
  let html = "";
  if (data.csv_file) {
    html += `<strong>${data.rows} row(s)</strong> saved to <code>${data.csv_file}</code> ` +
            `(ecg_id ${data.first_id}-${data.last_id}, label <em>${data.label}</em>). ` +
            `Recorded ${data.duration_s}s, ${data.discarded_s}s left over at the end.`;
    downloadLink.href = `/download/${data.csv_file}`;
    downloadLink.style.display = "inline";
    cfg && (startIdInput.value = data.last_id + 1);
  } else {
    html += `<strong>No CSV row created.</strong> ${data.message || ""}`;
    downloadLink.style.display = "none";
  }
  if (data.raw_file) {
    rawLink.href = `/download/${data.raw_file}`;
    rawLink.style.display = "inline";
  } else {
    rawLink.style.display = "none";
  }
  (data.warnings || []).forEach((w) => { html += `<div class="warn">&#9888; ${w}</div>`; });
  resultText.innerHTML = html;
  linksRow.style.display = "flex";
});

// ---- manual ESP32-S3 IP ----
espConnectBtn.addEventListener("click", async () => {
  const host = espHostInput.value.trim();
  const res = await fetch("/api/esp_host", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ host }),
  });
  const data = await res.json();
  searchInfoEl.textContent = data.ok
    ? (host ? `Connecting to ${host} ...` : "Searching automatically ...")
    : "Error: " + data.error;
});

// ---- display controls ----
const filterOn = document.getElementById("filter-on");
const mainsSelect = document.getElementById("mains-select");
const styleSelect = document.getElementById("style-select");
const modeSelect = document.getElementById("mode-select");
const gainSelect = document.getElementById("gain-select");
const invertOn = document.getElementById("invert-on");
const smoothSelect = document.getElementById("smooth-select");
const qrsOnly = document.getElementById("qrs-only");
const pauseBtn = document.getElementById("pause-btn");
const traceSelect = document.getElementById("trace-select");
traceSelect.addEventListener("change", () => { display.trace = traceSelect.value; autoScale = autoScale.map(() => 0); });

function pushFilterSettings() {
  fetch("/api/live_filter", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ on: filterOn.checked, mains_hz: parseFloat(mainsSelect.value),
                           lp_hz: parseFloat(smoothSelect.value), qrs_only: qrsOnly.checked }),
  });
}
filterOn.addEventListener("change", pushFilterSettings);
mainsSelect.addEventListener("change", pushFilterSettings);
smoothSelect.addEventListener("change", pushFilterSettings);
qrsOnly.addEventListener("change", pushFilterSettings);
fetch("/api/config").then((r) => r.json()).then((c) => {
  filterOn.checked = c.live_filter;
  mainsSelect.value = String(c.mains_hz);
  smoothSelect.value = String(c.lp_hz);
  qrsOnly.checked = c.qrs_only !== false;
});
function applyStyle() {
  display.style = styleSelect.value;
  cards.forEach((k) => { k.canvas.style.background = THEMES[display.style].bg; });
}
applyStyle();
styleSelect.addEventListener("change", applyStyle);
modeSelect.addEventListener("change", () => { display.mode = modeSelect.value; });
gainSelect.addEventListener("change", () => { display.gain = gainSelect.value; autoScale = autoScale.map(() => 0); });
invertOn.addEventListener("change", () => { display.invert = invertOn.checked; });
pauseBtn.addEventListener("click", () => {
  display.paused = !display.paused;
  pauseBtn.textContent = display.paused ? "Resume" : "Pause";
});
