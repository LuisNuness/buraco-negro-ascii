const canvas = document.getElementById("scene");
const ctx = canvas.getContext("2d");

const hudTime = document.getElementById("hud-time");
const hudMetrics = document.getElementById("hud-metrics");
const hudLetters = document.getElementById("hud-letters");
const hudFps = document.getElementById("hud-fps");
const codeBody = document.getElementById("code-body");
const breadcrumbFn = document.getElementById("breadcrumb-fn");
const signatureOverlay = document.getElementById("signature-overlay");
const sigWriteWrap = document.getElementById("sig-write-wrap");
const sigPath = document.getElementById("sig-path");

const pauseBtn = document.getElementById("pause-btn");
const paceBtn = document.getElementById("pace-btn");
const replayBtn = document.getElementById("replay-btn");

const PYTHON_LINES = [
  "import math",
  "import numpy as np",
  "",
  "TAU = 2.0 * np.pi",
  "R0 = 0.24",
  "R_IN = 0.26",
  "R_OUT = 1.05",
  "TILT = 0.24",
  "FLASH = 10.6",
  "FILL = list(' .,:;-=+*#%@')",
  "TANGENT_LETTERS = list('BLACKHOLEVENTHORIZON')",
  "",
  "def smooth(x):",
  "    t = np.clip(x, 0.0, 1.0)",
  "    return t * t * (3.0 - 2.0 * t)",
  "",
  "def gas(phi, rho, t, w):",
  "    arm1 = np.sin(2.0 * phi - 7.5 * np.log(np.maximum(rho, 1e-4)) - w * 2.2)",
  "    arm2 = np.cos(3.0 * phi - 5.2 * np.log(np.maximum(rho, 1e-4)) - w * 1.6)",
  "    streak = 0.55 + 0.30 * arm1 + 0.15 * arm2",
  "    return streak",
  "",
  "def accretion_disk(X, Y, t, w, inc):",
  "    v = -X * np.sin(TILT) + Y * np.cos(TILT)",
  "    u =  X * np.cos(TILT) + Y * np.sin(TILT)",
  "    rho = np.hypot(u, v / inc)",
  "    phi = np.arctan2(v / inc, u)",
  "    streak = gas(phi, rho, t, w)",
  "    edge = smooth((rho - R_IN) / (0.25 * R0)) * smooth((R_OUT - rho) / 0.28)",
  "    heat = 1.5 * edge * streak * (R_IN / np.maximum(rho, R_IN))",
  "    heat *= 1.0 - 0.24 * u / np.maximum(rho, 0.08)",
  "    return heat, u, v",
  "",
  "def lensed_halo(r, ang, t, w):",
  "    top = 0.5 - 0.5 * np.sin(ang - TILT)",
  "    side = np.abs(np.cos(ang - TILT)) ** 10",
  "    out = np.maximum(r - 1.1 * R0, 0.0)",
  "    band = np.exp(-out / (0.2 * R0 + 0.24 * R0 * top + 0.45 * R0 * side))",
  "    return 1.2 * band * (0.5 + 0.8 * top)",
  "",
  "def frame(t, cols, rows, aspect):",
  "    ring = photon_ring(r, ang, t)",
  "    disk, u, v = accretion_disk(X, Y, t, w, inc)",
  "    halo = lensed_halo(r, ang, t, w)",
  "    shock = shockwave(r, t, FLASH)",
  "    signature = write_signature('Luís Nunes', t - 11.4)",
  "    return render_ascii(disk, halo, ring, shock)",
];

const TAU = Math.PI * 2;
const R0 = 0.24;
const R_IN = 0.26;
const R_OUT = 1.05;
const TILT = 0.24;
const SIN_TILT = Math.sin(TILT);
const COS_TILT = Math.cos(TILT);
const FLASH = 10.6;
const SIG_START = 11.4;
const SIG_DURATION = 2.0;

const HEAT_STOPS = [
  [38, 22, 14],
  [92, 56, 34],
  [162, 108, 66],
  [222, 168, 112],
  [255, 226, 184],
  [255, 250, 240],
];

const FILL_CHARS = [" ", ".", ":", "-", "=", "+", "*", "#", "%", "@", "W", "M"];
const TANGENT_WORD = "BLACKHOLEVENTHORIZON";

const PACES = [0.75, 1.0, 1.35];
let paceIndex = 1;
if (paceBtn) paceBtn.textContent = `${PACES[paceIndex]}x`;

let width = 0;
let height = 0;
let cols = 0;
let rows = 0;
let cellW = 6.2;
let cellH = 9.6;

let gridX = new Float32Array(0);
let gridY = new Float32Array(0);
let gridR = new Float32Array(0);
let gridAng = new Float32Array(0);
let gridRnd = new Float32Array(0);
let gridHsh = new Float32Array(0);

let lastFrameTime = performance.now();
let simTime = 0;
let paused = false;
let fpsSmooth = 60;
let sigPathLen = 0;

if (sigPath && typeof sigPath.getTotalLength === "function") {
  sigPathLen = sigPath.getTotalLength();
  sigPath.style.strokeDasharray = `${sigPathLen}`;
  sigPath.style.strokeDashoffset = `${sigPathLen}`;
}

function smooth(x) {
  const t = x < 0 ? 0 : x > 1 ? 1 : x;
  return t * t * (3 - 2 * t);
}

function clamp01(x) {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function heatColor(h) {
  const t = clamp01(h / 1.45) * (HEAT_STOPS.length - 1);
  const i = Math.min(HEAT_STOPS.length - 2, Math.floor(t));
  const f = t - i;
  const a = HEAT_STOPS[i];
  const b = HEAT_STOPS[i + 1];
  const r = Math.round(a[0] + (b[0] - a[0]) * f);
  const g = Math.round(a[1] + (b[1] - a[1]) * f);
  const bl = Math.round(a[2] + (b[2] - a[2]) * f);
  return `rgb(${r},${g},${bl})`;
}

function gasField(phi, rho, w) {
  const safeRho = rho > 1e-4 ? rho : 1e-4;
  const lnR = Math.log(safeRho);
  const arm1 = Math.sin(2.0 * phi - 7.4 * lnR - w * 2.2);
  const arm2 = Math.cos(3.0 * phi - 5.1 * lnR - w * 1.6);
  const dust = Math.sin(5.0 * phi - 11.0 * lnR - w * 3.0);
  return 0.56 + 0.28 * arm1 + 0.11 * arm2 + 0.05 * dust;
}

function tangentChar(tx, ty) {
  const ang = Math.atan2(ty, tx);
  const idx = Math.floor((((ang + Math.PI) / TAU) * TANGENT_WORD.length) % TANGENT_WORD.length);
  return TANGENT_WORD[Math.abs(idx) % TANGENT_WORD.length];
}

function highlightPython(line) {
  if (!line) return " ";
  const escaped = line
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

  const commentIdx = escaped.indexOf("#");
  let codePart = escaped;
  let commentPart = "";
  if (commentIdx !== -1) {
    codePart = escaped.slice(0, commentIdx);
    commentPart = `<span class="cm">${escaped.slice(commentIdx)}</span>`;
  }

  codePart = codePart
    .replace(/'[^']*'/g, (m) => `<span class="str">${m}</span>`)
    .replace(/\b(import|def|return|if)\b/g, '<span class="kw">$1</span>')
    .replace(
      /\b(smooth|gas|accretion_disk|lensed_halo|frame|photon_ring|shockwave|write_signature|render_ascii|list)\b/g,
      '<span class="fn">$1</span>'
    )
    .replace(/\b(\d+\.\d+|\d+)\b/g, '<span class="num">$1</span>');

  return codePart + commentPart;
}

function getCodeWindow(t) {
  const sigLineIdx = PYTHON_LINES.findIndex((l) => l.includes("write_signature"));
  const lastBeforeSig = Math.max(0, (sigLineIdx !== -1 ? sigLineIdx : PYTHON_LINES.length - 2) - 1);
  let activeIdx;
  if (t >= SIG_START - 0.6) {
    activeIdx = sigLineIdx !== -1 ? sigLineIdx : PYTHON_LINES.length - 2;
  } else {
    const progress = clamp01(t / (SIG_START - 0.6));
    activeIdx = Math.min(lastBeforeSig, Math.floor(progress * Math.max(1, PYTHON_LINES.length - 3)));
  }
  const windowSize = 10;
  const start = Math.max(0, Math.min(PYTHON_LINES.length - windowSize, activeIdx - 5));
  const end = Math.min(PYTHON_LINES.length, start + windowSize);
  const breadcrumb = activeIdx < 21 ? "gas" : activeIdx < 32 ? "accretion_disk" : activeIdx < 39 ? "lensed_halo" : "frame";
  return { start, end, activeIdx, breadcrumb };
}

function updateCodeEditor(t) {
  if (!codeBody) return;
  const { start, end, activeIdx, breadcrumb } = getCodeWindow(t);
  if (breadcrumbFn) breadcrumbFn.textContent = breadcrumb;
  let html = "";
  for (let i = start; i < end; i++) {
    html +=
      `<div class="code-line ${i === activeIdx ? "active" : ""}">` +
      `<span class="ln">${i + 1}</span>` +
      `<span>${highlightPython(PYTHON_LINES[i])}</span>` +
      `</div>`;
  }
  codeBody.innerHTML = html;
}

function updateSignatureWrite(t) {
  if (!signatureOverlay || !sigWriteWrap) return;
  if (t < SIG_START) {
    signatureOverlay.classList.remove("active");
    sigWriteWrap.style.clipPath = "inset(0 100% 0 0)";
    if (sigPath && sigPathLen > 0) {
      sigPath.style.strokeDashoffset = `${sigPathLen}`;
    }
    return;
  }

  signatureOverlay.classList.add("active");
  const p = smooth((t - SIG_START) / SIG_DURATION);
  const hideRight = (1 - p) * 100;
  sigWriteWrap.style.clipPath = `inset(0 ${hideRight.toFixed(2)}% 0 0)`;

  if (sigPath && sigPathLen > 0) {
    const lineP = clamp01((p - 0.55) / 0.45);
    sigPath.style.strokeDashoffset = `${(sigPathLen * (1 - lineP)).toFixed(2)}`;
  }
}

function rebuildGrid() {
  const dpr = exporting ? 1 : Math.min(window.devicePixelRatio || 1, 1.5);
  width = Math.max(240, canvas.parentElement.offsetWidth);
  height = Math.max(240, canvas.parentElement.offsetHeight);

  canvas.width = Math.floor(width * dpr);
  canvas.height = Math.floor(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const cellScale = width / 405;
  cellW = 5.6 * cellScale;
  cellH = 8.8 * cellScale;

  cols = Math.floor(width / cellW);
  rows = Math.floor(height / cellH);

  const total = cols * rows;
  gridX = new Float32Array(total);
  gridY = new Float32Array(total);
  gridR = new Float32Array(total);
  gridAng = new Float32Array(total);
  gridRnd = new Float32Array(total);
  gridHsh = new Float32Array(total);

  const aspect = width / height;
  // Escala equilibrada para caber o disco inteiro sem cortar nas bordas do 9:16
  const scaleY = 1.12;
  const scaleX = 1.02;

  let idx = 0;
  for (let r = 0; r < rows; r++) {
    const ny = ((r + 0.5) / rows - 0.48) * 2.0 * scaleY;
    for (let c = 0; c < cols; c++) {
      const nx = ((c + 0.5) / cols - 0.5) * 2.0 * Math.max(aspect, 0.92) * scaleX;
      gridX[idx] = nx;
      gridY[idx] = ny;
      gridR[idx] = Math.hypot(nx, ny);
      gridAng[idx] = Math.atan2(ny, nx);

      const s1 = Math.sin((c + 1) * 12.9898 + (r + 1) * 78.233) * 43758.5453;
      const s2 = Math.sin((c + 1) * 39.346 + (r + 1) * 11.135) * 24634.6345;
      gridRnd[idx] = s1 - Math.floor(s1);
      gridHsh[idx] = s2 - Math.floor(s2);
      idx++;
    }
  }
}

let exporting = false;
let lastMetrics = { spin: 0, heat: 0, letters: 0 };

function renderFrame(now, exportT = null) {
  if (exporting && exportT === null) return;
  if (exportT !== null) {
    simTime = exportT;
    lastFrameTime = now;
  } else {
    const dt = Math.min(0.05, (now - lastFrameTime) / 1000);
    lastFrameTime = now;
    if (dt > 0) fpsSmooth = fpsSmooth * 0.9 + (1 / dt) * 0.1;
    if (!paused) simTime += dt * PACES[paceIndex];
  }

  const t = simTime;
  const cam = smooth(smooth((t - FLASH + 0.3) / 2.6));
  const zoom = 1.0 + 0.14 * cam;
  const inc = 0.145 + 0.04 * cam;
  const w = t * 0.62;
  const flash = Math.exp(-Math.pow((t - FLASH) / 0.24, 2));

  const ringK = smooth((t - 0.35) / 2.1);
  const diskOn = smooth((t - 4.8) / 2.6);
  const auraK = smooth((t - 2.0) / 1.7) * (1.0 - 0.58 * diskOn);
  const haloOn = smooth((t - 5.6) / 2.2);
  const span = R0 + diskOn * (R_OUT * 1.05 - R0);

  let frontShock = 0;
  let shockDecay = 0;
  if (t > FLASH) {
    frontShock = R0 + (t - FLASH) * 0.52;
    shockDecay = Math.exp(-(t - FLASH) * 0.65);
  }

  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, width, height);

  ctx.font = `600 ${Math.round(cellH * 0.94)}px Consolas, "Courier New", monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  let letterCount = 0;
  let heatSum = 0;
  let idx = 0;

  for (let r = 0; r < rows; r++) {
    const py = (r + 0.5) * cellH;
    for (let c = 0; c < cols; c++, idx++) {
      const px = (c + 0.5) * cellW;

      const X = gridX[idx] / zoom;
      const Y = (gridY[idx] + 0.01 * cam) / zoom;
      const rad = zoom === 1 ? gridR[idx] : Math.hypot(X, Y);
      const ang = gridAng[idx];
      const rnd = gridRnd[idx];
      const hsh = gridHsh[idx];

      let around = ((ang + Math.PI * 0.5) % TAU) / TAU;
      if (around < 0) around += 1;
      const ringDist = (rad - 1.02 * R0) / (0.044 * R0);
      const ring = Math.exp(-ringDist * ringDist) * smooth((ringK - around) * 14.0);

      const radialAfterR0 = Math.max(0, rad - R0);
      const ringsGas = gasField(ang - TILT, R_IN + radialAfterR0, w);
      const puffWave =
        0.5 +
        0.5 * Math.sin(2.0 * ang + Math.sin(5.0 * rad - 0.55 * t) * 1.4 + 0.45 * t);
      const puff = puffWave * (1.0 - diskOn) + ringsGas * diskOn;
      const reach = 0.34 * R0 * (0.72 + 0.62 * puff);
      const aura = auraK * Math.pow(Math.exp(-radialAfterR0 / reach), 1.55);

      const u = X * COS_TILT + Y * SIN_TILT;
      const v = -X * SIN_TILT + Y * COS_TILT;
      const vInc = v / inc;
      const rho = Math.hypot(u, vInc);
      const phi = Math.atan2(vInc, u);
      const streak = gasField(phi, rho, w);

      const edgeIn = smooth((rho - R_IN) / (0.24 * R0));
      const edgeOut = smooth((R_OUT - rho) / 0.30);
      let disk =
        1.55 *
        edgeIn *
        edgeOut *
        streak *
        (R_IN / Math.max(rho, R_IN)) *
        smooth((t - 4.8) / 0.85) *
        smooth((span - Math.abs(u)) / 0.55);
      disk *= 1.0 - 0.24 * (u / Math.max(rho, 0.08));

      const top = 0.5 - 0.5 * Math.sin(ang - TILT);
      const side = Math.pow(Math.abs(Math.cos(ang - TILT)), 10);
      const outH = Math.max(0, rad - 1.08 * R0);
      const band = Math.exp(-outH / (0.20 * R0 + 0.25 * R0 * top + 0.44 * R0 * side));
      const rhoH = (1.0 - side) * (R_IN + Math.max(0, rad - R0) * 2.5) + side * rad;
      const flowH = gasField(ang - TILT, rhoH, w);
      const halo =
        1.22 *
        band *
        flowH *
        (0.52 + 0.82 * top) *
        (1.0 - 0.22 * Math.cos(ang)) *
        haloOn;

      let shock = 0;
      if (t > FLASH) {
        const sd = (rad - frontShock) / 0.032;
        shock = Math.exp(-sd * sd) * shockDecay;
      }

      const aClip = clamp01(aura * 0.58);
      const hClip = clamp01(halo);
      const soft = 1.0 - (1.0 - aClip) * (1.0 - hClip);
      let heat = Math.max(soft, Math.max(disk, halo));
      heat = Math.max(heat, ring * (0.92 + 0.28 * smooth((t - 5.0) / 2.0)));
      heat = heat * (1.0 + 1.35 * flash) + shock * 0.85;

      const inside = rad < R0 * 0.96;
      const frontSide = v > 0;
      if (inside) {
        if (!frontSide) heat = 0;
        else heat = disk > 0.22 ? disk : 0;
      }

      const isStar = !inside && rnd < 0.0028 && heat < 0.07;
      if (isStar) {
        const twinkle = 0.35 + 0.65 * Math.sin(t * 2.2 + hsh * TAU);
        ctx.fillStyle = `rgba(220, 215, 210, ${twinkle * 0.65})`;
        ctx.fillText(hsh > 0.5 ? "." : "+", px, py);
        continue;
      }

      if (heat <= 0.068) continue;

      letterCount++;
      heatSum += heat;

      const isRing = ring > aura * 0.82 && ring > disk * 0.95 && ring > halo * 0.95;
      let ch;
      if (isRing) {
        ch = tangentChar(-Math.sin(ang), Math.cos(ang));
      } else {
        const level = Math.min(
          FILL_CHARS.length - 1,
          Math.max(1, Math.floor(heat * 6.8 + hsh * 1.4))
        );
        ch = FILL_CHARS[level];
      }

      ctx.fillStyle = heatColor(heat);
      ctx.fillText(ch, px, py);
    }
  }

  updateSignatureWrite(t);

  if (hudTime) hudTime.textContent = `t ${t.toFixed(2).padStart(5, "0")}s`;
  if (hudMetrics) {
    const avgHeat = letterCount > 0 ? heatSum / letterCount : 0;
    hudMetrics.textContent = `spin ${w.toFixed(2)}   heat ${avgHeat.toFixed(2)}`;
  }
  if (hudLetters) hudLetters.textContent = `letters ${letterCount}`;
  if (hudFps) hudFps.textContent = "running - 60 fps";

  lastMetrics = {
    spin: w,
    heat: letterCount > 0 ? heatSum / letterCount : 0,
    letters: letterCount,
  };
  updateCodeEditor(t);
  if (exportT === null) requestAnimationFrame(renderFrame);
}

if (pauseBtn) {
  pauseBtn.addEventListener("click", () => {
    paused = !paused;
    pauseBtn.textContent = paused ? "▶" : "❚❚";
  });
}
if (paceBtn) {
  paceBtn.addEventListener("click", () => {
    paceIndex = (paceIndex + 1) % PACES.length;
    paceBtn.textContent = `${PACES[paceIndex]}x`;
  });
}
if (replayBtn) {
  replayBtn.addEventListener("click", () => {
    simTime = 0;
    updateSignatureWrite(0);
  });
}

window.addEventListener("resize", rebuildGrid);
rebuildGrid();
requestAnimationFrame(renderFrame);
/* ============================================================
   EXPORTAÇÃO MP4 1080x1920 (9:16) — frame a frame, sem gravar tela
   Botão "MP4" nos controles ou tecla E.
   Renderiza a animação com tempo virtual (t = frame / fps) e
   codifica com WebCodecs + mp4-muxer. Sem engasgo, sem corte,
   qualidade máxima. Se o navegador não tiver WebCodecs,
   cai para MediaRecorder (WebM em tempo real).
   ============================================================ */

const EXPORT_W = 1080;
const EXPORT_H = 1920;
const EXPORT_FPS = 60;
const EXPORT_DURATION = 16; // s — assinatura termina em 13.4s, sobra respiro
const EXPORT_BITRATE = 20_000_000;

const exportBtn = document.getElementById("export-btn");
const frameEl = document.querySelector(".frame-9x16");

window.addEventListener("keydown", (e) => {
  if (e.key === "h" || e.key === "H") frameEl?.classList.toggle("clean-mode");
  if (e.key === "e" || e.key === "E") exportMP4();
});
exportBtn?.addEventListener("click", exportMP4);

function roundRectPath(c, x, y, w, h, r) {
  c.beginPath();
  c.moveTo(x + r, y);
  c.arcTo(x + w, y, x + w, y + h, r);
  c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r);
  c.arcTo(x, y, x + w, y, r);
  c.closePath();
}

const TOKEN_COLORS = [
  [/'[^']*'/g, "#ce9178"],
  [/\b(import|def|return|if)\b/g, "#c586c0"],
  [/\b(smooth|gas|accretion_disk|lensed_halo|frame|photon_ring|shockwave|write_signature|render_ascii|list)\b/g, "#dcdcaa"],
  [/\b(\d+\.\d+|\d+)\b/g, "#b5cea8"],
];

function drawCodeLine(c, x, y, line) {
  const spans = [];
  for (const [re, color] of TOKEN_COLORS) {
    re.lastIndex = 0;
    let m;
    while ((m = re.exec(line)) !== null) spans.push([m.index, m.index + m[0].length, color]);
  }
  spans.sort((a, b) => a[0] - b[0]);
  let pos = 0;
  let cx = x;
  const draw = (text, color) => {
    if (!text) return;
    c.fillStyle = color;
    c.fillText(text, cx, y);
    cx += c.measureText(text).width;
  };
  for (const [a, b, color] of spans) {
    if (a < pos) continue;
    draw(line.slice(pos, a), "#e2e0dc");
    draw(line.slice(a, b), color);
    pos = b;
  }
  draw(line.slice(pos), "#e2e0dc");
}

/* Compõe um frame completo (palco + HUD + assinatura + card de código)
   no canvas de exportação, replicando o layout do CSS em 1080x1920. */
function composeExportFrame(out, t) {
  const c = out.getContext("2d");
  const S = EXPORT_W / 405; // escala a partir do layout de ~405px de largura
  c.fillStyle = "#030203";
  c.fillRect(0, 0, EXPORT_W, EXPORT_H);

  const pad = 10 * S;
  const stageW = EXPORT_W - pad * 2;
  const stageH = EXPORT_H * 0.70;
  const stageX = pad;
  const stageY = pad;

  c.save();
  roundRectPath(c, stageX, stageY, stageW, stageH, 12 * S);
  c.clip();
  c.fillStyle = "#000";
  c.fillRect(stageX, stageY, stageW, stageH);
  c.drawImage(canvas, stageX, stageY, stageW, stageH);

  // HUD superior direito
  c.font = `${11 * S}px Consolas, "Courier New", monospace`;
  c.textBaseline = "alphabetic";
  const timeText = `t ${t.toFixed(2).padStart(5, "0")}s`;
  const tw = c.measureText(timeText).width;
  c.fillStyle = "#ffcf96";
  c.textAlign = "right";
  c.fillText("●", stageX + stageW - 14 * S - tw - 8 * S, stageY + 22 * S);
  c.fillStyle = "rgba(240,224,206,0.85)";
  c.fillText(timeText, stageX + stageW - 14 * S, stageY + 22 * S);

  // HUD inferior esquerdo
  c.textAlign = "left";
  c.font = `${10 * S}px Consolas, "Courier New", monospace`;
  c.fillStyle = "rgba(185,178,170,0.62)";
  c.fillText(
    `spin ${lastMetrics.spin.toFixed(2)}   heat ${lastMetrics.heat.toFixed(2)}`,
    stageX + 12 * S, stageY + stageH - 72 * S
  );
  c.fillText(`letters ${lastMetrics.letters}`, stageX + 12 * S, stageY + stageH - 58 * S);

  // Assinatura com escrita progressiva
  if (t >= SIG_START) {
    const p = smooth((t - SIG_START) / SIG_DURATION);
    c.font = `italic ${21 * S}px Georgia, "Times New Roman", serif`;
    const name = "Luís Nunes";
    const nameW = c.measureText(name).width;
    const nameX = stageX + stageW / 2 - nameW / 2;
    const nameY = stageY + stageH - 22 * S;
    c.save();
    c.beginPath();
    c.rect(nameX - 4 * S, nameY - 30 * S, (nameW + 8 * S) * p, 44 * S);
    c.clip();
    c.fillStyle = "rgba(255,234,212,0.94)";
    c.shadowColor = "rgba(255,170,100,0.35)";
    c.shadowBlur = 14 * S;
    c.fillText(name, nameX, nameY);
    c.shadowBlur = 0;
    const lineP = clamp01((p - 0.55) / 0.45);
    if (lineP > 0) {
      const lw = 134 * S;
      const lx = stageX + stageW / 2 - lw / 2;
      c.strokeStyle = "rgba(255,220,185,0.72)";
      c.lineWidth = 1.8 * S;
      c.beginPath();
      c.moveTo(lx + lw * 0.05, nameY + 8 * S);
      c.quadraticCurveTo(
        lx + lw / 2, nameY + 2 * S,
        lx + lw * (0.05 + 0.9 * lineP), nameY + 8 * S
      );
      c.stroke();
    }
    c.restore();
  }
  c.restore();

  // Card de código
  const cardX = pad;
  const cardW = stageW;
  const cardH = EXPORT_H * 0.295;
  const cardY = EXPORT_H - 14 * S - cardH;
  c.save();
  roundRectPath(c, cardX, cardY, cardW, cardH, 12 * S);
  c.clip();
  c.fillStyle = "rgba(18,16,20,0.94)";
  c.fillRect(cardX, cardY, cardW, cardH);

  const headerH = 32 * S;
  c.fillStyle = "rgba(28,25,30,0.95)";
  c.fillRect(cardX, cardY, cardW, headerH);
  const dotColors = ["#ff5f56", "#ffbd2e", "#27c93f"];
  dotColors.forEach((col, i) => {
    c.fillStyle = col;
    c.beginPath();
    c.arc(cardX + (14 + i * 14) * S, cardY + headerH / 2, 4.5 * S, 0, TAU);
    c.fill();
  });
  c.font = `${11 * S}px Consolas, "Courier New", monospace`;
  c.fillStyle = "rgba(235,228,220,0.85)";
  c.textAlign = "center";
  c.fillText("black-hole.py", cardX + cardW / 2, cardY + headerH / 2 + 4 * S);

  const footerH = 22 * S;
  const { start, end, activeIdx, breadcrumb } = getCodeWindow(t);
  const bodyY = cardY + headerH;
  const bodyH = cardH - headerH - footerH;
  const lineH = bodyH / 10;
  c.font = `${10.2 * S}px Consolas, "Courier New", monospace`;
  c.textAlign = "left";
  for (let i = start; i < end; i++) {
    const ly = bodyY + (i - start) * lineH;
    if (i === activeIdx) {
      c.fillStyle = "rgba(255,195,130,0.10)";
      c.fillRect(cardX + 6 * S, ly + 2 * S, cardW - 12 * S, lineH - 2 * S);
    }
    c.fillStyle = "#5e5a62";
    c.textAlign = "right";
    c.fillText(String(i + 1), cardX + 34 * S, ly + lineH * 0.72);
    c.textAlign = "left";
    drawCodeLine(c, cardX + 44 * S, ly + lineH * 0.72, PYTHON_LINES[i]);
  }

  c.fillStyle = "rgba(14,12,16,0.9)";
  c.fillRect(cardX, cardY + cardH - footerH, cardW, footerH);
  c.font = `${9.5 * S}px Consolas, "Courier New", monospace`;
  c.fillStyle = "rgba(185,176,168,0.72)";
  c.textAlign = "left";
  c.fillText(breadcrumb, cardX + 10 * S, cardY + cardH - footerH / 2 + 3.5 * S);
  c.textAlign = "right";
  c.fillText("running - 60 fps", cardX + cardW - 10 * S, cardY + cardH - footerH / 2 + 3.5 * S);
  c.restore();

  c.strokeStyle = "rgba(255,210,170,0.14)";
  c.lineWidth = S;
  roundRectPath(c, cardX, cardY, cardW, cardH, 12 * S);
  c.stroke();
}

function downloadBlob(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

async function exportMP4() {
  if (exporting) return;
  exporting = true;
  const label = exportBtn?.textContent;
  const setProgress = (p) => { if (exportBtn) exportBtn.textContent = `${Math.round(p * 100)}%`; };

  // Palco em tamanho real de exportação (escalado só na tela)
  frameEl.classList.add("exporting");
  const fit = Math.min(1, window.innerWidth / EXPORT_W, window.innerHeight / EXPORT_H);
  frameEl.style.transform = `scale(${fit})`;
  rebuildGrid();

  const out = document.createElement("canvas");
  out.width = EXPORT_W;
  out.height = EXPORT_H;
  const totalFrames = EXPORT_FPS * EXPORT_DURATION;

  try {
    if (!("VideoEncoder" in window)) throw new Error("sem WebCodecs");
    const { Muxer, ArrayBufferTarget } = await import(
      "https://cdn.jsdelivr.net/npm/mp4-muxer@5/+esm"
    );
    const muxer = new Muxer({
      target: new ArrayBufferTarget(),
      video: { codec: "avc", width: EXPORT_W, height: EXPORT_H },
      fastStart: "in-memory",
    });
    const encoder = new VideoEncoder({
      output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
      error: (e) => { throw e; },
    });
    encoder.configure({
      codec: "avc1.640028",
      width: EXPORT_W,
      height: EXPORT_H,
      bitrate: EXPORT_BITRATE,
      framerate: EXPORT_FPS,
    });

    for (let i = 0; i < totalFrames; i++) {
      const t = i / EXPORT_FPS;
      renderFrame(performance.now(), t);
      composeExportFrame(out, t);
      const frame = new VideoFrame(out, {
        timestamp: (i * 1e6) / EXPORT_FPS,
        duration: 1e6 / EXPORT_FPS,
      });
      encoder.encode(frame, { keyFrame: i % 120 === 0 });
      frame.close();
      while (encoder.encodeQueueSize > 10) {
        await new Promise((r) => setTimeout(r, 5));
      }
      if (i % 30 === 0) {
        setProgress(i / totalFrames);
        await new Promise((r) => setTimeout(r, 0)); // deixa a UI respirar
      }
    }
    await encoder.flush();
    muxer.finalize();
    downloadBlob(
      new Blob([muxer.target.buffer], { type: "video/mp4" }),
      "black-hole-1080x1920.mp4"
    );
  } catch (err) {
    console.warn("WebCodecs indisponível, usando MediaRecorder:", err);
    await exportWebM(out, totalFrames, setProgress);
  } finally {
    exporting = false;
    frameEl.classList.remove("exporting");
    frameEl.style.transform = "";
    if (exportBtn) exportBtn.textContent = label;
    simTime = 0;
    lastFrameTime = performance.now();
    rebuildGrid();
    requestAnimationFrame(renderFrame);
  }
}

/* Fallback: grava o canvas composto em tempo real (WebM, alta qualidade) */
async function exportWebM(out, totalFrames, setProgress) {
  const stream = out.captureStream(EXPORT_FPS);
  const recorder = new MediaRecorder(stream, {
    mimeType: "video/webm;codecs=vp9",
    videoBitsPerSecond: 25_000_000,
  });
  const chunks = [];
  recorder.ondataavailable = (e) => chunks.push(e.data);
  const done = new Promise((r) => (recorder.onstop = r));
  recorder.start();
  const start = performance.now();
  await new Promise((resolve) => {
    const tick = () => {
      const t = (performance.now() - start) / 1000;
      if (t >= EXPORT_DURATION) return resolve();
      renderFrame(performance.now(), t);
      composeExportFrame(out, t);
      setProgress(t / EXPORT_DURATION);
      requestAnimationFrame(tick);
    };
    tick();
  });
  recorder.stop();
  await done;
  downloadBlob(new Blob(chunks, { type: "video/webm" }), "black-hole-1080x1920.webm");
}
