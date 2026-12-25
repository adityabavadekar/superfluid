// Superfluid runtime monitor — Material 3 tonal UI + zero external deps.
const $ = (id) => document.getElementById(id);
const colors = ["#a8c7fa", "#d0bcff", "#7dd3fc", "#f6c963", "#6dd58c", "#8e918f"];
const metricColors = ["#a8c7fa", "#f6c963", "#6dd58c", "#f2b8b5"];
const ms = (n) => n / 1e6;
const fmt = (n) => (Number.isFinite(n) ? n.toFixed(1) : "—");
const seconds = (e) => e.ns / 1e9;

const metrics = [
  ["Median", "ms", "P50 · total", "tone-info"],
  ["Tail P95", "ms", "P95 · total", "tone-warn"],
  ["Capture", "fps", "Target 30 fps", "tone-good"],
  ["Dropped", "", "Superseded", "tone-bad"],
];

$("metrics").innerHTML = metrics
  .map(
    ([label, unit, desc, tone], i) =>
      `<article class="panel metric ${tone}">
         <h2>${label}</h2>
         <div class="metric-val"><b id="v${i}">—</b><small>${unit}</small></div>
         <p id="d${i}">${desc}</p>
         <canvas id="s${i}"></canvas>
       </article>`,
  )
  .join("");

let journal = [];
let cursor = 0;
let now = 0;
let config = null;
let points = [];
let runMax = new Map();
let commands = new Map();
let activeEpoch = null;
let activeStartedWall = 0;
let totalPromptTokens = 0;
let totalCompletionTokens = 0;
let totalCostUsd = 0;
let lastIdleMessage = "Waiting for completed actions…";
let lastSourceText = "Waiting for source…";
let sysState = defaultSysState();
let frameLoaded = false;
let frameLoading = false;

const frameImg = $("frame");
if (frameImg) {
  frameImg.onload = () => {
    frameLoaded = true;
    frameLoading = false;
    frameImg.hidden = false;
  };
  frameImg.onerror = () => {
    frameLoaded = false;
    frameLoading = false;
  };
}

function defaultSysState() {
  return {
    micMode: "Off",
    micActive: false,
    hearing: false,
    fluxConnected: false,
    modelLabel: "Standby",
    modelMeta: "—",
    modelTone: "neutral",
    prefillLabel: "Standby",
    prefillTone: "neutral",
    execLabel: "Idle",
    execTone: "neutral",
    overlayActive: false,
    chainStep: 0,
    lastError: "",
  };
}

const duration = () => Number($("range").value);
const percentile = (values, p) => {
  if (!values.length) return NaN;
  const s = values.slice().sort((a, b) => a - b);
  return s[Math.ceil(s.length * p) - 1];
};

const maxStages = () => {
  const decision = config?.decision ?? 500;
  return [
    ["queue", "Queue", 5],
    ["resize", "Resize", 3],
    ["diff", "Diff", 2],
    ["encode", "Encode", 5],
    ["pack", "Pack", 2],
    ["uplink", "Uplink", 10],
    ["age", "Age", 80],
    ["decode", "Decode", 8],
    ["decision", "Decision", decision + 35],
    ["downlink", "Downlink", 5],
    ["wait", "Wait", 20],
    ["track", "Track", 5],
    ["execution", "Exec", 100],
    ["total", "Total", decision + 150],
  ];
};

function trackRunMax(events) {
  for (const e of events) {
    for (const [key] of maxStages()) {
      if (key === "age" && e.event !== "DECISION_START") continue;
      const ns = e[key + "_ns"];
      if (typeof ns !== "number" || !Number.isFinite(ns)) continue;
      const cur = runMax.get(key);
      if (!cur || ns > cur.ns) runMax.set(key, { ns, frame: e.frame });
    }
  }
}

function renderRunMax() {
  const root = $("max-items");
  if (!root) return;
  const all = maxStages().map(([key, label, budget]) => ({
    key,
    label,
    budget,
    cur: runMax.get(key) || null,
  }));
  // Show only the top 5 slowest recorded stages (fallback to core 5 before data arrives).
  const recorded = all.filter((x) => x.cur !== null).sort((a, b) => b.cur.ns - a.cur.ns);
  const fallbackKeys = ["total", "decision", "age", "decode", "execution"];
  const top5 =
    recorded.length >= 5
      ? recorded.slice(0, 5)
      : recorded.concat(
          all.filter((x) => x.cur === null && fallbackKeys.includes(x.key)),
        ).slice(0, 5);
  root.innerHTML = top5
    .map(({ label, budget, cur }) => {
      if (!cur) return `<span class="max-pill"><span>${label}</span><b>—</b></span>`;
      const val = ms(cur.ns);
      const cls = val > budget ? " bad" : val > budget * 0.75 ? " warn" : "";
      const tip =
        cur.frame == null
          ? `${label}: ${fmt(val)} ms (budget ${budget} ms)`
          : `${label}: ${fmt(val)} ms on f#${cur.frame} (budget ${budget} ms)`;
      return `<span class="max-pill${cls}" title="${tip}"><span>${label}</span><b>${fmt(val)}</b></span>`;
    })
    .join("");
}

function ensureCmd(epoch) {
  if (!commands.has(epoch)) {
    commands.set(epoch, {
      epoch,
      prompt: "",
      tier: "",
      frame: null,
      route: config?.backend ?? "connecting",
      status: "running",
      dsl: [],
      raw: "",
      parseErrors: 0,
      decisionMs: null,
      tokens: null,
      cost: 0,
    });
    if (commands.size > 40) {
      commands.delete(commands.keys().next().value);
    }
  }
  return commands.get(epoch);
}

function processAgentEvents(events) {
  for (const e of events) {
    const ep = e.epoch;
    if (e.event === "MIC_START") {
      sysState.micActive = true;
      sysState.micMode = e.mode === "deepgram_flux" ? `Flux · ${e.model || "en"}` : "REST VAD";
    } else if (e.event === "FLUX_CONNECTED") {
      sysState.micActive = true;
      sysState.fluxConnected = true;
      sysState.micMode = `Flux · ${e.model || "connected"}`;
    } else if (e.event === "FLUX_DISCONNECTED") {
      sysState.fluxConnected = false;
      sysState.hearing = false;
      sysState.micMode = "Flux reconnecting…";
    } else if (e.event === "MIC_STOP") {
      sysState.micActive = false;
      sysState.fluxConnected = false;
      sysState.hearing = false;
      sysState.micMode = "Off";
    } else if (e.event === "STT_TURN_START") {
      sysState.micActive = true;
      sysState.hearing = true;
    } else if (e.event === "STT_RESULT") {
      sysState.hearing = false;
      if (e.provider) sysState.micMode = `${e.provider} · ${e.stt_ms != null ? e.stt_ms + " ms" : "ok"}`;
    } else if (e.event === "OVERLAY_START") {
      sysState.overlayActive = true;
    } else if (e.event === "OVERLAY_STATUS") {
      if (e.status === "Listening") sysState.micActive = true;
    } else if (e.event === "PREFILL_READY") {
      sysState.prefillLabel = `Ready · ${fmt(e.total_ms)} ms`;
      sysState.prefillTone = "info";
    } else if (e.event === "PREFILL_REUSED") {
      sysState.prefillLabel = `Reused · −${fmt(e.saved_ms)} ms`;
      sysState.prefillTone = "ok";
    } else if (e.event === "SCREEN_CACHE_HIT") {
      sysState.prefillLabel = `Cache #${e.screen_id} · ${Math.round((e.similarity || 0) * 100)}%`;
      sysState.prefillTone = "ok";
    } else if (e.event === "LLM_ERROR") {
      sysState.lastError = `${e.provider || "llm"} ${e.rate_limited ? "429" : "err"}`;
      sysState.modelLabel = e.will_failover ? "Failover…" : sysState.lastError;
      sysState.modelTone = "warn";
    } else if (e.event === "LLM_FAILOVER") {
      sysState.modelLabel = `${e.provider}/${e.model}`;
      sysState.modelMeta = `failover #${e.failovers}`;
      sysState.modelTone = "warn";
    } else if (e.event === "LLM_CALL") {
      sysState.lastError = "";
      sysState.modelLabel = e.model || e.provider || config?.backend || "model";
      const tok = e.total_tokens ?? ((e.prompt_tokens || 0) + (e.completion_tokens || 0));
      sysState.modelMeta = `${fmt(e.latency_ms)} ms · ${tok} tok`;
      sysState.modelTone = "ok";
    } else if (e.event === "CHAIN_STEP") {
      sysState.chainStep = e.step || 0;
    } else if (e.event === "ACTION_START") {
      sysState.execLabel = e.dsl ? `Running ${e.dsl}` : "Executing action…";
      sysState.execTone = "warn";
    }
    if (e.event === "USAGE") {
      totalPromptTokens += e.prompt_tokens || 0;
      totalCompletionTokens += e.completion_tokens || 0;
      totalCostUsd += e.estimated_cost_usd || 0;
    }
    if (e.event === "ROUTED" && ep != null) {
      const c = ensureCmd(ep);
      if (e.prompt) c.prompt = e.prompt;
      if (e.tier) c.tier = e.tier;
      c.frame = e.frame;
      if (e.route === "instant") {
        c.route = e.tier || "instant";
        if (Array.isArray(e.actions) && e.actions.length) c.dsl = e.actions;
        c.decisionMs = 0;
        c.status = "done";
        if (e.summary && !c.raw) c.raw = e.summary;
        sysState.execLabel = e.matched ? `Instant · ${e.matched}` : "Instant shortcut";
        sysState.execTone = "ok";
      }
    } else if (e.event === "DECISION_START" && ep != null) {
      const isLive = config?.backend;
      const hasPrompt = typeof e.prompt === "string" && e.prompt.length > 0;
      if (isLive || hasPrompt) {
        const c = ensureCmd(ep);
        if (hasPrompt) c.prompt = e.prompt;
        c.frame = e.frame;
        c.route = config?.backend ?? "backend";
        c.status = "running";
        activeEpoch = ep;
        activeStartedWall = Date.now();
        sysState.chainStep = 1;
        sysState.execLabel = "Waiting for agent…";
        sysState.execTone = "warn";
      }
    } else if (e.event === "SERVER_SEND" && ep != null) {
      if (e.dsl) {
        sysState.execLabel = `Dispatch ${e.dsl}`;
        sysState.execTone = "info";
      }
      if (e.route === "instant") {
        const c = ensureCmd(ep);
        c.route = "instant";
        c.frame = e.frame;
        if (e.dsl) c.dsl.push(e.dsl);
        c.decisionMs = 0;
        c.status = "done";
      } else if (commands.has(ep)) {
        const c = commands.get(ep);
        if (e.dsl) c.dsl.push(e.dsl);
        if (e.decision_ns != null) c.decisionMs = ms(e.decision_ns);
      }
    } else if (e.event === "VLM_RESPONSE" && ep != null) {
      const c = ensureCmd(ep);
      c.frame = e.frame;
      c.route = e.model || e.backend || c.route;
      c.raw = Array.isArray(e.say) && e.say.length
        ? e.say.join(" · ")
        : (e.summary || e.raw_output || "");
      c.parseErrors = e.parse_errors || 0;
      c.decisionMs = ms(e.decision_ns || 0);
      if (e.prompt_tokens != null || e.completion_tokens != null) {
        c.tokens = (e.prompt_tokens || 0) + (e.completion_tokens || 0);
      }
      c.cost = e.estimated_cost_usd || 0;
      if (e.model) {
        sysState.modelLabel = e.model;
        sysState.modelMeta = `${fmt(c.decisionMs)} ms${c.tokens != null ? " · " + c.tokens + " tok" : ""}`;
        sysState.modelTone = e.cancelled ? "neutral" : "ok";
      }
      sysState.chainStep = 0;
      if (e.cancelled) {
        c.status = "cancelled";
        sysState.execLabel = "Cancelled";
        sysState.execTone = "neutral";
      } else if (c.parseErrors > 0 && (e.emitted || 0) === 0 && !(e.branches && e.branches.length)) {
        c.status = "parse_error";
        sysState.execLabel = "Parse error";
        sysState.execTone = "err";
      } else {
        c.status = "done";
        sysState.execLabel = Array.isArray(e.say) && e.say.length
          ? "Replied on overlay"
          : (e.emitted || 0) > 0
            ? `Done · ${e.emitted} actions`
            : "Done";
        sysState.execTone = "ok";
      }
      if (activeEpoch === ep) activeEpoch = null;
    } else if (e.event === "INTENT_IGNORED") {
      if (liveListening) {
        $("agent-state").textContent = `IGNORED · ${e.reason || "aside"}`;
        $("agent-state").className = "state-pill ready";
      }
    } else if (e.event === "PREEMPT") {
      if (activeEpoch != null && commands.has(activeEpoch)) {
        commands.get(activeEpoch).status = "cancelled";
      }
      activeEpoch = null;
      sysState.chainStep = 0;
      sysState.execLabel = "Preempted (barge-in)";
      sysState.execTone = "warn";
      if (liveListening) {
        $("agent-state").textContent = "BARGE-IN";
        $("agent-state").className = "state-pill thinking";
      }
    } else if (e.event === "CANCEL" && ep != null && commands.has(ep)) {
      const c = commands.get(ep);
      if (c.status === "running") c.status = "cancelled";
      if (activeEpoch === ep) activeEpoch = null;
    } else if (e.event === "ACTION_DONE" && ep != null && commands.has(ep)) {
      const c = commands.get(ep);
      if (c.status === "running") c.status = "done";
      sysState.execLabel = `Done · ${fmt(ms(e.execution_ns || 0))} ms`;
      sysState.execTone = "ok";
      if (activeEpoch === ep && config?.backend !== "local" && config?.backend !== "gemini") {
        activeEpoch = null;
      }
    }
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (ch) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch],
  );
}

function renderAgentConsole() {
  const pill = $("agent-state");
  const overlay = $("preview-overlay");
  const overlayText = $("overlay-text");

  if (activeEpoch != null) {
    const elapsed = ((Date.now() - activeStartedWall) / 1000).toFixed(1) + "s";
    pill.textContent = "THINKING · " + elapsed;
    pill.className = "state-pill thinking";
    overlay.hidden = false;
    overlayText.textContent = elapsed;
  } else {
    pill.textContent = "READY";
    pill.className = "state-pill ready";
    overlay.hidden = true;
  }

  const totalTok = totalPromptTokens + totalCompletionTokens;
  $("usage-totals").textContent =
    `${totalTok.toLocaleString()} tok · $${totalCostUsd.toFixed(4)}`;

  const feed = $("agent-feed");
  const latest =
    activeEpoch != null && commands.has(activeEpoch)
      ? commands.get(activeEpoch)
      : [...commands.values()].at(-1);
  if (!latest) {
    feed.innerHTML = `<div class="feed-empty">No commands yet.</div>`;
  } else {
    const c = latest;
    const cls =
      c.status === "running"
        ? "running"
        : c.status === "parse_error"
          ? "warn"
          : "done";
    const badgeCls =
      c.route === "instant"
        ? "inst"
        : c.status === "running"
          ? "run"
          : c.status === "parse_error"
            ? "err"
            : "ok";
    const badgeText =
      c.status === "running"
        ? "RUN"
        : c.status === "parse_error"
          ? "ERR"
          : c.status === "cancelled"
            ? "CANCEL"
            : c.route === "instant"
              ? "INSTANT"
              : "DONE";
    const dur =
      c.decisionMs == null
        ? "…"
        : c.decisionMs >= 1000
          ? (c.decisionMs / 1000).toFixed(2) + " s"
          : fmt(c.decisionMs) + " ms";
    const meta = [
      c.route,
      c.frame != null ? "f#" + c.frame : null,
      dur,
      c.tokens != null ? c.tokens + " tok" : null,
      c.dsl.length ? "→ " + c.dsl.join(", ") : null,
    ]
      .filter(Boolean)
      .join(" · ");
    const rawHtml = c.raw
      ? `<div class="cmd-raw">${escapeHtml(c.raw)}</div>`
      : "";
    feed.innerHTML = `<article class="cmd-item ${cls}">
      <div class="cmd-top">
        <span class="cmd-prompt">${escapeHtml(c.prompt || "Frame #" + (c.frame ?? "?"))}</span>
        <span class="cmd-badge ${badgeCls}">${badgeText}</span>
      </div>
      <div class="cmd-detail">${escapeHtml(meta)}</div>
      ${rawHtml}
    </article>`;
  }
  renderSystemState();
}

function renderSystemState() {
  const badge = $("sys-badge");
  const head = $("sys-headline");
  const grid = $("sys-grid");
  if (!badge || !head || !grid) return;

  const isListening = sysState.micActive || liveListening;
  const isHearing = sysState.hearing || liveSpeaking;

  if (activeEpoch != null) {
    const elapsed = ((Date.now() - activeStartedWall) / 1000).toFixed(1) + "s";
    badge.textContent = sysState.chainStep > 1 ? `STEP ${sysState.chainStep}` : "WAITING";
    badge.className = "state-pill thinking";
    head.textContent =
      sysState.chainStep > 1
        ? `Executing multi-step flow (step ${sysState.chainStep}) · ${elapsed}`
        : `Waiting for agent… · ${elapsed}`;
    head.className = "sys-headline warn";
  } else if (isHearing) {
    badge.textContent = "HEARING";
    badge.className = "state-pill thinking";
    head.textContent = "Capturing speech & prefilling baseline…";
    head.className = "sys-headline info";
  } else if (isListening) {
    badge.textContent = "LISTENING";
    badge.className = "state-pill ready";
    head.textContent = `Listening · ${liveListening ? "Browser live mic" : sysState.micMode}`;
    head.className = "sys-headline ok";
  } else {
    badge.textContent = "IDLE";
    badge.className = "state-pill";
    head.textContent = "Idle · ready for command";
    head.className = "sys-headline";
  }

  const micVal = isHearing
    ? "Hearing speech…"
    : liveListening
      ? "Browser Live"
      : sysState.micActive
        ? sysState.micMode
        : "Off";
  const micTone = isHearing ? "warn" : isListening ? "ok" : "neutral";

  const tiles = [
    ["Voice", micVal, micTone],
    ["Model", sysState.modelLabel, sysState.modelTone, sysState.modelMeta],
    ["Cache", sysState.prefillLabel, sysState.prefillTone],
    ["Pipe", sysState.execLabel, sysState.execTone, sysState.overlayActive ? "HUD" : ""],
  ];

  grid.innerHTML = tiles
    .map(([k, v, tone, sub]) => {
      const valText = sub && sub !== "—" ? `${v} · ${sub}` : v;
      return `<div class="sys-tile ${tone || "neutral"}">
        <span class="sys-k">${escapeHtml(k)}</span>
        <strong class="sys-v">${escapeHtml(valText)}</strong>
      </div>`;
    })
    .join("");
}

function plot(canvas, data, color, full = false, median) {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (!w || !h) return;
  const scale = devicePixelRatio || 1;
  canvas.width = w * scale;
  canvas.height = h * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const values = data.map((a) => a[1]);
  const lo = values.length ? Math.min(...values) : 0;
  const hi = values.length ? Math.max(...values) : 100;
  const step = values.length
    ? Math.max(1, Math.ceil((hi - lo) / 4 / 5) * 5)
    : 25;
  const min = values.length
    ? Math.max(0, Math.floor(lo / step) * step - step)
    : 0;
  const max = values.length
    ? Math.max(min + 5 * step, Math.ceil(hi / step) * step)
    : 100;
  let l = 0;
  if (full) {
    ctx.font = "10.5px ui-monospace, monospace";
    l = Math.max(48, Math.ceil(ctx.measureText(Math.round(max) + " ms").width) + 12);
  }
  const r = full ? w - 10 : w;
  const t = full ? 8 : 2;
  const b = full ? h - 20 : h - 2;
  const x = (v) => r - ((now - v) * (r - l)) / duration();
  const y = (v) => b - ((v - min) * (b - t)) / (max - min);
  canvas.dataset.padLeft = String(l);
  if (full) {
    ctx.fillStyle = "#8e918f";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const v = min + (i * (max - min)) / 4;
      ctx.fillText(Math.round(v) + " ms", l - 6, y(v) + 3);
      ctx.fillStyle = "#282a2f";
      ctx.fillRect(l, y(v), r - l, 1);
      ctx.fillStyle = "#8e918f";
    }
    ctx.textAlign = "center";
    for (let i = 0; i <= 3; i++) {
      ctx.fillText(
        i ? "-" + Math.round((duration() * i) / 3) + "s" : "now",
        x(now - (duration() * i) / 3),
        h - 4,
      );
    }
    if (!values.length) {
      ctx.fillStyle = "#8e918f";
      ctx.fillText(lastIdleMessage, (l + r) / 2, (t + b) / 2);
    }
  }
  if (!data.length) return;
  ctx.beginPath();
  for (const [time, value] of data) ctx.lineTo(x(time), y(value));
  ctx.strokeStyle = color;
  ctx.lineWidth = full ? 2 : 1.5;
  ctx.stroke();
  const grad = ctx.createLinearGradient(0, t, 0, b);
  grad.addColorStop(0, color + "38");
  grad.addColorStop(1, color + "00");
  ctx.lineTo(x(data.at(-1)[0]), b);
  ctx.lineTo(x(data[0][0]), b);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();
  if (full && Number.isFinite(median)) {
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#f6c963";
    ctx.beginPath();
    ctx.moveTo(l, y(median));
    ctx.lineTo(r, y(median));
    ctx.stroke();
    ctx.setLineDash([]);
    const [time, value] = data.at(-1);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x(time), y(value), 3.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

$("chart").onpointermove = (e) => {
  if (!points.length) return;
  const padL = Number(e.target.dataset.padLeft) || 48;
  const time =
    now -
    (duration() * (e.target.clientWidth - 10 - e.offsetX)) /
      Math.max(1, e.target.clientWidth - (padL + 10));
  const nearest = points.reduce((a, b) =>
    Math.abs(a[0] - time) < Math.abs(b[0] - time) ? a : b,
  );
  $("tip").textContent = "f#" + nearest[2] + " · " + fmt(nearest[1]) + " ms";
  $("tip").hidden = false;
};
$("chart").onpointerleave = () => ($("tip").hidden = true);

function breakdown(done) {
  if (!done) return;
  const stages = Object.fromEntries(
    journal.filter((e) => e.frame === done.frame).map((e) => [e.event, e]),
  );
  const c = stages.ENCODED;
  const s = stages.DECISION_START;
  const end = stages.SERVER_SEND;
  if (!c || !s || !end || !stages.SERVER_RECEIVE || !stages.CLIENT_RECEIVE) return;
  const parts = [
    c.capture_ns || 0,
    c.encode_ns || 0,
    (stages.SERVER_RECEIVE.uplink_ns || 0) + (stages.CLIENT_RECEIVE.downlink_ns || 0),
    Math.max(0, end.ns - s.ns),
    done.execution_ns || 0,
  ];
  parts.push(Math.max(0, done.total_ns - parts.reduce((a, b) => a + b, 0)));
  const labels = ["Resize", "Encode", "WebRTC", "Decision", "Exec", "Other"];
  $("latest").textContent = "#" + done.frame + " · " + fmt(ms(done.total_ns)) + " ms";
  $("stack").innerHTML = parts
    .map((n, i) => `<i style="background:${colors[i]};flex:${Math.max(n, 1)};min-width:2px"></i>`)
    .join("");
  $("parts").innerHTML = parts
    .map((n, i) => `<div><i style="background:${colors[i]}"></i>${labels[i]}<b>${fmt(ms(n))}</b></div>`)
    .join("");
}

function render() {
  const start = Math.max(0, now - duration());
  const rows = journal.filter((e) => seconds(e) >= start);
  const done = rows.filter((e) => e.event === "ACTION_DONE");
  points = done.map((e) => [seconds(e), ms(e.total_ns), e.frame]);
  const values = points.map((p) => p[1]);
  const captures = rows.filter((e) => e.event === "CAPTURE");
  const dedups = rows.filter((e) => e.event === "DEDUP");
  const drops = rows.filter((e) => e.event === "DROP" && e.reason !== "executor_busy");
  const rate =
    captures.length > 1
      ? (captures.length - 1) / Math.max(0.001, seconds(captures.at(-1)) - seconds(captures[0]))
      : NaN;
  const nums = [percentile(values, 0.5), percentile(values, 0.95), rate, drops.length];
  nums.forEach((n, i) => ($("v" + i).textContent = i === 3 ? n : fmt(n)));
  $("d0").textContent = "P50 · " + done.length + " actions";
  $("d2").textContent = dedups.length > 0 ? dedups.length + " deduped" : "Target 30 fps";
  $("d3").textContent =
    drops.filter((e) => e.reason === "server_busy").length + " server busy";

  lastIdleMessage =
    dedups.length > 0
      ? "Idle · skipped " + dedups.length + " frames"
      : config?.backend
        ? "0-FPS idle gate · send a command"
        : "Waiting for completed actions…";

  plot($("chart"), points, metricColors[0], true, nums[0]);

  const buckets = new Map();
  for (const e of rows) {
    const t = Math.floor(seconds(e));
    if (!buckets.has(t)) buckets.set(t, { values: [], frames: 0, drops: 0 });
    const a = buckets.get(t);
    if (e.event === "ACTION_DONE") a.values.push(ms(e.total_ns));
    if (e.event === "CAPTURE") a.frames++;
    if (e.event === "DROP" && e.reason !== "executor_busy") a.drops++;
  }
  for (let i = 0; i < 4; i++) {
    const series = [];
    for (const [t, a] of buckets) {
      if (t < start || t + 1 > now) continue;
      const v = i === 2 ? a.frames : i === 3 ? a.drops : percentile(a.values, i ? 0.95 : 0.5);
      if (Number.isFinite(v)) series.push([t + 1, v]);
    }
    plot($("s" + i), series, metricColors[i]);
  }

  breakdown(done.at(-1));
  renderRunMax();
  renderAgentConsole();
  $("clock").textContent = new Date(now * 1000).toISOString().slice(11, 19);

  const frame = rows.findLast((e) => e.event === "SERVER_RECEIVE");
  const lastCapture = journal.findLast((e) => e.event === "CAPTURE");
  const sourceStalled = lastCapture && now - seconds(lastCapture) > 2;
  const recentActive = journal.some(
    (e) => (e.event === "ACTION_DONE" || e.event === "SERVER_RECEIVE") && seconds(e) >= now - 5,
  );
  const recentDedup = journal.some((e) => e.event === "DEDUP" && seconds(e) >= now - 5);

  if (frame) {
    $("frameID").textContent =
      !recentActive && recentDedup ? "#" + frame.frame + " · idle" : "#" + frame.frame;
  } else if (dedups.length > 0) {
    $("frameID").textContent = dedups.length + " skipped";
  }

  $("source").textContent = lastSourceText;
  if (sourceStalled) {
    $("status").textContent = "Stalled";
    $("status").className = "pill down";
  } else if (!recentActive && recentDedup) {
    $("status").textContent = "Idle";
    $("status").className = "pill idle";
  } else {
    $("status").textContent = "Live";
    $("status").className = "pill live";
  }
}

async function sendPrompt(prompt) {
  const clean = prompt.trim();
  if (!clean) return;
  try {
    const res = await fetch("/intent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: clean }),
    });
    const data = await res.json();
    const c = ensureCmd(data.epoch);
    c.prompt = clean;
    c.route = data.route;
    c.frame = data.frame ?? c.frame;
    if (data.route === "instant") {
      c.dsl = data.actions || [];
      c.decisionMs = 0;
      c.status = "done";
    } else {
      c.status = "running";
      activeEpoch = data.epoch;
      activeStartedWall = Date.now();
    }
    renderAgentConsole();
  } catch (err) {
    $("agent-state").textContent = "ERROR";
    $("agent-state").className = "state-pill error";
  }
}

$("intent-bar").onsubmit = (ev) => {
  ev.preventDefault();
  const input = $("intent-input");
  const prompt = input.value;
  input.value = "";
  sendPrompt(prompt);
};

$("range").onchange = render;

// Always-on real-time full-duplex listening (`Live`) + Push-to-talk (`Mic`).
let mediaRecorder = null;
let audioChunks = [];
let liveListening = false;
let liveStream = null;
let liveCtx = null;
let liveTimer = null;
let liveRecorder = null;
let liveRecChunks = [];
let liveSpeaking = false;
let liveSpeechStart = 0;
let liveLastVoice = 0;
let liveNoiseFloor = 0.012;
let liveBargeSent = false;
const liveBtn = $("live-btn");
const micBtn = $("mic-btn");
const audioFileInput = $("audio-file");

async function triggerPreempt(reason) {
  try {
    await fetch("/preempt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reason }),
    });
  } catch (_) {}
}

async function uploadVoiceBlob(blob, contentType, isLive = false) {
  if (!isLive && micBtn) {
    micBtn.textContent = "…";
    micBtn.className = "mic-btn busy";
  }
  try {
    const url = isLive ? "/voice?live=1" : "/voice";
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": contentType || blob.type || "audio/webm" },
      body: blob,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data?.error || res.statusText);
    }
    const intent = data.intent || {};
    if (intent.ignored) {
      $("agent-state").textContent = `IGNORED · ${intent.reason || "aside"}`;
      $("agent-state").className = "state-pill ready";
      return;
    }
    if (intent.route === "preempt") {
      $("agent-state").textContent = "STOPPED";
      $("agent-state").className = "state-pill ready";
      activeEpoch = null;
      return;
    }
    if (data.transcript) {
      const c = ensureCmd(intent.epoch ?? Date.now());
      c.prompt = data.transcript;
      c.tier = intent.tier || c.tier;
      c.route = intent.route || c.route;
      if (intent.route === "instant" || intent.route === "unified") {
        c.dsl = intent.actions || [];
        c.decisionMs = intent.decision_ms ?? 0;
        c.status = "done";
        if (Array.isArray(intent.say) && intent.say.length) {
          c.raw = intent.say.join(" · ");
        } else if (intent.summary && !c.raw) {
          c.raw = intent.summary;
        }
        activeEpoch = null;
      } else {
        c.status = "running";
        activeEpoch = intent.epoch;
        activeStartedWall = Date.now();
      }
      renderAgentConsole();
    }
  } catch (err) {
    $("agent-state").textContent = "STT ERR";
    $("agent-state").className = "state-pill error";
  } finally {
    if (!isLive && micBtn) {
      micBtn.textContent = "Mic";
      micBtn.className = "mic-btn";
    }
  }
}

function stopLiveListening() {
  liveListening = false;
  if (liveTimer) clearInterval(liveTimer);
  liveTimer = null;
  if (liveRecorder && liveRecorder.state === "recording") {
    try { liveRecorder.stop(); } catch (_) {}
  }
  liveRecorder = null;
  if (liveStream) liveStream.getTracks().forEach((t) => t.stop());
  liveStream = null;
  if (liveCtx) liveCtx.close().catch(() => {});
  liveCtx = null;
  liveSpeaking = false;
  if (liveBtn) {
    liveBtn.textContent = "Live";
    liveBtn.className = "mic-btn live-btn";
  }
}

async function startLiveListening() {
  if (!navigator.mediaDevices?.getUserMedia) {
    $("agent-state").textContent = "HTTPS NEEDED";
    $("agent-state").className = "state-pill error";
    return;
  }
  try {
    liveStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    liveCtx = new AudioContext();
    const src = liveCtx.createMediaStreamSource(liveStream);
    const analyser = liveCtx.createAnalyser();
    analyser.fftSize = 512;
    src.connect(analyser);
    const buf = new Float32Array(analyser.fftSize);
    liveListening = true;
    liveNoiseFloor = 0.012;
    if (liveBtn) {
      liveBtn.textContent = "Live";
      liveBtn.className = "mic-btn live-btn on";
    }
    $("agent-state").textContent = "LISTENING";
    $("agent-state").className = "state-pill ready";

    liveTimer = setInterval(() => {
      if (!liveListening || !liveStream) return;
      analyser.getFloatTimeDomainData(buf);
      let sum = 0;
      for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
      const rms = Math.sqrt(sum / buf.length);
      const threshold = Math.max(0.022, liveNoiseFloor * 2.8);
      const nowMs = Date.now();

      if (rms >= threshold) {
        liveLastVoice = nowMs;
        if (!liveSpeaking) {
          liveSpeaking = true;
          liveSpeechStart = nowMs;
          liveBargeSent = false;
          liveRecChunks = [];
          try {
            liveRecorder = new MediaRecorder(liveStream);
            liveRecorder.ondataavailable = (ev) => {
              if (ev.data && ev.data.size > 0) liveRecChunks.push(ev.data);
            };
            liveRecorder.onstop = () => {
              const type = liveRecorder?.mimeType || "audio/webm";
              const chunks = liveRecChunks.slice();
              liveRecChunks = [];
              if (chunks.length && nowMs - liveSpeechStart >= 180) {
                uploadVoiceBlob(new Blob(chunks, { type }), type, true);
              }
            };
            liveRecorder.start();
          } catch (_) {}
          if (liveBtn) liveBtn.className = "mic-btn live-btn hearing";
        } else if (activeEpoch != null && !liveBargeSent && nowMs - liveSpeechStart >= 240) {
          // Real-time barge-in: preempt active work as soon as sustained speech starts.
          liveBargeSent = true;
          triggerPreempt("live_voice_barge_in");
        }
      } else {
        if (!liveSpeaking) {
          // Track ambient noise floor slowly while silent.
          liveNoiseFloor = liveNoiseFloor * 0.96 + rms * 0.04;
        } else if (nowMs - liveLastVoice >= 480) {
          // Short 480ms silence endpoint -> commit utterance and keep listening!
          liveSpeaking = false;
          if (liveBtn) liveBtn.className = "mic-btn live-btn on";
          if (liveRecorder && liveRecorder.state === "recording") {
            try { liveRecorder.stop(); } catch (_) {}
          }
        }
      }
    }, 30);
  } catch (err) {
    stopLiveListening();
    $("agent-state").textContent = "MIC BLOCKED";
    $("agent-state").className = "state-pill error";
  }
}

if (liveBtn) {
  liveBtn.onclick = () => {
    if (liveListening) stopLiveListening();
    else startLiveListening();
  };
}

if (micBtn) {
  micBtn.onclick = async () => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      return;
    }
    // Plain LAN HTTP disables getUserMedia on mobile browsers; fall back to capture input.
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      audioFileInput?.click();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) audioChunks.push(ev.data);
      };
      mediaRecorder.onstop = () => {
        const type = mediaRecorder.mimeType || "audio/webm";
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(audioChunks, { type });
        uploadVoiceBlob(blob, type);
      };
      mediaRecorder.start();
      micBtn.textContent = "Stop";
      micBtn.className = "mic-btn rec";
    } catch (err) {
      audioFileInput?.click();
    }
  };
}

if (audioFileInput) {
  audioFileInput.onchange = () => {
    const file = audioFileInput.files?.[0];
    audioFileInput.value = "";
    if (file) uploadVoiceBlob(file, file.type || "audio/wav");
  };
}

setInterval(() => {
  if (activeEpoch != null) renderAgentConsole();
}, 150);

async function poll() {
  try {
    const cfg = await (await fetch("/config")).json();
    if (config?.session !== cfg.session) {
      config = cfg;
      $("context").textContent = `v${cfg.version} · ${cfg.backend ?? "connecting"}`;
      document.title = `Superfluid v${cfg.version}`;
      cursor = 0;
      journal = [];
      runMax = new Map();
      commands = new Map();
      activeEpoch = null;
      totalPromptTokens = 0;
      totalCompletionTokens = 0;
      totalCostUsd = 0;
      lastSourceText = "Waiting for source…";
      sysState = defaultSysState();
      frameLoaded = false;
      frameLoading = false;
      if (frameImg) frameImg.hidden = true;
    }
    const batch = await (await fetch("/events/" + cursor)).json();
    const src = batch.events.find((e) => e.event === "SOURCE");
    if (src) lastSourceText = `${src.backend} · 4:2:0 JPEG`;
    cursor = batch.next;
    now = batch.now / 1e9;
    trackRunMax(batch.events);
    processAgentEvents(batch.events);
    journal = journal.concat(batch.events).filter((e) => seconds(e) >= now - 65);
    render();
    const hasNewFrame = batch.events.some((e) => e.event === "SERVER_RECEIVE");
    if (frameImg && config?.preview_key && (hasNewFrame || (!frameLoaded && !frameLoading))) {
      frameLoading = true;
      frameImg.src =
        "/frame?t=" +
        cursor +
        "_" +
        Date.now() +
        "&k=" +
        encodeURIComponent(config.preview_key);
    }
  } catch (err) {
    $("status").textContent = "Offline";
    $("status").className = "pill down";
  }
  setTimeout(poll, 500);
}

poll();
