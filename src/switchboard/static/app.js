const promptInput = document.getElementById("prompt-input");
const promptForm = document.getElementById("prompt-form");
const bypassCache = document.getElementById("bypass-cache");
const sendBtn = document.getElementById("send-btn");
const clearCacheBtn = document.getElementById("clear-cache-btn");
const cacheSlider = document.getElementById("cache-slider");
const routeSlider = document.getElementById("route-slider");
const cacheVal = document.getElementById("cache-val");
const routeVal = document.getElementById("route-val");
const thresholdTag = document.getElementById("threshold-tag");
const healthPill = document.getElementById("health-pill");

function badgeClass(route) {
  if (route === "CACHE_HIT") return "route-badge badge-cache";
  if (route === "SLM") return "route-badge badge-slm";
  if (route === "LLM") return "route-badge badge-llm";
  return "route-badge badge-idle";
}

function renderResult(data) {
  const meta = data.switchboard;
  const badge = document.getElementById("res-badge");
  badge.textContent = meta.route;
  badge.className = badgeClass(meta.route);

  document.getElementById("res-model").textContent = data.model;
  document.getElementById("res-latency").textContent = `${meta.latency_ms.toFixed(1)} ms`;
  document.getElementById("res-sim").textContent = meta.similarity.toFixed(4);
  document.getElementById("res-prob").textContent = meta.frontier_prob.toFixed(4);
  const stages = meta.stage_latencies_ms;
  document.getElementById("res-ec").textContent = `${stages.embed_ms.toFixed(1)} / ${stages.cache_ms.toFixed(1)} ms`;
  document.getElementById("res-saved").textContent = `$${meta.saved_usd.toFixed(6)}`;
  document.getElementById("res-output").textContent = data.choices[0].message.content;
}

function renderMetrics(m) {
  const total = m.total_requests;
  const hits = m.cache.hits;
  const slm = m.slm_calls;
  const llm = m.llm_calls;

  document.getElementById("kpi-requests").textContent = String(total);
  document.getElementById("kpi-split").textContent = `${hits} cache · ${slm} SLM · ${llm} LLM`;
  document.getElementById("kpi-hit-rate").textContent = `${(m.cache.hit_rate * 100).toFixed(1)}%`;
  document.getElementById("kpi-cache-entries").textContent = `${m.cache.entries} cached entries`;
  document.getElementById("kpi-savings").textContent = `${m.savings_pct.toFixed(1)}%`;
  document.getElementById("kpi-saved-usd").textContent = `$${m.total_saved_usd.toFixed(6)} saved`;
  document.getElementById("kpi-latency").textContent = `${m.p50_latency_ms.toFixed(1)} / ${m.p95_latency_ms.toFixed(1)} ms`;

  if (total > 0) {
    document.getElementById("bar-cache").style.width = `${(hits / total) * 100}%`;
    document.getElementById("bar-slm").style.width = `${(slm / total) * 100}%`;
    document.getElementById("bar-llm").style.width = `${(llm / total) * 100}%`;
  } else {
    document.getElementById("bar-cache").style.width = "0%";
    document.getElementById("bar-slm").style.width = "0%";
    document.getElementById("bar-llm").style.width = "0%";
  }

  const tbody = document.getElementById("log-body");
  tbody.replaceChildren();
  if (!m.recent_requests.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 6;
    cell.className = "empty-row";
    cell.textContent = "Waiting for requests...";
    row.appendChild(cell);
    tbody.appendChild(row);
    return;
  }

  for (const item of m.recent_requests.slice(0, 12)) {
    const row = document.createElement("tr");

    const routeCell = document.createElement("td");
    const span = document.createElement("span");
    span.className = badgeClass(item.route);
    span.textContent = item.route;
    routeCell.appendChild(span);

    const promptCell = document.createElement("td");
    promptCell.textContent = item.prompt_preview.length > 48
      ? `${item.prompt_preview.slice(0, 48)}...`
      : item.prompt_preview;

    const simCell = document.createElement("td");
    simCell.textContent = Number(item.similarity).toFixed(2);

    const probCell = document.createElement("td");
    probCell.textContent = Number(item.frontier_prob).toFixed(2);

    const latCell = document.createElement("td");
    latCell.textContent = `${Number(item.total_ms).toFixed(1)} ms`;

    const savedCell = document.createElement("td");
    savedCell.textContent = `$${Number(item.saved_usd).toFixed(5)}`;

    row.append(routeCell, promptCell, simCell, probCell, latCell, savedCell);
    tbody.appendChild(row);
  }
}

async function refreshStatus() {
  const [healthRes, metricsRes] = await Promise.all([fetch("/health"), fetch("/metrics")]);
  const health = await healthRes.json();
  const metrics = await metricsRes.json();
  healthPill.textContent = `${health.provider_mode.toUpperCase()} · ${health.router_trained ? "RouterNet Ready" : "Untrained"}`;
  healthPill.className = "pill pill-ok";
  renderMetrics(metrics);
}

async function syncThresholds() {
  const cVal = Number(cacheSlider.value);
  const rVal = Number(routeSlider.value);
  cacheVal.textContent = cVal.toFixed(2);
  routeVal.textContent = rVal.toFixed(2);
  thresholdTag.textContent = `cache=${cVal.toFixed(2)} · route=${rVal.toFixed(2)}`;
  await fetch("/v1/config/thresholds", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cache_threshold: cVal, route_threshold: rVal }),
  });
}

for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => {
    promptInput.value = chip.dataset.prompt || "";
    promptInput.focus();
  });
}

cacheSlider.addEventListener("change", syncThresholds);
routeSlider.addEventListener("change", syncThresholds);
cacheSlider.addEventListener("input", () => {
  cacheVal.textContent = Number(cacheSlider.value).toFixed(2);
});
routeSlider.addEventListener("input", () => {
  routeVal.textContent = Number(routeSlider.value).toFixed(2);
});

clearCacheBtn.addEventListener("click", async () => {
  await fetch("/v1/cache/clear", { method: "POST" });
  await refreshStatus();
});

promptForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = promptInput.value.trim();
  if (!text) return;
  sendBtn.disabled = true;
  try {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: text }],
        bypass_cache: bypassCache.checked,
        cache_threshold: Number(cacheSlider.value),
        route_threshold: Number(routeSlider.value),
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      document.getElementById("res-output").textContent = data.detail || "Request failed";
      return;
    }
    renderResult(data);
    await refreshStatus();
  } finally {
    sendBtn.disabled = false;
  }
});

refreshStatus();
