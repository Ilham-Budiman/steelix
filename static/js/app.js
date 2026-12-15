let currentUser = null;
let eventSource = null;
let packetCounter = 0;
let streamHistory = [];

document.addEventListener("DOMContentLoaded", () => {
  checkAuthStatus();

  document.getElementById("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const username = document.getElementById("username").value;
    const password = document.getElementById("password").value;
    await doLogin(username, password);
  });

  document.getElementById("add-zone-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      zone_code: document.getElementById("new-zone-code").value,
      zone_name: document.getElementById("new-zone-name").value,
      commodity: document.getElementById("new-zone-commodity").value,
      area_hectare: document.getElementById("new-zone-area").value,
    };
    const res = await fetch("/api/zones", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "Gagal menambah zona", true);
      return;
    }
    showToast(data.message);
    document.getElementById("add-zone-form").reset();
    document.getElementById("add-zone-panel").classList.add("hidden");
    loadDashboardData();
  });

  document.getElementById("upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("cloud-file-input");
    if (!fileInput.files.length) return;
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    formData.append("category", document.getElementById("file-category").value);

    const res = await fetch("/api/storage/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "Upload gagal", true);
      return;
    }
    showToast(data.message);
    fileInput.value = "";
    loadStorageInfo();
  });
});

function showToast(msg, isError = false) {
  const box = document.getElementById("toast-box");
  box.textContent = msg;
  box.style.background = isError ? "#7f1d1d" : "#064e3b";
  box.style.borderColor = isError ? "#ef4444" : "#34d399";
  box.classList.remove("hidden");
  setTimeout(() => box.classList.add("hidden"), 3600);
}

async function quickLogin(username, password) {
  document.getElementById("username").value = username;
  document.getElementById("password").value = password;
  await doLogin(username, password);
}

async function doLogin(username, password) {
  const errEl = document.getElementById("login-error");
  errEl.classList.add("hidden");
  const res = await fetch("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  const data = await res.json();
  if (!res.ok) {
    errEl.textContent = data.error || "Login gagal";
    errEl.classList.remove("hidden");
    return;
  }
  currentUser = data.user;
  enterApp();
}

async function checkAuthStatus() {
  const res = await fetch("/api/auth/status");
  const data = await res.json();
  if (data.authenticated) {
    currentUser = data.user;
    enterApp();
  }
}

function enterApp() {
  document.getElementById("login-screen").classList.add("hidden");
  document.getElementById("app-shell").classList.remove("hidden");
  document.getElementById("user-fullname").textContent = currentUser.full_name;
  document.getElementById("user-role-badge").textContent = currentUser.role.toUpperCase();
  document.getElementById("user-avatar").textContent = currentUser.username[0].toUpperCase();

  loadDashboardData();
  executeMapReduce();
  loadStorageInfo();
  loadResources();
}

async function logout() {
  stopTelemetryStream();
  await fetch("/api/auth/logout", { method: "POST" });
  currentUser = null;
  document.getElementById("app-shell").classList.add("hidden");
  document.getElementById("login-screen").classList.remove("hidden");
}

function switchTab(tabId, btnEl) {
  document.querySelectorAll(".tab-panel").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".nav-item").forEach((el) => el.classList.remove("active"));
  document.getElementById("tab-" + tabId).classList.add("active");
  btnEl.classList.add("active");

  if (tabId === "dashboard") loadDashboardData();
  if (tabId === "mapreduce") executeMapReduce();
  if (tabId === "storage") loadStorageInfo();
  if (tabId === "resources") loadResources();
}

function toggleZoneForm() {
  document.getElementById("add-zone-panel").classList.toggle("hidden");
}

async function loadDashboardData() {
  const [zonesRes, secRes, resInfo] = await Promise.all([
    fetch("/api/zones"),
    fetch("/api/security/logs"),
    fetch("/api/resources"),
  ]);
  const zones = await zonesRes.json();
  const secLogs = await secRes.json();
  const resources = await resInfo.json();

  if (Array.isArray(zones) && zones.length) {
    const avgTemp = (zones.reduce((a, b) => a + b.temperature, 0) / zones.length).toFixed(1);
    const avgMoist = (zones.reduce((a, b) => a + b.soil_moisture, 0) / zones.length).toFixed(1);
    document.getElementById("kpi-zones").textContent = `${zones.length} Zona`;
    document.getElementById("kpi-temp").textContent = `${avgTemp} °C`;
    document.getElementById("kpi-moisture").textContent = `${avgMoist} %`;
    document.getElementById("kpi-records").textContent = resources.metrics.total_telemetry_records;

    const grid = document.getElementById("zones-grid");
    grid.innerHTML = zones
      .map(
        (z) => `
      <div class="zone-card">
        <div class="zone-top">
          <span class="zone-code">${z.zone_code} • ${z.area_hectare} Ha</span>
          <span class="zone-status">${z.irrigation_status}</span>
        </div>
        <h3>${z.zone_name}</h3>
        <div class="zone-commodity">Komoditas: <strong>${z.commodity}</strong></div>
        <div class="sensor-metrics">
          <div class="metric-box"><small>Suhu Udara</small><strong>${z.temperature} °C</strong></div>
          <div class="metric-box"><small>Kelembaban Tanah</small><strong>${z.soil_moisture} %</strong></div>
          <div class="metric-box"><small>pH Tanah</small><strong>${z.soil_ph}</strong></div>
          <div class="metric-box"><small>Intensitas Cahaya</small><strong>${z.light_lux.toLocaleString()} lux</strong></div>
        </div>
      </div>`
      )
      .join("");
  }

  if (Array.isArray(secLogs)) {
    document.getElementById("security-logs-body").innerHTML = secLogs
      .map(
        (l) => `
      <tr>
        <td>${l.timestamp}</td>
        <td><strong>${l.username}</strong></td>
        <td>${l.role}</td>
        <td>${l.action}</td>
        <td><span class="zone-code">${l.status}</span></td>
      </tr>`
      )
      .join("");
  }
}

async function simulateSingleIngest() {
  const zones = ["ZN-01", "ZN-02", "ZN-03", "ZN-04"];
  const pick = zones[Math.floor(Math.random() * zones.length)];
  const res = await fetch("/api/sensors/ingest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ zone_code: pick }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || "Akses ditolak oleh RBAC", true);
    return;
  }
  showToast(`Telemetri baru masuk untuk ${pick} (${data.data.temperature}°C, ${data.data.soil_moisture}%)`);
  loadDashboardData();
}

// ========================
// DATA STREAMING (SSE)
// ========================
function startTelemetryStream() {
  if (eventSource) return;
  document.getElementById("btn-start-stream").disabled = true;
  document.getElementById("btn-stop-stream").disabled = false;
  document.getElementById("stream-state-text").textContent = "STREAMING AKTIF (Azure SSE)";

  eventSource = new EventSource("/api/stream/telemetry");
  eventSource.onmessage = (event) => {
    const pkt = JSON.parse(event.data);
    packetCounter++;
    document.getElementById("stream-packet-count").textContent = `${packetCounter} paket`;

    const consoleEl = document.getElementById("stream-console");
    const line = document.createElement("div");
    line.className = "terminal-line";
    line.textContent = `[${pkt.timestamp}] STREAM ${pkt.zone_code} (${pkt.commodity}) | Suhu: ${pkt.temperature}°C | Soil: ${pkt.soil_moisture}% | pH: ${pkt.soil_ph} | Status: ${pkt.irrigation_status}`;
    consoleEl.prepend(line);

    streamHistory.push(pkt);
    if (streamHistory.length > 18) streamHistory.shift();
    drawStreamChart();
  };

  eventSource.onerror = () => {
    stopTelemetryStream();
  };
}

function stopTelemetryStream() {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
  document.getElementById("btn-start-stream").disabled = false;
  document.getElementById("btn-stop-stream").disabled = true;
  document.getElementById("stream-state-text").textContent = "DIHENTIKAN (Standby)";
}

function drawStreamChart() {
  const canvas = document.getElementById("streamCanvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (streamHistory.length < 2) return;
  const pad = 32;
  const w = canvas.width - pad * 2;
  const h = canvas.height - pad * 2;

  ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
  ctx.beginPath();
  ctx.moveTo(pad, pad);
  ctx.lineTo(pad, h + pad);
  ctx.lineTo(w + pad, h + pad);
  ctx.stroke();

  // Garis Kelembaban Tanah (%)
  ctx.strokeStyle = "#34d399";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  streamHistory.forEach((pt, idx) => {
    const x = pad + (idx / (streamHistory.length - 1)) * w;
    const y = pad + h - ((pt.soil_moisture - 20) / 70) * h;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Garis Suhu (°C)
  ctx.strokeStyle = "#fbbf24";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  streamHistory.forEach((pt, idx) => {
    const x = pad + (idx / (streamHistory.length - 1)) * w;
    const y = pad + h - ((pt.temperature - 15) / 25) * h;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.fillStyle = "#34d399";
  ctx.fillText("— Kelembaban Tanah (%)", pad + 10, 18);
  ctx.fillStyle = "#fbbf24";
  ctx.fillText("— Suhu Udara (°C)", pad + 180, 18);
}

// ========================
// MAPREDUCE ANALYTICS
// ========================
async function executeMapReduce() {
  const res = await fetch("/api/mapreduce/run");
  const data = await res.json();
  const m = data.pipeline_metrics;

  document.getElementById("mr-metrics").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Input Sensor Logs</div><div class="kpi-value">${m.total_input_records}</div><div class="kpi-sub">Record Mentah Cloud DB</div></div>
    <div class="kpi-card"><div class="kpi-label">Map Emitted Pairs</div><div class="kpi-value">${m.map_emitted_pairs}</div><div class="kpi-sub">Pasangan (Komoditas, Metrik)</div></div>
    <div class="kpi-card"><div class="kpi-label">Reduce Groups</div><div class="kpi-value">${m.reduce_output_groups}</div><div class="kpi-sub">${m.worker_nodes_used} Worker Nodes</div></div>
    <div class="kpi-card"><div class="kpi-label">Waktu Eksekusi</div><div class="kpi-value">${m.execution_time_ms} ms</div><div class="kpi-sub">Parallel Batch Aggregation</div></div>
  `;

  document.getElementById("mr-map-preview").textContent = JSON.stringify(data.sample_map_output, null, 2);

  document.getElementById("mr-results-body").innerHTML = data.results
    .map(
      (r) => `
    <tr>
      <td><strong>${r.commodity}</strong></td>
      <td>${r.zones}</td>
      <td>${r.sample_count}</td>
      <td>${r.avg_temperature} °C</td>
      <td>${r.avg_soil_moisture} %</td>
      <td>${r.avg_soil_ph}</td>
      <td><span class="zone-code">${r.health_score}/100</span></td>
      <td>${r.recommendation}</td>
    </tr>`
    )
    .join("");
}

// ========================
// CLOUD STORAGE
// ========================
async function loadStorageInfo() {
  const res = await fetch("/api/storage/info");
  const data = await res.json();
  document.getElementById("storage-provider-badge").textContent = data.provider.provider;

  document.getElementById("storage-files-body").innerHTML = data.files
    .map(
      (f) => `
    <tr>
      <td><strong>${f.original_name}</strong></td>
      <td>${f.category}</td>
      <td>${f.size_kb} KB</td>
      <td><code>${f.storage_uri}</code></td>
      <td>${f.uploaded_by}</td>
      <td>${f.created_at}</td>
      <td>
        <a class="btn btn-outline btn-sm" href="/api/storage/download/${encodeURIComponent(f.blob_name)}">Unduh</a>
        <button class="btn btn-danger" onclick="deleteBlob('${f.blob_name}')">Hapus</button>
      </td>
    </tr>`
    )
    .join("");
}

async function deleteBlob(blobName) {
  const res = await fetch(`/api/storage/delete/${encodeURIComponent(blobName)}`, { method: "DELETE" });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || "Gagal menghapus objek", true);
    return;
  }
  showToast(data.message);
  loadStorageInfo();
}

// ========================
// AZURE & RESOURCE MANAGEMENT
// ========================
async function loadResources() {
  const res = await fetch("/api/resources");
  const data = await res.json();
  const az = data.azure;
  const mt = data.metrics;

  document.getElementById("header-region").textContent = `Region: ${az.region}`;

  document.getElementById("azure-info-grid").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Resource Group</div><div class="kpi-value" style="font-size:16px">${az.resource_group}</div><div class="kpi-sub">${az.region}</div></div>
    <div class="kpi-card"><div class="kpi-label">Compute Tier</div><div class="kpi-value" style="font-size:16px">${az.app_service_tier}</div><div class="kpi-sub">${az.runtime}</div></div>
    <div class="kpi-card"><div class="kpi-label">Active Container Nodes</div><div class="kpi-value">${mt.active_instances} / ${mt.max_instances}</div><div class="kpi-sub">Auto-Scale: AKTIF</div></div>
    <div class="kpi-card"><div class="kpi-label">API Latency</div><div class="kpi-value">${mt.api_latency_ms} ms</div><div class="kpi-sub">Storage: ${az.storage_provider}</div></div>
  `;

  document.getElementById("res-cpu-text").textContent = `${mt.cpu_usage_percent}%`;
  document.getElementById("res-cpu-bar").style.width = `${mt.cpu_usage_percent}%`;

  document.getElementById("res-ram-text").textContent = `${mt.ram_usage_percent}%`;
  document.getElementById("res-ram-bar").style.width = `${mt.ram_usage_percent}%`;

  const storagePct = Math.min(100, Math.max(4, (mt.storage_used_mb / mt.storage_quota_mb) * 100)).toFixed(1);
  document.getElementById("res-storage-text").textContent = `${mt.storage_used_mb} MB / ${mt.storage_quota_mb} MB`;
  document.getElementById("res-storage-bar").style.width = `${storagePct}%`;
}

async function scaleCluster(action) {
  const res = await fetch("/api/resources/scale", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || "Akses ditolak (Hanya Admin)", true);
    return;
  }
  showToast(data.message);
  loadResources();
}
