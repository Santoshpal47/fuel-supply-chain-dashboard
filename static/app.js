const state = {
  payload: window.__INITIAL_PAYLOAD__ || null,
};

let stockUllageChart = null;
let stockHorizChart = null;
let forecastChart = null;

function money(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "-";
  return Number(value).toLocaleString("en-IN");
}

function round1(value) {
  return value === null || value === undefined || Number.isNaN(value) ? "-" : Number(value).toFixed(1);
}

function round2(value) {
  return value === null || value === undefined || Number.isNaN(value) ? "-" : Number(value).toFixed(2);
}

function statusClass(level) {
  if (level === "crit") return "crit";
  if (level === "warn") return "warn";
  return "ok";
}

function setOverviewMetricCards(payload) {
  const cards = document.querySelectorAll("#panel-overview .metrics-grid .metric-card");
  if (!cards.length) return;

  const forecast = payload.forecast || {};
  const benchmark = payload.benchmark || null;
  const operational = [
    {
      label: "Total Depots",
      value: `${payload.summary?.total_depots ?? (payload.depot_rows || []).length ?? 0} <span>active</span>`,
      note: payload.source === "upload" ? `${payload.files?.length || 0} file(s) processed` : "NCR Region",
    },
    {
      label: "Avg Days of Cover",
      value: `${round1(payload.summary?.avg_doc)} <span>days</span>`,
      note: payload.summary?.manual_hours_saved !== undefined
        ? `${payload.summary.manual_hours_saved.toFixed(1)} hours saved vs manual consolidation`
        : "Operational dashboard synchronized",
    },
    {
      label: "Total Ullage Available",
      value: `${money(payload.summary?.total_ullage)} <span>KL</span>`,
      note: "Across all tanks",
    },
    {
      label: "Critical Depots",
      value: `${payload.summary?.critical_depots ?? 0} <span>depot</span>`,
      note: "Threshold watchlist",
    },
    {
      label: "Forecast MAPE",
      value: `${round2(forecast.metrics?.hybrid_mape ?? payload.summary?.forecast_mape)} <span>%</span>`,
      note: "Hybrid residual model",
    },
  ];

  const ppacMetrics = [
    {
      label: "Series Length",
      value: `${benchmark.series_length} <span>months</span>`,
      note: `${benchmark.start_label} to ${benchmark.end_label}`,
    },
    {
      label: "Latest Month",
      value: `${money(benchmark.latest_value)} <span>TMT</span>`,
      note: `${benchmark.latest_label} total consumption`,
    },
    {
      label: "YoY Growth",
      value: `${round2(benchmark.yoy_growth)} <span>%</span>`,
      note: `vs ${benchmark.prev_year_label}`,
    },
    {
      label: "Peak Month",
      value: `${benchmark.peak_label}`,
      note: `${money(benchmark.peak_value)} <span>TMT</span>`,
    },
    {
      label: "Forecast MAPE",
      value: `${round2(forecast.metrics?.hybrid_mape ?? payload.summary?.forecast_mape)} <span>%</span>`,
      note: "Official PPAC benchmark",
    },
  ];

  const specs = payload.source === "ppac" && benchmark ? ppacMetrics : operational;
  cards.forEach((card, index) => {
    const spec = specs[index];
    if (!spec) return;
    const label = card.querySelector(".metric-label");
    const value = card.querySelector(".metric-value");
    const note = card.querySelector(".metric-note");
    if (label) label.textContent = spec.label;
    if (value) value.innerHTML = spec.value;
    if (note) note.innerHTML = spec.note;
  });
}

function setClock() {
  const el = document.getElementById("clock");
  if (!el) return;
  const now = new Date();
  el.textContent = now.toLocaleTimeString("en-IN", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function clearLog(node) {
  node.innerHTML = "";
}

function pushLog(node, line, kind = "info") {
  const div = document.createElement("div");
  div.className = `log-line ${kind}`;
  div.textContent = line;
  node.appendChild(div);
  node.scrollTop = node.scrollHeight;
}

function renderPayload(payload) {
  state.payload = payload;
  const summary = payload.summary || {};
  const depots = payload.depot_rows || [];
  const alerts = payload.alerts || [];
  const forecast = payload.forecast || {};

  const datasetState = payload.source === "ppac"
    ? "PPAC official series"
    : payload.source === "demo"
      ? "Dataset ready"
      : "Uploaded dataset processed";
  const datasetStateEl = document.getElementById("datasetState");
  if (datasetStateEl) datasetStateEl.textContent = datasetState;

  setOverviewMetricCards(payload);

  const region = payload.source === "ppac"
    ? `${payload.benchmark?.start_label || "Apr 2023"} to ${payload.benchmark?.end_label || "Apr 2026"}`
    : payload.source === "demo"
      ? "NCR Region"
      : `${payload.files?.length || 0} file(s) processed`;
  document.getElementById("metricRegion").textContent = region;

  const delta = summary.manual_hours_saved !== undefined
    ? `${summary.manual_hours_saved.toFixed(1)} hours saved vs manual consolidation`
    : payload.source === "ppac"
      ? `${payload.benchmark?.series_length || 0} months of official data`
      : "Operational dashboard synchronized";
  document.getElementById("metricDocDelta").textContent = delta;

  const totalStock = summary.total_stock ?? depots.reduce((acc, row) => acc + Number(row.stock_kl || 0), 0);
  const totalUllage = summary.total_ullage ?? depots.reduce((acc, row) => acc + Number(row.ullage_kl || 0), 0);
  const capacity = depots.reduce((acc, row) => acc + Number(row.capacity_kl || 0), 0);
  document.getElementById("metricTotalStock").innerHTML = `${money(totalStock)} <span>KL</span>`;
  document.getElementById("metricTotalUllage2").innerHTML = `${money(totalUllage)} <span>KL</span>`;
  document.getElementById("metricCapacity").innerHTML = `${money(capacity)} <span>KL</span>`;

  document.getElementById("forecastModel").textContent = "SARIMA-LSTM";
  document.getElementById("forecastMape").innerHTML = `${round2(forecast.metrics?.hybrid_mape ?? summary.forecast_mape)}<span>%</span>`;
  document.getElementById("forecastMae").textContent = round2(forecast.metrics?.sarima_mae);
  document.getElementById("forecastRmse").textContent = round2(forecast.metrics?.sarima_rmse);
  document.getElementById("forecastMapeNote").textContent = forecast.metrics?.hybrid_mape <= 3 ? "< 3% hybrid result" : "< 5% target";

  renderDepotTable(depots);
  renderStockTable(depots);
  renderDocBars(depots);
  renderAlerts(alerts);
  renderForecast(forecast, depots, summary);
  renderComparisonTable(forecast.comparison || []);
  renderForecastTable(payload.forecast, depots);
  renderDispatchTable(depots);
  renderSummaryCards(payload);
  renderCharts(payload);
  renderLogs(payload);
}

function renderSummaryCards(payload) {
  const summary = payload.summary || {};
  if (payload.source === "ppac") {
    document.getElementById("carbonTankTop").textContent = `${payload.benchmark?.series_length || 0}`;
    document.getElementById("carbonTrips").textContent = `${round2(payload.benchmark?.yoy_growth)}%`;
    document.getElementById("carbonSaved").textContent = `${payload.benchmark?.latest_label || "Apr 2026"} benchmark`;
    document.getElementById("summaryFiles").textContent = "Official PPAC feed";
    document.getElementById("summaryProcessing").textContent = "Live fetch";
    document.getElementById("summaryMismatches").textContent = "0";
    document.getElementById("summaryOutliers").textContent = `${round2(payload.benchmark?.average_monthly)} TMT avg`;
    return;
  }
  document.getElementById("carbonTankTop").textContent = summary.critical_depots || 0;
  document.getElementById("carbonTrips").textContent = payload.source === "demo" ? 3 : Math.max(1, (payload.files?.length || 0) - 1);
  document.getElementById("carbonSaved").textContent = payload.source === "demo" ? "~840 litres/day" : `~${Math.max(120, (payload.files?.length || 1) * 80)} litres/day`;
  document.getElementById("summaryFiles").textContent = payload.source === "demo"
    ? "30 MDP files"
    : `${payload.files?.length || 0} file(s)`;
  document.getElementById("summaryProcessing").textContent = payload.source === "demo"
    ? "2.3 seconds"
    : "real-time";
  document.getElementById("summaryMismatches").textContent = payload.source === "demo"
    ? "7"
    : `${Math.max(0, (payload.logs || []).filter((x) => String(x).toLowerCase().includes("date")).length)}`;
  document.getElementById("summaryOutliers").textContent = payload.source === "demo"
    ? "2 entries"
    : `${Math.max(0, (payload.logs || []).filter((x) => String(x).toLowerCase().includes("outlier")).length)} flagged`;
}

function renderDepotTable(depots) {
  const body = document.getElementById("depotTableBody");
  body.innerHTML = "";
  depots.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${row.depot}</strong></td>
      <td>${money(row.stock_kl)}</td>
      <td>${money(row.ullage_kl)}</td>
      <td>${round1(row.doc)}</td>
      <td><span class="pill ${statusClass(row.status_level)}">${row.status}</span></td>
    `;
    body.appendChild(tr);
  });
}

function renderStockTable(depots) {
  const body = document.getElementById("stockTableBody");
  body.innerHTML = "";
  depots.forEach((row) => {
    const fillClass = row.status_level === "crit" ? "fill-crit" : row.status_level === "warn" ? "fill-warn" : "fill-ok";
    const safeLabel = row.status_level === "crit" ? "HOLD" : row.status_level === "warn" ? "LIMITED" : "OK";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${row.depot}</strong></td>
      <td>${money(row.capacity_kl)}</td>
      <td>${money(row.stock_kl)}</td>
      <td>${money(row.ullage_kl)}</td>
      <td>
        <div class="progress"><div class="progress-fill ${fillClass}" style="width:${Math.min(100, row.fill_pct || 0)}%"></div></div>
        <div class="doc-unit">${round1(row.fill_pct)}%</div>
      </td>
      <td><span class="pill ${statusClass(row.status_level)}">${safeLabel}</span></td>
    `;
    body.appendChild(tr);
  });
}

function renderDocBars(depots) {
  const el = document.getElementById("docBars");
  el.innerHTML = "";
  [...depots].sort((a, b) => Number(b.doc) - Number(a.doc)).forEach((row) => {
    const wrap = document.createElement("div");
    wrap.className = "doc-row";
    const fillClass = row.status_level === "crit" ? "fill-crit" : row.status_level === "warn" ? "fill-warn" : "fill-ok";
    const width = Math.max(8, Math.min(100, Number(row.doc) * 8));
    wrap.innerHTML = `
      <div class="doc-name">${row.depot}</div>
      <div class="progress"><div class="progress-fill ${fillClass}" style="width:${width}%"></div></div>
      <div class="doc-value">${round1(row.doc)}</div>
      <div class="doc-unit">days</div>
    `;
    el.appendChild(wrap);
  });
}

function renderAlerts(alerts) {
  const el = document.getElementById("overviewAlerts");
  el.innerHTML = "";
  alerts.slice(0, 4).forEach((alert) => {
    const div = document.createElement("div");
    const cls = alert.severity === "critical" ? "critical" : alert.severity === "warning" ? "warning" : "info";
    div.className = `alert ${cls}`;
    div.innerHTML = `
      <h4>${alert.title}</h4>
      <p>${alert.message}</p>
      <div class="action">${alert.action}</div>
    `;
    el.appendChild(div);
  });
}

function renderComparisonTable(rows) {
  const body = document.querySelector("#comparisonTable tbody");
  body.innerHTML = "";
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${row.model}</strong></td>
      <td>${round2(row.mae)}</td>
      <td>${round2(row.rmse)}</td>
      <td>${round2(row.mape)}%</td>
      <td>${row.note || ""}</td>
    `;
    body.appendChild(tr);
  });
}

function deriveForecastRows(depots, payloadForecast) {
  const rows = (payloadForecast && payloadForecast.depot_rows) || [];
  if (rows.length) return rows;

  const averageDaily = payloadForecast?.average_daily_demand || 400;
  return depots.map((row, index) => {
    const adjustment = 1 + ((index - 2) * 0.03);
    const forecastPerDay = Math.round(averageDaily * adjustment);
    const total30 = forecastPerDay * 30;
    const trend = index % 2 === 0 ? `▲ +${(1.8 + index * 0.6).toFixed(1)}%` : `▼ -${(0.9 + index * 0.3).toFixed(1)}%`;
    return { depot: row.depot, forecast_per_day: forecastPerDay, total_30_day: total30, trend };
  });
}

function renderForecastTable(payloadForecast, depots) {
  const body = document.getElementById("forecastTableBody");
  body.innerHTML = "";
  const rows = deriveForecastRows(depots, payloadForecast);
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.depot}</td>
      <td>${money(row.forecast_per_day || row.forecast_kl_per_day)}</td>
      <td>${money(row.total_30_day || row.total30)}</td>
      <td>${row.trend || "<span class='pill ok'>Stable</span>"}</td>
    `;
    body.appendChild(tr);
  });
}

function renderDispatchTable(depots) {
  const body = document.getElementById("dispatchTableBody");
  body.innerHTML = "";
  [...depots].sort((a, b) => Number(a.doc) - Number(b.doc)).forEach((row) => {
    const priority = row.status_level === "crit" ? "P1 - URGENT" : row.status_level === "warn" ? "P2 - Within 2 days" : "P3 - This week";
    const action = row.status_level === "crit" ? "Dispatch IMMEDIATELY" : row.status_level === "warn" ? "Schedule dispatch" : "Monitor";
    const recommendation = row.status_level === "crit"
      ? "Send 2 tankers today"
      : row.status_level === "warn"
        ? "Send 1 tanker within 48 hours"
        : "Routine replenishment only";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><span class="pill ${statusClass(row.status_level)}">${priority}</span></td>
      <td><strong>${row.depot}</strong></td>
      <td>${round1(row.doc)} days</td>
      <td>${money(row.ullage_kl)} KL</td>
      <td>${action}</td>
      <td>${recommendation}</td>
    `;
    body.appendChild(tr);
  });
}

function renderForecast(forecast) {
  const note = document.getElementById("forecastMapeNote");
  note.textContent = forecast.metrics?.hybrid_mape <= 3 ? "< 3% hybrid result" : "< 5% target";
}

function renderCharts(payload) {
  const depots = payload.depot_rows || [];
  const forecast = payload.forecast || {};
  const labels = depots.map((row) => row.depot);

  const stockData = depots.map((row) => row.stock_kl);
  const ullageData = depots.map((row) => row.ullage_kl);
  const capacities = depots.map((row) => row.capacity_kl);

  const stockUllageCtx = document.getElementById("stockUllageChart");
  const stockHorizCtx = document.getElementById("stockHorizChart");
  const forecastCtx = document.getElementById("forecastChart");

  if (stockUllageChart) stockUllageChart.destroy();
  if (stockHorizChart) stockHorizChart.destroy();
  if (forecastChart) forecastChart.destroy();

  stockUllageChart = new Chart(stockUllageCtx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "Stock (KL)", data: stockData, backgroundColor: "#173a6a", borderRadius: 8, stack: "stack1" },
        { label: "Ullage (KL)", data: ullageData, backgroundColor: "#cf7d00", borderRadius: 8, stack: "stack1" },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "top" } },
      scales: {
        x: { stacked: true, grid: { display: false } },
        y: { stacked: true, ticks: { callback: (v) => Number(v).toLocaleString("en-IN") } },
      },
    },
  });

  stockHorizChart = new Chart(stockHorizCtx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "Stock (KL)", data: stockData, backgroundColor: "#102b52", borderRadius: 8, stack: "stack1" },
        { label: "Ullage (KL)", data: ullageData, backgroundColor: "#c43c3c", borderRadius: 8, stack: "stack1" },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "top" } },
      scales: {
        x: { stacked: true, ticks: { callback: (v) => `${Number(v).toLocaleString("en-IN")} KL` } },
        y: { stacked: true, grid: { display: false } },
      },
    },
  });

  const months = forecast.months || [];
  forecastChart = new Chart(forecastCtx, {
    type: "line",
    data: {
      labels: months,
      datasets: [
        {
          label: "Actual Demand",
          data: forecast.actual || [],
          borderColor: "#102b52",
          backgroundColor: "rgba(16,43,82,0.10)",
          tension: 0.3,
          borderWidth: 2.5,
          pointRadius: 3,
          fill: true,
        },
        {
          label: "SARIMA Forecast",
          data: forecast.sarima || [],
          borderColor: "#cf7d00",
          backgroundColor: "rgba(207,125,0,0.08)",
          tension: 0.3,
          borderWidth: 2.5,
          pointRadius: 3,
          borderDash: [6, 4],
          fill: true,
        },
        {
          label: "LSTM Forecast",
          data: forecast.lstm || [],
          borderColor: "#6b5fd3",
          backgroundColor: "rgba(107,95,211,0.08)",
          tension: 0.3,
          borderWidth: 2.5,
          pointRadius: 3,
          borderDash: [4, 4],
          fill: false,
        },
        {
          label: "Hybrid Forecast",
          data: forecast.hybrid || [],
          borderColor: "#1f8a5b",
          backgroundColor: "rgba(31,138,91,0.08)",
          tension: 0.3,
          borderWidth: 2.5,
          pointRadius: 3,
          fill: true,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "top" } },
      scales: {
        x: { grid: { color: "rgba(16,43,82,0.06)" } },
        y: {
          grid: { color: "rgba(16,43,82,0.06)" },
          ticks: { callback: (v) => `${Number(v).toLocaleString("en-IN")} KL` },
        },
      },
    },
  });
}

function renderLogs(payload) {
  const syncLog = document.getElementById("syncLog");
  const pipelineLog = document.getElementById("pipelineLog");
  if (syncLog) clearLog(syncLog);
  if (pipelineLog) clearLog(pipelineLog);

  (payload.logs || []).forEach((line) => {
    const kind = /warn|outlier|mismatch|critical/i.test(line) ? "warn" : /ready|complete|loaded|detected|synchron/i.test(line) ? "ok" : "info";
    if (syncLog) pushLog(syncLog, line, kind);
    if (pipelineLog) pushLog(pipelineLog, line, kind);
  });
}

function setTab(tabName) {
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.tab === tabName);
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel-${tabName}`);
  });
}

async function loadDemo() {
  const res = await fetch("/api/demo");
  const payload = await res.json();
  renderPayload(payload);
}

async function uploadFiles(fileList) {
  if (!fileList.length) return;
  const form = new FormData();
  [...fileList].forEach((file) => form.append("files", file));
  const fileListNode = document.getElementById("fileList");
  fileListNode.innerHTML = "";
  [...fileList].forEach((file) => {
    const div = document.createElement("div");
    div.className = "file-item";
    div.innerHTML = `
      <div>
        <div class="file-name">${file.name}</div>
        <div class="file-meta">${Math.round(file.size / 1024)} KB</div>
      </div>
      <div class="pill ok">Queued</div>
    `;
    fileListNode.appendChild(div);
  });
  const res = await fetch("/api/process", { method: "POST", body: form });
  const payload = await res.json();
  renderPayload(payload);
}

function wireUI() {
  setClock();
  setInterval(setClock, 1000);

  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => setTab(tab.dataset.tab));
  });

  const fileInput = document.getElementById("fileInput");
  const chooseFiles = document.getElementById("chooseFiles");
  const dropZone = document.getElementById("dropZone");

  if (chooseFiles) chooseFiles.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (event) => uploadFiles(event.target.files));

  dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
    uploadFiles(event.dataTransfer.files);
  });
}

document.addEventListener("DOMContentLoaded", () => {
  wireUI();
  renderPayload(state.payload);
});
