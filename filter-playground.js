import filterWidget from "./lib/peregrin/src/filtering/_filter.js";

const chart = document.querySelector("#chart");
const result = document.querySelector("#selection-result");
const errorDisplay = document.querySelector("#playground-error");
const errorOrigin = document.querySelector("#error-origin");
const errorDetails = document.querySelector("#error-details");
const errorTraceback = document.querySelector("#error-traceback");
const settings = document.querySelector("#playground-settings");
const sampleSize = document.querySelector("#sample-size");
const sampleSeed = document.querySelector("#sample-seed");
const dataSeed = document.querySelector("#data-seed");
const colourMap = document.querySelector("#colour-map");
const metricX = document.querySelector("#metric-x");
const metricY = document.querySelector("#metric-y");
const metricYControl = document.querySelector("#metric-y-control");
const logScale = document.querySelector("#log-scale");
const debounce = document.querySelector("#debounce-ms");
const figureWidth = document.querySelector("#figure-width");
const figureHeight = document.querySelector("#figure-height");
const histBins = document.querySelector("#hist-bins");
const pointSize = document.querySelector("#point-size");
const pointAlpha = document.querySelector("#point-alpha");
const pointBandwidth = document.querySelector("#point-bw");
const pointMarker = document.querySelector("#point-marker");
const background = document.querySelector("#background");
const gridColor = document.querySelector("#grid-color");
const gridWidth = document.querySelector("#grid-width");
const gridEnabled = document.querySelector("#grid-enabled");
const autoApply = document.querySelector("#auto-apply");
const applySelection = document.querySelector("#apply-selection");
const tracksHead = document.querySelector("#tracks-head");
const tracksBody = document.querySelector("#tracks-body");
const tracksStatus = document.querySelector("#tracks-status");
const tracksPage = document.querySelector("#tracks-page");
const tracksPrevious = document.querySelector("#tracks-previous");
const tracksNext = document.querySelector("#tracks-next");
const modeButtons = [...document.querySelectorAll(".mode-button")];
const apiBase = new URLSearchParams(location.search).get("api") ?? "http://127.0.0.1:8765";

let mode = "2d";
let dispose;
let model;
let sessionId;
let sourceVersion;
let mountNumber = 0;
let selectionNumber = 0;
let tableRevision = 0;
let currentTable;
let mountInProgress = false;
let queuedMount;

function clearError() {
  errorDisplay.hidden = true;
}

function showError(error, origin = error?.origin) {
  result.textContent = `Error: ${error?.message ?? String(error)}`;
  if (error?.handled) {
    clearError();
    return;
  }
  errorOrigin.textContent = origin
    ? `Origin: ${origin.file}:${origin.line}`
    : "";
  const details = error?.traceback || error?.stack || "";
  errorTraceback.textContent = details;
  errorDetails.hidden = !details;
  errorDisplay.hidden = !errorOrigin.textContent && !details;
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${apiBase}${path}`, options);
  } catch (error) {
    throw new Error(
      `Could not connect to the Python filter server at ${apiBase}. Start it with "python filter_playground_server.py".`,
      { cause: error },
    );
  }
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.error ?? `Python server returned HTTP ${response.status}.`);
    error.origin = data.origin;
    error.traceback = data.traceback;
    error.handled = data.handled === true;
    throw error;
  }
  return data;
}

function currentPlotOptions() {
  const options = {
    mode,
    x: metricX.value,
    y: metricY.value,
    resample: sampleSize.value,
    seed: sampleSeed.value,
    data_seed: dataSeed.value,
    debounce_ms: debounce.value,
    auto_apply: autoApply.checked,
    log: logScale.value,
    cmap: colourMap.value,
    point_size: pointSize.value,
    alpha: pointAlpha.value,
    bw: pointBandwidth.value,
    marker: pointMarker.value,
    background: background.value,
    grid: gridEnabled.checked,
    grid_color: gridColor.value,
    grid_width: gridWidth.value,
  };
  if (figureWidth.value) options.width = figureWidth.value;
  if (figureHeight.value) options.height = figureHeight.value;
  if (histBins.value) options.bins = histBins.value;
  return options;
}

function renderTable(table) {
  currentTable = table;
  const heading = document.createElement("tr");
  for (const column of table.columns) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = column;
    heading.appendChild(cell);
  }
  tracksHead.replaceChildren(heading);
  const rows = table.rows.map((values) => {
    const row = document.createElement("tr");
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value === null ? "" : String(value);
      row.appendChild(cell);
    }
    return row;
  });
  if (!rows.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = table.columns.length;
    cell.textContent = "No tracks match the applied selection.";
    row.appendChild(cell);
    rows.push(row);
  }
  tracksBody.replaceChildren(...rows);
  const pages = Math.max(1, Math.ceil(table.total / table.page_size));
  tracksStatus.textContent = `${table.total.toLocaleString()} tracks`;
  tracksPage.textContent = `Page ${table.page + 1} of ${pages}`;
  tracksPrevious.disabled = table.page === 0;
  tracksNext.disabled = table.page + 1 >= pages;
}

function updateResult(selection, response, total, message = "") {
  tableRevision++;
  renderTable(response.table);
  applySelection.hidden = autoApply.checked;
  applySelection.disabled = !response.pending;
  result.textContent = response.pending
    ? `Selection pending · ${response.selected_count.toLocaleString()} tracks from the last applied gate.`
    : formatSelection(selection, response.selected_count, total);
  if (message) result.textContent += ` · ${message}`;
}

function formatSelection(selection, selectedCount, total) {
  if (selection.range) {
    const bounds = selection.range.map((value) => value.toPrecision(3)).join(" to ");
    return `Selected ${selectedCount.toLocaleString()} of ${total.toLocaleString()} tracks · range ${bounds}`;
  }
  if (selection.vertices) {
    return `Selected ${selectedCount.toLocaleString()} of ${total.toLocaleString()} tracks · polygon gate`;
  }
  return `No gate · all ${total.toLocaleString()} tracks included`;
}

function createPlaygroundModel(plot, id, currentMount, selection, selectedCount, pending) {
  const state = {
    plot,
    selection,
    selected_count: pending ? -1 : selectedCount,
    error: "",
  };
  const listeners = new Map();
  model = {
    get(key) {
      return state[key];
    },
    set(key, value) {
      state[key] = value;
      for (const listener of listeners.get(key) ?? []) listener();
    },
    on(name, listener) {
      const key = name.replace(/^change:/, "");
      if (!listeners.has(key)) listeners.set(key, new Set());
      listeners.get(key).add(listener);
    },
    off(name, listener) {
      listeners.get(name.replace(/^change:/, ""))?.delete(listener);
    },
    async save_changes() {
      const revision = ++selectionNumber;
      const submitted = structuredClone(state.selection);
      clearError();
      result.textContent = "Applying selection with the Python filter…";
      try {
        const response = await request("/api/selection", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: id, selection: submitted, revision }),
        });
        if (revision !== selectionNumber || currentMount !== mountNumber) return;
        this.set("selected_count", response.pending ? -1 : response.selected_count);
        updateResult(submitted, response, plot.total);
      } catch (error) {
        if (revision !== selectionNumber || currentMount !== mountNumber) return;
        showError(error);
      }
    },
  };
}

async function mount(message) {
  const job = {
    options: currentPlotOptions(),
    selection: dispose?.getSelection?.(),
    number: ++mountNumber,
  };
  selectionNumber++;
  clearError();
  chart.inert = true;
  if (message) result.textContent = message;
  else result.textContent = "Creating plot with the Python filter…";

  if (mountInProgress) {
    queuedMount = job;
    return;
  }
  mountInProgress = true;
  let current = job;
  while (current) {
    try {
      const response = await request("/api/plot", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          options: current.options,
          previous_id: sessionId,
          selection: current.selection,
        }),
      });
      dispose?.();
      chart.replaceChildren();
      sessionId = response.session_id;
      createPlaygroundModel(
        response.plot, sessionId, current.number,
        response.selection, response.selected_count, response.pending,
      );
      dispose = filterWidget.render({ model, el: chart });
      if (current.number === mountNumber) {
        updateResult(response.selection, response, response.plot.total, response.message);
      }
    } catch (error) {
      if (current.number === mountNumber) showError(error);
    }
    current = queuedMount;
    queuedMount = undefined;
  }
  mountInProgress = false;
  chart.inert = false;
}

async function watchPythonSource() {
  try {
    const { version } = await request("/api/version");
    if (sourceVersion === undefined) {
      sourceVersion = version;
    } else if (sourceVersion !== version) {
      sourceVersion = version;
      sessionId = undefined;
      await mount("Python filter changed — rebuilding the plot…");
    }
  } catch (error) {
    if (sourceVersion !== undefined) showError(error);
  }
}

for (const button of modeButtons) {
  button.addEventListener("click", () => {
    mode = button.dataset.mode;
    sampleSize.value = mode === "1d" ? "50000" : "5000";
    metricX.value = mode === "1d" ? "speed_mean" : "speed_sd";
    metricYControl.hidden = mode === "1d";
    logScale.querySelector('option[value="y"]').disabled = mode === "1d";
    if (mode === "1d" && logScale.value === "y") logScale.value = "false";
    for (const item of modeButtons) item.classList.toggle("is-active", item === button);
    mount();
  });
}

settings.addEventListener("submit", (event) => event.preventDefault());
settings.addEventListener("change", () => {
  applySelection.hidden = autoApply.checked;
  mount();
});
document.querySelector("#regenerate").addEventListener("click", () => {
  if (!dataSeed.checkValidity()) {
    result.textContent = "Enter a valid non-negative data seed.";
    return;
  }
  dataSeed.value = String(Number(dataSeed.value) + 271);
  mount();
});

async function loadTracks(page) {
  const revision = ++tableRevision;
  const id = sessionId;
  try {
    const table = await request(`/api/tracks?${new URLSearchParams({ session_id: id, page: String(page) })}`);
    if (revision !== tableRevision || id !== sessionId) return;
    renderTable(table);
  } catch (error) {
    if (revision === tableRevision && id === sessionId) showError(error);
  }
}

tracksPrevious.addEventListener("click", () => loadTracks(currentTable.page - 1));
tracksNext.addEventListener("click", () => loadTracks(currentTable.page + 1));

applySelection.addEventListener("click", async () => {
  const id = sessionId;
  const currentMount = mountNumber;
  const revision = ++selectionNumber;
  const selection = dispose.getSelection();
  dispose.cancelPendingSelection();
  model.set("selection", selection);
  applySelection.disabled = true;
  chart.inert = true;
  clearError();
  result.textContent = "Applying selection with the Python filter…";
  try {
    await request("/api/selection", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: id, selection, revision }),
    });
    if (revision !== selectionNumber || currentMount !== mountNumber) return;
    const response = await request("/api/apply", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: id }),
    });
    if (revision !== selectionNumber || currentMount !== mountNumber) return;
    model.set("selected_count", response.selected_count);
    updateResult(selection, response, model.get("plot").total);
  } catch (error) {
    if (revision === selectionNumber && currentMount === mountNumber) {
      applySelection.disabled = false;
      showError(error);
    }
  } finally {
    if (revision === selectionNumber && currentMount === mountNumber) chart.inert = false;
  }
});

async function start() {
  try {
    const { version } = await request("/api/version");
    sourceVersion = version;
    const { colormaps } = await request("/api/colormaps");
    colourMap.replaceChildren(...colormaps.map((name) => {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      return option;
    }));
    colourMap.value = "rainbow";
    await mount();
    window.setInterval(watchPythonSource, 1000);
  } catch (error) {
    showError(error);
  }
}

window.addEventListener("error", (event) => {
  const origin = event.filename ? { file: event.filename, line: event.lineno } : undefined;
  showError(event.error ?? event.message, origin);
});
window.addEventListener("unhandledrejection", (event) => showError(event.reason));

start();
