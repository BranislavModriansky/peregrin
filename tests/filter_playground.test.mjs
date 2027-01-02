import assert from "node:assert/strict";
import test from "node:test";
import filterWidget from "../lib/peregrin/src/filtering/_filter.js";

test("playground displays the Python error origin and traceback", async () => {
  const elements = Object.fromEntries([
    "#chart", "#selection-result", "#playground-error", "#error-origin",
    "#error-details", "#error-traceback", "#sample-size", "#sample-seed", "#data-seed",
    "#colour-map", "#regenerate", "#playground-settings", "#metric-x", "#metric-y",
    "#metric-y-control", "#log-scale", "#debounce-ms", "#figure-width", "#figure-height",
    "#hist-bins", "#point-size", "#point-alpha", "#point-bw", "#point-marker", "#background",
    "#grid-color", "#grid-width", "#grid-enabled", "#auto-apply", "#apply-selection",
    "#tracks-head", "#tracks-body", "#tracks-status", "#tracks-page", "#tracks-previous",
    "#tracks-next",
  ].map((id) => [id, {
    hidden: false,
    textContent: "",
    value: "5000",
    listeners: {},
    addEventListener(name, callback) { this.listeners[name] = callback; },
    checkValidity() { return true; },
    replaceChildren() {},
  }]));
  globalThis.document = {
    querySelector: (id) => elements[id],
    querySelectorAll: () => [],
    createElement: () => ({}),
  };
  globalThis.location = { search: "" };
  const events = {};
  globalThis.window = {
    setInterval() {},
    addEventListener: (name, listener) => { events[name] = listener; },
  };
  let handled = false;
  globalThis.fetch = async (url) => {
    if (url.endsWith("/api/version")) {
      return { ok: true, json: async () => ({ version: "1" }) };
    }
    if (url.endsWith("/api/colormaps")) {
      return { ok: true, json: async () => ({ colormaps: ["magma"] }) };
    }
    if (handled) {
      return { ok: false, status: 400, json: async () => ({ error: "Invalid setting", handled: true }) };
    }
    return {
      ok: false,
      status: 500,
      json: async () => ({
        error: "TypeError: plot failed",
        origin: { file: "filters.py", line: 311 },
        traceback: 'File "filters.py", line 311\nTypeError: plot failed',
      }),
    };
  };

  await import("../filter-playground.js");
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(elements["#selection-result"].textContent, "Error: TypeError: plot failed");
  assert.equal(elements["#error-origin"].textContent, "Origin: filters.py:311");
  assert.match(elements["#error-traceback"].textContent, /File "filters.py", line 311/);
  assert.equal(elements["#playground-error"].hidden, false);
  assert.equal(elements["#error-details"].hidden, false);

  events.error({
    error: new Error("chart failed"),
    filename: "http://localhost:5500/chart.js",
    lineno: 42,
  });
  assert.equal(elements["#selection-result"].textContent, "Error: chart failed");
  assert.equal(elements["#error-origin"].textContent, "Origin: http://localhost:5500/chart.js:42");
  assert.match(elements["#error-traceback"].textContent, /Error: chart failed/);

  events.unhandledrejection({ reason: null });
  assert.equal(elements["#selection-result"].textContent, "Error: null");

  handled = true;
  elements["#playground-settings"].listeners.change();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(elements["#selection-result"].textContent, "Error: Invalid setting");
  assert.equal(elements["#playground-error"].hidden, true);
});

test("rapid settings changes are serialized and preserve the latest gate", async () => {
    const ids = [
      "#chart", "#selection-result", "#playground-error", "#error-origin",
      "#error-details", "#error-traceback", "#sample-size", "#sample-seed", "#data-seed",
      "#colour-map", "#regenerate", "#playground-settings", "#metric-x", "#metric-y",
      "#metric-y-control", "#log-scale", "#debounce-ms", "#figure-width", "#figure-height",
      "#hist-bins", "#point-size", "#point-alpha", "#point-bw", "#point-marker", "#background",
      "#grid-color", "#grid-width", "#grid-enabled", "#auto-apply", "#apply-selection",
      "#tracks-head", "#tracks-body", "#tracks-status", "#tracks-page", "#tracks-previous",
      "#tracks-next",
    ];
    function element(value = "") {
      return {
        value, checked: false, hidden: false, textContent: "", listeners: {},
        addEventListener(name, callback) { this.listeners[name] = callback; },
        replaceChildren() {},
        appendChild() {},
      };
    }
    const elements = Object.fromEntries(ids.map((id) => [id, element()]));
    Object.entries({
      "#sample-size": "5000", "#sample-seed": "41", "#data-seed": "41",
      "#metric-x": "speed_sd", "#metric-y": "track_displacement", "#log-scale": "false",
      "#debounce-ms": "160", "#point-size": "2.4", "#point-alpha": "0.8",
      "#point-marker": "o", "#background": "#f0f0f0", "#grid-color": "#f9f9f9",
      "#grid-width": "1",
    }).forEach(([id, value]) => { elements[id].value = value; });
    elements["#grid-enabled"].checked = true;
    elements["#auto-apply"].checked = true;
    globalThis.document = {
      querySelector: (id) => elements[id],
      querySelectorAll: () => [],
      createElement: () => element(),
    };
    globalThis.location = { search: "" };
    globalThis.window = { setInterval() {}, addEventListener() {} };
    let active = 0;
    let maxActive = 0;
    const calls = [];
    globalThis.fetch = async (url, options) => {
      if (url.endsWith("/api/version")) return { ok: true, json: async () => ({ version: "1" }) };
      if (url.endsWith("/api/colormaps")) return { ok: true, json: async () => ({ colormaps: ["magma"] }) };
      const body = JSON.parse(options.body);
      calls.push(body);
      active++;
      maxActive = Math.max(maxActive, active);
      await new Promise((resolve) => setTimeout(resolve, 25));
      active--;
      const selection = body.selection ?? { range: [1, 2] };
      const payload = {
        session_id: `session-${calls.length}`, plot: { total: 3 }, selection,
        selected_count: 2, pending: false, message: "",
        table: { columns: ["track_uid"], rows: [[1], [2]], total: 2, page: 0, page_size: 50 },
      };
      return { ok: true, json: async () => payload };
    };
    const originalRender = filterWidget.render;
    filterWidget.render = ({ model }) => {
      const dispose = () => {};
      dispose.getSelection = () => model.get("selection");
      return dispose;
    };
    try {
      await import("../filter-playground.js?rapid-settings-test");
      await new Promise((resolve) => setTimeout(resolve, 70));
      for (let i = 1; i <= 9; i++) {
        elements["#grid-width"].value = String(i);
        elements["#playground-settings"].listeners.change();
      }
      await new Promise((resolve) => setTimeout(resolve, 180));
      assert.equal(maxActive, 1);
      assert.equal(calls.at(-1).options.grid_width, "9");
      assert.deepEqual(calls.at(-1).selection, { range: [1, 2] });
      assert.match(elements["#selection-result"].textContent, /Selected 2/);
    } finally {
      filterWidget.render = originalRender;
    }
});
