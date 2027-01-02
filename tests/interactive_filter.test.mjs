import assert from "node:assert/strict";
import test from "node:test";
import filterWidget from "../lib/peregrin/src/filtering/_filter.js";

class Element {
  constructor() {
    this.listeners = {};
    this.style = {};
    this.classList = { add() {} };
    this.clientWidth = 500;
    this.clientHeight = 500;
    this.textContent = "";
    this.drawCalls = [];
    this.context = new Proxy({}, {
      get: (target, key) => {
        if (key === "measureText") return (text) => ({ width: text.length * 7 });
        if (["fillText", "fillRect", "strokeRect", "arc", "stroke", "fill", "moveTo", "lineTo"].includes(key)) {
          return (...args) => this.drawCalls.push({
            method: key, args, fillStyle: target.fillStyle, textAlign: target.textAlign,
            strokeStyle: target.strokeStyle, lineWidth: target.lineWidth, alpha: target.globalAlpha,
          });
        }
        return target[key] ?? (() => {});
      },
    });
  }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  removeEventListener(name) { delete this.listeners[name]; }
  fire(name, event = {}) { this.listeners[name]?.({ type: name, preventDefault() {}, ...event }); }
  getBoundingClientRect() { return { left: 0, top: 0 }; }
  setPointerCapture() {}
  focus() {}
  getContext() { return this.context; }
}

class Model {
  constructor(plot) {
    this.state = { plot, selection: {}, selected_count: 5, error: "" };
    this.handlers = {};
    this.saved = [];
  }
  get(key) { return this.state[key]; }
  set(key, value) {
    this.state[key] = value;
    for (const callback of this.handlers[`change:${key}`] ?? []) callback();
  }
  on(key, callback) { (this.handlers[key] ??= []).push(callback); }
  off(key, callback) {
    this.handlers[key] = (this.handlers[key] ?? []).filter((item) => item !== callback);
  }
  save_changes() { this.saved.push(structuredClone(this.state.selection)); }
}

function setup(is2d, overrides = {}) {
  const elements = Object.fromEntries([
    ".pg-filter-hint", ".pg-filter-count", ".pg-filter-error", ".pg-filter-notice",
    ".pg-filter-refresh", ".pg-filter-reset-view", ".pg-filter-remove", ".pg-filter-plot", "canvas",
  ].map((key) => [key, new Element()]));
  const root = new Element();
  root.querySelector = (selector) => elements[selector];
  const model = new Model({
    x: [1, 2, 3, 4, 5], y: is2d ? [1, 2, 3, 4, 5] : [],
    x_label: "x", y_label: is2d ? "y" : null,
    x_extent: [0, 6], y_extent: is2d ? [0, 6] : [0, 1],
    cmap: "viridis", size: [6, 6], point_size: 3, debounce_ms: 10, seed: 42,
    palette: [[0, 0, 0], [1, 1, 1]],
    ...overrides,
  });
  const dispose = filterWidget.render({ model, el: root });
  return { elements, model, root, dispose };
}

globalThis.window = { devicePixelRatio: 1 };
globalThis.ResizeObserver = class {
  constructor(callback) { this.callback = callback; }
  observe() { this.callback(); }
  disconnect() {}
};
globalThis.requestAnimationFrame = (callback) => setTimeout(callback, 0);
globalThis.cancelAnimationFrame = clearTimeout;

const wait = (ms = 30) => new Promise((resolve) => setTimeout(resolve, ms));
const pointer = (x, y, extra = {}) => ({ button: 0, pointerId: 1, clientX: x, clientY: y, ...extra });
const sx = (x) => 76 + x / 6 * 400;
const sy = (y) => 424 - y / 6 * 400;
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-8, `${a} != ${b}`);
const vertices = [[1, 1], [5, 1], [5, 5], [1, 5]];
function click(canvas, x, y) {
  canvas.fire("pointerdown", pointer(x, y));
  canvas.fire("pointerup", pointer(x, y));
}
function drag(canvas, x1, y1, x2, y2, extra = {}) {
  canvas.fire("pointerdown", pointer(x1, y1, extra));
  canvas.fire("pointermove", pointer(x2, y2, extra));
  canvas.fire("pointerup", pointer(x2, y2, extra));
}

test("1D draws a histogram with counts rather than scatter points", async () => {
  const { elements, dispose } = setup(false);
  const canvas = elements.canvas;
  await wait();
  assert.ok(canvas.drawCalls.some((call) => call.method === "fillText" && call.args[0] === "Count"));
  const bars = canvas.drawCalls.filter((call) =>
    call.method === "fillRect" && call.fillStyle.startsWith("rgb("));
  assert.equal(bars.length, 5);
  close(bars.reduce((sum, bar) => sum + bar.args[3] * 1.05 / 400, 0), 5);
  assert.equal(canvas.drawCalls.filter((call) => call.method === "arc").length, 0);
  assert.match(elements[".pg-filter-count"].textContent, /5 \/ 5 shown/);
  dispose();
});

test("2D interpolates continuous palette colors by density", async () => {
  const { elements, dispose } = setup(true, {
    x: [1, 5, 5, 5], y: [1, 5, 5, 5],
  });
  await wait();
  const colors = elements.canvas.drawCalls
    .filter((call) => call.method === "arc")
    .map((call) => call.fillStyle);
  assert.equal(colors[0], "rgb(85,85,85)");
  assert.deepEqual(colors.slice(1), ["rgb(255,255,255)", "rgb(255,255,255)", "rgb(255,255,255)"]);
  dispose();
});

test("2D density colors are continuous and independent of axis padding", async () => {
  const data = { x: [1, 1.03, 1.1, 1.4, 5], y: [1, 1.02, 1.08, 1.4, 5] };
  const first = setup(true, data);
  const second = setup(true, { ...data, x_extent: [-10, 20], y_extent: [-20, 30] });
  await wait();
  const colors = (widget) => widget.elements.canvas.drawCalls
    .filter((call) => call.method === "arc").map((call) => call.fillStyle);
  assert.deepEqual(colors(first), colors(second));
  assert.ok(new Set(colors(first)).size >= 3);
  first.dispose();
  second.dispose();
});

test("bandwidth multiplier changes density smoothing and defaults to one", async () => {
  const data = { x: [1, 1.03, 1.1, 1.4, 5], y: [1, 1.02, 1.08, 1.4, 5] };
  const standard = setup(true, data);
  const explicit = setup(true, { ...data, bw_factor: 1 });
  const narrow = setup(true, { ...data, bw_factor: 0.5 });
  const broad = setup(true, { ...data, bw_factor: 2 });
  await wait();
  const colors = (widget) => widget.elements.canvas.drawCalls
    .filter((call) => call.method === "arc").map((call) => call.fillStyle);
  assert.deepEqual(colors(standard), colors(explicit));
  assert.notDeepEqual(colors(narrow), colors(broad));
  for (const widget of [standard, explicit, narrow, broad]) widget.dispose();
});

test("log histogram uses logarithmic ticks and returns data-coordinate bounds", async () => {
  const { elements, model, dispose } = setup(false, {
    x: [1, 10, 100, 1000], x_extent: [1, 1000], log_x: true, hist_bins: 3,
    notice: "Excluded 2 tracks",
  });
  const canvas = elements.canvas;
  await wait();
  const ticks = canvas.drawCalls.filter((call) => call.method === "fillText" && call.args[2] === 434);
  assert.deepEqual(ticks.map((call) => call.args[0]), ["1", "10", "100", "1000"]);
  const bars = canvas.drawCalls.filter((call) => call.method === "fillRect" && call.fillStyle.startsWith("rgb("));
  assert.equal(bars.length, 3);
  assert.equal(elements[".pg-filter-notice"].textContent, "Excluded 2 tracks");
  drag(canvas, 76 + 400 / 3, 100, 76 + 800 / 3, 100);
  await wait();
  close(model.saved.at(-1).range[0], 10);
  close(model.saved.at(-1).range[1], 100);
  dispose();
});

test("log polygon drawing and dragging use transformed coordinates but synchronize data units", async () => {
  const { elements, model, dispose } = setup(true, {
    x: [1, 10, 100], y: [1, 10, 100],
    x_extent: [1, 100], y_extent: [1, 100], log_x: true, log_y: true,
  });
  const canvas = elements.canvas;
  const screenX = (v) => 76 + Math.log10(v) / 2 * 400;
  const screenY = (v) => 424 - Math.log10(v) / 2 * 400;
  for (const [x, y] of [[2, 2], [20, 2], [20, 20], [2, 20], [2, 2]]) {
    click(canvas, screenX(x), screenY(y));
  }
  await wait();
  const gate = model.saved.at(-1).vertices;
  close(gate[0][0], 2); close(gate[0][1], 2);
  close(gate[2][0], 20); close(gate[2][1], 20);
  drag(canvas, screenX(2), screenY(2), screenX(4), screenY(4));
  await wait();
  close(model.saved.at(-1).vertices[0][0], 4);
  close(model.saved.at(-1).vertices[0][1], 4);
  dispose();
});

test("chart styles control histogram bins, scatter shape, opacity, background, and grid", async () => {
  const histogram = setup(false, { hist_bins: 2, background: "#123456", grid: false });
  await wait();
  const calls = histogram.elements.canvas.drawCalls;
  assert.ok(calls.some((call) => call.method === "fillRect" && call.fillStyle === "#123456"));
  assert.equal(calls.filter((call) => call.method === "fillRect" && call.fillStyle.startsWith("rgb(")).length, 2);
  assert.equal(calls.filter((call) => call.method === "stroke").length, 0);
  histogram.dispose();

  const zeroGrid = setup(false, { grid: true, grid_width: 0 });
  await wait();
  assert.equal(zeroGrid.elements.canvas.drawCalls.filter((call) => call.method === "stroke").length, 0);
  zeroGrid.dispose();

  const scatter = setup(true, { scatter_marker: "s", point_size: 6, scatter_alpha: 0.3, grid_color: "#ff0000", grid_width: 2.5 });
  await wait();
  const scatterCalls = scatter.elements.canvas.drawCalls;
  assert.equal(scatterCalls.filter((call) => call.method === "arc").length, 0);
  assert.ok(scatterCalls.some((call) => call.method === "fill" && call.alpha === 0.3));
  assert.ok(scatterCalls.some((call) => call.method === "moveTo" && call.args[0] === sx(1) - 6));
  assert.ok(scatterCalls.some((call) => call.method === "stroke" && call.strokeStyle === "#ff0000" && call.lineWidth === 2.5));
  scatter.dispose();
});

test("all documented scatter markers render, including stroked symbols", async () => {
  for (const marker of ["o", "s", "^", "v", "<", ">", "D", "d", "x", "+", ".", "*"]) {
    const { elements, dispose } = setup(true, { x: [1], y: [1], scatter_marker: marker, grid: false });
    await wait();
    const points = elements.canvas.drawCalls.filter((call) =>
      ["x", "+"].includes(marker) ? call.method === "stroke" : call.method === "fill");
    assert.equal(points.length, 1, `marker ${marker}`);
    dispose();
  }
});

test("log view zoom and reset preserve data-coordinate selection", async () => {
  const { elements, model, dispose } = setup(true, {
    x: [1, 10, 100], y: [1, 10, 100],
    x_extent: [1, 100], y_extent: [1, 100], log_x: true, log_y: true,
  });
  const canvas = elements.canvas;
  const gate = { vertices: [[2, 2], [20, 2], [20, 20], [2, 20]] };
  model.set("selection", gate);
  await wait();
  canvas.fire("wheel", { clientX: 276, clientY: 224, deltaY: -120 });
  drag(canvas, 276, 224, 300, 240, { shiftKey: true });
  elements[".pg-filter-reset-view"].fire("click");
  await wait();
  assert.deepEqual(model.get("selection"), gate);
  assert.equal(model.saved.length, 0);
  canvas.fire("pointermove", pointer(76 + Math.log10(2) * 200, 424 - Math.log10(2) * 200));
  await wait();
  assert.ok(canvas.drawCalls.some((call) => call.method === "fillText" && call.args[0] === "(2, 2)"));
  dispose();
});

test("log zoom and selections remain finite at floating-point extremes", async () => {
  const { elements, model, dispose } = setup(false, {
    x: [Number.MIN_VALUE, Number.MAX_VALUE],
    x_extent: [Number.MIN_VALUE, Number.MAX_VALUE],
    log_x: true,
  });
  const canvas = elements.canvas;
  canvas.fire("wheel", { clientX: 276, clientY: 200, deltaY: 1000 });
  await wait();
  drag(canvas, 76, 100, 476, 100);
  await wait();
  const bounds = model.saved.at(-1).range;
  assert.ok(bounds.every((value) => Number.isFinite(value) && value > 0));
  assert.equal(bounds[0], Number.MIN_VALUE);
  assert.equal(bounds[1], Number.MAX_VALUE);
  dispose();
});

test("1D ranges move as a unit, adjust individual bounds, and move the nearest bound on an outside click", async () => {
  const { elements, model, dispose } = setup(false);
  const canvas = elements.canvas;
  drag(canvas, sx(2), 100, sx(4), 100);
  await wait();
  close(model.saved.at(-1).range[0], 2);
  close(model.saved.at(-1).range[1], 4);

  const savedCount = model.saved.length;
  click(canvas, sx(3), 100);
  await wait();
  assert.equal(model.saved.length, savedCount);
  drag(canvas, sx(3), 100, sx(4), 100);
  await wait();
  close(model.saved.at(-1).range[0], 3);
  close(model.saved.at(-1).range[1], 5);

  drag(canvas, sx(3), 100, sx(2), 100);
  await wait();
  close(model.saved.at(-1).range[0], 2);
  close(model.saved.at(-1).range[1], 5);
  click(canvas, sx(1), 100);
  await wait();
  close(model.saved.at(-1).range[0], 1);
  close(model.saved.at(-1).range[1], 5);
  elements[".pg-filter-refresh"].fire("click");
  await wait();
  assert.deepEqual(model.saved.at(-1), {});
  dispose();
});

test("nearby 1D bound labels remain separated on the same row", async () => {
  const { elements, model, dispose } = setup(false);
  const canvas = elements.canvas;
  model.set("selection", { range: [3, 3.01] });
  await wait();
  const labels = canvas.drawCalls.filter((call) =>
    call.method === "fillText" && ["3", "3.01"].includes(call.args[0]) && call.fillStyle === "#262626" &&
    call.args[2] === 22);
  const left = labels.find((call) => call.args[0] === "3");
  const right = labels.find((call) => call.args[0] === "3.01");
  assert.ok(left && right);
  assert.ok(right.args[1] - left.args[1] >= ((1 * 7 + 8) + (4 * 7 + 8)) / 2);
  assert.ok(left.args[1] < sx(3) && right.args[1] > sx(3.01));
  dispose();
});

test("clicking the first polygon vertex closes and applies the gate", async () => {
  const { elements, model, dispose } = setup(true);
  const canvas = elements.canvas;
  for (const [x, y] of [[1, 1], [5, 1], [3, 5], [1, 1]]) {
    click(canvas, sx(x), sy(y));
  }
  await wait();
  assert.equal(model.saved.length, 1);
  assert.equal(model.saved[0].vertices.length, 3);
  dispose();
});

test("polygon can move, insert and delete vertices, but retains at least three", async () => {
  const { elements, model, dispose } = setup(true);
  const canvas = elements.canvas;
  model.set("selection", { vertices: structuredClone(vertices) });
  drag(canvas, sx(3), sy(3), sx(3.5), sy(3.5));
  await wait();
  for (let i = 0; i < vertices.length; i++) {
    close(model.saved.at(-1).vertices[i][0], vertices[i][0] + 0.5);
    close(model.saved.at(-1).vertices[i][1], vertices[i][1] + 0.5);
  }
  click(canvas, sx(3.5), sy(5.5));
  await wait();
  assert.equal(model.saved.at(-1).vertices.length, 5);
  click(canvas, sx(5.8), sy(3));
  await wait();
  assert.equal(model.saved.at(-1).vertices.length, 6);
  const first = model.saved.at(-1).vertices[0];
  click(canvas, sx(first[0]), sy(first[1]));
  await wait();
  assert.equal(model.saved.at(-1).vertices.length, 5);

  model.set("selection", { vertices: [[1, 1], [5, 1], [3, 5]] });
  const before = model.saved.length;
  click(canvas, sx(1), sy(1));
  await wait();
  assert.equal(model.saved.length, before);
  assert.equal(model.get("selection").vertices.length, 3);
  dispose();
});

test("polygon vertex dragging preserves the vertex and shows its coordinates", async () => {
  const { elements, model, dispose } = setup(true);
  const canvas = elements.canvas;
  model.set("selection", { vertices: structuredClone(vertices) });
  canvas.fire("pointermove", pointer(sx(1), sy(1)));
  await wait();
  assert.ok(canvas.drawCalls.some((call) => call.method === "fillText" && call.args[0] === "(1, 1)"));
  drag(canvas, sx(1), sy(1), sx(2), sy(2));
  await wait();
  assert.equal(model.saved.at(-1).vertices.length, 4);
  close(model.saved.at(-1).vertices[0][0], 2);
  close(model.saved.at(-1).vertices[0][1], 2);
  dispose();
});

test("wheel zoom and both pan gestures preserve selection and 1D count axis", async () => {
  for (const is2d of [false, true]) {
    const { elements, model, dispose } = setup(is2d);
    const canvas = elements.canvas;
    const gate = is2d ? { vertices: structuredClone(vertices) } : { range: [1, 4] };
    model.set("selection", gate);
    await wait();
    const ticks = () => ({
      x: canvas.drawCalls.filter((call) => call.method === "fillText" && call.args[2] === 434).map((call) => call.args[0]).slice(-5),
      y: canvas.drawCalls.filter((call) => call.method === "fillText" && call.args[1] === 67).map((call) => call.args[0]).slice(-5),
    });
    const before = ticks();
    canvas.drawCalls.length = 0;
    canvas.fire("wheel", { clientX: 250, clientY: 200, deltaY: -120 });
    await wait();
    const zoomed = ticks();
    assert.notDeepEqual(zoomed.x, before.x);
    if (is2d) assert.notDeepEqual(zoomed.y, before.y);
    else assert.deepEqual(zoomed.y, before.y);
    canvas.drawCalls.length = 0;
    drag(canvas, 250, 200, 300, 240, { shiftKey: true });
    await wait();
    const panned = ticks();
    assert.notDeepEqual(panned.x, zoomed.x);
    if (is2d) assert.notDeepEqual(panned.y, zoomed.y);
    else assert.deepEqual(panned.y, zoomed.y);
    canvas.drawCalls.length = 0;
    drag(canvas, 250, 200, 280, 210, { button: 1 });
    await wait();
    assert.notDeepEqual(ticks().x, panned.x);
    assert.deepEqual(model.get("selection"), gate);
    assert.equal(model.saved.length, 0);
    dispose();
  }
});

test("Reset view restores the original axes without changing either type of gate", async () => {
  for (const is2d of [false, true]) {
    const { elements, model, dispose } = setup(is2d);
    const canvas = elements.canvas;
    const gate = is2d ? { vertices: structuredClone(vertices) } : { range: [1, 4] };
    model.set("selection", gate);
    await wait();
    const ticks = () => ({
      x: canvas.drawCalls.filter((call) => call.method === "fillText" && call.args[2] === 434).map((call) => call.args[0]),
      y: canvas.drawCalls.filter((call) => call.method === "fillText" && call.args[1] === 67).map((call) => call.args[0]),
    });
    const original = ticks();
    canvas.fire("wheel", { clientX: 250, clientY: 200, deltaY: -120 });
    drag(canvas, 250, 200, 300, 240, { shiftKey: true });
    await wait();
    canvas.drawCalls.length = 0;
    elements[".pg-filter-reset-view"].fire("click");
    await wait();
    assert.deepEqual(ticks(), original);
    assert.deepEqual(model.get("selection"), gate);
    assert.equal(model.saved.length, 0);
    dispose();
  }
});

test("Refresh restores the view and clears pending selection changes", async () => {
  for (const is2d of [false, true]) {
    const { elements, model, dispose } = setup(is2d);
    const canvas = elements.canvas;
    const gate = is2d ? { vertices: structuredClone(vertices) } : { range: [1, 4] };
    model.set("selection", gate);
    await wait();
    const ticks = () => ({
      x: canvas.drawCalls.filter((call) => call.method === "fillText" && call.args[2] === 434).map((call) => call.args[0]).slice(-5),
      y: canvas.drawCalls.filter((call) => call.method === "fillText" && call.args[1] === 67).map((call) => call.args[0]).slice(-5),
    });
    const original = ticks();
    canvas.fire("wheel", { clientX: 250, clientY: 200, deltaY: -120 });
    drag(canvas, 250, 200, 300, 240, { shiftKey: true });
    await wait();
    drag(canvas, 200, 100, 250, 100);
    canvas.drawCalls.length = 0;
    elements[".pg-filter-refresh"].fire("click");
    await wait();
    assert.deepEqual(model.saved, [{}]);
    assert.deepEqual(model.get("selection"), {});
    assert.deepEqual(ticks(), original);
    dispose();
  }
});

test("Reset view keeps an unsynchronized selection while Refresh clears an unfinished polygon", async () => {
  const one = setup(false);
  drag(one.elements.canvas, sx(2), 100, sx(4), 100);
  one.elements[".pg-filter-reset-view"].fire("click");
  await wait();
  close(one.model.saved.at(-1).range[0], 2);
  close(one.model.saved.at(-1).range[1], 4);
  one.dispose();

  const two = setup(true);
  click(two.elements.canvas, sx(1), sy(1));
  click(two.elements.canvas, sx(5), sy(1));
  two.elements[".pg-filter-refresh"].fire("click");
  for (const [x, y] of [[1, 2], [4, 2], [2, 5], [1, 2]]) {
    click(two.elements.canvas, sx(x), sy(y));
  }
  await wait();
  assert.equal(two.model.saved.at(-1).vertices.length, 3);
  two.dispose();
});

test("selection removal button tracks incomplete and completed gates without resetting the view", async () => {
  for (const is2d of [false, true]) {
    const { elements, model, dispose } = setup(is2d);
    const canvas = elements.canvas;
    const remove = elements[".pg-filter-remove"];
    await wait();
    assert.equal(remove.hidden, true);
    canvas.fire("wheel", { clientX: 250, clientY: 200, deltaY: -120 });
    await wait();
    const ticks = () => canvas.drawCalls
      .filter((call) => call.method === "fillText" && call.args[2] === 434)
      .slice(-5).map((call) => call.args[0]);
    const zoomedTicks = ticks();
    if (is2d) {
      click(canvas, 150, 150);
      assert.equal(remove.hidden, false);
    } else {
      drag(canvas, 160, 150, 320, 150);
      assert.equal(remove.hidden, false);
    }
    remove.fire("click");
    await wait();
    assert.equal(remove.hidden, true);
    assert.deepEqual(model.saved.at(-1), {});
    assert.deepEqual(ticks(), zoomedTicks);
    dispose();
  }
});

test("removing a completed polygon clears its gate while preserving both zoomed axes", async () => {
  const { elements, model, dispose } = setup(true);
  const canvas = elements.canvas;
  model.set("selection", { vertices: structuredClone(vertices) });
  canvas.fire("wheel", { clientX: 250, clientY: 200, deltaY: -120 });
  await wait();
  const ticks = () => ({
    x: canvas.drawCalls.filter((call) => call.method === "fillText" && call.args[2] === 434).slice(-5).map((call) => call.args[0]),
    y: canvas.drawCalls.filter((call) => call.method === "fillText" && call.args[1] === 67).slice(-5).map((call) => call.args[0]),
  });
  const before = ticks();
  assert.equal(elements[".pg-filter-remove"].hidden, false);
  elements[".pg-filter-remove"].fire("click");
  await wait();
  assert.deepEqual(ticks(), before);
  assert.deepEqual(model.saved.at(-1), {});
  assert.equal(elements[".pg-filter-remove"].hidden, true);
  dispose();
});

test("Escape clears only the focused widget and cancels pending gate updates", async () => {
  const first = setup(false);
  const second = setup(false);
  second.model.set("selection", { range: [1, 4] });
  drag(first.elements.canvas, sx(2), 100, sx(4), 100);
  let prevented = false;
  first.root.fire("keydown", {
    key: "Escape",
    preventDefault() { prevented = true; },
    stopPropagation() {},
  });
  await wait();
  assert.equal(prevented, true);
  assert.deepEqual(first.model.saved, [{}]);
  assert.deepEqual(second.model.get("selection"), { range: [1, 4] });
  assert.equal(first.elements[".pg-filter-remove"].hidden, true);
  first.dispose();
  second.dispose();
});

test("a completed gate can be read before its debounced update is sent", () => {
  const { elements, model, dispose } = setup(false);
  drag(elements.canvas, sx(2), 100, sx(4), 100);
  const gate = dispose.getSelection();
  close(gate.range[0], 2);
  close(gate.range[1], 4);
  assert.equal(model.saved.length, 0);
  dispose();
});

test("unchanged log-scaled gate snapshots retain their exact data coordinates", () => {
  const { model, dispose } = setup(false, {
    x: [0.1, 0.2, 0.3], x_extent: [0.1, 1], log_x: true,
  });
  const gate = { range: [0.2, 0.3] };
  model.set("selection", gate);
  assert.deepEqual(dispose.getSelection(), gate);
  dispose();

  const polygon = setup(true, {
    x: [0.1, 0.2, 0.3], y: [0.1, 0.2, 0.3],
    x_extent: [0.1, 1], y_extent: [0.1, 1], log_x: true, log_y: true,
  });
  const vertices = { vertices: [[0.2, 0.2], [0.3, 0.2], [0.3, 0.3]] };
  polygon.model.set("selection", vertices);
  assert.deepEqual(polygon.dispose.getSelection(), vertices);
  polygon.dispose();
});

test("1D bounds stop at both current axes edges and respond immediately when reversing", async () => {
  const { elements, model, dispose } = setup(false);
  const canvas = elements.canvas;
  model.set("selection", { range: [2, 4] });
  canvas.fire("pointerdown", pointer(sx(4), 100));
  canvas.fire("pointermove", pointer(sx(9), 100));
  await wait();
  close(model.saved.at(-1).range[1], 6);
  canvas.fire("pointermove", pointer(sx(9) - 1, 100));
  await wait();
  close(model.saved.at(-1).range[1], 6 - 6 / 400);
  canvas.fire("pointerup", pointer(sx(9) - 1, 100));
  await wait();

  drag(canvas, sx(2), 100, sx(-3), 100);
  await wait();
  close(model.saved.at(-1).range[0], 0);
  dispose();
});

test("1D span translation stops at both edges without changing its width", async () => {
  const { elements, model, dispose } = setup(false);
  const canvas = elements.canvas;
  model.set("selection", { range: [2, 4] });
  canvas.fire("pointerdown", pointer(sx(3), 100));
  canvas.fire("pointermove", pointer(sx(9), 100));
  await wait();
  close(model.saved.at(-1).range[0], 4);
  close(model.saved.at(-1).range[1], 6);
  canvas.fire("pointermove", pointer(sx(9) - 1, 100));
  await wait();
  close(model.saved.at(-1).range[1], 6 - 6 / 400);
  close(model.saved.at(-1).range[1] - model.saved.at(-1).range[0], 2);
  canvas.fire("pointerup", pointer(sx(9) - 1, 100));
  drag(canvas, sx(5), 100, sx(-6), 100);
  await wait();
  close(model.saved.at(-1).range[0], 0);
  close(model.saved.at(-1).range[1], 2);
  dispose();
});

test("zoomed 1D axes constrain dragging without changing off-screen bounds on zoom", async () => {
  const { elements, model, dispose } = setup(false);
  const canvas = elements.canvas;
  model.set("selection", { range: [2.4, 3.6] });
  canvas.fire("wheel", { clientX: sx(3), clientY: 200, deltaY: -120 });
  await wait();
  assert.deepEqual(model.get("selection"), { range: [2.4, 3.6] });
  const factor = Math.exp(-120 * 0.0015);
  const lo = 3 - 3 * factor, hi = 3 + 3 * factor;
  const zoomX = (value) => 76 + (value - lo) / (hi - lo) * 400;
  drag(canvas, zoomX(3), 100, zoomX(hi) + 300, 100);
  await wait();
  close(model.saved.at(-1).range[1], hi);
  close(model.saved.at(-1).range[1] - model.saved.at(-1).range[0], 1.2);

  model.set("selection", { range: [-3, 10] });
  const before = model.saved.length;
  drag(canvas, zoomX(3), 100, zoomX(3.2), 100);
  await wait();
  assert.equal(model.saved.length, before + 1);
  close(model.saved.at(-1).range[0], -2.8);
  close(model.saved.at(-1).range[1], 10.2);
  dispose();
});

test("an off-screen 1D bound near the edge cannot be grabbed", async () => {
  const { elements, model, dispose } = setup(false);
  const canvas = elements.canvas;
  model.set("selection", { range: [-0.06, 4] });
  drag(canvas, sx(0), 100, sx(1), 100);
  await wait();
  close(model.saved.at(-1).range[0], 0.94);
  close(model.saved.at(-1).range[1], 5);
  dispose();
});

test("a visible 1D bound remains editable while the opposite bound is off-screen", async () => {
  const { elements, model, dispose } = setup(false);
  const canvas = elements.canvas;
  model.set("selection", { range: [-1, 3] });
  drag(canvas, sx(3), 100, sx(8), 100);
  await wait();
  close(model.saved.at(-1).range[0], -1);
  close(model.saved.at(-1).range[1], 6);
  dispose();
});

test("new 1D ranges and grabs near a bound do not jump beyond the axes", async () => {
  const { elements, model, dispose } = setup(false);
  const canvas = elements.canvas;
  drag(canvas, sx(3), 100, sx(9), 100);
  await wait();
  close(model.saved.at(-1).range[0], 3);
  close(model.saved.at(-1).range[1], 6);
  model.set("selection", { range: [2, 4] });
  drag(canvas, sx(2) + 5, 100, sx(2) + 6, 100);
  await wait();
  close(model.saved.at(-1).range[0], 2 + 6 / 400);
  close(model.saved.at(-1).range[1], 4);
  dispose();
});

test("2D vertices stop at each visible axis edge and respond immediately when reversing", async () => {
  const { elements, model, dispose } = setup(true);
  const canvas = elements.canvas;
  model.set("selection", { vertices: structuredClone(vertices) });
  canvas.fire("pointerdown", pointer(sx(1), sy(1)));
  canvas.fire("pointermove", pointer(sx(-4), sy(10)));
  await wait();
  close(model.saved.at(-1).vertices[0][0], 0);
  close(model.saved.at(-1).vertices[0][1], 6);
  canvas.fire("pointermove", pointer(sx(-4) + 1, sy(10) + 1));
  await wait();
  close(model.saved.at(-1).vertices[0][0], 6 / 400);
  close(model.saved.at(-1).vertices[0][1], 6 - 6 / 400);
  canvas.fire("pointerup", pointer(sx(-4) + 1, sy(10) + 1));
  model.set("selection", { vertices: structuredClone(vertices) });
  drag(canvas, sx(5), sy(1), sx(10), sy(-4));
  await wait();
  close(model.saved.at(-1).vertices[1][0], 6);
  close(model.saved.at(-1).vertices[1][1], 0);
  dispose();
});

test("2D vertex drag uses the zoomed axes and preserves the grab offset", async () => {
  const { elements, model, dispose } = setup(true);
  const canvas = elements.canvas;
  const square = [[2.5, 2.5], [3.5, 2.5], [3.5, 3.5], [2.5, 3.5]];
  model.set("selection", { vertices: structuredClone(square) });
  canvas.fire("wheel", { clientX: sx(3), clientY: sy(3), deltaY: -1000 });
  await wait();
  assert.deepEqual(model.get("selection"), { vertices: square });
  const factor = Math.exp(-1.5);
  const lo = 3 - 3 * factor, hi = 3 + 3 * factor;
  const zoomX = (value) => 76 + (value - lo) / (hi - lo) * 400;
  const zoomY = (value) => 424 - (value - lo) / (hi - lo) * 400;
  drag(canvas, zoomX(2.5) + 5, zoomY(2.5), zoomX(2.5) + 15, zoomY(2.5));
  await wait();
  close(model.saved.at(-1).vertices[0][0], 2.5 + 10 * (hi - lo) / 400);
  close(model.saved.at(-1).vertices[0][1], 2.5);
  model.set("selection", { vertices: structuredClone(square) });
  drag(canvas, zoomX(2.5), zoomY(2.5), zoomX(hi) + 100, zoomY(hi) - 100);
  await wait();
  close(model.saved.at(-1).vertices[0][0], hi);
  close(model.saved.at(-1).vertices[0][1], hi);
  dispose();
});

test("2D polygon translation preserves its shape and stops its vertex-average at the axes", async () => {
  const { elements, model, dispose } = setup(true);
  const canvas = elements.canvas;
  model.set("selection", { vertices: structuredClone(vertices) });
  canvas.fire("pointerdown", pointer(sx(3), sy(3)));
  canvas.fire("pointermove", pointer(sx(12), sy(12)));
  await wait();
  const moved = model.saved.at(-1).vertices;
  for (let i = 0; i < vertices.length; i++) {
    close(moved[i][0] - vertices[i][0], 3);
    close(moved[i][1] - vertices[i][1], 3);
  }
  canvas.fire("pointermove", pointer(sx(12) - 1, sy(12) + 1));
  await wait();
  close(model.saved.at(-1).vertices[0][0], moved[0][0] - 6 / 400);
  close(model.saved.at(-1).vertices[0][1], moved[0][1] - 6 / 400);
  canvas.fire("pointerup", pointer(sx(12) - 1, sy(12) + 1));
  dispose();
});

test("a polygon with its center outside the view moves back without snapping", async () => {
  const { elements, model, dispose } = setup(true);
  const canvas = elements.canvas;
  const partlyVisible = [[-3, 1], [2, 1], [2, 5], [-3, 5]];
  model.set("selection", { vertices: structuredClone(partlyVisible) });
  canvas.fire("pointerdown", pointer(sx(1), sy(3)));
  canvas.fire("pointermove", pointer(sx(0), sy(3)));
  await wait();
  assert.deepEqual(model.saved.at(-1).vertices, partlyVisible);
  canvas.fire("pointermove", pointer(sx(0.1), sy(3)));
  await wait();
  close(model.saved.at(-1).vertices[0][0], -2.9);
  close(model.saved.at(-1).vertices[1][0], 2.1);
  canvas.fire("pointerup", pointer(sx(0.1), sy(3)));
  dispose();
});
