export function densityColors(x, y, smoothing = 1) {
  if (!x.length) return [];
  const size = 64;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < x.length; i++) {
    minX = Math.min(minX, x[i]); maxX = Math.max(maxX, x[i]);
    minY = Math.min(minY, y[i]); maxY = Math.max(maxY, y[i]);
  }
  const spanX = maxX - minX || 1, spanY = maxY - minY || 1;
  const stepX = spanX / (size - 4), stepY = spanY / (size - 4);
  const originX = minX - 2 * stepX, originY = minY - 2 * stepY;
  const counts = new Float64Array(size * size);
  const indexes = x.map((value, i) => {
    const col = Math.max(0, Math.min(size - 1, Math.floor((value - originX) / stepX)));
    const row = Math.max(0, Math.min(size - 1, Math.floor((y[i] - originY) / stepY)));
    const index = row * size + col;
    counts[index]++;
    return index;
  });
  const sigma = Math.max(Number.MIN_VALUE, Math.min(Number.MAX_VALUE, 1.5 * smoothing));
  const radius = Math.min(size - 1, Math.ceil(3 * sigma));
  const weights = Array.from({ length: 2 * radius + 1 }, (_, i) =>
    Math.exp(-0.5 * ((i - radius) / sigma) ** 2));
  const total = weights.reduce((sum, value) => sum + value, 0);
  for (let i = 0; i < weights.length; i++) weights[i] /= total;
  const horizontal = new Float64Array(counts.length);
  const density = new Float64Array(counts.length);
  for (let row = 0; row < size; row++) {
    for (let col = 0; col < size; col++) {
      for (let k = -radius; k <= radius; k++) {
        if (col + k >= 0 && col + k < size) {
          horizontal[row * size + col] += counts[row * size + col + k] * weights[k + radius];
        }
      }
    }
  }
  for (let row = 0; row < size; row++) {
    for (let col = 0; col < size; col++) {
      for (let k = -radius; k <= radius; k++) {
        if (row + k >= 0 && row + k < size) {
          density[row * size + col] += horizontal[(row + k) * size + col] * weights[k + radius];
        }
      }
    }
  }

  const occupied = [...new Set(indexes)];
  occupied.sort((a, b) => density[b] - density[a]);
  const thresholds = [];
  let cumulative = 0, group = 0, target = 0.1;
  while (group < occupied.length) {
    const level = density[occupied[group]];
    do { cumulative += counts[occupied[group++]]; }
    while (group < occupied.length && density[occupied[group]] === level);
    while (target < 1 && cumulative >= x.length * target) {
      thresholds.push(level);
      target = Math.round((target + 0.1) * 10) / 10;
    }
  }
  const colors = indexes.map((index) =>
    thresholds.filter((level) => density[index] >= level).length / Math.max(1, thresholds.length));

  return colors;
}

function render({ model, el }) {
  const plot = model.get("plot");
  const is2d = plot.y_label !== null;
  el.classList.add("pg-filter");
  el.innerHTML = `
    <div class="pg-filter-header">
      <div class="pg-filter-actions"><button class="pg-filter-refresh" type="button">Refresh</button><button class="pg-filter-reset-view" type="button">Reset view</button><button class="pg-filter-remove" type="button" hidden>Remove selection</button></div>
    </div>
    <div class="pg-filter-plot"><canvas aria-label="Interactive track filter plot" tabindex="0"></canvas></div>
    <div class="pg-filter-footer"><span class="pg-filter-hint"></span><span class="pg-filter-count"></span></div>
    <div class="pg-filter-notice" role="status"></div>
    <div class="pg-filter-error" role="alert"></div>`;

  const hint = el.querySelector(".pg-filter-hint");
  const count = el.querySelector(".pg-filter-count");
  const error = el.querySelector(".pg-filter-error");
  const notice = el.querySelector(".pg-filter-notice");
  const refresh = el.querySelector(".pg-filter-refresh");
  const resetViewButton = el.querySelector(".pg-filter-reset-view");
  const removeSelectionButton = el.querySelector(".pg-filter-remove");
  const container = el.querySelector(".pg-filter-plot");
  const canvas = el.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  if (notice) notice.textContent = plot.notice || "";
  
  hint.textContent = is2d
    ? "Click to add or remove vertices; drag vertices or the gate. Scroll to zoom; Shift-drag or middle-drag to pan."
    : "Drag to select or move a range; click outside to adjust the nearest bound. Scroll to zoom; Shift-drag or middle-drag to pan.";
  container.style.width = `${plot.size[0]}in`;
  container.style.aspectRatio = `${plot.size[0]} / ${plot.size[1]}`;

  const logX = plot.log_x === true;
  const logY = is2d && plot.log_y === true;
  const minLog = Math.log10(Number.MIN_VALUE);
  const maxLog = Math.log10(Number.MAX_VALUE);
  const pow10 = (value) => value <= minLog ? Number.MIN_VALUE : value >= maxLog ? Number.MAX_VALUE : 10 ** value;
  const xScale = (value) => logX ? Math.log10(value) : value;
  const yScale = (value) => logY ? Math.log10(value) : value;
  const xValue = (value) => logX ? pow10(value) : value;
  const yValue = (value) => logY ? pow10(value) : value;
  function toChart(gate) {
    if (gate.range) return { range: gate.range.map(xScale) };
    if (gate.vertices) return { vertices: gate.vertices.map(([x, y]) => [xScale(x), yScale(y)]) };
    return {};
  }
  function toData(gate) {
    if (gate.range) return { range: gate.range.map(xValue) };
    if (gate.vertices) return { vertices: gate.vertices.map(([x, y]) => [xValue(x), yValue(y)]) };
    return {};
  }

  let selection = toChart(model.get("selection") || {});
  let vertices = selection.vertices ? selection.vertices.map((p) => [...p]) : [];
  let polygonDone = !!selection.vertices;
  let drag = null;
  let timer = null;
  let width = 0;
  let height = 0;
  let frame = null;
  let hoveredVertex = -1;
  const margin = { left: 76, right: 24, top: 24, bottom: 76 };
  const accent = "#262626";
  const palette = plot.palette;
  const domainX = plot.x_extent.map(xScale);
  const domainY = plot.y_extent.map(yScale);
  const x = plot.x.map(xScale);
  const y = plot.y.map(yScale);

  function px(value) {
    return margin.left + (value - domainX[0]) / (domainX[1] - domainX[0]) * (width - margin.left - margin.right);
  }
  function py(value) {
    return height - margin.bottom - (value - domainY[0]) / (domainY[1] - domainY[0]) * (height - margin.top - margin.bottom);
  }
  function dataX(value) {
    const fraction = (value - margin.left) / (width - margin.left - margin.right);
    return domainX[0] + fraction * (domainX[1] - domainX[0]);
  }
  function dataY(value) {
    const fraction = (height - margin.bottom - value) / (height - margin.top - margin.bottom);
    return domainY[0] + fraction * (domainY[1] - domainY[0]);
  }
  function location(event) {
    const bounds = canvas.getBoundingClientRect();
    return [event.clientX - bounds.left, event.clientY - bounds.top];
  }
  function inPlot([sx, sy]) {
    return sx >= margin.left && sx <= width - margin.right && sy >= margin.top && sy <= height - margin.bottom;
  }
  function inDomain(value, domain) {
    return value >= domain[0] && value <= domain[1];
  }
  function clamp(value, lo, hi) {
    return Math.max(lo, Math.min(hi, value));
  }
  function setDomain(domain, lo, hi, logarithmic) {
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo >= hi) return;
    if (logarithmic) {
      if (hi - lo >= maxLog - minLog) {
        lo = minLog;
        hi = maxLog;
      } else {
        if (lo < minLog) { hi += minLog - lo; lo = minLog; }
        if (hi > maxLog) { lo -= hi - maxLog; hi = maxLog; }
      }
    }
    domain[0] = lo;
    domain[1] = hi;
  }
  function nearVertex([sx, sy], vertex) {
    return inDomain(vertex[0], domainX) && inDomain(vertex[1], domainY) &&
      Math.hypot(sx - px(vertex[0]), sy - py(vertex[1])) <= 10;
  }
  function rangeDelta(bounds, delta) {
    let lo = -Infinity, hi = Infinity;
    for (const bound of bounds) {
      if (bound < domainX[0]) {
        hi = Math.min(hi, domainX[1] - bound);
      } else if (bound > domainX[1]) {
        lo = Math.max(lo, domainX[0] - bound);
      } else {
        lo = Math.max(lo, domainX[0] - bound);
        hi = Math.min(hi, domainX[1] - bound);
      }
    }
    return clamp(delta, lo, hi);
  }
  function centroidDelta(center, delta, domain) {
    return clamp(delta, Math.min(0, domain[0] - center), Math.max(0, domain[1] - center));
  }
  function insidePolygon(xv, yv, points) {
    let inside = false;
    for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
      const [x1, y1] = points[j], [x2, y2] = points[i];
      const dx = x2 - x1, dy = y2 - y1;
      if ((xv - x1) * dy - (yv - y1) * dx === 0 &&
          xv >= Math.min(x1, x2) && xv <= Math.max(x1, x2) &&
          yv >= Math.min(y1, y2) && yv <= Math.max(y1, y2)) return true;
      if ((y1 > yv) !== (y2 > yv) && xv < dx * (yv - y1) / dy + x1) inside = !inside;
    }
    return inside;
  }
  function closestEdge(point) {
    let bestIndex = 0;
    let bestDistance = Infinity;
    for (let i = 0; i < vertices.length; i++) {
      const start = vertices[i], end = vertices[(i + 1) % vertices.length];
      const ax = px(start[0]), ay = py(start[1]);
      const dx = px(end[0]) - ax, dy = py(end[1]) - ay;
      const length = dx * dx + dy * dy;
      const t = length ? Math.max(0, Math.min(1, ((point[0] - ax) * dx + (point[1] - ay) * dy) / length)) : 0;
      const distance = Math.hypot(point[0] - ax - t * dx, point[1] - ay - t * dy);
      if (distance < bestDistance) {
        bestDistance = distance;
        bestIndex = i;
      }
    }
    return { index: bestIndex, distance: bestDistance };
  }
  function selected(i) {
    if (selection.range) return x[i] >= selection.range[0] && x[i] <= selection.range[1];
    if (selection.vertices) return insidePolygon(x[i], y[i], selection.vertices);
    return true;
  }
  function colorAt(t) {
    const value = Math.max(0, Math.min(1, t));
    const colors = palette;
    const position = value * (colors.length - 1);
    const index = Math.floor(position), fraction = position - index;
    const a = colors[index], b = colors[Math.min(index + 1, colors.length - 1)];
    return `rgb(${a.map((component, i) => Math.round((component * (1 - fraction) + b[i] * fraction) * 255)).join(",")})`;
  }

  const initialX = [...domainX], initialY = [...domainY];
  const colors = is2d ? densityColors(x, y, plot.bw_factor ?? 1).map(colorAt) : [];

  const histogram = [];
  if (!is2d) {
    const binCount = plot.hist_bins ?? Math.min(80, Math.max(10, Math.ceil(Math.sqrt(x.length))));
    const binWidth = (initialX[1] - initialX[0]) / binCount;
    for (let i = 0; i < binCount; i++) {
      histogram.push({ left: initialX[0] + i * binWidth, right: initialX[0] + (i + 1) * binWidth, count: 0 });
    }
    for (const value of x) {
      const index = Math.min(binCount - 1, Math.max(0, Math.floor((value - initialX[0]) / binWidth)));
      histogram[index].count++;
    }
    domainY[0] = 0;
    domainY[1] = Math.max(1, ...histogram.map((bin) => bin.count)) * 1.05;
  }

  function number(value) {
    return Number(value.toPrecision(4)).toString();
  }
  function coordinate(value) {
    return Number(value.toPrecision(6)).toString();
  }
  function ticks(domain, logarithmic) {
    if (logarithmic) {
      const step = Math.max(1, Math.ceil((domain[1] - domain[0]) / 6));
      const values = [];
      for (let value = Math.ceil(domain[0] / step) * step; value <= domain[1]; value += step) {
        values.push(value);
      }
      if (values.length >= 2) return values;
    }
    return Array.from({ length: 5 }, (_, i) => domain[0] + i * (domain[1] - domain[0]) / 4);
  }
  function drawMarker(x, y, size, marker) {
    ctx.beginPath();
    if (marker === "o" || marker === ".") {
      ctx.arc(x, y, marker === "." ? size * 0.5 : size, 0, Math.PI * 2);
    } else if (marker === "x" || marker === "+") {
      if (marker === "x") {
        ctx.moveTo(x - size, y - size); ctx.lineTo(x + size, y + size);
        ctx.moveTo(x - size, y + size); ctx.lineTo(x + size, y - size);
      } else {
        ctx.moveTo(x - size, y); ctx.lineTo(x + size, y);
        ctx.moveTo(x, y - size); ctx.lineTo(x, y + size);
      }
      ctx.strokeStyle = ctx.fillStyle;
      ctx.lineWidth = Math.max(1, size * 0.35);
      ctx.stroke();
      return;
    } else {
      const shapes = {
        s: [[-1, -1], [1, -1], [1, 1], [-1, 1]],
        "^": [[0, -1], [1, 1], [-1, 1]],
        v: [[0, 1], [1, -1], [-1, -1]],
        "<": [[-1, 0], [1, -1], [1, 1]],
        ">": [[1, 0], [-1, -1], [-1, 1]],
        D: [[0, -1], [1, 0], [0, 1], [-1, 0]],
        d: [[0, -1], [0.6, 0], [0, 1], [-0.6, 0]],
      };
      const points = marker === "*"
        ? Array.from({ length: 10 }, (_, i) => {
          const angle = -Math.PI / 2 + i * Math.PI / 5;
          const radius = i % 2 ? 0.4 : 1;
          return [Math.cos(angle) * radius, Math.sin(angle) * radius];
        })
        : shapes[marker];
      points.forEach(([dx, dy], i) => {
        if (i === 0) ctx.moveTo(x + dx * size, y + dy * size);
        else ctx.lineTo(x + dx * size, y + dy * size);
      });
      ctx.closePath();
    }
    ctx.fill();
  }
  function draw() {
    frame = null;

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = plot.background ?? "#f0f0f0";
    ctx.fillRect(margin.left, margin.top, width - margin.left - margin.right, height - margin.top - margin.bottom);
    ctx.lineWidth = 1;
    ctx.font = "13px system-ui, sans-serif";

    // ctx.fillStyle = "#718096";
    ctx.fillStyle = "#262626";  // Color of the ax tick labels

    ctx.strokeStyle = plot.grid_color ?? "#f9f9f9";
    const gridWidth = plot.grid_width ?? 1;
    ctx.lineWidth = gridWidth || 1;
    for (const tick of ticks(domainY, logY)) {
      const sy = py(tick);
      if (plot.grid !== false && gridWidth > 0) {
        ctx.beginPath(); ctx.moveTo(margin.left, sy); ctx.lineTo(width - margin.right, sy); ctx.stroke();
      }
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(number(yValue(tick)), margin.left - 9, sy);
    }
    for (const tick of ticks(domainX, logX)) {
      const sx = px(tick);
      if (plot.grid !== false && gridWidth > 0) {
        ctx.beginPath(); ctx.moveTo(sx, margin.top); ctx.lineTo(sx, height - margin.bottom); ctx.stroke();
      }
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(number(xValue(tick)), sx, height - margin.bottom + 10);
    }

    // ctx.fillStyle = "#445269"; 
    ctx.fillStyle = "#262626";
    ctx.font = "15px system-ui, sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillText(plot.x_label, (margin.left + width - margin.right) / 2, height - 4);
    ctx.save(); ctx.translate(14, (margin.top + height - margin.bottom) / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText(is2d ? plot.y_label : "Count", 0, 0); ctx.restore();
    ctx.save();
    ctx.beginPath(); ctx.rect(margin.left, margin.top, width - margin.left - margin.right, height - margin.top - margin.bottom); ctx.clip();
    let shown = 0;
    for (let i = 0; i < x.length; i++) {
      const active = selected(i);
      if (active) shown++;
      if (is2d) {
        const alpha = plot.scatter_alpha ?? 0.8;
        ctx.globalAlpha = active ? alpha : alpha * 0.225;
        ctx.fillStyle = active ? colors[i] : "#a2a2a2";
        drawMarker(px(x[i]), py(y[i]), plot.point_size, plot.scatter_marker ?? "o");
      }
    }
    if (!is2d) {
      const drawBars = (active) => {
        for (const bin of histogram) {
          if (!bin.count) continue;
          const left = px(bin.left), right = px(bin.right);
          if (right < margin.left || left > width - margin.right) continue;
          ctx.fillStyle = active ? colorAt(bin.count / domainY[1]) : "#a2a2a2";
          ctx.globalAlpha = active ? 0.8 : 0.25;
          ctx.fillRect(left, py(bin.count), Math.max(0, right - left - 0.5), py(0) - py(bin.count));
        }
      };
      if (selection.range) {
        drawBars(false);
        ctx.save();
        const left = px(selection.range[0]), right = px(selection.range[1]);
        ctx.beginPath(); ctx.rect(left, margin.top, right - left, height - margin.top - margin.bottom); ctx.clip();
        drawBars(true);
        ctx.restore();
      } else {
        drawBars(true);
      }
    }
    
    ctx.globalAlpha = 1;
    ctx.strokeStyle = accent;
    // ctx.fillStyle = "rgba(77, 104, 220, 0.13)"; 
    ctx.fillStyle = "rgba(0, 0, 0, 0)"; 
    ctx.lineWidth = 2;
    
    if (selection.range) {
      const left = px(selection.range[0]), right = px(selection.range[1]);
      ctx.fillRect(left, margin.top, right - left, height - margin.top - margin.bottom);
      ctx.beginPath(); ctx.moveTo(left, margin.top); ctx.lineTo(left, height - margin.bottom);
      ctx.moveTo(right, margin.top); ctx.lineTo(right, height - margin.bottom); ctx.stroke();
    } else if (is2d && vertices.length) {
      ctx.beginPath(); ctx.moveTo(px(vertices[0][0]), py(vertices[0][1]));
      for (const [vx, vy] of vertices.slice(1)) ctx.lineTo(px(vx), py(vy));
      if (polygonDone) { ctx.closePath(); ctx.fill(); }
      ctx.stroke();
      for (const [vx, vy] of vertices) {
        ctx.beginPath(); ctx.arc(px(vx), py(vy), 3.5, 0, Math.PI * 2);
        // ctx.fillStyle = "#262626"; ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#fff"; ctx.fill(); ctx.stroke();
      }
    }
    ctx.restore();

    ctx.globalAlpha = 1;
    ctx.strokeStyle = "#6c6c6c";
    ctx.lineWidth = 2;

    ctx.strokeRect(margin.left, margin.top, width - margin.left - margin.right, height - margin.top - margin.bottom);
    if (selection.range) {
      ctx.font = "bold 12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      const labels = selection.range.map((value) => coordinate(xValue(value)));
      const labelWidths = labels.map((label) => ctx.measureText(label).width + 8);
      const positions = selection.range.map((value, i) => Math.max(
        labelWidths[i] / 2,
        Math.min(width - labelWidths[i] / 2, px(value)),
      ));
      const separation = (labelWidths[0] + labelWidths[1]) / 2 + 4;
      const overlap = separation - (positions[1] - positions[0]);
      if (overlap > 0) {
        positions[0] -= overlap / 2;
        positions[1] += overlap / 2;
        if (positions[0] < labelWidths[0] / 2) {
          positions[1] += labelWidths[0] / 2 - positions[0];
          positions[0] = labelWidths[0] / 2;
        }
        if (positions[1] > width - labelWidths[1] / 2) {
          positions[0] -= positions[1] - (width - labelWidths[1] / 2);
          positions[1] = width - labelWidths[1] / 2;
        }
      }

      labels.forEach((label, i) => {
        const bottom = margin.top - 2;

        ctx.fillStyle = "rgba(255,255,255,0)";

        ctx.fillRect(positions[i] - labelWidths[i] / 2, bottom - 14, labelWidths[i], 16);
        ctx.fillStyle = accent;
        ctx.fillText(label, positions[i], bottom);
      });
    }
    const activeVertex = drag?.type === "vertex" ? drag.index : hoveredVertex;
    if (is2d && activeVertex >= 0 && activeVertex < vertices.length &&
        inDomain(vertices[activeVertex][0], domainX) && inDomain(vertices[activeVertex][1], domainY)) {
      const vertex = vertices[activeVertex];
      const label = `(${coordinate(xValue(vertex[0]))}, ${coordinate(yValue(vertex[1]))})`;
      ctx.font = "12px system-ui, sans-serif";
      const labelWidth = ctx.measureText(label).width + 12;
      const left = Math.max(0, Math.min(width - labelWidth, px(vertex[0]) + 10));
      const top = Math.max(0, Math.min(height - 22, py(vertex[1]) - 30));
      ctx.fillStyle = "#fff";
      ctx.fillRect(left, top, labelWidth, 22);
      ctx.strokeStyle = accent;
      ctx.strokeRect(left, top, labelWidth, 22);
      ctx.fillStyle = accent;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(label, left + 6, top + 11);
    }
    const applied = model.get("selected_count");
    const fullCount = applied < 0 ? "Not applied" : `Last applied: ${applied.toLocaleString()} tracks`;
    count.textContent = `${shown.toLocaleString()} / ${x.length.toLocaleString()} shown · ${fullCount}`;
  }
  function redraw() {
    removeSelectionButton.hidden = !selection.range && vertices.length === 0;
    if (frame === null) frame = requestAnimationFrame(draw);
  }
  function sync() {
    clearTimeout(timer);
    timer = setTimeout(() => {
      model.set("selection", toData(selection));
      model.save_changes();
    }, plot.debounce_ms);
  }
  function closePolygon() {
    if (vertices.length < 3) return;
    polygonDone = true;
    selection = { vertices: vertices.map((p) => [...p]) };
    sync();
    redraw();
  }
  function resetView() {
    [domainX[0], domainX[1]] = initialX;
    if (is2d) [domainY[0], domainY[1]] = initialY;
    hoveredVertex = -1;
    redraw();
  }
  function removeSelection() {
    selection = {};
    vertices = [];
    polygonDone = false;
    hoveredVertex = -1;
    drag = null;
    sync();
    redraw();
  }
  function refreshPlot() {
    removeSelection();
    resetView();
  }
  function onKeyDown(event) {
    if (event.key === "Escape" && (selection.range || vertices.length)) {
      event.preventDefault();
      event.stopPropagation();
      removeSelection();
    }
  }

  canvas.addEventListener("pointerdown", (event) => {
    const point = location(event);
    if (!inPlot(point)) return;
    canvas.focus({ preventScroll: true });
    if (event.button === 1 || (event.button === 0 && event.shiftKey)) {
      event.preventDefault();
      drag = { type: "pan", start: point, x: [...domainX], y: [...domainY] };
      canvas.setPointerCapture(event.pointerId);
      return;
    }
    if (event.button !== 0 || !x.length) return;
    if (!is2d) {
      const value = dataX(point[0]);
      const bounds = selection.range;
      if (!bounds) {
        drag = { type: "range", fixed: value, value, last: point, changed: false };
        selection = { range: [value, value] };
      } else {
        const leftDistance = inDomain(bounds[0], domainX) ? Math.abs(point[0] - px(bounds[0])) : Infinity;
        const rightDistance = inDomain(bounds[1], domainX) ? Math.abs(point[0] - px(bounds[1])) : Infinity;
        if (Math.min(leftDistance, rightDistance) <= 8) {
          const index = leftDistance <= rightDistance ? 0 : 1;
          drag = { type: "range", fixed: bounds[1 - index], value: bounds[index], last: point, changed: false };
        } else if (value >= bounds[0] && value <= bounds[1]) {
          drag = { type: "move-range", last: point, changed: false };
        } else {
          if (!Number.isFinite(leftDistance) && !Number.isFinite(rightDistance)) return;
          const fixed = leftDistance <= rightDistance ? bounds[1] : bounds[0];
          drag = { type: "range", fixed, value, last: point, changed: true };
          selection = { range: [Math.min(fixed, value), Math.max(fixed, value)] };
        }
      }
      canvas.setPointerCapture(event.pointerId);
      redraw();
    } else if (polygonDone) {
      const index = vertices.findIndex((v) => nearVertex(point, v));
      if (index >= 0) {
        hoveredVertex = index;
        drag = { type: "vertex", index, start: point, last: point, changed: false };
      } else {
        const edge = closestEdge(point);
        const value = [dataX(point[0]), dataY(point[1])];
        if (edge.distance <= 8 || !insidePolygon(value[0], value[1], vertices)) {
          vertices.splice(edge.index + 1, 0, value);
          hoveredVertex = edge.index + 1;
          drag = { type: "insert", index: hoveredVertex, start: point, last: point, changed: true };
          selection = { vertices: vertices.map((v) => [...v]) };
        } else {
          drag = { type: "move-polygon", last: point, changed: false };
        }
      }
      canvas.setPointerCapture(event.pointerId);
      redraw();
    } else if (vertices.length >= 3 && nearVertex(point, vertices[0])) {
      closePolygon();
    } else {
      vertices.push([dataX(point[0]), dataY(point[1])]);
      hoveredVertex = vertices.length - 1;
      redraw();
    }
  });
  canvas.addEventListener("pointermove", (event) => {
    const point = location(event);
    if (!drag) {
      const index = is2d ? vertices.findIndex((vertex) => nearVertex(point, vertex)) : -1;
      if (index !== hoveredVertex) {
        hoveredVertex = index;
        redraw();
      }
      return;
    }
    if (drag.type === "pan") {
      const dx = (point[0] - drag.start[0]) / (width - margin.left - margin.right) * (drag.x[1] - drag.x[0]);
      setDomain(domainX, drag.x[0] - dx, drag.x[1] - dx, logX);
      if (is2d) {
        const dy = (point[1] - drag.start[1]) / (height - margin.top - margin.bottom) * (drag.y[1] - drag.y[0]);
        setDomain(domainY, drag.y[0] + dy, drag.y[1] + dy, logY);
      }
      redraw();
      return;
    }
    const dx = dataX(point[0]) - dataX(drag.last[0]);
    const dy = dataY(point[1]) - dataY(drag.last[1]);
    if (drag.type === "range") {
      drag.value = clamp(drag.value + dx, domainX[0], domainX[1]);
      selection = { range: [Math.min(drag.fixed, drag.value), Math.max(drag.fixed, drag.value)] };
    } else if (drag.type === "move-range") {
      const delta = rangeDelta(selection.range, dx);
      selection = { range: selection.range.map((bound) => bound + delta) };
    } else if (drag.type === "move-polygon") {
      const center = vertices.reduce(
        ([cx, cy], [vx, vy]) => [cx + vx / vertices.length, cy + vy / vertices.length],
        [0, 0],
      );
      const xDelta = centroidDelta(center[0], dx, domainX);
      const yDelta = centroidDelta(center[1], dy, domainY);
      vertices = vertices.map(([vx, vy]) => [vx + xDelta, vy + yDelta]);
      selection = { vertices: vertices.map((v) => [...v]) };
    } else {
      if (drag.type === "vertex" && !drag.changed && Math.hypot(point[0] - drag.start[0], point[1] - drag.start[1]) < 4) return;
      const vertex = vertices[drag.index];
      vertices[drag.index] = [
        clamp(vertex[0] + dx, domainX[0], domainX[1]),
        clamp(vertex[1] + dy, domainY[0], domainY[1]),
      ];
      selection = { vertices: vertices.map((p) => [...p]) };
    }
    drag.last = point;
    drag.changed = true;
    sync();
    redraw();
  });
  function endDrag(event) {
    if (!drag) return;
    if (drag.type === "pan") {
      drag = null;
      return;
    }
    if (drag.type === "vertex" && !drag.changed && event.type !== "pointercancel" && vertices.length > 3) {
      vertices.splice(drag.index, 1);
      hoveredVertex = -1;
      selection = { vertices: vertices.map((v) => [...v]) };
      drag.changed = true;
    }
    const changed = drag.changed;
    drag = null;
    if (selection.range && selection.range[0] === selection.range[1]) {
      selection = {};
      if (changed) sync();
    } else if (changed) {
      sync();
    }
    redraw();
  }
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("wheel", (event) => {
    const point = location(event);
    if (!inPlot(point) || drag) return;
    event.preventDefault();
    const factor = Math.exp(Math.max(-2, Math.min(2, event.deltaY * 0.0015)));
    const zoom = (domain, anchor, initial, logarithmic) => {
      const span = (domain[1] - domain[0]) * factor;
      const initialSpan = initial[1] - initial[0];
      if (!Number.isFinite(span) || span < initialSpan * 1e-8 || span > initialSpan * 1e8) return;
      const lo = anchor + (domain[0] - anchor) * factor;
      const hi = anchor + (domain[1] - anchor) * factor;
      if (Number.isFinite(lo) && Number.isFinite(hi) && lo < hi) {
        setDomain(domain, lo, hi, logarithmic);
      }
    };
    zoom(domainX, dataX(point[0]), initialX, logX);
    if (is2d) zoom(domainY, dataY(point[1]), initialY, logY);
    redraw();
  }, { passive: false });
  canvas.addEventListener("pointerleave", () => {
    if (!drag && hoveredVertex !== -1) {
      hoveredVertex = -1;
      redraw();
    }
  });
  refresh.addEventListener("click", refreshPlot);
  resetViewButton.addEventListener("click", resetView);
  removeSelectionButton.addEventListener("click", removeSelection);
  el.addEventListener("keydown", onKeyDown);

  const updateSelection = () => {
    selection = toChart(model.get("selection") || {});
    vertices = selection.vertices ? selection.vertices.map((p) => [...p]) : [];
    polygonDone = !!selection.vertices;
    if (hoveredVertex >= vertices.length) hoveredVertex = -1;
    redraw();
  };
  const updateError = () => { error.textContent = model.get("error"); };
  model.on("change:selection", updateSelection);
  model.on("change:selected_count", redraw);
  model.on("change:error", updateError);

  const observer = new ResizeObserver(() => {
    width = container.clientWidth;
    height = container.clientHeight;
    if (width <= 0 || height <= 0) return;
    margin.left = Math.min(76, width * 0.3);
    margin.right = Math.min(24, width * 0.1);
    margin.top = Math.min(24, height * 0.1);
    margin.bottom = Math.min(76, height * 0.3);
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    redraw();
  });
  observer.observe(container);
  updateError();

  const dispose = () => {
    clearTimeout(timer);
    if (frame !== null) cancelAnimationFrame(frame);
    observer.disconnect();
    el.removeEventListener("keydown", onKeyDown);
    model.off("change:selection", updateSelection);
    model.off("change:selected_count", redraw);
    model.off("change:error", updateError);
  };
  dispose.getSelection = () => {
    const saved = model.get("selection") || {};
    return JSON.stringify(selection) === JSON.stringify(toChart(saved))
      ? structuredClone(saved)
      : toData(selection);
  };
  dispose.cancelPendingSelection = () => {
    clearTimeout(timer);
    timer = null;
  };
  return dispose;
}

export default { render };
