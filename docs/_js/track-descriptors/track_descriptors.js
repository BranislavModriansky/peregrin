import { makeSvgElement } from "./track_svg.js";

document.addEventListener("DOMContentLoaded", () => {
  const dataframeSelect = document.querySelector("#dataframe-select");
  const metricSelect = document.querySelector("#metric-select");
  const status = document.querySelector("#explorer-status");
  const workspace = document.querySelector("#explorer-workspace");
  const chartSvg = document.querySelector("#tracks-chart");
  const zoomInButton = document.querySelector("#chart-zoom-in");
  const zoomOutButton = document.querySelector("#chart-zoom-out");
  const resetZoomButton = document.querySelector("#chart-zoom-reset");
  const table = document.querySelector("#dataframe-table");
  const legend = document.querySelector("#track-legend");
  const explanation = document.querySelector("#descriptor-explanation");
  const descriptorContent = document.querySelector("#descriptor-content");
  const interactionHint = document.querySelector("#descriptor-interaction-hint");
  const currentSelection = document.querySelector("#descriptor-current-selection");

  const dataframeNames = ["spots", "tracks", "timepoints", "timelags"];
  const identifiers = new Set([
    "track_id", "track_uid", "set", "subset", "frame", "time_point", "x_coordinate", "y_coordinate",
    "frame_lag", "time_lag", "grouping_lvl",
  ]);
  const colors = ["#2768b7", "#d27a34", "#15917e", "#8c68ad"];
  // Descriptor modules export selectionType, description, formatSelection, and drawOverlay.
  const metricLoaders = {
    spots: {
      distance: () => import("./distance.js"),
      instantaneous_direction: () => import("./instantaneous_direction.js"),
    },
    tracks: {
      track_length: () => import("./track_length.js"),
      track_displacement: () => import("./track_displacement.js"),
      greatest_distance: () => import("./greatest_distance.js"),
      x_location: () => import("./x_location.js"),
      y_location: () => import("./y_location.js"),
      track_start_frame: () => import("./track_start_frame.js"),
      track_end_frame: () => import("./track_end_frame.js"),
      track_points: () => import("./track_points.js"),
      directionality: () => import("./directionality.js"),
      straightness: () => import("./straightness.js"),
      speed_min: () => import("./speed_min.js"),
      speed_max: () => import("./speed_max.js"),
      speed_mean: () => import("./speed_mean.js"),
      speed_sd: () => import("./speed_sd.js"),
      speed_median: () => import("./speed_median.js"),
    },
  };
  let datasets;
  let tracks = [];
  let activeMetric = null;
  let metricRequest = 0;
  let chartNeedsReset = false;
  let selectedSpotRowIndex = null;
  let chartView = null;
  let chartDefaultView = null;
  let chartWorldBounds = null;
  let chartMinScale = 0;
  let chartMaxScale = 0;
  let chartPlot = null;
  let chartDrag = null;

  function dropdownOptions(dropdown) {
    return Array.from(dropdown.querySelector('[role="listbox"]').children);
  }

  function updateDropdownSelection(dropdown) {
    const selectedValue = dropdown.dataset.value;
    const options = dropdownOptions(dropdown);
    options.forEach((option) => {
      const selected = option.dataset.value === selectedValue;
      option.setAttribute("aria-selected", String(selected));
      option.tabIndex = selected ? 0 : -1;
      option.classList.toggle("is-selected", selected);
      if (selected) {
        dropdown.querySelector("[data-dropdown-value]").textContent = option.textContent;
      }
    });
  }

  function populateDropdown(dropdown, items, selectedValue) {
    const menu = dropdown.querySelector('[role="listbox"]');
    const fragment = document.createDocumentFragment();
    items.forEach((item) => {
      const option = document.createElement("li");
      option.setAttribute("role", "option");
      option.dataset.value = item.value;
      option.textContent = item.label;
      fragment.appendChild(option);
    });
    menu.replaceChildren(fragment);
    dropdown.dataset.value = items.some((item) => item.value === selectedValue)
      ? selectedValue
      : (items.length ? items[0].value : "");
    updateDropdownSelection(dropdown);
  }

  function setDropdownEnabled(dropdown, enabled) {
    dropdown.dataset.disabled = String(!enabled);
    dropdown.querySelector("summary").tabIndex = enabled ? 0 : -1;
    dropdown.querySelector("summary").setAttribute("aria-disabled", String(!enabled));
    if (!enabled) dropdown.open = false;
  }

  function chooseDropdownOption(dropdown, option) {
    const changed = dropdown.dataset.value !== option.dataset.value;
    dropdown.dataset.value = option.dataset.value;
    updateDropdownSelection(dropdown);
    dropdown.open = false;
    if (changed) dropdown.dispatchEvent(new Event("change", { bubbles: true }));
    dropdown.querySelector("summary").focus();
  }

  function focusDropdownOption(dropdown, index) {
    const options = dropdownOptions(dropdown);
    if (!options.length) return;
    const nextIndex = Math.max(0, Math.min(index, options.length - 1));
    dropdown.open = true;
    options[nextIndex].focus();
  }

  function positionDropdownMenu(dropdown) {
    const menu = dropdown.querySelector('[role="listbox"]');
    menu.style.transform = "";
    const bounds = menu.getBoundingClientRect();
    const offset = Math.max(8 - bounds.left, Math.min(0, window.innerWidth - 8 - bounds.right));
    if (offset) menu.style.transform = `translateX(${offset}px)`;
  }

  function attachDropdownBehavior(dropdown) {
    const summary = dropdown.querySelector("summary");
    const menu = dropdown.querySelector('[role="listbox"]');

    summary.addEventListener("keydown", (event) => {
      if (dropdown.dataset.disabled === "true") return;
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        const options = dropdownOptions(dropdown);
        const selectedIndex = options.findIndex((option) => option.dataset.value === dropdown.dataset.value);
        focusDropdownOption(dropdown, selectedIndex < 0
          ? (event.key === "ArrowDown" ? 0 : options.length - 1)
          : selectedIndex);
      } else if (event.key === "Escape" && dropdown.open) {
        event.preventDefault();
        dropdown.open = false;
      }
    });

    menu.addEventListener("click", (event) => {
      const option = event.target.closest('[role="option"]');
      if (option) chooseDropdownOption(dropdown, option);
    });

    menu.addEventListener("keydown", (event) => {
      const option = event.target.closest('[role="option"]');
      if (!option) return;
      const options = dropdownOptions(dropdown);
      const index = options.indexOf(option);
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        focusDropdownOption(dropdown, index + (event.key === "ArrowDown" ? 1 : -1));
      } else if (event.key === "Home" || event.key === "End") {
        event.preventDefault();
        focusDropdownOption(dropdown, event.key === "Home" ? 0 : options.length - 1);
      } else if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        chooseDropdownOption(dropdown, option);
      } else if (event.key === "Escape") {
        event.preventDefault();
        dropdown.open = false;
        summary.focus();
      }
    });

    dropdown.addEventListener("toggle", () => {
      summary.setAttribute("aria-expanded", String(dropdown.open));
      if (dropdown.open) {
        positionDropdownMenu(dropdown);
        document.querySelectorAll(".descriptor-dropdown[open]").forEach((otherDropdown) => {
          if (otherDropdown !== dropdown) otherDropdown.open = false;
        });
      }
    });
  }

  function parseCsv(text, name) {
    const records = [];
    let record = [];
    let field = "";
    let quoted = false;
    const input = text.replace(/^\uFEFF/, "");

    for (let i = 0; i < input.length; i += 1) {
      const character = input[i];
      if (quoted) {
        if (character === '"' && input[i + 1] === '"') {
          field += '"';
          i += 1;
        } else if (character === '"') {
          quoted = false;
        } else {
          field += character;
        }
      } else if (character === '"' && field === "") {
        quoted = true;
      } else if (character === ",") {
        record.push(field);
        field = "";
      } else if (character === "\n" || character === "\r") {
        if (character === "\r" && input[i + 1] === "\n") i += 1;
        record.push(field);
        if (record.some((value) => value !== "")) records.push(record);
        record = [];
        field = "";
      } else {
        field += character;
      }
    }

    if (quoted) throw new Error(`${name}.csv contains an unfinished quoted field.`);
    if (field !== "" || record.length) {
      record.push(field);
      records.push(record);
    }
    const headers = records.shift();
    if (!headers || !headers.length || records.some((row) => row.length !== headers.length)) {
      throw new Error(`${name}.csv has an invalid table structure.`);
    }
    return { headers, rows: records };
  }

  async function loadDataframe(name) {
    let response;
    try {
      response = await fetch(`./media/data/${name}.csv`);
    } catch (error) {
      throw new Error(`Could not load ${name}.csv: ${error.message}`);
    }
    if (!response.ok) throw new Error(`Could not load ${name}.csv (HTTP ${response.status}).`);
    return parseCsv(await response.text(), name);
  }

  function makeTracks(spots) {
    const columns = ["track_uid", "frame", "x_coordinate", "y_coordinate", "distance"]
      .map((name) => spots.headers.indexOf(name));
    if (columns.some((index) => index === -1)) {
      throw new Error("spots.csv is missing columns needed to draw the tracks.");
    }
    const grouped = new Map();
    spots.rows.forEach((row) => {
      const [id, frame, x, y, distance] = columns.map((index) => row[index]);
      if ([id, frame, x, y].some((value) => value.trim() === "" || !Number.isFinite(Number(value)))) {
        throw new Error("spots.csv contains an invalid track position.");
      }
      if (distance.trim() && distance.trim().toLowerCase() !== "nan"
        && (!Number.isFinite(Number(distance)) || Number(distance) < 0)) {
        throw new Error("spots.csv contains an invalid step distance.");
      }
      if (!grouped.has(id)) grouped.set(id, []);
      grouped.get(id).push({
        frame: Number(frame), x: Number(x), y: Number(y),
        distance: distance.trim() && distance.trim().toLowerCase() !== "nan" ? Number(distance) : null,
      });
    });
    return Array.from(grouped, ([id, points]) => ({
      id,
      points: points.sort((a, b) => a.frame - b.frame),
    })).sort((a, b) => Number(a.id) - Number(b.id))
      .map((track, index) => ({ ...track, color: colors[index % colors.length] }));
  }

  function formatValue(value) {
    if (value === "" || value.toLowerCase() === "nan") return "\u2014";
    const number = Number(value);
    if (!Number.isFinite(number)) return value;
    if (number !== 0 && Math.abs(number) < 0.001) return number.toPrecision(3);
    return new Intl.NumberFormat("en", { maximumFractionDigits: 3 }).format(number);
  }

  function revealSelectedHeader(selectedHeader) {
    if (!selectedHeader || !selectedHeader.isConnected) return;
    const scroller = table.parentElement;
    const headerRect = selectedHeader.getBoundingClientRect();
    const scrollRect = scroller.getBoundingClientRect();
    const pinned = table.tHead.querySelector(".is-pinned");
    const left = scrollRect.left + scroller.clientLeft + (pinned ? pinned.getBoundingClientRect().width : 0);
    const right = scrollRect.left + scroller.clientLeft + scroller.clientWidth;
    if (headerRect.width > right - left || headerRect.left < left) {
      scroller.scrollLeft += headerRect.left - left - 8;
    } else if (headerRect.right > right) {
      scroller.scrollLeft += headerRect.right - right + 8;
    }
  }

  function isSpotMetric() {
    return activeMetric?.selectionType === "spot";
  }

  function spotSelection(rowIndex) {
    if (!isSpotMetric() || rowIndex === null) return null;
    const data = datasets.spots;
    const row = data.rows[rowIndex];
    if (!row) return null;
    const id = row[data.headers.indexOf("track_uid")];
    const frame = row[data.headers.indexOf("frame")];
    const track = tracksForCurrentView().find((item) => item.id === id);
    if (!track || !frame.trim()) return null;
    const pointIndex = track.points.findIndex((point) => point.frame === Number(frame));
    if (pointIndex < 0) return null;
    const value = row[data.headers.indexOf(metricSelect.dataset.value)];
    return {
      track,
      point: track.points[pointIndex],
      previous: pointIndex > 0 ? track.points[pointIndex - 1] : null,
      value: value.trim() && Number.isFinite(Number(value)) ? value : null,
    };
  }

  function defaultSpotRow() {
    if (!isSpotMetric()) return null;
    const rows = datasets.spots.rows;
    const validIndex = rows.findIndex((_, index) => {
      const selection = spotSelection(index);
      return selection && selection.previous && selection.value !== null;
    });
    if (validIndex !== -1) return validIndex;
    const firstIndex = rows.findIndex((_, index) => spotSelection(index));
    return firstIndex === -1 ? null : firstIndex;
  }

  function trackMetricSelection(visibleTracks = tracksForCurrentView()) {
    const metric = metricSelect.dataset.value;
    if (activeMetric?.selectionType !== "track") return null;
    const track = visibleTracks.find((item) => item.id === "3");
    const data = datasets.tracks;
    const row = track && data.rows.find((item) => item[data.headers.indexOf("track_uid")] === track.id);
    if (!row) return null;
    const value = row[data.headers.indexOf(metric)];
    return { track, value: value.trim() && Number.isFinite(Number(value)) ? value : null };
  }

  function updateExplanation() {
    const name = dataframeSelect.dataset.value;
    const metric = metricSelect.dataset.value;
    descriptorContent.dataset.dataframe = name;
    descriptorContent.dataset.metric = metric;
    descriptorContent.innerHTML = activeMetric ? activeMetric.description : "";
    document.querySelector("#descriptor-unavailable").hidden = Boolean(activeMetric);
    updateCurrentSelection();
    explanation.hidden = false;
  }

  function updateCurrentSelection() {
    const selection = spotSelection(selectedSpotRowIndex);
    if (isSpotMetric()) {
      interactionHint.textContent = "Hover or select a track 3 row to explore its step. Focus a row and use the up and down arrow keys to move between positions.";
      if (!selection) {
        currentSelection.textContent = "No matching track 3 position is available.";
        return;
      }
      const prefix = `Track ${selection.track.id}, frame ${selection.point.frame}: `;
      if (!selection.previous || selection.value === null) {
        currentSelection.textContent = `${prefix}${selection.previous ? "no value is available" : "no previous position"}.`;
        return;
      }
      interactionHint.textContent += " The hollow marker is the previous position; the filled marker is the current position.";
      currentSelection.textContent = prefix + activeMetric.formatSelection(selection, formatValue);
      return;
    }
    const trackSelection = trackMetricSelection();
    const isTrackMetric = activeMetric?.selectionType === "track";
    const issue = trackSelection && trackSelection.value !== null && activeMetric.getIssue
      ? activeMetric.getIssue(trackSelection)
      : null;
    interactionHint.textContent = trackSelection && trackSelection.value !== null
      ? (issue || activeMetric.interactionHint || "The orange highlight represents track 3.")
      : "";
    currentSelection.textContent = trackSelection
      ? `Track ${trackSelection.track.id}: ${trackSelection.value === null ? `${metricSelect.dataset.value.replace(/_/g, " ")} is not available.` : activeMetric.formatSelection(trackSelection, formatValue)}`
      : (isTrackMetric ? "No matching track 3 row is available." : "");
  }

  function renderTable(data, metric) {
    const pinnedIndex = data.headers.indexOf("track_uid");
    const trackSelection = trackMetricSelection();
    const columnIndexes = data.headers.map((_, index) => index);
    if (pinnedIndex !== -1) {
      columnIndexes.splice(pinnedIndex, 1);
      columnIndexes.unshift(pinnedIndex);
    }
    const formattedRows = data.rows.map((row) => row.map(formatValue));
    const integerWidths = data.headers.map((_, index) => data.rows.reduce((width, row, rowIndex) => {
      const value = row[index];
      if (!value.trim() || !Number.isFinite(Number(value))) return width;
      return Math.max(width, formattedRows[rowIndex][index].split(/[.eE]/)[0].length);
    }, 0));

    const headerRow = document.createElement("tr");
    columnIndexes.forEach((index) => {
      const header = data.headers[index];
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = header;
      cell.classList.toggle("is-selected", header === metric);
      cell.classList.toggle("is-pinned", index === pinnedIndex);
      headerRow.appendChild(cell);
    });
    table.tHead.replaceChildren(headerRow);

    const fragment = document.createDocumentFragment();
    data.rows.forEach((row, rowIndex) => {
      const tableRow = document.createElement("tr");
      if (isSpotMetric() && spotSelection(rowIndex)) {
        tableRow.dataset.spotRow = String(rowIndex);
        tableRow.tabIndex = rowIndex === selectedSpotRowIndex ? 0 : -1;
        tableRow.classList.toggle("is-current", rowIndex === selectedSpotRowIndex);
      } else if (trackSelection && row[pinnedIndex] === trackSelection.track.id) {
        tableRow.classList.add("is-current");
      }
      columnIndexes.forEach((index) => {
        const value = row[index];
        const formatted = formattedRows[rowIndex][index];
        const cell = document.createElement("td");
        if (value.trim() && Number.isFinite(Number(value))) {
          const integerLength = formatted.split(/[.eE]/)[0].length;
          cell.textContent = " ".repeat(integerWidths[index] - integerLength) + formatted;
          cell.classList.add("is-number");
        } else {
          cell.textContent = formatted;
        }
        if (value && value !== formatted) cell.title = value;
        cell.classList.toggle("is-selected", data.headers[index] === metric);
        cell.classList.toggle("is-pinned", index === pinnedIndex);
        tableRow.appendChild(cell);
      });
      fragment.appendChild(tableRow);
    });
    table.tBodies[0].replaceChildren(fragment);

    const selectedHeader = table.tHead.querySelector(".is-selected");
    revealSelectedHeader(selectedHeader);
    document.fonts.ready.then(() => revealSelectedHeader(selectedHeader));
  }

  function formatCoordinate(value) {
    return new Intl.NumberFormat("en", { maximumFractionDigits: 1 }).format(value);
  }

  function gridStep(range) {
    const rawStep = range / 6;
    const magnitude = 10 ** Math.floor(Math.log10(rawStep));
    const fraction = rawStep / magnitude;
    const niceFraction = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
    return niceFraction * magnitude;
  }

  function constrainChartView(view) {
    const scale = Math.max(chartMinScale, Math.min(view.scale, chartMaxScale));
    const halfWidth = chartPlot.width / (2 * scale);
    const halfHeight = chartPlot.height / (2 * scale);
    const clampCenter = (center, minimum, maximum, halfRange) => (
      halfRange * 2 >= maximum - minimum
        ? (minimum + maximum) / 2
        : Math.max(minimum + halfRange, Math.min(center, maximum - halfRange))
    );
    return {
      centerX: clampCenter(view.centerX, chartWorldBounds.minX, chartWorldBounds.maxX, halfWidth),
      centerY: clampCenter(view.centerY, chartWorldBounds.minY, chartWorldBounds.maxY, halfHeight),
      scale,
    };
  }

  function drawMetricOverlay(layer, visibleTracks, xAt, yAt) {
    if (!activeMetric) return;
    const selection = isSpotMetric()
      ? spotSelection(selectedSpotRowIndex)
      : trackMetricSelection(visibleTracks);
    if (!selection || selection.value === null || (isSpotMetric() && !selection.previous)
      || (activeMetric.getIssue && activeMetric.getIssue(selection))) return;
    layer.appendChild(activeMetric.drawOverlay(selection, xAt, yAt, chartPlot));
  }

  function renderChart(visibleTracks, resetView = false) {
    const rect = chartSvg.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const width = rect.width;
    const height = rect.height;
    chartPlot = {
      left: 72,
      top: 56,
      right: width - 24,
      bottom: height - 72,
    };
    chartPlot.width = Math.max(1, chartPlot.right - chartPlot.left);
    chartPlot.height = Math.max(1, chartPlot.bottom - chartPlot.top);

    if (resetView || !chartView) {
      const points = visibleTracks.flatMap((track) => track.points);
      const dataMinX = Math.min(...points.map((point) => point.x));
      const dataMaxX = Math.max(...points.map((point) => point.x));
      const dataMinY = Math.min(...points.map((point) => point.y));
      const dataMaxY = Math.max(...points.map((point) => point.y));
      const centerX = (dataMinX + dataMaxX) / 2;
      const centerY = (dataMinY + dataMaxY) / 2;
      const initialScale = Math.min(
        chartPlot.width / (Math.max(dataMaxX - dataMinX, 1) * 1.15),
        chartPlot.height / (Math.max(dataMaxY - dataMinY, 1) * 1.15),
      );
      const initialViewBounds = {
        minX: centerX - chartPlot.width / (2 * initialScale),
        maxX: centerX + chartPlot.width / (2 * initialScale),
        minY: centerY - chartPlot.height / (2 * initialScale),
        maxY: centerY + chartPlot.height / (2 * initialScale),
      };
      chartWorldBounds = {
        minX: initialViewBounds.minX - 150,
        maxX: initialViewBounds.maxX + 150,
        minY: initialViewBounds.minY - 150,
        maxY: initialViewBounds.maxY + 150,
      };
      chartDefaultView = { centerX, centerY, scale: initialScale };
      chartView = { ...chartDefaultView };
      chartMaxScale = initialScale * 32;
    }

    chartMinScale = Math.max(
      chartPlot.width / (chartWorldBounds.maxX - chartWorldBounds.minX),
      chartPlot.height / (chartWorldBounds.maxY - chartWorldBounds.minY),
    );
    chartMaxScale = Math.max(chartMaxScale, chartMinScale);
    chartView = constrainChartView(chartView || chartDefaultView);

    const { left, top, right, bottom } = chartPlot;
    const minX = chartView.centerX - chartPlot.width / (2 * chartView.scale);
    const maxX = chartView.centerX + chartPlot.width / (2 * chartView.scale);
    const minY = chartView.centerY - chartPlot.height / (2 * chartView.scale);
    const maxY = chartView.centerY + chartPlot.height / (2 * chartView.scale);
    const xAt = (x) => left + (x - minX) * chartView.scale;
    const yAt = (y) => bottom - (y - minY) * chartView.scale;
    const defs = makeSvgElement("defs");
    const clip = makeSvgElement("clipPath", { id: "track-plot-clip" });
    clip.appendChild(makeSvgElement("rect", {
      x: left,
      y: top,
      width: chartPlot.width,
      height: chartPlot.height,
    }));
    defs.appendChild(clip);

    const plotBackground = makeSvgElement("rect", {
      x: left,
      y: top,
      width: chartPlot.width,
      height: chartPlot.height,
      fill: "#ffffff",
      stroke: "#e5ebef",
      "stroke-width": 1,
    });
    const grid = makeSvgElement("g", {
      stroke: "#edf1f4",
      "stroke-width": 1,
    });
    const xStep = gridStep(maxX - minX);
    const yStep = gridStep(maxY - minY);
    const appendGridLines = (minimum, maximum, step, vertical) => {
      const first = Math.ceil(minimum / step) * step;
      for (let index = 0; index < 1000; index += 1) {
        const value = first + index * step;
        if (value > maximum + step * 1e-9) break;
        const position = vertical ? xAt(value) : yAt(value);
        grid.appendChild(makeSvgElement("line", vertical
          ? { x1: position, y1: top, x2: position, y2: bottom }
          : { x1: left, y1: position, x2: right, y2: position }));
      }
    };
    appendGridLines(minX, maxX, xStep, true);
    appendGridLines(minY, maxY, yStep, false);

    const trackLayer = makeSvgElement("g", { "clip-path": "url(#track-plot-clip)" });
    visibleTracks.forEach((track) => {
      const path = track.points.map((point, index) => (
        `${index === 0 ? "M" : "L"}${xAt(point.x)},${yAt(point.y)}`
      )).join(" ");
      trackLayer.appendChild(makeSvgElement("path", {
        d: path,
        fill: "none",
        stroke: track.color,
        "stroke-width": 2.5,
        "stroke-linecap": "round",
        "stroke-linejoin": "round",
      }));
      track.points.forEach((point) => {
        trackLayer.appendChild(makeSvgElement("circle", {
          cx: xAt(point.x),
          cy: yAt(point.y),
          r: 2.2,
          fill: track.color,
        }));
      });
      const head = track.points[track.points.length - 1];
      trackLayer.appendChild(makeSvgElement("circle", {
        cx: xAt(head.x),
        cy: yAt(head.y),
        r: 5,
        fill: track.color,
      }));
    });
    drawMetricOverlay(trackLayer, visibleTracks, xAt, yAt);

    const labels = makeSvgElement("g", {
      fill: "#718191",
      "font-family": "JetBrains, monospace",
      "font-size": 11,
    });
    const addLabel = (text, x, y, anchor = "middle") => {
      const label = makeSvgElement("text", {
        x,
        y,
        "text-anchor": anchor,
        "dominant-baseline": "middle",
      });
      label.textContent = text;
      labels.appendChild(label);
    };
    addLabel(formatCoordinate(minX), left, bottom + 15, "start");
    addLabel(formatCoordinate(maxX), right, bottom + 15, "end");
    addLabel(formatCoordinate(maxY), left - 8, top + 2, "end");
    addLabel(formatCoordinate(minY), left - 8, bottom - 2, "end");
    addLabel("x coordinate", (left + right) / 2, height - 20);
    const yTitle = makeSvgElement("text", {
      x: 24,
      y: (top + bottom) / 2,
      "text-anchor": "middle",
      "dominant-baseline": "middle",
      transform: `rotate(-90 24 ${(top + bottom) / 2})`,
    });
    yTitle.textContent = "y coordinate";
    labels.appendChild(yTitle);

    chartSvg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    chartSvg.setAttribute("aria-label", `Interactive trajectory chart showing ${visibleTracks.map((track) => `track ${track.id}`).join(", ")}. Drag to pan, use the mouse wheel or zoom buttons, and reset to return to the initial view.`);
    chartSvg.replaceChildren(defs, plotBackground, grid, trackLayer, labels);
  }

  function svgPointFromEvent(event) {
    const matrix = chartSvg.getScreenCTM();
    if (!matrix) return null;
    const point = chartSvg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    return point.matrixTransform(matrix.inverse());
  }

  function zoomChart(factor, anchor) {
    if (!chartView || !chartPlot) return;
    const plotCenterX = (chartPlot.left + chartPlot.right) / 2;
    const plotCenterY = (chartPlot.top + chartPlot.bottom) / 2;
    const point = anchor || { x: plotCenterX, y: plotCenterY };
    const anchorX = chartView.centerX + (point.x - plotCenterX) / chartView.scale;
    const anchorY = chartView.centerY - (point.y - plotCenterY) / chartView.scale;
    const scale = Math.max(chartMinScale, Math.min(chartView.scale * factor, chartMaxScale));
    chartView = constrainChartView({
      centerX: anchorX - (point.x - plotCenterX) / scale,
      centerY: anchorY + (point.y - plotCenterY) / scale,
      scale,
    });
    renderChart(tracksForCurrentView());
  }

  function tracksForCurrentView() {
    return dataframeSelect.dataset.value === "spots" || dataframeSelect.dataset.value === "tracks"
      ? tracks.filter((track) => track.id === "3")
      : tracks;
  }

  function panChart(deltaX, deltaY) {
    if (!chartView) return;
    chartView = constrainChartView({
      centerX: chartView.centerX - deltaX / chartView.scale,
      centerY: chartView.centerY + deltaY / chartView.scale,
      scale: chartView.scale,
    });
    renderChart(tracksForCurrentView());
  }

  chartSvg.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || !chartView) return;
    const point = svgPointFromEvent(event);
    if (!point || point.x < chartPlot.left || point.x > chartPlot.right
      || point.y < chartPlot.top || point.y > chartPlot.bottom) return;
    chartDrag = {
      pointerId: event.pointerId,
      x: point.x,
      y: point.y,
      centerX: chartView.centerX,
      centerY: chartView.centerY,
    };
    chartSvg.setPointerCapture(event.pointerId);
    chartSvg.classList.add("is-dragging");
    event.preventDefault();
  });

  chartSvg.addEventListener("pointermove", (event) => {
    if (!chartDrag || event.pointerId !== chartDrag.pointerId) return;
    const point = svgPointFromEvent(event);
    if (!point) return;
    chartView = constrainChartView({
      centerX: chartDrag.centerX - (point.x - chartDrag.x) / chartView.scale,
      centerY: chartDrag.centerY + (point.y - chartDrag.y) / chartView.scale,
      scale: chartView.scale,
    });
    renderChart(tracksForCurrentView());
  });

  function endChartDrag(event) {
    if (!chartDrag || event.pointerId !== chartDrag.pointerId) return;
    chartDrag = null;
    chartSvg.classList.remove("is-dragging");
    if (chartSvg.hasPointerCapture(event.pointerId)) chartSvg.releasePointerCapture(event.pointerId);
  }

  chartSvg.addEventListener("pointerup", endChartDrag);
  chartSvg.addEventListener("pointercancel", endChartDrag);
  chartSvg.addEventListener("lostpointercapture", endChartDrag);
  chartSvg.addEventListener("wheel", (event) => {
    const point = svgPointFromEvent(event);
    if (!point || point.x < chartPlot.left || point.x > chartPlot.right
      || point.y < chartPlot.top || point.y > chartPlot.bottom) return;
    event.preventDefault();
    zoomChart(event.deltaY < 0 ? 1.15 : 1 / 1.15, point);
  }, { passive: false });
  chartSvg.addEventListener("keydown", (event) => {
    if (event.key === "+" || event.key === "=") {
      event.preventDefault();
      zoomChart(1.25);
    } else if (event.key === "-" || event.key === "_") {
      event.preventDefault();
      zoomChart(1 / 1.25);
    } else if (event.key === "Home") {
      event.preventDefault();
      chartView = { ...chartDefaultView };
      renderChart(tracksForCurrentView());
    } else if (event.key.startsWith("Arrow")) {
      event.preventDefault();
      const direction = {
        ArrowLeft: [-24, 0],
        ArrowRight: [24, 0],
        ArrowUp: [0, -24],
        ArrowDown: [0, 24],
      }[event.key];
      panChart(direction[0], direction[1]);
    }
  });
  zoomInButton.addEventListener("click", () => zoomChart(1.25));
  zoomOutButton.addEventListener("click", () => zoomChart(1 / 1.25));
  resetZoomButton.addEventListener("click", () => {
    if (!chartDefaultView) return;
    chartView = { ...chartDefaultView };
    renderChart(tracksForCurrentView());
  });

  function revealSpotRow(row, alignTop = false) {
    const scroller = table.parentElement;
    const bounds = scroller.getBoundingClientRect();
    const headerHeight = table.tHead.getBoundingClientRect().height;
    const rowBounds = row.getBoundingClientRect();
    const top = bounds.top + scroller.clientTop + headerHeight;
    const bottom = bounds.top + scroller.clientTop + scroller.clientHeight;
    if (alignTop) {
      scroller.scrollTop += rowBounds.top - top - rowBounds.height;
    } else if (rowBounds.top < top) {
      scroller.scrollTop -= top - rowBounds.top;
    } else if (rowBounds.bottom > bottom) {
      scroller.scrollTop += rowBounds.bottom - bottom;
    }
  }

  function selectSpotRow(row) {
    if (!row || !isSpotMetric()) return;
    const rowIndex = Number(row.dataset.spotRow);
    if (rowIndex === selectedSpotRowIndex || !spotSelection(rowIndex)) return;
    const previous = table.tBodies[0].querySelector("tr.is-current");
    if (previous) {
      previous.classList.remove("is-current");
      previous.tabIndex = -1;
    }
    selectedSpotRowIndex = rowIndex;
    row.classList.add("is-current");
    row.tabIndex = 0;
    updateCurrentSelection();
    renderChart(tracksForCurrentView());
  }

  function spotRowFromEvent(event) {
    return event.target.closest("tr[data-spot-row]");
  }

  table.tBodies[0].addEventListener("pointerover", (event) => selectSpotRow(spotRowFromEvent(event)));
  table.tBodies[0].addEventListener("click", (event) => selectSpotRow(spotRowFromEvent(event)));
  table.tBodies[0].addEventListener("focusin", (event) => selectSpotRow(spotRowFromEvent(event)));
  table.tBodies[0].addEventListener("keydown", (event) => {
    const row = spotRowFromEvent(event);
    if (!row || (event.key !== "ArrowUp" && event.key !== "ArrowDown")) return;
    event.preventDefault();
    const rows = Array.from(table.tBodies[0].querySelectorAll("tr[data-spot-row]"));
    const index = rows.indexOf(row) + (event.key === "ArrowDown" ? 1 : -1);
    const next = rows[Math.max(0, Math.min(index, rows.length - 1))];
    next.focus({ preventScroll: true });
    revealSpotRow(next);
  });

  async function updateMetric() {
    const request = ++metricRequest;
    const name = dataframeSelect.dataset.value;
    const metric = metricSelect.dataset.value;
    const loaders = metricLoaders[name];
    const loader = loaders && Object.hasOwn(loaders, metric) ? loaders[metric] : null;
    activeMetric = null;
    descriptorContent.replaceChildren();
    document.querySelector("#descriptor-unavailable").hidden = true;
    interactionHint.textContent = loader ? "Loading metric..." : "";
    currentSelection.textContent = "";
    explanation.hidden = false;
    if (chartNeedsReset) document.querySelector(".descriptor-table-wrap").scrollTo(0, 0);
    renderTable(datasets[name], metric);
    renderChart(tracksForCurrentView(), chartNeedsReset);

    let loadedMetric = null;
    try {
      if (loader) {
        loadedMetric = (await loader()).default;
        if (!loadedMetric || !["spot", "track"].includes(loadedMetric.selectionType)
          || typeof loadedMetric.description !== "string"
          || typeof loadedMetric.formatSelection !== "function"
          || typeof loadedMetric.drawOverlay !== "function") {
          throw new Error("The descriptor module is invalid.");
        }
      }
    } catch (error) {
      if (request !== metricRequest) return;
      throw new Error(`Could not load the ${metric} visualization: ${error.message}`);
    }
    if (request !== metricRequest) return;
    activeMetric = loadedMetric;
    if (chartNeedsReset) {
      selectedSpotRowIndex = defaultSpotRow();
    } else if (isSpotMetric() && selectedSpotRowIndex === null) {
      selectedSpotRowIndex = defaultSpotRow();
    }
    renderTable(datasets[name], metric);
    const selectedRow = table.tBodies[0].querySelector("tr.is-current");
    if (selectedRow) revealSpotRow(selectedRow, chartNeedsReset && isSpotMetric());
    updateExplanation();
    renderChart(tracksForCurrentView());
    chartNeedsReset = false;
  }

  function renderView() {
    const name = dataframeSelect.dataset.value;
    const data = datasets[name];
    const previousMetric = metricSelect.dataset.value;
    const metrics = data.headers.filter((header) => !identifiers.has(header));
    if (!metrics.length) throw new Error(`${name}.csv has no metric columns.`);
    populateDropdown(
      metricSelect,
      metrics.map((metric) => ({
        value: metric,
        label: metric.charAt(0).toUpperCase() + metric.slice(1).replace(/_/g, " "),
      })),
      metrics.includes(previousMetric) ? previousMetric : metrics[0],
    );
    selectedSpotRowIndex = null;
    chartNeedsReset = true;

    const visibleTracks = name === "spots" || name === "tracks"
      ? tracks.filter((track) => track.id === "3")
      : tracks;
    if (!visibleTracks.length) throw new Error("No tracks are available for this view.");

    legend.replaceChildren(...visibleTracks.map((track) => {
      const item = document.createElement("span");
      const swatch = document.createElement("span");
      swatch.className = "descriptor-legend-swatch";
      swatch.style.backgroundColor = track.color;
      item.append(swatch, `Track ${track.id}`);
      return item;
    }));
    return updateMetric();
  }

  function showError(error) {
    console.error(error);
    status.textContent = `Unable to load the explorer: ${error.message} Check that the explorer files are available and serve this page over HTTP.`;
    status.classList.add("descriptor-error");
    status.hidden = false;
    workspace.hidden = true;
    explanation.hidden = true;
    setDropdownEnabled(dataframeSelect, false);
    setDropdownEnabled(metricSelect, false);
  }

  [dataframeSelect, metricSelect].forEach(attachDropdownBehavior);
  populateDropdown(dataframeSelect, dataframeNames.map((name) => ({
    value: name,
    label: `${name[0].toUpperCase()}${name.slice(1)}`,
  })), "spots");
  document.addEventListener("click", (event) => {
    document.querySelectorAll(".descriptor-dropdown[open]").forEach((dropdown) => {
      if (!dropdown.contains(event.target)) dropdown.open = false;
    });
  });

  dataframeSelect.addEventListener("change", () => {
    try {
      renderView().catch(showError);
    } catch (error) {
      showError(error);
    }
  });
  metricSelect.addEventListener("change", () => {
    updateMetric().catch(showError);
  });
  window.addEventListener("resize", () => {
    document.querySelectorAll(".descriptor-dropdown[open]").forEach(positionDropdownMenu);
    if (!workspace.hidden) {
      revealSelectedHeader(table.tHead.querySelector(".is-selected"));
      renderChart(tracksForCurrentView());
    }
  });

  Promise.all(dataframeNames.map(loadDataframe))
    .then(async (loaded) => {
      datasets = Object.fromEntries(dataframeNames.map((name, index) => [name, loaded[index]]));
      tracks = makeTracks(datasets.spots);
      if (!chartSvg) throw new Error("Your browser does not support SVG.");
      workspace.hidden = false;
      await renderView();
      setDropdownEnabled(dataframeSelect, true);
      setDropdownEnabled(metricSelect, true);
      status.hidden = true;
    })
    .catch(showError);
});
