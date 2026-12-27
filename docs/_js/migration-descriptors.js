document.addEventListener("DOMContentLoaded", () => {
  const dataframeSelect = document.querySelector("#dataframe-select");
  const metricSelect = document.querySelector("#metric-select");
  const status = document.querySelector("#explorer-status");
  const workspace = document.querySelector("#explorer-workspace");
  const canvas = document.querySelector("#tracks-chart");
  const context = canvas.getContext("2d");
  const table = document.querySelector("#dataframe-table");
  const legend = document.querySelector("#track-legend");

  const dataframeNames = ["spots", "tracks", "timepoints", "timelags"];
  const identifiers = new Set([
    "track_id", "track_uid", "set", "subset", "frame", "time_point", "x_coordinate", "y_coordinate",
    "frame_lag", "time_lag", "grouping_lvl",
  ]);
  const colors = ["#2768b7", "#d27a34", "#15917e", "#8c68ad"];
  let datasets;
  let tracks = [];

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
    items.forEach((item, index) => {
      const option = document.createElement("li");
      option.id = `${dropdown.id}-option-${index}`;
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
    const columns = ["track_uid", "frame", "x_coordinate", "y_coordinate"]
      .map((name) => spots.headers.indexOf(name));
    if (columns.some((index) => index === -1)) {
      throw new Error("spots.csv is missing columns needed to draw the tracks.");
    }
    const grouped = new Map();
    spots.rows.forEach((row) => {
      const [id, frame, x, y] = columns.map((index) => row[index]);
      if ([id, frame, x, y].some((value) => value.trim() === "" || !Number.isFinite(Number(value)))) {
        throw new Error("spots.csv contains an invalid track position.");
      }
      if (!grouped.has(id)) grouped.set(id, []);
      grouped.get(id).push({ frame: Number(frame), x: Number(x), y: Number(y) });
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

  function renderTable(data, metric) {
    const headerRow = document.createElement("tr");
    data.headers.forEach((header) => {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = header;
      cell.classList.toggle("is-selected", header === metric);
      headerRow.appendChild(cell);
    });
    table.tHead.replaceChildren(headerRow);

    const fragment = document.createDocumentFragment();
    data.rows.forEach((row) => {
      const tableRow = document.createElement("tr");
      row.forEach((value, index) => {
        const cell = document.createElement("td");
        cell.textContent = formatValue(value);
        if (value && value !== cell.textContent) cell.title = value;
        cell.classList.toggle("is-selected", data.headers[index] === metric);
        tableRow.appendChild(cell);
      });
      fragment.appendChild(tableRow);
    });
    table.tBodies[0].replaceChildren(fragment);

    const selectedHeader = table.tHead.querySelector(".is-selected");
    const scroller = table.parentElement;
    const headerRect = selectedHeader.getBoundingClientRect();
    const scrollRect = scroller.getBoundingClientRect();
    const pinnedWidth = table.tHead.rows[0].cells[0].getBoundingClientRect().width;
    if (headerRect.right > scrollRect.right) {
      scroller.scrollLeft += headerRect.right - scrollRect.right + 8;
    } else if (headerRect.left < scrollRect.left + pinnedWidth) {
      scroller.scrollLeft -= scrollRect.left + pinnedWidth - headerRect.left + 8;
    }
  }

  function drawChart(visibleTracks) {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * ratio);
    canvas.height = Math.round(rect.height * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, rect.width, rect.height);

    const padding = { top: 24, right: 24, bottom: 49, left: 62 };
    const width = Math.max(1, rect.width - padding.left - padding.right);
    const height = Math.max(1, rect.height - padding.top - padding.bottom);
    const points = visibleTracks.flatMap((track) => track.points);
    const minX = Math.min(...points.map((point) => point.x));
    const maxX = Math.max(...points.map((point) => point.x));
    const minY = Math.min(...points.map((point) => point.y));
    const maxY = Math.max(...points.map((point) => point.y));
    const scale = Math.min(width / (Math.max(maxX - minX, 1) * 1.15), height / (Math.max(maxY - minY, 1) * 1.15));
    const centerX = (minX + maxX) / 2;
    const centerY = (minY + maxY) / 2;
    const xAt = (x) => padding.left + width / 2 + (x - centerX) * scale;
    const yAt = (y) => padding.top + height / 2 - (y - centerY) * scale;

    context.font = "11px Inter, sans-serif";
    context.textBaseline = "middle";
    context.lineWidth = 1;
    for (let i = 0; i <= 4; i += 1) {
      const x = padding.left + width * i / 4;
      const y = padding.top + height * i / 4;
      context.strokeStyle = "#e7edf3";
      context.beginPath();
      context.moveTo(x, padding.top);
      context.lineTo(x, padding.top + height);
      context.moveTo(padding.left, y);
      context.lineTo(padding.left + width, y);
      context.stroke();
      context.fillStyle = "#788595";
      context.textAlign = "center";
      context.fillText((centerX + (x - padding.left - width / 2) / scale).toFixed(1), x, padding.top + height + 16);
      context.textAlign = "right";
      context.fillText((centerY - (y - padding.top - height / 2) / scale).toFixed(1), padding.left - 10, y);
    }

    visibleTracks.forEach((track) => {
      context.strokeStyle = track.color;
      context.fillStyle = track.color;
      context.lineWidth = 2.5;
      context.lineJoin = "round";
      context.lineCap = "round";
      context.beginPath();
      track.points.forEach((point, index) => {
        if (index === 0) context.moveTo(xAt(point.x), yAt(point.y));
        else context.lineTo(xAt(point.x), yAt(point.y));
      });
      context.stroke();
      track.points.forEach((point) => {
        context.beginPath();
        context.arc(xAt(point.x), yAt(point.y), 2.2, 0, Math.PI * 2);
        context.fill();
      });
      const start = track.points[0];
      context.beginPath();
      context.arc(xAt(start.x), yAt(start.y), 5, 0, Math.PI * 2);
      context.fillStyle = "#ffffff";
      context.fill();
      context.stroke();
    });

    context.fillStyle = "#586a7d";
    context.font = "12px Inter, sans-serif";
    context.textAlign = "center";
    context.fillText("x coordinate", padding.left + width / 2, rect.height - 8);
    context.save();
    context.translate(14, padding.top + height / 2);
    context.rotate(-Math.PI / 2);
    context.fillText("y coordinate", 0, 0);
    context.restore();
  }

  function renderView() {
    const name = dataframeSelect.dataset.value;
    const data = datasets[name];
    const previousMetric = metricSelect.dataset.value;
    const metrics = data.headers.filter((header) => !identifiers.has(header));
    if (!metrics.length) throw new Error(`${name}.csv has no metric columns.`);
    populateDropdown(
      metricSelect,
      metrics.map((metric) => ({ value: metric, label: metric })),
      metrics.includes(previousMetric) ? previousMetric : metrics[0],
    );

    const visibleTracks = name === "spots" || name === "tracks"
      ? tracks.filter((track) => track.id === "3")
      : tracks;
    if (!visibleTracks.length) throw new Error("No tracks are available for this view.");

    document.querySelector("#table-title").textContent = `${name[0].toUpperCase()}${name.slice(1)} dataframe`;
    document.querySelector("#row-count").textContent = `${data.rows.length} rows`;
    document.querySelector("#track-count").textContent = `${visibleTracks.length} ${visibleTracks.length === 1 ? "track" : "tracks"}`;
    document.querySelector("#chart-description").textContent = name === "spots" || name === "tracks"
      ? "Showing track 3 as an example. The table contains all tracks."
      : `Showing all ${visibleTracks.length} tracks from the example data.`;
    canvas.setAttribute("aria-label", `Trajectory chart showing ${visibleTracks.map((track) => `track ${track.id}`).join(", ")}. Coordinates use equal scales on both axes.`);
    legend.replaceChildren(...visibleTracks.map((track) => {
      const item = document.createElement("span");
      const swatch = document.createElement("span");
      swatch.className = "descriptor-legend-swatch";
      swatch.style.backgroundColor = track.color;
      item.append(swatch, `Track ${track.id}`);
      return item;
    }));
    document.querySelector(".descriptor-table-wrap").scrollTo(0, 0);
    renderTable(data, metricSelect.dataset.value);
    drawChart(visibleTracks);
  }

  function showError(error) {
    console.error(error);
    status.textContent = `Unable to load the explorer: ${error.message} Check the CSV files and serve this page over HTTP.`;
    status.classList.add("descriptor-error");
    status.hidden = false;
    workspace.hidden = true;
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
      renderView();
    } catch (error) {
      showError(error);
    }
  });
  metricSelect.addEventListener("change", () => renderTable(datasets[dataframeSelect.dataset.value], metricSelect.dataset.value));
  window.addEventListener("resize", () => {
    if (!workspace.hidden) {
      const visibleTracks = dataframeSelect.dataset.value === "spots" || dataframeSelect.dataset.value === "tracks"
        ? tracks.filter((track) => track.id === "3")
        : tracks;
      drawChart(visibleTracks);
    }
  });

  Promise.all(dataframeNames.map(loadDataframe))
    .then((loaded) => {
      datasets = Object.fromEntries(dataframeNames.map((name, index) => [name, loaded[index]]));
      tracks = makeTracks(datasets.spots);
      if (!context) throw new Error("Your browser does not support canvas.");
      workspace.hidden = false;
      renderView();
      setDropdownEnabled(dataframeSelect, true);
      setDropdownEnabled(metricSelect, true);
      status.hidden = true;
    })
    .catch(showError);
});
