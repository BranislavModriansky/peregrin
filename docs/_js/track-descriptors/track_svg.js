const svgNamespace = "http://www.w3.org/2000/svg";
const highlightColor = "#e18b00";

export function makeSvgElement(name, attributes = {}) {
  const element = document.createElementNS(svgNamespace, name);
  Object.entries(attributes).forEach(([attribute, value]) => {
    element.setAttribute(attribute, String(value));
  });
  return element;
}

export function makeMetricOverlay(metric, points, xAt, yAt, {
  dashed = false,
  endColor = highlightColor,
  firstHollow = true,
} = {}) {
  const overlay = makeSvgElement("g", { "data-descriptor-overlay": metric });
  const path = points.map((point, index) => (
    `${index === 0 ? "M" : "L"}${xAt(point.x)},${yAt(point.y)}`
  )).join(" ");
  const lineStyle = {
    d: path,
    fill: "none",
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
    ...(dashed ? { "stroke-dasharray": "7 5" } : {}),
  };
  overlay.appendChild(makeSvgElement("path", { ...lineStyle, stroke: "#ffffff", "stroke-width": 6 }));
  overlay.appendChild(makeSvgElement("path", {
    ...lineStyle, stroke: highlightColor, "stroke-width": 3.5, "data-metric-line": "",
  }));
  const coincident = points[0].x === points[points.length - 1].x
    && points[0].y === points[points.length - 1].y;
  const differentFills = endColor !== "#ffffff";
  [points[0], points[points.length - 1]].forEach((point, index) => {
    overlay.appendChild(makeSvgElement("circle", {
      cx: xAt(point.x), cy: yAt(point.y),
      r: coincident && differentFills ? (index === 0 ? 7 : 3) : 6,
      fill: index === 0 && firstHollow ? "#ffffff" : endColor,
      stroke: highlightColor, "stroke-width": 2,
    }));
  });
  return overlay;
}

export function makeCompositeOverlay(metric, overlays) {
  const overlay = makeSvgElement("g", { "data-descriptor-overlay": metric });
  overlays.forEach((part) => {
    part.removeAttribute("data-descriptor-overlay");
    overlay.appendChild(part);
  });
  return overlay;
}

export function makeReferenceOverlay(metric, x1, y1, x2, y2) {
  const overlay = makeSvgElement("g", { "data-descriptor-overlay": metric });
  const path = {
    d: `M${x1},${y1} L${x2},${y2}`,
    fill: "none",
    "stroke-linecap": "round",
    "stroke-dasharray": "7 5",
  };
  overlay.appendChild(makeSvgElement("path", { ...path, stroke: "#ffffff", "stroke-width": 5 }));
  overlay.appendChild(makeSvgElement("path", {
    ...path, stroke: highlightColor, "stroke-width": 2.5, "data-metric-line": "",
  }));
  return overlay;
}

export function makePointOverlay(metric, points, xAt, yAt, { firstHollow = true, endColor = highlightColor } = {}) {
  const overlay = makeSvgElement("g", { "data-descriptor-overlay": metric });
  points.forEach((point, index) => {
    const fill = index === 0 && firstHollow
      ? "#ffffff"
      : (index === points.length - 1 ? endColor : highlightColor);
    overlay.appendChild(makeSvgElement("circle", {
      cx: xAt(point.x), cy: yAt(point.y), r: 6,
      fill, stroke: highlightColor, "stroke-width": 2,
      "data-metric-point": "",
    }));
  });
  return overlay;
}

export function makeStepOverlay(metric, steps, xAt, yAt, { deviationWidths = false } = {}) {
  const overlay = makeSvgElement("g", { "data-descriptor-overlay": metric });
  const halos = makeSvgElement("g");
  const lines = makeSvgElement("g");
  const mean = steps.reduce((sum, step) => sum + step.distance, 0) / steps.length;
  const maxDeviation = steps.reduce((max, step) => Math.max(max, Math.abs(step.distance - mean)), 0);
  steps.forEach((step) => {
    const width = deviationWidths && maxDeviation > 0
      ? 2.5 + 3 * Math.abs(step.distance - mean) / maxDeviation
      : 3.5;
    const path = {
      d: `M${xAt(step.start.x)},${yAt(step.start.y)} L${xAt(step.end.x)},${yAt(step.end.y)}`,
      fill: "none", "stroke-linecap": "round", "stroke-linejoin": "round",
    };
    const segment = makeSvgElement("g", { "data-step-frame": step.end.frame });
    halos.appendChild(makeSvgElement("path", { ...path, stroke: "#ffffff", "stroke-width": width + 2.5 }));
    segment.appendChild(makeSvgElement("path", {
      ...path, stroke: highlightColor, "stroke-width": width, "data-metric-line": "",
    }));
    lines.appendChild(segment);
  });
  overlay.appendChild(halos);
  overlay.appendChild(lines);
  const markers = makePointOverlay(metric, [steps[0].start, steps[steps.length - 1].end], xAt, yAt, { endColor: "#ffffff" });
  markers.removeAttribute("data-descriptor-overlay");
  overlay.appendChild(markers);
  return overlay;
}
