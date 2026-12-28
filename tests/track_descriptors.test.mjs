import { test } from "node:test";
import assert from "node:assert/strict";

import { extremeSteps, farthestPair, medianSteps, validSteps } from "../docs/_js/track-descriptors/track_geometry.js";
import distance from "../docs/_js/track-descriptors/distance.js";
import directionality from "../docs/_js/track-descriptors/directionality.js";
import greatestDistance from "../docs/_js/track-descriptors/greatest_distance.js";
import instantaneousDirection from "../docs/_js/track-descriptors/instantaneous_direction.js";
import speedMax from "../docs/_js/track-descriptors/speed_max.js";
import speedMean from "../docs/_js/track-descriptors/speed_mean.js";
import speedMedian from "../docs/_js/track-descriptors/speed_median.js";
import speedMin from "../docs/_js/track-descriptors/speed_min.js";
import speedSd from "../docs/_js/track-descriptors/speed_sd.js";
import straightness from "../docs/_js/track-descriptors/straightness.js";
import trackEndFrame from "../docs/_js/track-descriptors/track_end_frame.js";
import trackDisplacement from "../docs/_js/track-descriptors/track_displacement.js";
import trackLength from "../docs/_js/track-descriptors/track_length.js";
import trackPoints from "../docs/_js/track-descriptors/track_points.js";
import trackStartFrame from "../docs/_js/track-descriptors/track_start_frame.js";
import xLocation from "../docs/_js/track-descriptors/x_location.js";
import yLocation from "../docs/_js/track-descriptors/y_location.js";

class SvgElement {
  constructor(name) {
    this.name = name;
    this.attributes = {};
    this.children = [];
  }

  setAttribute(name, value) {
    this.attributes[name] = value;
  }

  removeAttribute(name) {
    delete this.attributes[name];
  }

  appendChild(child) {
    this.children.push(child);
  }

  prepend(child) {
    this.children.unshift(child);
  }
}

globalThis.document = { createElementNS: (_, name) => new SvgElement(name) };

const points = [
  { frame: 0, x: 0, y: 0, distance: null },
  { frame: 1, x: 1, y: 0, distance: 2 },
  { frame: 2, x: 2, y: 0, distance: null },
  { frame: 3, x: 1, y: 4, distance: 7 },
  { frame: 4, x: 0, y: 0, distance: 7 },
  { frame: 5, x: -2, y: 0, distance: 2 },
];
const track = { id: "3", points, color: "#15917e" };
const selection = { track, value: "1" };
const xAt = (x) => x * 2;
const yAt = (y) => 20 - y * 2;

function descendants(element, attribute) {
  return [
    ...(Object.hasOwn(element.attributes, attribute) ? [element] : []),
    ...element.children.flatMap((child) => descendants(child, attribute)),
  ];
}

function circles(element) {
  return [
    ...(element.name === "circle" ? [element] : []),
    ...element.children.flatMap(circles),
  ];
}

test("farthest pair is selected across the entire track in time order", () => {
  assert.deepEqual(farthestPair(points), [points[3], points[5]]);
  assert.equal(farthestPair(points.slice(0, 1)), null);
  const overlay = greatestDistance.drawOverlay(selection, xAt, yAt);
  const line = descendants(overlay, "data-metric-line")[0];
  assert.equal(line.attributes.d, "M2,12 L-4,20");
  assert.equal(line.attributes["stroke-dasharray"], "7 5");
});

test("location guides span the plot through the selected coordinate", () => {
  const plot = { left: 10, right: 90, top: 5, bottom: 80 };
  const x = xLocation.drawOverlay({ ...selection, value: "3.5" }, xAt, yAt, plot);
  const y = yLocation.drawOverlay({ ...selection, value: "3.5" }, xAt, yAt, plot);
  assert.equal(descendants(x, "data-metric-line")[0].attributes.d, "M7,5 L7,80");
  assert.equal(descendants(y, "data-metric-line")[0].attributes.d, "M10,13 L90,13");
});

test("frame and point overlays mark the corresponding positions", () => {
  const start = descendants(trackStartFrame.drawOverlay(selection, xAt, yAt), "data-metric-point");
  const end = descendants(trackEndFrame.drawOverlay(selection, xAt, yAt), "data-metric-point");
  const all = descendants(trackPoints.drawOverlay(selection, xAt, yAt), "data-metric-point");
  assert.equal(start[0].attributes.cx, "0");
  assert.equal(start[0].attributes.fill, "#ffffff");
  assert.equal(end[0].attributes.cx, "-4");
  assert.equal(end[0].attributes.fill, "#ffffff");
  assert.equal(all.length, points.length);
  assert.ok(all.every((point) => point.attributes.fill === "#e18b00"));
});

test("ratio overlays combine the track path with the correct dashed numerator", () => {
  const directionPaths = descendants(directionality.drawOverlay(selection, xAt, yAt), "data-metric-line");
  const straightPaths = descendants(straightness.drawOverlay(selection, xAt, yAt), "data-metric-line");
  assert.equal(directionPaths.length, 2);
  assert.equal(directionPaths[0].attributes["stroke-dasharray"], undefined);
  assert.equal(directionPaths[1].attributes.d, "M0,20 L-4,20");
  assert.equal(directionPaths[1].attributes["stroke-dasharray"], "7 5");
  assert.equal(straightPaths[1].attributes.d, "M2,12 L-4,20");
  assert.equal(straightPaths[1].attributes["stroke-dasharray"], "7 5");
});

test("speed extrema use recorded distances, include ties, and skip missing steps", () => {
  assert.deepEqual(validSteps(points).map((step) => step.end.frame), [1, 3, 4, 5]);
  assert.deepEqual(extremeSteps(points, "min").map((step) => step.end.frame), [1, 5]);
  assert.deepEqual(extremeSteps(points, "max").map((step) => step.end.frame), [3, 4]);
  assert.deepEqual(
    descendants(speedMin.drawOverlay(selection, xAt, yAt), "data-metric-line").map((line) => line.attributes.d),
    ["M0,20 L2,20", "M0,20 L-4,20"],
  );
  assert.deepEqual(
    descendants(speedMax.drawOverlay(selection, xAt, yAt), "data-metric-line").map((line) => line.attributes.d),
    ["M4,20 L2,12", "M2,12 L0,20"],
  );
  assert.ok(speedMin.getIssue({ track: { points: points.slice(0, 1) } }));
  assert.ok(speedSd.getIssue({ track: { points: points.slice(0, 2) } }));
});

test("a stationary minimum-speed step covers the underlying position in white", () => {
  const stationary = [
    { frame: 0, x: 2, y: 3, distance: null },
    { frame: 1, x: 2, y: 3, distance: 0 },
  ];
  const overlay = speedMin.drawOverlay({ ...selection, track: { ...track, points: stationary } }, xAt, yAt);
  const markers = overlay.children[0].children.filter((child) => child.name === "circle");
  assert.equal(markers.length, 2);
  assert.ok(markers.every((marker) => marker.attributes.fill === "#ffffff"));
  assert.ok(markers.every((marker) => Number(marker.attributes.r) > 5));
});

test("median steps handle odd, even, tied and missing distances", () => {
  const makePoints = (distances) => [
    { frame: 0, x: 0, y: 0, distance: null },
    ...distances.map((value, index) => ({ frame: index + 1, x: index + 1, y: 0, distance: value })),
  ];
  assert.deepEqual(medianSteps(makePoints([1, 3, 5])).map((step) => step.end.frame), [2]);
  assert.deepEqual(medianSteps(makePoints([1, 3, 5, 9])).map((step) => step.end.frame), [2, 3]);
  assert.deepEqual(medianSteps(makePoints([1, 3, null, 3, 8, 9])).map((step) => step.end.frame), [2, 4]);
  assert.deepEqual(medianSteps(makePoints([null])), []);
  const sample = { ...selection, track: { ...track, points: makePoints([1, 3, 5, 9]) } };
  assert.deepEqual(
    descendants(speedMedian.drawOverlay(sample, xAt, yAt), "data-metric-line").map((line) => line.attributes.d),
    ["M2,20 L4,20", "M4,20 L6,20"],
  );
  assert.ok(speedMedian.getIssue({ track: { points: makePoints([null]) } }));
});

test("descriptor markers use the requested fills and cover default endpoints", () => {
  const spot = { ...selection, previous: points[0], point: points[1] };
  for (const metric of [distance, instantaneousDirection]) {
    const markers = circles(metric.drawOverlay(spot, xAt, yAt));
    assert.deepEqual(markers.map((marker) => marker.attributes.fill), ["#ffffff", "#e18b00"]);
    assert.ok(markers.every((marker) => Number(marker.attributes.r) > 5));
  }
  const lengthMarkers = circles(trackLength.drawOverlay(selection, xAt, yAt));
  assert.ok(lengthMarkers.length > 0);
  assert.ok(lengthMarkers.every((marker) => marker.attributes.fill === "#e18b00"));
  assert.ok(lengthMarkers.every((marker) => Number(marker.attributes.r) > 5));

  for (const metric of [
    trackDisplacement, greatestDistance, directionality, straightness, trackStartFrame,
    trackEndFrame, speedMin, speedMax, speedMean, speedSd, speedMedian,
  ]) {
    const markers = circles(metric.drawOverlay(selection, xAt, yAt));
    assert.ok(markers.length > 0);
    assert.ok(markers.every((marker) => marker.attributes.fill === "#ffffff"));
    assert.ok(markers.every((marker) => Number(marker.attributes.r) > 5));
  }
  const pointMarkers = circles(trackPoints.drawOverlay(selection, xAt, yAt));
  assert.equal(pointMarkers.length, points.length);
  assert.ok(pointMarkers.every((marker) => marker.attributes.fill === "#e18b00"));
  assert.ok(pointMarkers.every((marker) => Number(marker.attributes.r) > 5));
});

test("coincident directional markers remain distinguishable", () => {
  const point = { frame: 0, x: 2, y: 3, distance: 0 };
  const markers = circles(distance.drawOverlay({ ...selection, previous: point, point }, xAt, yAt));
  assert.deepEqual(markers.map((marker) => marker.attributes.fill), ["#ffffff", "#e18b00"]);
  assert.ok(Number(markers[0].attributes.r) > 5);
  assert.ok(Number(markers[0].attributes.r) > Number(markers[1].attributes.r));
});

test("speed summaries show only contributing steps and SD widths reflect deviation", () => {
  const sample = { ...selection, track: { ...track, points: points.slice(0, 5) } };
  const mean = speedMean.drawOverlay(sample, xAt, yAt);
  const sd = speedSd.drawOverlay(sample, xAt, yAt);
  assert.deepEqual(descendants(mean, "data-step-frame").map((step) => step.attributes["data-step-frame"]), ["1", "3", "4"]);
  const widths = descendants(sd, "data-metric-line").map((line) => Number(line.attributes["stroke-width"]));
  assert.ok(widths[0] > widths[1]);
  assert.equal(widths[1], widths[2]);
});
