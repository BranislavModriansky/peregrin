import { makeMetricOverlay, makeSvgElement } from "./track_svg.js";

export default {
  selectionType: "spot",
  description: `
    <h3>Instantaneous direction</h3>
    <p>The direction of the step from the previous position, measured in radians from the positive x-axis: positive angles are counterclockwise and negative angles are clockwise. The first position has no previous step.</p>
    <math display="block" aria-label="Direction is atan2 of the change in y and the change in x">
      <msub><mi>θ</mi><mi>i</mi></msub><mo>=</mo><mi>atan2</mi><mo>(</mo>
      <msub><mi>y</mi><mi>i</mi></msub><mo>−</mo><msub><mi>y</mi><mrow><mi>i</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>,</mo>
      <msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><msub><mi>x</mi><mrow><mi>i</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>)</mo>
    </math>
  `,
  formatSelection(selection, formatValue) {
    const noMovement = selection.previous.x === selection.point.x
      && selection.previous.y === selection.point.y;
    return `direction ${formatValue(selection.value)} radians.${noMovement ? " No angle arc is drawn for a zero-length step." : ""}`;
  },
  drawOverlay(selection, xAt, yAt) {
    const start = selection.previous;
    const end = selection.point;
    const overlay = makeMetricOverlay("instantaneous_direction", [start, end], xAt, yAt);
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const length = Math.hypot(dx, dy);
    if (length === 0) return overlay;

    const x = xAt(start.x);
    const y = yAt(start.y);
    const angle = Math.atan2(dy, dx);
    const radius = 18;
    const guideLength = 28;
    const guides = makeSvgElement("g", {
      fill: "none",
      "stroke-width": 1.5,
      "stroke-linecap": "round",
    });
    guides.appendChild(makeSvgElement("line", {
      x1: x, y1: y, x2: x + guideLength, y2: y,
      stroke: "#708090", "stroke-dasharray": "3 3",
    }));
    guides.appendChild(makeSvgElement("line", {
      x1: x, y1: y,
      x2: x + guideLength * dx / length, y2: y - guideLength * dy / length,
      stroke: "#e18b00", "stroke-dasharray": "3 3",
    }));
    if (Math.abs(angle) > 1e-8) {
      guides.appendChild(makeSvgElement("path", {
        d: `M${x + radius},${y} A${radius},${radius} 0 0 ${angle < 0 ? 1 : 0} ${x + radius * Math.cos(angle)},${y - radius * Math.sin(angle)}`,
        stroke: "#e18b00",
        "data-direction-arc": "",
      }));
    }
    overlay.prepend(guides);
    return overlay;
  },
};
