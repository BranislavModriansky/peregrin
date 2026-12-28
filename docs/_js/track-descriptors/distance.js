import { makeMetricOverlay } from "./track_svg.js";

export default {
  selectionType: "spot",
  description: `
    <h3>Distance</h3>
    <p>Distance is the straight-line length from the previous position to the current position. The first position has no previous position. Here, p is a position and i is its index.</p>
    <math display="block" aria-label="Distance at position i equals the length of p i minus p i minus 1">
      <msub><mi>d</mi><mi>i</mi></msub><mo>=</mo>
      <msub><mrow><mo>‖</mo><msub><mi>p</mi><mi>i</mi></msub><mo>−</mo><msub><mi>p</mi><mrow><mi>i</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>‖</mo></mrow><mn>2</mn></msub>
    </math>
  `,
  formatSelection: (selection, formatValue) => `distance ${formatValue(selection.value)}.`,
  drawOverlay(selection, xAt, yAt) {
    return makeMetricOverlay("distance", [selection.previous, selection.point], xAt, yAt);
  },
};
