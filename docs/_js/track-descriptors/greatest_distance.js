import { farthestPair } from "./track_geometry.js";
import { makeMetricOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Greatest distance</h3>
    <p>The greatest distance is the largest straight-line distance between any two positions in the track.</p>
    <math display="block" aria-label="Greatest distance is the maximum distance between any two track positions">
      <mi>G</mi><mo>=</mo><munder><mo>max</mo><mrow><mi>i</mi><mo>&lt;</mo><mi>j</mi></mrow></munder>
      <msub><mrow><mo>‖</mo><msub><mi>p</mi><mi>j</mi></msub><mo>−</mo><msub><mi>p</mi><mi>i</mi></msub><mo>‖</mo></mrow><mn>2</mn></msub>
    </math>
  `,
  interactionHint: "The dashed line connects the farthest pair in track 3. White markers show the two positions.",
  formatSelection: (selection, formatValue) => `greatest distance ${formatValue(selection.value)}.`,
  getIssue: (selection) => selection.track.points.length < 2 ? "At least two positions are needed to draw the greatest distance." : null,
  drawOverlay(selection, xAt, yAt) {
    return makeMetricOverlay("greatest_distance", farthestPair(selection.track.points), xAt, yAt, {
      dashed: true,
      endColor: "#ffffff",
    });
  },
};
