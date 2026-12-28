import { makeMetricOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Track displacement</h3>
    <p>Track displacement is the straight-line distance from the first position p₀ to the final position pₙ.</p>
    <math display="block" aria-label="Displacement equals the length of the final position minus the initial position">
      <mi>D</mi><mo>=</mo><msub><mrow><mo>‖</mo><msub><mi>p</mi><mi>n</mi></msub><mo>−</mo><msub><mi>p</mi><mn>0</mn></msub><mo>‖</mo></mrow><mn>2</mn></msub>
    </math>
  `,
  interactionHint: "The dashed line shows track 3's displacement. White markers show its start and end.",
  formatSelection: (selection, formatValue) => `track displacement ${formatValue(selection.value)}.`,
  drawOverlay(selection, xAt, yAt) {
    const points = selection.track.points;
    return makeMetricOverlay("track_displacement", [points[0], points[points.length - 1]], xAt, yAt, {
      dashed: true,
      endColor: "#ffffff",
    });
  },
};
