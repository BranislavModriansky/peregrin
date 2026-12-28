import { medianSteps } from "./track_geometry.js";
import { makeCompositeOverlay, makeMetricOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Median speed</h3>
    <p>Median speed is the median step distance divided by the dataset's time interval. For an even number of steps, the two middle speeds are averaged.</p>
    <math display="block" aria-label="Median speed equals the median step distance divided by the time interval">
      <msub><mi>v</mi><mtext>median</mtext></msub><mo>=</mo>
      <mfrac><mrow><mi>median</mi><mo>(</mo><msub><mi>d</mi><mi>i</mi></msub><mo>)</mo></mrow><mrow><mi>Δ</mi><mi>t</mi></mrow></mfrac>
    </math>
  `,
  interactionHint: "The highlighted steps have the middle speed or speeds, including ties. When the two middle speeds differ, their average is the median. White markers show the step endpoints.",
  formatSelection: (selection, formatValue) => `speed median ${formatValue(selection.value)}.`,
  getIssue: (selection) => medianSteps(selection.track.points).length ? null : "No recorded step distances are available to locate the median speed.",
  drawOverlay(selection, xAt, yAt) {
    return makeCompositeOverlay("speed_median", medianSteps(selection.track.points).map((step) => (
      makeMetricOverlay("speed_median", [step.start, step.end], xAt, yAt, { endColor: "#ffffff" })
    )));
  },
};
