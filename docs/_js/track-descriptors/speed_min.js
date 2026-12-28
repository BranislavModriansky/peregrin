import { extremeSteps } from "./track_geometry.js";
import { makeCompositeOverlay, makeMetricOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Minimum speed</h3>
    <p>Minimum speed is the smallest step distance divided by the dataset's time interval.</p>
    <math display="block" aria-label="Minimum speed equals the minimum step distance divided by the time interval">
      <msub><mi>v</mi><mtext>min</mtext></msub><mo>=</mo><mfrac><mrow><munder><mo>min</mo><mi>i</mi></munder><msub><mi>d</mi><mi>i</mi></msub></mrow><mrow><mi>Δ</mi><mi>t</mi></mrow></mfrac>
    </math>
  `,
  interactionHint: "The highlighted step or steps have the minimum speed in track 3. White markers show their endpoints.",
  formatSelection: (selection, formatValue) => `speed min ${formatValue(selection.value)}.`,
  getIssue: (selection) => extremeSteps(selection.track.points, "min").length ? null : "No recorded step distances are available to locate the minimum speed.",
  drawOverlay(selection, xAt, yAt) {
    const steps = extremeSteps(selection.track.points, "min");
    return makeCompositeOverlay("speed_min", steps.map((step) => (
      makeMetricOverlay("speed_min", [step.start, step.end], xAt, yAt, { endColor: "#ffffff" })
    )));
  },
};
