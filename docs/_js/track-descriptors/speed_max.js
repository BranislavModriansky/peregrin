import { extremeSteps } from "./track_geometry.js";
import { makeCompositeOverlay, makeMetricOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Maximum speed</h3>
    <p>Maximum speed is the largest step distance divided by the dataset's time interval.</p>
    <math display="block" aria-label="Maximum speed equals the maximum step distance divided by the time interval">
      <msub><mi>v</mi><mtext>max</mtext></msub><mo>=</mo><mfrac><mrow><munder><mo>max</mo><mi>i</mi></munder><msub><mi>d</mi><mi>i</mi></msub></mrow><mrow><mi>Δ</mi><mi>t</mi></mrow></mfrac>
    </math>
  `,
  interactionHint: "The highlighted step or steps have the maximum speed in track 3. White markers show their endpoints.",
  formatSelection: (selection, formatValue) => `speed max ${formatValue(selection.value)}.`,
  getIssue: (selection) => extremeSteps(selection.track.points, "max").length ? null : "No recorded step distances are available to locate the maximum speed.",
  drawOverlay(selection, xAt, yAt) {
    const steps = extremeSteps(selection.track.points, "max");
    return makeCompositeOverlay("speed_max", steps.map((step) => (
      makeMetricOverlay("speed_max", [step.start, step.end], xAt, yAt, { endColor: "#ffffff" })
    )));
  },
};
