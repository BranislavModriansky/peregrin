import { validSteps } from "./track_geometry.js";
import { makeStepOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Mean speed</h3>
    <p>Mean speed is the average of the recorded step distances divided by the dataset's time interval.</p>
    <math display="block" aria-label="Mean speed equals the mean step distance divided by the time interval">
      <mover><mi>v</mi><mo>¯</mo></mover><mo>=</mo><mfrac><mrow><mover><mi>d</mi><mo>¯</mo></mover></mrow><mrow><mi>Δ</mi><mi>t</mi></mrow></mfrac>
    </math>
  `,
  interactionHint: "All highlighted steps contribute to the mean; they do not each have the mean speed. White markers show the first and last included positions.",
  formatSelection: (selection, formatValue) => `speed mean ${formatValue(selection.value)}.`,
  getIssue: (selection) => validSteps(selection.track.points).length ? null : "No recorded step distances are available to show the mean speed's inputs.",
  drawOverlay(selection, xAt, yAt) {
    return makeStepOverlay("speed_mean", validSteps(selection.track.points), xAt, yAt);
  },
};
