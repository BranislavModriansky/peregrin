import { validSteps } from "./track_geometry.js";
import { makeStepOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Speed standard deviation</h3>
    <p>Speed SD is the sample standard deviation of step speeds, using the dataset's time interval. It describes how much the step speeds vary around their mean.</p>
    <math display="block" aria-label="Speed standard deviation is the square root of the sum of squared deviations from mean speed divided by n minus one">
      <msub><mi>s</mi><mi>v</mi></msub><mo>=</mo><msqrt><mfrac>
      <mrow><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover>
      <msup><mrow><mo>(</mo><msub><mi>v</mi><mi>i</mi></msub><mo>−</mo><mover><mi>v</mi><mo>¯</mo></mover><mo>)</mo></mrow><mn>2</mn></msup></mrow>
      <mrow><mi>N</mi><mo>−</mo><mn>1</mn></mrow></mfrac></msqrt>
    </math>
  `,
  interactionHint: "All highlighted steps contribute to speed SD. Thicker lines indicate a larger absolute difference from the mean speed, not whether the step is faster or slower. White markers show the first and last included positions.",
  formatSelection: (selection, formatValue) => `speed sd ${formatValue(selection.value)}.`,
  getIssue: (selection) => validSteps(selection.track.points).length >= 2 ? null : "At least two recorded step distances are needed to show the speed SD's inputs.",
  drawOverlay(selection, xAt, yAt) {
    return makeStepOverlay("speed_sd", validSteps(selection.track.points), xAt, yAt, {
      deviationWidths: true,
    });
  },
};
