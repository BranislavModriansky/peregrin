import { makeReferenceOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>X location</h3>
    <p>X location is the mean x-coordinate of all positions in the track.</p>
    <math display="block" aria-label="X location is the mean of the x coordinates">
      <mover><mi>x</mi><mo>¯</mo></mover><mo>=</mo><mfrac><mn>1</mn><mi>N</mi></mfrac>
      <munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover><msub><mi>x</mi><mi>i</mi></msub>
    </math>
  `,
  interactionHint: "The dashed vertical line shows track 3's mean x-coordinate.",
  formatSelection: (selection, formatValue) => `x location ${formatValue(selection.value)}.`,
  drawOverlay(selection, xAt, yAt, plot) {
    const x = xAt(Number(selection.value));
    return makeReferenceOverlay("x_location", x, plot.top, x, plot.bottom);
  },
};
