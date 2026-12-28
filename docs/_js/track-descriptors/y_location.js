import { makeReferenceOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Y location</h3>
    <p>Y location is the mean y-coordinate of all positions in the track.</p>
    <math display="block" aria-label="Y location is the mean of the y coordinates">
      <mover><mi>y</mi><mo>¯</mo></mover><mo>=</mo><mfrac><mn>1</mn><mi>N</mi></mfrac>
      <munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover><msub><mi>y</mi><mi>i</mi></msub>
    </math>
  `,
  interactionHint: "The dashed horizontal line shows track 3's mean y-coordinate.",
  formatSelection: (selection, formatValue) => `y location ${formatValue(selection.value)}.`,
  drawOverlay(selection, xAt, yAt, plot) {
    const y = yAt(Number(selection.value));
    return makeReferenceOverlay("y_location", plot.left, y, plot.right, y);
  },
};
