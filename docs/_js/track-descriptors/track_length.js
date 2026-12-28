import { makeMetricOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Track length</h3>
    <p>Track length is the sum of the distances d between consecutive positions, up to the final position n.</p>
    <math display="block" aria-label="Track length is the sum of distances from i equals 1 to n">
      <mi>L</mi><mo>=</mo><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>
      <msub><mi>d</mi><mi>i</mi></msub>
    </math>
  `,
  interactionHint: "The solid line shows track 3's length. White markers show its start and end.",
  formatSelection: (selection, formatValue) => `track length ${formatValue(selection.value)}.`,
  drawOverlay(selection, xAt, yAt) {
    return makeMetricOverlay("track_length", selection.track.points, xAt, yAt, {
      firstHollow: false,
    });
  },
};
