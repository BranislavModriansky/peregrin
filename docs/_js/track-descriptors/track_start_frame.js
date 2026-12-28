import { makePointOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Track start frame</h3>
    <p>The track start frame is the frame of the first position in the track.</p>
    <math display="block" aria-label="Start frame is the minimum frame">
      <msub><mi>f</mi><mtext>start</mtext></msub><mo>=</mo><munder><mo>min</mo><mi>i</mi></munder><msub><mi>f</mi><mi>i</mi></msub>
    </math>
  `,
  interactionHint: "The white marker highlights the first position of track 3.",
  formatSelection: (selection, formatValue) => `track start frame ${formatValue(selection.value)}.`,
  drawOverlay(selection, xAt, yAt) {
    return makePointOverlay("track_start_frame", [selection.track.points[0]], xAt, yAt);
  },
};
