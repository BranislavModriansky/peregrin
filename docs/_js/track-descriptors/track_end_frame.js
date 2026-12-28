import { makePointOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Track end frame</h3>
    <p>The track end frame is the frame of the last position in the track.</p>
    <math display="block" aria-label="End frame is the maximum frame">
      <msub><mi>f</mi><mtext>end</mtext></msub><mo>=</mo><munder><mo>max</mo><mi>i</mi></munder><msub><mi>f</mi><mi>i</mi></msub>
    </math>
  `,
  interactionHint: "The white marker highlights the last position of track 3.",
  formatSelection: (selection, formatValue) => `track end frame ${formatValue(selection.value)}.`,
  drawOverlay(selection, xAt, yAt) {
    const points = selection.track.points;
    return makePointOverlay("track_end_frame", [points[points.length - 1]], xAt, yAt);
  },
};
