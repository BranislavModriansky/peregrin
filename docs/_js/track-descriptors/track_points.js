import { makePointOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Track points</h3>
    <p>Track points is the number of recorded positions in the track.</p>
    <math display="block" aria-label="Track points equals the number of positions">
      <mi>N</mi><mo>=</mo><mrow><mo>|</mo><mtext>track positions</mtext><mo>|</mo></mrow>
    </math>
  `,
  interactionHint: "The filled markers highlight all positions of track 3.",
  formatSelection: (selection, formatValue) => `track points ${formatValue(selection.value)}.`,
  drawOverlay(selection, xAt, yAt) {
    return makePointOverlay("track_points", selection.track.points, xAt, yAt, {
      firstHollow: false,
    });
  },
};
