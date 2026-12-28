import { makeCompositeOverlay, makeMetricOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Directionality</h3>
    <p>Directionality is track displacement divided by track length.</p>
    <math display="block" aria-label="Directionality equals track displacement divided by track length">
      <mtext>directionality</mtext><mo>=</mo><mfrac><mtext>track displacement</mtext><mtext>track length</mtext></mfrac>
    </math>
  `,
  interactionHint: "The solid line shows track 3's length; the dashed line shows its displacement. White markers show the start and end.",
  formatSelection: (selection, formatValue) => `directionality ${formatValue(selection.value)}.`,
  drawOverlay(selection, xAt, yAt) {
    const points = selection.track.points;
    const options = { endColor: "#ffffff" };
    return makeCompositeOverlay("directionality", [
      makeMetricOverlay("track_length", points, xAt, yAt, options),
      makeMetricOverlay("track_displacement", [points[0], points[points.length - 1]], xAt, yAt, { ...options, dashed: true }),
    ]);
  },
};
