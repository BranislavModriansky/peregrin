import { farthestPair } from "./track_geometry.js";
import { makeCompositeOverlay, makeMetricOverlay } from "./track_svg.js";

export default {
  selectionType: "track",
  description: `
    <h3>Straightness</h3>
    <p>Straightness is the greatest distance between any two positions divided by track length.</p>
    <math display="block" aria-label="Straightness equals greatest distance divided by track length">
      <mtext>straightness</mtext><mo>=</mo><mfrac><mtext>greatest distance</mtext><mtext>track length</mtext></mfrac>
    </math>
  `,
  interactionHint: "The solid line shows track 3's length; the dashed line connects its farthest pair. White markers show the endpoints.",
  formatSelection: (selection, formatValue) => `straightness ${formatValue(selection.value)}.`,
  getIssue: (selection) => selection.track.points.length < 2 ? "At least two positions are needed to draw the greatest distance." : null,
  drawOverlay(selection, xAt, yAt) {
    const points = selection.track.points;
    const optionsTrackLength = { firstHollow: false, };
    const optionsGreatestDistance = { endColor: "#ffffff", dashed: true };
    return makeCompositeOverlay("straightness", [
      makeMetricOverlay("track_length", points, xAt, yAt, optionsTrackLength),
      makeMetricOverlay("greatest_distance", farthestPair(points), xAt, yAt, optionsGreatestDistance),
    ]);
  },
};
