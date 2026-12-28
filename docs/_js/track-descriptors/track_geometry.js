export function farthestPair(points) {
  let pair = null;
  let maxSquaredDistance = -1;
  for (let i = 0; i < points.length; i += 1) {
    for (let j = i + 1; j < points.length; j += 1) {
      const dx = points[j].x - points[i].x;
      const dy = points[j].y - points[i].y;
      const squaredDistance = dx * dx + dy * dy;
      if (squaredDistance > maxSquaredDistance) {
        maxSquaredDistance = squaredDistance;
        pair = [points[i], points[j]];
      }
    }
  }
  return pair;
}

export function validSteps(points) {
  const steps = [];
  for (let i = 1; i < points.length; i += 1) {
    const distance = points[i].distance;
    if (Number.isFinite(distance)) {
      steps.push({ start: points[i - 1], end: points[i], distance });
    }
  }
  return steps;
}

export function extremeSteps(points, extreme) {
  const steps = validSteps(points);
  if (!steps.length) return [];
  const distance = steps.reduce((value, step) => (
    extreme === "min" ? Math.min(value, step.distance) : Math.max(value, step.distance)
  ), steps[0].distance);
  return steps.filter((step) => step.distance === distance);
}

export function medianSteps(points) {
  const steps = validSteps(points);
  if (!steps.length) return [];
  const distances = steps.map((step) => step.distance).sort((a, b) => a - b);
  const lower = distances[Math.floor((distances.length - 1) / 2)];
  const upper = distances[Math.floor(distances.length / 2)];
  return steps.filter((step) => step.distance === lower || step.distance === upper);
}
