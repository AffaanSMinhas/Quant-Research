// linalg.js — the small amount of linear algebra the charts need.

// Eigen-decomposition of a symmetric 2x2 matrix [[a, c], [c, b]].
// Returns eigenvalues in descending order with matching unit eigenvectors.
// By the spectral theorem the eigenvalues are real and the vectors orthogonal.
export function symmetricEigen2(a, b, c) {
  const half = (a + b) / 2;
  const disc = Math.sqrt(((a - b) / 2) ** 2 + c * c);
  const l1 = half + disc, l2 = half - disc;
  // Angle of the first eigenvector: tan(2θ) = 2c / (a − b).
  const theta = 0.5 * Math.atan2(2 * c, a - b);
  const v1 = [Math.cos(theta), Math.sin(theta)];
  const v2 = [-Math.sin(theta), Math.cos(theta)];
  return { values: [l1, l2], vectors: [v1, v2], angle: theta };
}

// Sample covariance matrix entries (a = var x, b = var y, c = cov xy) of points.
export function covariance2(points) {
  const n = points.length;
  let mx = 0, my = 0;
  for (const [x, y] of points) { mx += x; my += y; }
  mx /= n; my /= n;
  let a = 0, b = 0, c = 0;
  for (const [x, y] of points) {
    a += (x - mx) ** 2; b += (y - my) ** 2; c += (x - mx) * (y - my);
  }
  return { a: a / n, b: b / n, c: c / n, mean: [mx, my] };
}

export const apply2 = (M, [x, y]) => [M[0][0] * x + M[0][1] * y, M[1][0] * x + M[1][1] * y];

export const rotate2 = ([x, y], angle) => {
  const ca = Math.cos(angle), sa = Math.sin(angle);
  return [x * ca - y * sa, x * sa + y * ca];
};
