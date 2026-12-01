// stats.js — descriptive statistics used by transforms and charts.

export const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

// Population standard deviation (divide by n), matching numpy's np.std default.
export function std(xs) {
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / xs.length);
}

// z-scores: how many standard deviations each value sits from the mean.
export function zscores(xs) {
  const m = mean(xs), s = std(xs) || 1;
  return xs.map((x) => (x - m) / s);
}

// Count values into `bins` equal-width buckets over [lo, hi]. Values outside
// the range are clamped into the edge buckets so nothing silently disappears.
export function binCounts(xs, bins, lo, hi) {
  const width = (hi - lo) / bins;
  const counts = new Array(bins).fill(0);
  for (const x of xs) {
    const i = Math.min(bins - 1, Math.max(0, Math.floor((x - lo) / width)));
    counts[i]++;
  }
  const centres = counts.map((_, i) => lo + width * (i + 0.5));
  return { counts, centres, width };
}
