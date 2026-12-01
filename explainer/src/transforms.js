// transforms.js — pure maths. Each transform is (data, params) -> result.
// Knows nothing about scenes, canvases or rendering. To add an operation,
// add a function here; nothing else needs to change.

import { zscores } from './maths/stats.js';

export const transforms = {
  // identity: the data unchanged (scenes that show raw material)
  none: (data) => data.slice(),

  // change from one step to the next; d[0] = 0 (no predecessor)
  difference: (prices) => prices.map((p, i) => (i === 0 ? 0 : p - prices[i - 1])),

  // ln(p_t / p_{t-1}) — the difference of log-prices; r[0] = 0
  logReturn: (prices) => prices.map((p, i) => (i === 0 ? 0 : Math.log(p / prices[i - 1]))),

  // ln of each price (shows that log-return = difference of log-price)
  logPrice: (prices) => prices.map((p) => Math.log(p)),

  // (x − mean) / σ for every value
  zscore: (values) => zscores(values),
};

// Resolve a transform by name. Unknown names are an authoring error.
export function applyTransform(name, data, params) {
  const fn = transforms[name || 'none'];
  if (!fn) throw new Error(`Unknown transform "${name}"`);
  return Array.isArray(data) ? fn(data, params) : data;
}
