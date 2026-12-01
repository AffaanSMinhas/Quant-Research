// histogram — what a distribution is.
//   Dice (render.hist.values + categories):
//     stacked: false  rolls in time order, each dot at its total (just noise)
//     stacked: true   the same rolls stacked by value: the distribution
//   Continuous (no values): the scene's data (pkg.result) binned into
//     hist.bins buckets over hist.range, with optional overlays:
//     showMean, meanLabel, showSigma (±σ bracket), tails + tailK (shaded beyond ±kσ)

import { COLORS } from '../draw.js';
import { binCounts } from '../../maths/stats.js';

function scatterOverTime(g, L, c, h) {
  const values = h.values, cats = h.categories;
  const baseY = L.padT + L.plotH;
  const lo = Math.min(...cats), hi = Math.max(...cats);
  const Yv = (v) => baseY - ((v - lo) / (hi - lo || 1)) * (L.plotH * 0.9);
  const Xt = (i) => L.padL + ((i + 0.5) / values.length) * L.plotW;
  g.axes(L, c);
  g.axisTitles(L, c, 'Dice total', 'Roll number (in order)');
  values.forEach((v, i) => g.dot(Xt(i), Yv(v), 6, COLORS.green, 0.9));
}

function stackedDice(g, L, c, h) {
  const cats = h.categories;
  const counts = cats.map((cat) => h.values.filter((v) => v === cat).length);
  const maxCount = Math.max(1, ...counts);
  const baseY = L.padT + L.plotH;
  const slotW = L.plotW / cats.length;
  const cx = (i) => L.padL + slotW * (i + 0.5);
  const unit = (L.plotH * 0.82) / maxCount;
  g.axes(L, c);
  g.axisTitles(L, c, h.countLabel || 'How often', h.xLabel || 'Dice total');
  cats.forEach((cat, i) => {
    g.label(cx(i), baseY + 20, String(cat), c, '600 15px');
    for (let k = 0; k < counts[i]; k++) {
      g.bar(cx(i), slotW * 0.7, baseY - k * unit, baseY - (k + 1) * unit + 4, COLORS.green, c, 0.92);
    }
    if (counts[i] > 0) g.label(cx(i), baseY - counts[i] * unit - 16, String(counts[i]), COLORS.green, '700 16px');
  });
}

function binned(g, L, c, h, values) {
  const [lo, hi] = h.range;
  const { counts, centres } = binCounts(values, h.bins, lo, hi);
  const baseY = L.padT + L.plotH;
  const slotW = L.plotW / counts.length;
  const unit = (L.plotH * 0.82) / Math.max(1, ...counts);
  const Xv = (v) => L.padL + ((v - lo) / (hi - lo)) * L.plotW;
  const fmt = h.ticks === 'pct' ? (v) => `${(v * 100).toFixed(1)}%` : (v) => v.toFixed(1);

  g.axes(L, c);
  g.axisTitles(L, c, h.countLabel || 'How often', h.xLabel || 'Value');

  if (h.tails) {
    const loT = Xv(h.mean - h.tailK * h.sigma), hiT = Xv(h.mean + h.tailK * h.sigma);
    g.rect(L.padL, L.padT, loT - L.padL, L.plotH, COLORS.red, 0.14);
    g.rect(hiT, L.padT, L.padL + L.plotW - hiT, L.plotH, COLORS.red, 0.14);
    g.label(hiT + 8, L.padT + 14, `beyond ${h.tailK}σ`, COLORS.red, '700 14px', 1, 'left');
  }

  counts.forEach((n, i) => {
    if (n > 0) g.bar(L.padL + slotW * (i + 0.5), slotW, baseY, baseY - n * unit, COLORS.green, c, 0.9);
  });

  if (h.showMean) {
    g.line(Xv(h.mean), L.padT, Xv(h.mean), baseY, COLORS.amber, { width: 2.5 });
    g.label(Xv(h.mean), L.padT - 6, h.meanLabel || 'mean', COLORS.amber, '700 16px');
  }
  if (h.showSigma) {
    const y = L.padT + 30, a = Xv(h.mean - h.sigma), b = Xv(h.mean + h.sigma);
    g.line(a, y, b, y, COLORS.blue, { width: 2.5 });
    g.line(a, y - 7, a, y + 7, COLORS.blue, { width: 2.5 });
    g.line(b, y - 7, b, y + 7, COLORS.blue, { width: 2.5 });
    g.label((a + Xv(h.mean)) / 2, y - 16, '−σ', COLORS.blue, '700 17px');
    g.label((b + Xv(h.mean)) / 2, y - 16, '+σ', COLORS.blue, '700 17px');
  }
  [0, Math.floor(counts.length / 2), counts.length - 1].forEach((i) =>
    g.label(L.padL + slotW * (i + 0.5), baseY + 20, fmt(centres[i]), c, '600 13px'));
  g.label(L.padL + L.plotW, L.padT - 20, `${values.length.toLocaleString('en-GB')} days`, c, '600 13px', 0.6, 'right');
}

export default {
  draw(g, { L, c }, pkg) {
    const h = pkg.render.hist || {};
    if (h.values) return h.stacked ? stackedDice(g, L, c, h) : scatterOverTime(g, L, c, h);
    return binned(g, L, c, h, pkg.result);
  },
};
