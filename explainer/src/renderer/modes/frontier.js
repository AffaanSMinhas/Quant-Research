// frontier — portfolios as (risk, return) points and the efficient frontier.
// The geometry comes precomputed in the 'frontier' dataset (see
// scenes/build_scenes.py): a cloud of random long-only mixes, the frontier
// split into efficient and inefficient branches, the minimum-variance and
// maximum-Sharpe points, and the single assets.
// render.fr = { showCloud, showCurve, showAssets, highlight: 'min' | 'best' }

import { COLORS } from '../draw.js';

const pct = (v) => `${Math.round(v * 100)}%`;

export default {
  draw(g, { L, c }, pkg) {
    const f = pkg.render.fr || {};
    const d = pkg.raw;
    const all = [...d.cloud, ...d.efficient, ...d.inefficient, ...d.assets.map((a) => [a.risk, a.ret])];
    const rLo = Math.min(...all.map((p) => p[0])) * 0.9, rHi = Math.max(...all.map((p) => p[0])) * 1.05;
    const mLo = Math.min(...all.map((p) => p[1])) * 0.9, mHi = Math.max(...all.map((p) => p[1])) * 1.06;
    const baseY = L.padT + L.plotH;
    const X = (r) => L.padL + ((r - rLo) / (rHi - rLo)) * L.plotW;
    const Y = (m) => baseY - ((m - mLo) / (mHi - mLo)) * L.plotH;
    const XY = ([r, m]) => [X(r), Y(m)];

    g.axes(L, c);
    g.axisTitles(L, c, 'Expected return (a year)', 'Risk: volatility σ (a year)', 18);
    for (const r of [0.1, 0.15, 0.2]) if (r > rLo && r < rHi) g.label(X(r), baseY + 18, pct(r), c, '600 13px');
    for (const m of [0.06, 0.1, 0.14]) if (m > mLo && m < mHi) g.label(L.padL - 22, Y(m), pct(m), c, '600 13px');

    if (f.showCloud) d.cloud.forEach(([r, m]) => g.dot(X(r), Y(m), 3, COLORS.green, 0.35));

    if (f.showCurve) {
      g.polyline(d.inefficient.map(XY), COLORS.amber, { width: 2.5, dash: [7, 6], alpha: 0.8 });
      g.polyline(d.efficient.map(XY), COLORS.amber, { width: 4 });
      const top = d.efficient[d.efficient.length - 1];
      g.label(X(top[0]) - 12, Y(top[1]) - 22, 'efficient frontier', COLORS.amber, '700 15px', 1, 'right');
    }

    if (f.showCurve || f.showAssets) {
      d.assets.forEach((a) => {
        g.dot(X(a.risk), Y(a.ret), 6, c);
        g.label(X(a.risk) + 12, Y(a.ret), `100% ${a.name}`, c, '600 13px', 1, 'left');
      });
    }

    if (f.highlight === 'min') {
      const p = d.minVar;
      g.dot(X(p.risk), Y(p.ret), 8, COLORS.blue);
      g.label(X(p.risk) + 14, Y(p.ret) + 22, `minimum variance: σ = ${pct(p.risk)}`, COLORS.blue, '700 14px', 1, 'left');
    }
    if (f.highlight === 'best') {
      const p = d.maxSharpe;
      g.dot(X(p.risk), Y(p.ret), 8, COLORS.red);
      g.label(X(p.risk) - 12, Y(p.ret) - 18, `max Sharpe (0% risk-free): ${(p.ret / p.risk).toFixed(2)}`, COLORS.red, '700 14px', 1, 'right');
    }
  },
};
