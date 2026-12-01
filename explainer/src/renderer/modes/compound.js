// compound — £1 growing 100% a year, compounded in n steps; the result climbs
// towards e as n grows. render.cmp = { n }

import { COLORS } from '../draw.js';

export default {
  draw(g, { L, c }, pkg) {
    const n = (pkg.render.cmp && pkg.render.cmp.n) || 1;
    const result = Math.pow(1 + 1 / n, n);
    const baseY = L.padT + L.plotH;
    const Y = (v) => baseY - (v / 3) * L.plotH;   // e ≈ 2.718, so 3 fits
    g.axes(L, c);
    g.axisTitles(L, c, 'Value of £1', 'Through the year');

    const eY = Y(Math.E);
    g.line(L.padL, eY, L.padL + L.plotW, eY, COLORS.amber, { width: 1.5, dash: [6, 5] });
    g.label(L.padL + L.plotW - 30, eY - 14, 'e ≈ 2.718', COLORS.amber, '700 16px');

    // each compounding period is one step of the staircase
    const x0 = L.padL + L.plotW * 0.15, stepW = (L.plotW * 0.7) / n;
    const pts = [[x0, Y(1)]];
    let val = 1;
    for (let k = 0; k < n; k++) {
      val *= 1 + 1 / n;
      pts.push([x0 + (k + 1) * stepW, Y(val)]);
    }
    g.polyline(pts, COLORS.green, { width: 3 });
    g.label(L.padL + L.plotW * 0.5, L.padT + 6,
      `${n} period${n > 1 ? 's' : ''}: £1 → £${result.toFixed(4)}`, c, '700 20px');
  },
};
