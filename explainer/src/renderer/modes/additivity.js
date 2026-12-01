// additivity — a short sequence of prices with growth-factor labels.
// render.add = { vals, stepLabel: { txt, col, bar } }

import { COLORS } from '../draw.js';

const colour = (name) => ({ blue: COLORS.blue, red: COLORS.red, green: COLORS.green }[name] || COLORS.amber);

export default {
  draw(g, { L, c }, pkg) {
    const a = pkg.render.add || {};
    const vals = a.vals || [100, 110, 100];
    const baseY = L.padT + L.plotH;
    const maxV = Math.max(...vals) * 1.25;
    const Y = (v) => baseY - (v / maxV) * L.plotH;
    g.axes(L, c);
    g.axisTitles(L, c, 'Price', null);

    const n = vals.length;
    const xs = vals.map((_, i) => L.padL + L.plotW * (0.2 + 0.6 * (n === 1 ? 0.5 : i / (n - 1))));
    const bw = L.plotW * 0.1;
    vals.forEach((v, i) => {
      g.bar(xs[i], bw, baseY, Y(v), COLORS.green, c);
      g.label(xs[i], baseY + 22, String(v), c);
    });
    if (a.stepLabel) {
      const bi = a.stepLabel.bar ?? n - 1;
      g.label(xs[bi], Y(vals[bi]) - 26, a.stepLabel.txt, colour(a.stepLabel.col), '700 20px');
    }
  },
};
