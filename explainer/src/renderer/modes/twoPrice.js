// twoPrice — the same +1 added to a small and a large price.
// render.two = { small, large }; animated: addSmall, addLarge, proportion.

import { COLORS } from '../draw.js';

const pct = (add, base) => `+${Number(((add / base) * 100).toFixed(1))}%`;

export default {
  defaults: { addSmall: 0, addLarge: 0, proportion: 0 },

  draw(g, { L, c }, pkg, state) {
    const t = pkg.render.two || {};
    const small = t.small ?? 1, large = t.large ?? 8;
    const baseY = L.padT + L.plotH;
    const maxV = (large + 1) * 1.25;
    const Y = (v) => baseY - (v / maxV) * L.plotH;
    g.axes(L, c);
    g.axisTitles(L, c, 'Price', null);

    const xS = L.padL + L.plotW * 0.33, xL = L.padL + L.plotW * 0.66, bw = L.plotW * 0.13;
    g.bar(xS, bw, baseY, Y(small), COLORS.green, c);
    g.bar(xL, bw, baseY, Y(large), COLORS.green, c);
    g.label(xS, baseY + 22, `price ${small}`, c);
    g.label(xL, baseY + 22, `price ${large}`, c);

    const sA = state.addSmall, lA = state.addLarge;
    if (sA > 0.02) {
      g.bar(xS, bw, Y(small), Y(small + sA), COLORS.amber, c, sA);
      g.label(xS, Y(small + sA) - 16, '+1', COLORS.amber, '700 16px', sA);
    }
    if (lA > 0.02) {
      g.bar(xL, bw, Y(large), Y(large + lA), COLORS.amber, c, lA);
      g.label(xL, Y(large + lA) - 16, '+1', COLORS.amber, '700 16px', lA);
    }
    if (state.proportion > 0.02) {
      g.label(xS, Y(small + 1) - 42, pct(1, small), COLORS.amber, '700 20px', state.proportion);
      g.label(xL, Y(large + 1) - 42, pct(1, large), COLORS.amber, '700 20px', state.proportion);
    }
  },
};
