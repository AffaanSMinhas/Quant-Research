// logCount — a value drawn as a stack of ×base multiplications; the log is the
// height of the stack. render.lc = { value, base } or { combine: true, a, b, base }

import { COLORS } from '../draw.js';

export default {
  draw(g, { L, c }, pkg) {
    const lc = pkg.render.lc || {};
    const base = lc.base || 10;
    const baseY = L.padT + L.plotH;
    g.axes(L, c);
    g.axisTitles(L, c, pkg.render.yLabel || 'Value', null);

    function stack(cx, bw, value, col, text) {
      const count = Math.round(Math.log(value) / Math.log(base));
      const segH = (L.plotH * 0.8) / Math.max(count, 1);
      for (let k = 0; k < count; k++) {
        const y0 = baseY - k * segH, y1 = baseY - (k + 1) * segH + 3;
        g.bar(cx, bw, y0, y1, col, c, 0.9);
        g.label(cx, (y0 + y1) / 2, `×${base}`, '#fff', '700 13px');
      }
      g.label(cx, baseY + 22, text, c, '600 14px');
      g.label(cx, baseY - count * segH - 22, `log = ${count}`, col, '700 18px');
      return count;
    }

    if (lc.combine) {
      const bw = L.plotW * 0.1;
      const ca = stack(L.padL + L.plotW * 0.22, bw, lc.a, COLORS.amber, `a = ${lc.a}`);
      const cb = stack(L.padL + L.plotW * 0.5, bw, lc.b, COLORS.blue, `b = ${lc.b}`);
      const xab = L.padL + L.plotW * 0.8;
      stack(xab, bw, lc.a * lc.b, COLORS.green, `a×b = ${lc.a * lc.b}`);
      g.label(xab, L.padT + 10, `${ca} + ${cb} = ${ca + cb}`, c, '700 20px');
    } else {
      stack(L.padL + L.plotW * 0.5, L.plotW * 0.12, lc.value || 1000, COLORS.green, `${lc.value || 1000}`);
    }
  },
};
