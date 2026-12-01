// pctDerive — one bar showing new value ÷ old value, with guide lines.
// render.pd = { old, new, showNew, showOld, showResult, startLine }

import { COLORS } from '../draw.js';

export default {
  draw(g, { L, c }, pkg) {
    const pd = pkg.render.pd || {};
    const oldV = pd.old ?? 100, newV = pd.new ?? 110;
    const baseY = L.padT + L.plotH;
    const maxV = Math.max(oldV, newV) * 1.35;
    const Y = (v) => baseY - (v / maxV) * L.plotH;
    const cx = L.padL + L.plotW * 0.5, bw = L.plotW * 0.14;
    const half = L.padL + L.plotW * 0.5;

    g.axes(L, c);
    g.axisTitles(L, c, 'Price', null);

    const grows = newV >= oldV;
    g.bar(cx, bw, baseY, Y(Math.min(oldV, newV)), COLORS.green, c);
    if (pd.showNew) {
      // the move itself: amber when it rises, blue when it falls
      g.bar(cx, bw, Y(oldV), Y(newV), grows ? COLORS.amber : COLORS.blue, c, grows ? 1 : 0.35);
      const col = grows ? COLORS.amber : COLORS.blue;
      g.line(L.padL, Y(newV), half, Y(newV), col, { width: 1.5, dash: [6, 5] });
      g.label(cx, Y(Math.max(oldV, newV)) - 18, `new value = ${newV}`, col, '700 15px');
    }
    if (pd.showOld) {
      g.line(L.padL, Y(oldV), half, Y(oldV), COLORS.blue, { width: 1.5, dash: [6, 5] });
      g.label(cx + bw, Y(oldV) + 16, `old value = ${oldV}`, COLORS.blue, '700 15px');
    }
    g.label(cx, baseY + 22, String(oldV), c);

    if (pd.showResult) {
      const change = Math.round(((newV - oldV) / oldV) * 1000) / 10;
      g.label(cx + bw * 1.4, Y(newV) + 20, `${change >= 0 ? '+' : ''}${change}%`, c, '700 22px');
    }
    if (pd.startLine != null) {
      g.line(L.padL, Y(pd.startLine), L.padL + L.plotW, Y(pd.startLine), c, { width: 1.5, dash: [5, 5], alpha: 0.5 });
      g.label(half + bw, Y(pd.startLine) - 12, `start = ${pd.startLine}`, c, '600 14px');
    }
  },
};
