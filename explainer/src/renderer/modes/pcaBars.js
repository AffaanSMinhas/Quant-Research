// pcaBars — share of total variance explained by each principal component.
// render.pcb = { values (fractions summing to 1), labels, caption }

import { COLORS } from '../draw.js';

const PALETTE = [COLORS.amber, COLORS.blue, COLORS.green];

export default {
  draw(g, { L, c }, pkg) {
    const pcb = pkg.render.pcb || {};
    const vals = pcb.values || [], labels = pcb.labels || [];
    const baseY = L.padT + L.plotH;
    const slotW = L.plotW / vals.length;
    g.axes(L, c);
    g.axisTitles(L, c, 'Variance explained', null, 18);
    vals.forEach((v, i) => {
      const cx = L.padL + slotW * (i + 0.5);
      const col = PALETTE[Math.min(i, PALETTE.length - 1)];
      const h = v * L.plotH * 0.85;
      g.bar(cx, slotW * 0.5, baseY, baseY - h, col, c, 0.9);
      g.label(cx, baseY - h - 16, `${Math.round(v * 100)}%`, col, '700 18px');
      g.label(cx, baseY + 20, labels[i], c, '600 15px');
    });
    if (pcb.caption) g.label(L.padL + L.plotW, L.padT - 20, pcb.caption, c, 'italic 600 14px', 0.65, 'right');
  },
};
