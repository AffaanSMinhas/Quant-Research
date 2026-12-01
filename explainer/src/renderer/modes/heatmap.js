// heatmap — a correlation (or covariance) matrix as a coloured grid.
// render.hm = { labels, matrix, reveal (cells shown, row-major),
//   scale (value that maps to full colour; 1 for correlations), digits }

import { COLORS } from '../draw.js';

const rgba = (hex, a) => {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
};

export default {
  draw(g, { L, c }, pkg) {
    const hm = pkg.render.hm || {};
    const labels = hm.labels || [], m = hm.matrix || [];
    const n = labels.length;
    const scale = hm.scale || 1, digits = hm.digits ?? 2;
    const size = Math.min(L.plotW, L.plotH) * 0.8;
    const cell = size / n;
    const ox = L.padL + (L.plotW - size) / 2 + 30, oy = L.padT + 20;
    const reveal = hm.reveal != null ? hm.reveal : n * n;

    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const idx = i * n + j, v = m[i][j];
        const x = ox + j * cell, y = oy + i * cell;
        const strength = Math.min(1, Math.abs(v) / scale);
        if (idx < reveal) {
          g.rect(x, y, cell - 2, cell - 2, rgba(v >= 0 ? COLORS.green : COLORS.red, strength));
          g.label(x + cell / 2, y + cell / 2, v.toFixed(digits), strength > 0.55 ? '#fff' : c, '600 14px');
        } else {
          g.rect(x, y, cell - 2, cell - 2, 'rgba(23,21,15,0.04)');
        }
        g.ctx.save();
        if (idx === reveal - 1 && reveal < n * n) { g.ctx.strokeStyle = COLORS.amber; g.ctx.lineWidth = 3; }
        else { g.ctx.strokeStyle = c; g.ctx.globalAlpha = 0.12; g.ctx.lineWidth = 1; }
        g.ctx.strokeRect(x, y, cell - 2, cell - 2);
        g.ctx.restore();
      }
    }
    for (let i = 0; i < n; i++) {
      g.label(ox - 14, oy + i * cell + cell / 2, labels[i], c, '700 14px');
      g.label(ox + i * cell + cell / 2, oy - 12, labels[i], c, '700 14px');
    }
  },
};
