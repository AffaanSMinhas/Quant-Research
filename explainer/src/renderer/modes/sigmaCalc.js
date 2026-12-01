// sigmaCalc — standard deviation built step by step on a few returns.
// render.sc = { values, step: 'dev' | 'sq' | 'avg' | 'root' }
// Uses the population formula (divide by n), as the narration says.

import { COLORS } from '../draw.js';
import { mean } from '../../maths/stats.js';

export default {
  draw(g, { L, c }, pkg) {
    const sc = pkg.render.sc || {};
    const vals = sc.values || [];
    const m = sc.mean ?? mean(vals);
    const step = sc.step || 'dev';
    const devs = vals.map((v) => v - m);
    const maxAbs = Math.max(...devs.map(Math.abs), 1e-6);
    const baseY = L.padT + L.plotH, midY = baseY - L.plotH * 0.5;
    const slotW = L.plotW / vals.length;
    const cx = (i) => L.padL + slotW * (i + 0.5);
    const Yd = (d) => midY - (d / maxAbs) * (L.plotH * 0.32);

    g.axes(L, c);
    g.line(L.padL, midY, L.padL + L.plotW, midY, COLORS.amber, { width: 2, dash: [5, 4] });
    g.label(L.padL + 40, midY - 14, 'mean', COLORS.amber, '700 15px');

    devs.forEach((d, i) => {
      if (step === 'dev') {
        const col = d >= 0 ? COLORS.green : COLORS.red;
        g.line(cx(i), midY, cx(i), Yd(d), col, { width: 3 });
        g.dot(cx(i), Yd(d), 5, col);
        g.label(cx(i), Yd(d) + (d >= 0 ? -16 : 16), d.toFixed(4), c, '600 13px');
      } else if (step === 'sq') {
        const hgt = ((d * d) / (maxAbs * maxAbs)) * (L.plotH * 0.5);
        g.bar(cx(i), slotW * 0.5, midY, midY - hgt, COLORS.blue, c, 0.85);
        g.label(cx(i), midY - hgt - 12, `${(d * d * 1e4).toFixed(2)}×10⁻⁴`, COLORS.blue, '600 12px');
      }
    });

    if (step === 'avg' || step === 'root') {
      const variance = devs.reduce((a, d) => a + d * d, 0) / vals.length;
      const sigma = Math.sqrt(variance);
      const avgH = L.plotH * 0.3;
      g.bar(L.padL + L.plotW * 0.5, slotW * 0.6, midY, midY - avgH, COLORS.blue, c, 0.85);
      const text = step === 'avg'
        ? `average = variance = ${(variance * 1e4).toFixed(2)}×10⁻⁴`
        : `√variance = σ = ${sigma.toFixed(4)}`;
      g.label(L.padL + L.plotW * 0.5, midY - avgH - 16, text, step === 'root' ? COLORS.blue : c, '700 16px');
    }
    g.axisTitles(L, c, 'Deviation from mean', 'Five sample returns');
  },
};
