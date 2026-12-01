// scatter — two assets' returns plotted against each other, one dot per day.
// render.sc2 = { rho (generator setting), n, label1, label2, colorAxes,
//   showLabel   (prints the sample correlation of the dots actually drawn),
//   devDot: i   (highlight one day and draw its two deviations),
//   products    (colour every dot by the sign of its deviation product),
//   product1: i (shade one day's signed product rectangle) }

import { COLORS } from '../draw.js';
import { correlatedPairs } from '../../maths/random.js';
import { covariance2 } from '../../maths/linalg.js';

export default {
  draw(g, { L, c }, pkg) {
    const s = pkg.render.sc2 || {};
    const rho = s.rho ?? 0.6, n = s.n ?? 80;
    const size = Math.min(L.plotW, L.plotH) * 0.86;
    const ox = L.padL + (L.plotW - size) / 2, oy = L.padT + (L.plotH - size) / 2;
    const cxm = ox + size / 2, cym = oy + size / 2;
    const A = COLORS.amber, B = COLORS.blue;

    g.polyline([[ox, oy], [ox, oy + size], [ox + size, oy + size]], c, { width: 2.5 });
    g.line(cxm, oy, cxm, oy + size, s.colorAxes ? A : c, { width: 1.5, alpha: s.colorAxes ? 0.55 : 0.25 });
    g.line(ox, cym, ox + size, cym, s.colorAxes ? B : c, { width: 1.5, alpha: s.colorAxes ? 0.55 : 0.25 });
    g.label(cxm, oy + size + 22, s.label1 || 'Asset A return', s.colorAxes ? A : c, '700 15px');
    g.ctx.save(); g.ctx.translate(ox - 22, cym); g.ctx.rotate(-Math.PI / 2);
    g.label(0, 0, s.label2 || 'Asset B return', s.colorAxes ? B : c, '700 15px');
    g.ctx.restore();
    if (s.colorAxes) {
      g.label(cxm + 34, oy + size - 6, 'meanA', A, '600 12px');
      g.label(ox + 34, cym - 10, 'meanB', B, '600 12px');
    }

    const pts = correlatedPairs(n, rho, 12345);
    const PX = (a) => cxm + a * size * 0.14, PY = (b) => cym - b * size * 0.14;
    const focus = s.devDot ?? s.product1;

    pts.forEach(([a, b], i) => {
      let col = COLORS.green, alpha = 0.7;
      if (s.products) { col = a * b >= 0 ? COLORS.green : COLORS.red; alpha = 0.8; }
      if (focus != null) alpha = i === focus ? 1 : 0.15;
      g.dot(PX(a), PY(b), 4.5, col, alpha);
    });

    if (focus != null && pts[focus]) {
      const [a, b] = pts[focus];
      const px = PX(a), py = PY(b);
      g.line(cxm, py, px, py, A, { width: 3 });
      g.label((cxm + px) / 2, py - 12, 'A−meanA', A, '700 13px');
      g.line(px, cym, px, py, B, { width: 3 });
      g.label(px + 44, (cym + py) / 2, 'B−meanB', B, '700 13px');
      if (s.product1 != null) {
        const col = a * b >= 0 ? COLORS.green : COLORS.red;
        g.rect(Math.min(cxm, px), Math.min(cym, py), Math.abs(px - cxm), Math.abs(py - cym), col, 0.18);
        g.label((cxm + px) / 2, (cym + py) / 2, a * b >= 0 ? '+ product' : '− product', col, '700 14px');
      }
    }
    if (s.showLabel) {
      // report the correlation these dots actually have, not the generator's setting
      const { a, b, c: cov } = covariance2(pts);
      g.label(cxm, oy - 6, `correlation ρ = ${(cov / Math.sqrt(a * b)).toFixed(2)}`, COLORS.amber, '700 20px');
    }
  },
};
