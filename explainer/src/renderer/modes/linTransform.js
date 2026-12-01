// linTransform — a symmetric 2x2 matrix acting on vectors. Generic vectors are
// rotated and stretched; eigenvectors stay on their own line and only stretch.
// The eigenvectors are computed from the matrix, not typed in.
// render.lt = { stage: 'vectors' | 'eigen', matrix: [[a, c], [c, b]] }

import { COLORS, clamp01 } from '../draw.js';
import { apply2, symmetricEigen2 } from '../../maths/linalg.js';

const DEFAULT_MATRIX = [[1.4, 0.5], [0.5, 1.0]];   // symmetric, like a covariance matrix
const FAN = [[1, 0.2], [0.6, 0.9], [-0.3, 1], [1, -0.5]];

export default {
  defaults: { t: 0 },

  // animate the matrix being applied every time a scene starts
  onPlay({ state, target }) { state.t = 0; target.t = 1; },

  draw(g, { L, c }, pkg, state) {
    const lt = pkg.render.lt || {};
    const M = lt.matrix || DEFAULT_MATRIX;
    const t = clamp01(state.t);
    // blend from the identity to M, so t = 0 shows the input and t = 1 the output
    const Mt = [[1 + t * (M[0][0] - 1), t * M[0][1]], [t * M[1][0], 1 + t * (M[1][1] - 1)]];
    const cx = L.padL + L.plotW / 2, cy = L.padT + L.plotH / 2;
    const S = Math.min(L.plotW, L.plotH) * 0.3;
    const P = ([x, y]) => [cx + x * S, cy - y * S];

    for (let k = -2; k <= 2; k++) {
      const [a0, a1] = [P([k, -2.2]), P([k, 2.2])];
      const [b0, b1] = [P([-2.2, k]), P([2.2, k])];
      g.line(a0[0], a0[1], a1[0], a1[1], c, { width: 1, alpha: 0.08 });
      g.line(b0[0], b0[1], b1[0], b1[1], c, { width: 1, alpha: 0.08 });
    }

    if (lt.stage === 'eigen') {
      const { values, vectors } = symmetricEigen2(M[0][0], M[1][1], M[0][1]);
      vectors.forEach((v, i) => {
        const col = i === 0 ? COLORS.amber : COLORS.blue;
        const a = P([v[0] * 2.4, v[1] * 2.4]), b = P([-v[0] * 2.4, -v[1] * 2.4]);
        g.line(a[0], a[1], b[0], b[1], col, { width: 1.5, dash: [7, 5], alpha: 0.35 });
        g.arrow(P([0, 0]), P(apply2(Mt, v)), col, 4);
        const tip = P([v[0] * values[i] * 1.2, v[1] * values[i] * 1.2]);
        g.label(tip[0] + 10, tip[1] - 10, `eigenvector ${i + 1} (λ = ${values[i].toFixed(2)})`, col, '700 13px', 1, 'left');
      });
      g.label(cx, L.padT + 8, 'eigenvectors stay on their line — they only stretch', c, '600 15px');
    } else {
      FAN.forEach((d) => {
        const o = P([0, 0]), b = P(d);
        g.line(o[0], o[1], b[0], b[1], c, { width: 1.5, dash: [4, 4], alpha: 0.25 });
        g.arrow(o, P(apply2(Mt, d)), COLORS.green, 3);
      });
      g.label(cx, L.padT + 8, 'a matrix transforms vectors — most rotate AND stretch', c, '600 15px');
    }
  },
};
