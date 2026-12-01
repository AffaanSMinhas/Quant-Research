// pcaCloud — a cloud of daily (A, B) return pairs, levelled by σ and rotated
// onto its principal axes. The principal axis is computed from the dots that
// are actually drawn, so the line always sits along the cloud.
//
// render.p3 = { rho, sigA, sigB, n,
//   stage: 'pair' | 'raw' | 'level' | 'tilt' | 'rotate',
//   scale: 'raw' | 'standard'   (default: raw for pair/raw, standard otherwise),
//   grow: animate the dots accumulating, pc2: also draw the second component }

import { COLORS, clamp01 } from '../draw.js';
import { correlatedPairs } from '../../maths/random.js';
import { covariance2, symmetricEigen2, rotate2 } from '../../maths/linalg.js';
import { std } from '../../maths/stats.js';

function cloud(p) {
  const pairs = correlatedPairs(p.n ?? 130, p.rho ?? 0.8, 999);
  const scale = p.scale || (p.stage === 'pair' || p.stage === 'raw' ? 'raw' : 'standard');
  let pts = pairs.map(([a, b]) => [a * (p.sigA ?? 1), b * (p.sigB ?? 1)]);
  if (scale === 'standard') {
    const sx = std(pts.map((q) => q[0])), sy = std(pts.map((q) => q[1]));
    pts = pts.map(([x, y]) => [x / sx, y / sy]);
  }
  const { a, b, c } = covariance2(pts);
  return { pts, scale, eig: symmetricEigen2(a, b, c) };
}

export default {
  defaults: { grow: 1, rot: 0 },

  onPlay({ state, target, memo }, pkg) {
    const p = pkg.render.p3 || {};
    if (p.grow) { state.grow = 0; target.grow = 1; } else { state.grow = 1; target.grow = 1; }
    const continuing = memo.lastStage === 'rotate' && p.stage === 'rotate';
    if (p.stage === 'rotate') { state.rot = continuing ? 1 : 0; target.rot = 1; }
    else { state.rot = 0; target.rot = 0; }
    memo.lastStage = p.stage;
  },

  draw(g, { L }, pkg, state) {
    const p = pkg.render.p3 || {};
    const { pts, scale, eig } = cloud(p);
    const cx = L.padL + L.plotW / 2, cy = L.padT + L.plotH / 2 + 30;
    const reach = 3 * Math.max(p.sigA ?? 1, p.sigB ?? 1, 1);
    const S = (Math.min(L.plotW, L.plotH) * 0.46) / reach;
    const P = ([x, y]) => [cx + x * S, cy - y * S];
    const theta = eig.angle;
    const rot = clamp01(state.rot);

    // axes of the original coordinates
    const axLen = reach * 0.85;
    const isStandard = scale === "standard";
    g.arrow(P([0, 0]), P([axLen, 0]), COLORS.amber, 3);
    g.arrow(P([0, 0]), P([0, axLen]), COLORS.blue, 3);
    g.label(P([axLen, 0])[0] + 14, P([axLen, 0])[1] + 18, isStandard ? 'A ÷ σA' : 'A return', COLORS.amber, '700 15px', 1, 'left');
    g.label(P([0, axLen])[0], P([0, axLen])[1] - 14, isStandard ? 'B ÷ σB' : 'B return', COLORS.blue, '700 15px');

    const shown = (q) => rotate2(q, -theta * rot);

    if (p.stage === 'pair') {
      const q = P(shown(pts[7]));
      const footA = P([pts[7][0], 0]), footB = P([0, pts[7][1]]);
      g.line(q[0], q[1], footA[0], footA[1], COLORS.amber, { width: 2.5, dash: [4, 3] });
      g.line(q[0], q[1], footB[0], footB[1], COLORS.blue, { width: 2.5, dash: [4, 3] });
      g.dot(q[0], q[1], 7, COLORS.green);
      g.label(q[0], q[1] - 16, 'one day', COLORS.ink, '700 13px');
      return;
    }

    if (p.stage === 'tilt' || p.stage === 'rotate') {
      const ang = theta * (1 - rot);
      const len = reach * 0.95;
      const a = P([Math.cos(ang) * len, Math.sin(ang) * len]), b = P([-Math.cos(ang) * len, -Math.sin(ang) * len]);
      g.line(b[0], b[1], a[0], a[1], COLORS.green, { width: 3.5, dash: [9, 5] });
      g.label(a[0] + 8, a[1] - 10, 'PC1', COLORS.green, '700 14px', 1, 'left');
      if (p.pc2) {
        const perp = ang + Math.PI / 2, l2 = len * 0.55;
        const qa = P([Math.cos(perp) * l2, Math.sin(perp) * l2]), qb = P([-Math.cos(perp) * l2, -Math.sin(perp) * l2]);
        g.line(qb[0], qb[1], qa[0], qa[1], COLORS.blue, { width: 3, dash: [7, 4] });
        g.label(qa[0] + 8, qa[1], 'PC2', COLORS.blue, '700 14px', 1, 'left');
      }
    }

    const count = Math.floor(pts.length * clamp01(state.grow));
    for (let i = 0; i < count; i++) {
      const [x, y] = P(shown(pts[i]));
      g.dot(x, y, 3.6, COLORS.green, 0.72);
    }
  },
};
