// series — the default mode: a price series drawn as a line and/or bars, which
// can collapse into its differences (the "ripple") and stream right to left.

import { COLORS, clamp01, lerp, mix } from '../draw.js';

const STREAM_SPEED = 0.012; // bars per 60 Hz frame

// Price and difference views use two fixed coordinate systems. Each bar's
// screen geometry is interpolated between them (never the ranges themselves),
// which keeps the transition free of jumps.
function scales(L, price, diff) {
  const pLo = Math.min(...price), pHi = Math.max(...price);
  const pSpan = (pHi - pLo) || 1;
  const pYlo = pLo - pSpan * 0.16, pYhi = pHi + pSpan * 0.16;
  const dm = Math.max(1e-6, ...diff.map(Math.abs));
  const dYlo = -dm * 1.3, dYhi = dm * 1.3;
  const baseY = L.padT + L.plotH;
  const Yp = (v) => L.padT + (1 - (v - pYlo) / (pYhi - pYlo)) * L.plotH;
  const Yd = (v) => L.padT + (1 - (v - dYlo) / (dYhi - dYlo)) * L.plotH;
  return { Yp, Yd, baseY };
}

function windowStart(state, memo, len, n) {
  const streaming = state.stream > 0.5 && len > n;
  const startF = streaming ? memo.offset % (len - n) : 0;
  const i0 = Math.floor(startF);
  return { i0, frac: startF - i0 };
}

function drawBars(g, L, c, price, diff, S, state, memo, { window, pick }) {
  const n = Math.min(price.length, window || price.length);
  const { i0, frac } = windowStart(state, memo, price.length, n);
  const gap = L.plotW / n, bw = gap * 0.86;
  const cxAt = (k) => L.padL + gap * (k - frac + 0.5);

  g.clipped(L, () => {
    for (let k = 0; k <= n; k++) {
      const idx = Math.min(price.length - 1, i0 + k);

      // ripple: bars move to the zero-line coordinates one after another
      const rev = state.diffAll > 0.001 ? clamp01((state.diffAll - (k / n) * 0.8) / 0.2) : 0;
      const pTop = S.Yp(price[idx]), pBase = S.baseY;
      let top = lerp(pTop, S.Yd(diff[idx]), rev);
      let base = lerp(pBase, S.Yd(0), rev);

      // single-bar subtract: the picked bar's top drops by the previous bar's
      // height, leaving only the difference standing on the baseline
      if (state.subtract > 0.001 && pick != null && idx === pick && state.diffAll < 0.001) {
        const dpx = S.Yp(price[Math.max(0, idx - 1)]) - S.Yp(price[idx]);
        top = lerp(pTop, pBase - dpx, clamp01(state.subtract));
        base = pBase;
      }

      let width = bw, fill = COLORS.green, lw = 1;
      if (pick != null && idx === pick && state.pickP > 0.01) {
        width = bw * (1 + 0.28 * state.pickP); fill = mix(COLORS.green, COLORS.amber, state.pickP); lw = 2;
      }
      if (pick != null && idx === pick - 1 && state.pickPrev > 0.01) {
        width = bw * (1 + 0.28 * state.pickPrev); fill = mix(COLORS.green, COLORS.blue, state.pickPrev); lw = 2;
      }
      g.bar(cxAt(k), width, base, top, fill, c, 1, lw);
    }
  });
}

function drawLine(g, L, c, price, S, state, memo, { window }) {
  const n = Math.min(price.length, window || price.length);
  const { i0, frac } = windowStart(state, memo, price.length, n);
  const gap = L.plotW / (n - 1);
  const xAt = (k) => L.padL + gap * (k - frac);
  const alpha = 1 - clamp01(state.barsAmt);   // fades out as the bars appear
  const pts = [];
  for (let k = 0; k <= n; k++) pts.push([xAt(k), S.Yp(price[Math.min(price.length - 1, i0 + k)])]);
  g.clipped(L, () => {
    g.polyline(pts, c, { width: 2.6, alpha });
    const lastIdx = Math.min(price.length - 1, i0 + n);
    g.dot(xAt(n), S.Yp(price[lastIdx]), 4.5, c, alpha);
  });
}

function pickIndex(pick, len, window) {
  if (!pick) return null;
  const w = window || len;
  return pick.index === 'mid' ? Math.floor(w * 0.5) : pick.index | 0;
}

export default {
  defaults: {
    barsAmt: 0,   // 0 = line, 1 = bars
    diffView: 0,  // 0 = axis at the bottom (price), 1 = axis at zero (change)
    diffAll: 0,   // 0 = bars show price, 1 = bars show their change
    pickP: 0,     // highlight the picked bar (amber)
    pickPrev: 0,  // highlight the bar before it (blue)
    subtract: 0,  // collapse the picked bar to its difference
    stream: 0,    // scroll right to left
  },

  onPlay({ memo }) { if (memo.offset == null) memo.offset = 0; },

  tick({ state, memo }, dt) {
    if (state.stream > 0.5) memo.offset += STREAM_SPEED * (dt / 16.7);
  },

  draw(g, { L, c }, pkg, state, memo) {
    const r = pkg.render;
    const price = pkg.raw, diff = pkg.result;
    const prims = r.primitives || ['bars'];
    const S = scales(L, price, diff);
    g.axes(L, c, lerp(S.baseY, S.Yd(0), clamp01(state.diffView)));
    g.axisTitles(L, c, r.yLabel || (state.diffView > 0.5 ? 'Change' : 'Price'));
    const opts = { window: r.window, pick: pickIndex(r.pick, price.length, r.window) };
    if (prims.includes('line') && state.barsAmt < 0.99) drawLine(g, L, c, price, S, state, memo, opts);
    if (prims.includes('bars') && state.barsAmt > 0.01) drawBars(g, L, c, price, diff, S, state, memo, opts);
  },
};
