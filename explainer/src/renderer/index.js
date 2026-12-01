// renderer/index.js — the animation loop and mode dispatch.
//
// A scene names a render mode (see modes/index.js). Each mode owns:
//   defaults  the animated values it uses (all tween smoothly towards targets)
//   onPlay    optional: reset or seed values when a scene using it starts
//   tick      optional: advance any continuous motion each frame
//   draw      required: paint one frame
// The renderer itself knows nothing about any particular chart.

import { MODES } from './modes/index.js';
import { COLORS, createDraw, layout } from './draw.js';

export function createRenderer(canvas, { autoStart = true } = {}) {
  const ctx = canvas.getContext('2d');
  const g = createDraw(ctx);

  const state = {};   // current animated values
  const target = {};  // values they are easing towards
  const memo = {};    // per-mode scratch space that is not tweened
  let mode = null, modeName = null, pkg = null;
  let size = { w: 0, h: 0, dpr: 1 };
  let last = null;

  function resize() {
    const dpr = (typeof window !== 'undefined' && window.devicePixelRatio) || 1;
    const w = canvas.clientWidth || canvas.width, h = canvas.clientHeight || canvas.height;
    if (w === size.w && h === size.h && dpr === size.dpr) return;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    size = { w, h, dpr };
  }

  function inkColour() {
    if (typeof getComputedStyle === 'undefined' || typeof document === 'undefined') return COLORS.ink;
    return getComputedStyle(document.documentElement).getPropertyValue('--ink').trim() || COLORS.ink;
  }

  function play(p) {
    const name = (p.render && p.render.mode) || 'series';
    const m = MODES[name];
    if (!m) throw new Error(`Unknown render mode "${name}"`);
    const goals = { ...(m.defaults || {}), ...((p.render && p.render.state) || {}) };
    for (const [k, v] of Object.entries(goals)) {
      if (!(k in state)) state[k] = (m.defaults && k in m.defaults) ? m.defaults[k] : 0;
      target[k] = v;
    }
    mode = m; modeName = name; pkg = p;
    memo[name] = memo[name] || {};
    if (m.onPlay) m.onPlay({ state, target, memo: memo[name] }, p);
  }

  // Advance the animation by dt milliseconds and draw one frame.
  function step(dt) {
    const k = 1 - Math.pow(0.001, dt / 1000);
    for (const key in target) state[key] += (target[key] - state[key]) * k;
    resize();
    ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0);
    ctx.clearRect(0, 0, size.w, size.h);
    if (!mode) return;
    if (mode.tick) mode.tick({ state, target, memo: memo[modeName] }, dt, pkg);
    const view = { L: layout(size.w, size.h), c: inkColour(), w: size.w, h: size.h };
    mode.draw(g, view, pkg, state, memo[modeName]);
  }

  function loop(now) {
    const dt = last == null ? 16.7 : Math.min(50, now - last);
    last = now;
    step(dt);
    requestAnimationFrame(loop);
  }

  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(resize).observe(canvas);
  resize();
  if (autoStart) requestAnimationFrame(loop);

  return { play, step, COLORS };
}
