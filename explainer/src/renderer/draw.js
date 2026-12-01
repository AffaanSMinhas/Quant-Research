// draw.js — the shared drawing vocabulary. Every mode draws with these
// helpers, so axes, bars and labels look the same everywhere and each piece
// of drawing code exists exactly once.

export const COLORS = {
  green: '#3f9b4f',
  amber: '#e0a53b',
  blue: '#2f7fbf',
  red: '#c0392b',
  ink: '#17150F',
};

export const FONT_BODY = '"Open Sans", system-ui, sans-serif';
export const FONT_HEAD = '"Fraunces", Georgia, serif';

export const clamp01 = (x) => Math.min(1, Math.max(0, x));
export const lerp = (a, b, t) => a + (b - a) * t;

function hexToRgb(h) {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function mix(a, b, t) {
  const pa = hexToRgb(a), pb = hexToRgb(b);
  const c = pa.map((v, i) => Math.round(lerp(v, pb[i], t)));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

// Plot area for a canvas of w x h, leaving room for the narration overlay.
export function layout(w, h) {
  const narration = w > 900 ? 250 : 150;
  const padL = 90, padR = Math.max(90, w * 0.12);
  const padT = narration + 100, padB = 110;
  return { padL, padR, padT, padB, plotW: w - padL - padR, plotH: Math.max(120, h - padT - padB) };
}

export function createDraw(ctx) {
  const g = {
    ctx,

    // L-shaped axes; the horizontal axis can sit at any height (e.g. zero).
    axes(L, c, xAxisY = L.padT + L.plotH) {
      ctx.save();
      ctx.strokeStyle = c; ctx.lineWidth = 3; ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(L.padL, L.padT - 10); ctx.lineTo(L.padL, L.padT + L.plotH);
      ctx.moveTo(L.padL, xAxisY); ctx.lineTo(L.padL + L.plotW + 10, xAxisY);
      ctx.stroke();
      ctx.restore();
    },

    // Rotated y-axis title and centred x-axis title.
    axisTitles(L, c, yLabel, xLabel = 'Time', size = 20) {
      ctx.save();
      ctx.fillStyle = c; ctx.font = `600 ${size}px ${FONT_HEAD}`;
      ctx.translate(L.padL - 44, L.padT + L.plotH / 2); ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(yLabel, 0, 0);
      ctx.restore();
      if (xLabel) {
        ctx.save();
        ctx.fillStyle = c; ctx.font = `600 ${size}px ${FONT_HEAD}`;
        ctx.textAlign = 'center'; ctx.textBaseline = 'top';
        ctx.fillText(xLabel, L.padL + L.plotW / 2, L.padT + L.plotH + 40);
        ctx.restore();
      }
    },

    bar(cx, bw, y0, y1, fill, stroke, alpha = 1, lineWidth = 1.5) {
      const x = cx - bw / 2, top = Math.min(y0, y1), hgt = Math.max(1, Math.abs(y1 - y0));
      ctx.save();
      ctx.globalAlpha = alpha; ctx.fillStyle = fill; ctx.fillRect(x, top, bw, hgt);
      ctx.globalAlpha = alpha * 0.9; ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth;
      ctx.strokeRect(x, top, bw, hgt);
      ctx.restore();
    },

    label(x, y, text, color, font = '600 15px', alpha = 1, align = 'center') {
      ctx.save();
      ctx.globalAlpha = alpha; ctx.fillStyle = color; ctx.font = `${font} ${FONT_BODY}`;
      ctx.textAlign = align; ctx.textBaseline = 'middle';
      ctx.fillText(text, x, y);
      ctx.restore();
    },

    line(x0, y0, x1, y1, color, { width = 2, dash = null, alpha = 1 } = {}) {
      ctx.save();
      ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      ctx.restore();
    },

    polyline(points, color, { width = 3, dash = null, alpha = 1 } = {}) {
      if (!points.length) return;
      ctx.save();
      ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = 'round';
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
      ctx.restore();
    },

    dot(x, y, r, color, alpha = 1) {
      ctx.save();
      ctx.globalAlpha = alpha; ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    },

    arrow([x0, y0], [x1, y1], color, width = 3) {
      const ang = Math.atan2(y1 - y0, x1 - x0);
      g.line(x0, y0, x1, y1, color, { width });
      ctx.save();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - 12 * Math.cos(ang - 0.4), y1 - 12 * Math.sin(ang - 0.4));
      ctx.lineTo(x1 - 12 * Math.cos(ang + 0.4), y1 - 12 * Math.sin(ang + 0.4));
      ctx.closePath(); ctx.fill();
      ctx.restore();
    },

    rect(x, y, w, h, color, alpha = 1) {
      ctx.save();
      ctx.globalAlpha = alpha; ctx.fillStyle = color; ctx.fillRect(x, y, w, h);
      ctx.restore();
    },

    // Clip drawing to the plot area (plus a small margin) for the callback.
    clipped(L, fn) {
      ctx.save();
      ctx.beginPath(); ctx.rect(L.padL, L.padT - 40, L.plotW + 14, L.plotH + 60); ctx.clip();
      fn();
      ctx.restore();
    },
  };
  return g;
}
