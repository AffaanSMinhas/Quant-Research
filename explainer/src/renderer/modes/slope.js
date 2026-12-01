// slope — y = ln(x) with its tangent at x, whose slope is exactly 1/x.
// render.slp = { x }

import { COLORS } from '../draw.js';

export default {
  draw(g, { L, c }, pkg) {
    const x0v = 0.3, x1v = 6, yLo = -1.5, yHi = 2;
    const baseY = L.padT + L.plotH;
    const X = (v) => L.padL + ((v - x0v) / (x1v - x0v)) * L.plotW;
    const Y = (v) => baseY - ((v - yLo) / (yHi - yLo)) * L.plotH;
    g.axes(L, c, Y(0));
    g.axisTitles(L, c, 'ln(x)', 'x');

    const curve = [];
    for (let v = x0v; v <= x1v + 1e-9; v += 0.05) curve.push([X(v), Y(Math.log(v))]);
    g.polyline(curve, COLORS.green, { width: 3 });

    const px = (pkg.render.slp && pkg.render.slp.x) || 2;
    const slope = 1 / px, py = Math.log(px), dx = 1.4;
    g.line(X(px - dx), Y(py - slope * dx), X(px + dx), Y(py + slope * dx), COLORS.amber, { width: 2.5 });
    g.dot(X(px), Y(py), 6, COLORS.blue);
    g.label(X(px), Y(py) - 26, `slope = 1/${px} = ${slope.toFixed(2)}`, COLORS.amber, '700 18px');
  },
};
