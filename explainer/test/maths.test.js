import test from 'node:test';
import assert from 'node:assert/strict';
import { transforms, applyTransform } from '../src/transforms.js';
import { mean, std, zscores, binCounts } from '../src/maths/stats.js';
import { symmetricEigen2, covariance2, apply2 } from '../src/maths/linalg.js';
import { correlatedPairs } from '../src/maths/random.js';

const close = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) < tol, `${a} vs ${b}`);

test('log return equals the difference of log prices', () => {
  const p = [100, 110, 99, 105];
  const lr = transforms.logReturn(p), lp = transforms.logPrice(p);
  for (let i = 1; i < p.length; i++) close(lr[i], lp[i] - lp[i - 1]);
});

test('log returns add up over a round trip; percentage returns do not', () => {
  const p = [100, 110, 100];
  const lr = transforms.logReturn(p);
  close(lr[1] + lr[2], 0);
  const pct = (a, b) => (b - a) / a;
  assert.ok(Math.abs(pct(100, 110) + pct(110, 100)) > 0.005);
});

test('z-scores have mean 0 and population standard deviation 1', () => {
  const z = zscores([0.01, -0.02, 0.005, 0.03, -0.011]);
  close(mean(z), 0, 1e-12);
  close(std(z), 1, 1e-12);
});

test('binning keeps every value', () => {
  const xs = [-5, -1, 0, 0.2, 3, 9];
  const { counts } = binCounts(xs, 4, -2, 2);
  assert.equal(counts.reduce((a, b) => a + b, 0), xs.length);
});

test('symmetric 2x2 eigenvectors satisfy Av = λv and are orthogonal', () => {
  const M = [[1.4, 0.5], [0.5, 1.0]];
  const { values, vectors } = symmetricEigen2(1.4, 1.0, 0.5);
  close(values[0], 1.2 + Math.sqrt(0.29), 1e-12);
  vectors.forEach((v, i) => {
    const Av = apply2(M, v);
    close(Av[0], values[i] * v[0], 1e-12);
    close(Av[1], values[i] * v[1], 1e-12);
  });
  close(vectors[0][0] * vectors[1][0] + vectors[0][1] * vectors[1][1], 0, 1e-12);
});

test('after standardising, the principal axis of a positively correlated cloud is at 45°', () => {
  const pts = correlatedPairs(2000, 0.8, 3);
  const sx = std(pts.map((p) => p[0])), sy = std(pts.map((p) => p[1]));
  const { a, b, c } = covariance2(pts.map(([x, y]) => [x / sx, y / sy]));
  close(symmetricEigen2(a, b, c).angle, Math.PI / 4, 1e-9);
});

test('unknown transforms are an error, not a silent identity', () => {
  assert.throws(() => applyTransform('nope', [1, 2]));
});
