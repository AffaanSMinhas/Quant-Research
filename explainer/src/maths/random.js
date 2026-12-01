// random.js — seeded random numbers, so every visit draws the same picture.

// A small linear congruential generator: returns a function giving floats in [0, 1).
export function seededRandom(seed = 1) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1103515245) + 12345) & 0x7fffffff;
    return s / 0x80000000;
  };
}

// Standard normal draws via the Box–Muller transform.
export function seededGaussian(seed = 1) {
  const rand = seededRandom(seed);
  return () => {
    let u = 0, v = 0;
    while (u === 0) u = rand();
    while (v === 0) v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}

// n pairs (a, b) of standard normals with correlation rho.
export function correlatedPairs(n, rho, seed = 1) {
  const gauss = seededGaussian(seed);
  const pts = [];
  for (let i = 0; i < n; i++) {
    const a = gauss();
    const b = rho * a + Math.sqrt(1 - rho * rho) * gauss();
    pts.push([a, b]);
  }
  return pts;
}
