// build.mjs — bundle the explainer into one classic script, docs/app.js.
// A single non-module script (with the scene data inlined) means the site
// works when docs/learning.html is opened straight from disk, as well as on
// GitHub Pages. Run `npm run scenes` first if you changed the scene script.

import { build } from 'esbuild';

await build({
  entryPoints: ['src/main.js'],
  bundle: true,
  format: 'iife',
  target: ['es2020'],
  outfile: '../docs/app.js',
  legalComments: 'none',
  banner: { js: '// Built from explainer/src by explainer/build.mjs. Edit the source, not this file.' },
  logLevel: 'info',
});
