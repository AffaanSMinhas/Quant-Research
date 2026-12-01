# Explainer source

The source of the animated explainer. The built site lives in [`../docs`](../docs).

## How it fits together

```
scenes/build_scenes.py   authoring: every scene, plus every computed number
        │                (writes src/data/raw.json and src/data/scenes.json)
        ▼
src/main.js              wires the page: input, narration, formula, notes
src/tapestry.js          the ordered timeline and the topic menu
src/scene.js             one scene: picks its dataset and transform, then plays
src/transforms.js        pure maths on a series (difference, log return, z-score…)
src/maths/               small statistics and linear-algebra helpers
src/renderer/index.js    the animation loop; dispatches to a render mode
src/renderer/draw.js     the shared drawing vocabulary (axes, bars, labels…)
src/renderer/modes/      one file per chart type, listed in modes/index.js
```

A scene is plain data: narration, a dataset, a transform, and a render block that
names a mode and the values it should animate towards. Adding a chart means writing
one mode file and registering it; adding a step means adding one entry to the
authoring script. The renderer never computes the maths the narration relies on:
sample statistics, the efficient frontier and PCA variance shares are computed in
the authoring script, and the eigenvectors and principal axes on screen come from
`src/maths/linalg.js`.

## Commands

```bash
npm install          # one dependency: esbuild
npm run scenes       # regenerate src/data from scenes/build_scenes.py (Python 3, stdlib only)
npm run build        # bundle src/ into ../docs/app.js
npm test             # maths, scene data and link checks (Node's built-in test runner)
```

The bundle is a single classic script with the data inlined, so
`docs/learning.html` works when opened straight from disk as well as when served.
