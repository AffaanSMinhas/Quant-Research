// scene.js — one unit of the timeline.
// A Scene carries its whole authored spec untouched, so new spec fields never
// require editing this class. On play() it pulls its dataset, applies its
// transform and hands the result to the renderer.

import { applyTransform } from './transforms.js';

export class Scene {
  constructor(spec, { data, renderer }) {
    this.spec = spec;
    this.data = data;
    this.renderer = renderer;
  }

  get id() { return this.spec.id; }
  get topic() { return this.spec.topic ?? null; }
  get description() { return this.spec.description ?? ''; }
  get formula() { return this.spec.formula ?? null; }
  get descriptive() { return this.spec.descriptive ?? null; }
  get generalize() { return this.spec.generalize ?? false; }
  get codeNote() { return this.spec.codeNote ?? null; }
  get formalNote() { return this.spec.formalNote ?? null; }

  play() {
    const s = this.spec;
    const raw = this.data[s.data || 'prices'];
    if (raw === undefined) throw new Error(`Scene ${s.id}: unknown dataset "${s.data}"`);
    const result = applyTransform(s.transform, raw, s.params);
    this.renderer.play({ raw, result, render: s.render || {} });
  }
}
