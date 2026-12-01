// tapestry.js — the ordered list of scenes and "where am I".
// Landing on a scene plays it from the beginning. Also owns the topic system:
// the current topic and the list of jump targets for the menu.

import { Scene } from './scene.js';

export class Tapestry {
  constructor(specs, { data, renderer, onScene }) {
    this.scenes = specs.map((sp) => new Scene(sp, { data, renderer }));
    this.index = 0;
    this.onScene = onScene || (() => {});
  }

  get length() { return this.scenes.length; }
  current() { return this.scenes[this.index]; }

  // the active topic = the most recent non-null topic at or before the index
  currentTopic() {
    for (let i = this.index; i >= 0; i--) {
      if (this.scenes[i].topic) return this.scenes[i].topic;
    }
    return null;
  }

  // every scene that introduces a topic, as { id, topic, index }
  topicList() {
    return this.scenes
      .map((s, i) => ({ id: s.id, topic: s.topic, index: i }))
      .filter((e) => e.topic);
  }

  land(dir = +1) {
    const scene = this.current();
    scene.play();
    this.onScene(scene, this.index, this.scenes.length, dir, this.currentTopic());
  }

  goTo(i, dir = +1) {
    if (i < 0 || i >= this.scenes.length || i === this.index) return false;
    this.index = i;
    this.land(dir);
    return true;
  }

  next() { return this.goTo(this.index + 1, +1); }
  prev() { return this.goTo(this.index - 1, -1); }

  jumpTo(id) {
    const i = this.scenes.findIndex((s) => s.id === id);
    if (i < 0) return false;
    this.index = i;
    this.land(+1);
    return true;
  }
}
