// main.js — the only file that wires everything together.
// Builds the renderer and the Tapestry from the bundled data, connects input
// (wheel, touch, keys, on-screen buttons, topic menu) and drives the text
// overlays (narration, formula, code note, formal note, topic label).
// No maths and no drawing here.

import raw from './data/raw.json';
import scenesFile from './data/scenes.json';
import { createRenderer } from './renderer/index.js';
import { Tapestry } from './tapestry.js';

const $ = (sel) => document.querySelector(sel);
const el = {
  canvas: $('#stage-canvas'),
  text: $('#scene-text'),
  formula: $('#formula-line'),
  desc: $('#descriptive-line'),
  code: $('#code-note'),
  formal: $('#formal-note'),
  progress: $('#progress-fill'),
  counter: $('#scene-counter'),
  topic: $('#topic-label'),
  menu: $('#topic-menu'),
  menuBtn: $('#menu-btn'),
  prev: $('#prev-btn'),
  next: $('#next-btn'),
};

const STEP_LOCK_MS = 500;
let colorMap = {};
let lastFormulaKey = '';

function reflowBelowNarration() {
  const bottom = el.text.getBoundingClientRect().bottom + 24;
  if (el.desc.classList.contains('show')) {
    el.desc.style.top = `${bottom}px`;
    el.formula.style.top = `${el.desc.getBoundingClientRect().bottom + 18}px`;
  } else {
    el.formula.style.top = `${bottom}px`;
  }
}

function showNarration(text) {
  el.text.style.opacity = '0';
  setTimeout(() => {
    el.text.textContent = text;
    el.text.style.opacity = '1';
    setTimeout(reflowBelowNarration, 20);
  }, 300);
}

function tokens(container, list, cls, animate) {
  container.innerHTML = '';
  list.forEach((tok, i) => {
    const span = document.createElement('span');
    span.className = cls + (tok.pulse ? ' pulse' : '');
    span.textContent = tok.t;
    span.style.color = colorMap[tok.c] || colorMap.ink;
    if (animate) span.style.animationDelay = `${i * 90}ms`;
    container.appendChild(span);
  });
}

function showDescriptive(list) {
  if (!list || !list.length) {
    el.desc.classList.remove('show');
    el.desc.innerHTML = '';
    return;
  }
  tokens(el.desc, list, 'dtok', false);
  el.desc.classList.add('show');
}

function showFormula(list, generalize) {
  if (!list || !list.length) {
    el.formula.classList.remove('show', 'generalize', 'stay-black');
    el.formula.innerHTML = '';
    lastFormulaKey = '';
    return;
  }
  const key = list.map((t) => t.t).join('|') + (generalize ? '#g' : '');
  const same = key === lastFormulaKey;
  lastFormulaKey = key;
  tokens(el.formula, list, 'ftok', true);
  el.formula.classList.add('show');
  el.formula.classList.remove('generalize', 'stay-black');
  if (generalize && same) el.formula.classList.add('stay-black');
  else if (generalize) setTimeout(() => el.formula.classList.add('generalize'), list.length * 90 + 150);
}

function showCard(card, note, fill) {
  if (!note) { card.classList.remove('show'); return; }
  fill(note);
  card.classList.add('show');
}

function onScene(scene, index, total, dir, topic) {
  showNarration(scene.description);
  showDescriptive(scene.descriptive);
  showFormula(scene.formula, scene.generalize);
  showCard(el.code, scene.codeNote, (n) => {
    el.code.querySelector('.code-py').textContent = n.python || '';
    el.code.querySelector('.code-explain').textContent = n.explain || '';
  });
  showCard(el.formal, scene.formalNote, (n) => {
    el.formal.querySelector('.formal-head').textContent = n.book || 'Linear algebra';
    el.formal.querySelector('.formal-ref').textContent = n.ref || '';
    el.formal.querySelector('.formal-body').textContent = n.note || '';
  });
  el.topic.textContent = topic || '';
  el.topic.classList.toggle('show', !!topic);
  el.progress.style.width = `${total > 1 ? (index / (total - 1)) * 100 : 100}%`;
  el.counter.textContent = `${index + 1} / ${total}`;
  el.prev.disabled = index === 0;
  el.next.disabled = index === total - 1;
  setTimeout(reflowBelowNarration, 30);
}

function buildMenu(tap) {
  el.menu.innerHTML = '';
  const add = (text, cls, action) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = text;
    if (cls) b.className = cls;
    b.addEventListener('click', () => { action(); el.menu.classList.remove('open'); el.menuBtn.setAttribute('aria-expanded', 'false'); });
    el.menu.appendChild(b);
  };
  tap.topicList().forEach((t) => add(t.topic, '', () => tap.jumpTo(t.id)));
  el.menuBtn.addEventListener('click', () => {
    const open = el.menu.classList.toggle('open');
    el.menuBtn.setAttribute('aria-expanded', String(open));
  });
}

function start() {
  const renderer = createRenderer(el.canvas);
  const C = renderer.COLORS;
  colorMap = { p: C.amber, prev: C.blue, ink: C.ink };

  const tap = new Tapestry(scenesFile.scenes, { data: raw, renderer, onScene });
  buildMenu(tap);

  // Start at a topic named in the URL hash (e.g. learning.html#PCA), if any.
  const wanted = decodeURIComponent(location.hash.slice(1));
  const target = tap.topicList().find((t) => t.topic === wanted);
  if (target) tap.jumpTo(target.id); else tap.land(+1);

  let locked = false;
  const step = (d) => {
    if (locked) return;
    const moved = d > 0 ? tap.next() : tap.prev();
    if (moved) { locked = true; setTimeout(() => { locked = false; }, STEP_LOCK_MS); }
  };

  el.prev.addEventListener('click', () => step(-1));
  el.next.addEventListener('click', () => step(+1));

  window.addEventListener('wheel', (e) => {
    if (el.menu.contains(e.target)) return;   // let the topic menu scroll
    e.preventDefault();
    if (Math.abs(e.deltaY) >= 8) step(e.deltaY > 0 ? +1 : -1);
  }, { passive: false });

  let touchY = null;
  window.addEventListener('touchstart', (e) => { touchY = e.touches[0].clientY; }, { passive: true });
  window.addEventListener('touchend', (e) => {
    if (touchY == null) return;
    const dy = touchY - e.changedTouches[0].clientY;
    if (Math.abs(dy) > 40) step(dy > 0 ? +1 : -1);
    touchY = null;
  }, { passive: true });

  window.addEventListener('keydown', (e) => {
    if (e.target.closest && e.target.closest('button') && (e.key === ' ' || e.key === 'Enter')) return;
    if (['ArrowDown', 'ArrowRight', 'PageDown', ' '].includes(e.key)) { e.preventDefault(); step(+1); }
    if (['ArrowUp', 'ArrowLeft', 'PageUp'].includes(e.key)) { e.preventDefault(); step(-1); }
    if (e.key === 'Home') { e.preventDefault(); tap.goTo(0, -1); }
    if (e.key === 'End') { e.preventDefault(); tap.goTo(tap.length - 1, +1); }
    if (e.key === 'Escape') { el.menu.classList.remove('open'); el.menuBtn.setAttribute('aria-expanded', 'false'); }
  });
}

start();
