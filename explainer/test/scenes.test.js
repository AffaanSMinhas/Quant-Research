import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { MODES } from '../src/renderer/modes/index.js';
import { transforms } from '../src/transforms.js';

const read = (p) => JSON.parse(fs.readFileSync(new URL(p, import.meta.url)));
const { scenes } = read('../src/data/scenes.json');
const raw = read('../src/data/raw.json');

test('scene ids are unique', () => {
  const ids = scenes.map((s) => s.id);
  assert.equal(new Set(ids).size, ids.length);
});

test('every scene uses a registered mode, a known transform and an existing dataset', () => {
  for (const s of scenes) {
    assert.ok(MODES[(s.render && s.render.mode) || 'series'], `${s.id}: mode`);
    assert.ok(transforms[s.transform || 'none'], `${s.id}: transform`);
    assert.ok((s.data || 'prices') in raw, `${s.id}: dataset`);
  }
});

test('formal notes sit at scene level, where the page reads them', () => {
  for (const s of scenes) {
    assert.ok(!JSON.stringify(s.render || {}).includes('formalNote'), `${s.id}: nested formalNote`);
  }
});

test('every topic link on the overview page opens a real topic', () => {
  const html = fs.readFileSync(new URL('../../docs/index.html', import.meta.url), 'utf8');
  const topics = new Set(scenes.filter((s) => s.topic).map((s) => s.topic));
  const links = [...html.matchAll(/href="learning\.html#([^"]+)"/g)].map((m) => decodeURIComponent(m[1]));
  assert.ok(links.length > 0);
  for (const l of links) assert.ok(topics.has(l), `no topic named "${l}"`);
});

test('the frontier minimum-variance mix is calmer than every single asset', () => {
  const f = raw.frontier;
  for (const a of f.assets) assert.ok(f.minVar.risk < a.risk, a.name);
  for (const [r] of f.cloud) assert.ok(r >= f.minVar.risk - 1e-4);
});
