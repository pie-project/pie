import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Inferlet, inferlet, programFile, withUpgradePath } from '../src/index.js';

test('a function becomes a module exporting it, named by it and keyed by its source', () => {
  const tokenCount = inferlet(async function tokenCount(input) {
    return pie.model.encode(input.prompt).length;
  });
  assert.ok(tokenCount instanceof Inferlet);
  assert.equal(tokenCount.name, 'tokenCount');
  assert.match(tokenCount.hash, /^[0-9a-f]{64}$/);
  assert.equal(tokenCount.program, `tokenCount@${tokenCount.hash}`);
  assert.equal(tokenCount.file, 'tokenCount.js');
  assert.match(tokenCount.source, /^export const main = async function tokenCount\(input\)/);
});

test('a program file is named by its stem, an entry script by its directory', () => {
  assert.equal(programFile('/x/release/beam_search.wasm'), 'beam-search.wasm');
  assert.equal(programFile('/x/text-completion-py/main.py'), 'text-completion-py.py');
  assert.equal(programFile('/x/text_completion_js/index.mjs'), 'text-completion-js.js');
  assert.throws(() => programFile('/x/notes.txt'));
});

test('the same source is the same build and an edit is a new one', () => {
  const a = inferlet((input) => input.x);
  const b = inferlet((input) => input.x);
  const c = inferlet((input) => input.x + 1);
  assert.equal(a.program, b.program);
  assert.notEqual(a.program, c.program);
});

test('a method shorthand is refused, an arrow and a function are taken', () => {
  assert.throws(() => inferlet({ main(input) { return input; } }.main), TypeError);
  assert.equal(inferlet(async (input) => input, { name: 'echo' }).name, 'echo');
  assert.equal(inferlet(function echo(input) { return input; }).name, 'echo');
});

test('a server URI with no path gets /_pie/ws, one with a path keeps it', () => {
  assert.equal(withUpgradePath('ws://127.0.0.1:8080'), 'ws://127.0.0.1:8080/_pie/ws');
  assert.equal(withUpgradePath('ws://127.0.0.1:8080/'), 'ws://127.0.0.1:8080/_pie/ws');
  assert.equal(withUpgradePath('ws://127.0.0.1:8080/_pie/ws'), 'ws://127.0.0.1:8080/_pie/ws');
  assert.equal(withUpgradePath('wss://pie.example/edge'), 'wss://pie.example/edge');
  assert.equal(withUpgradePath('not a url'), 'not a url');
});
