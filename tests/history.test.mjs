import { test } from 'node:test';
import assert from 'node:assert/strict';
import { agregarAlHistorial, leerHistorial, borrarHistorial, extracto, MAX_ENTRADAS } from '../public/js/history.js';

function memoria() {
  const m = new Map();
  return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => m.set(k, String(v)), removeItem: (k) => m.delete(k) };
}

test('extracto de 80 caracteres', () => {
  const e = extracto('a '.repeat(100));
  assert.ok(e.length <= 80);
  assert.ok(e.endsWith('…'));
  assert.equal(extracto('corto'), 'corto');
});

test('guarda solo las últimas 10, la más reciente primero', () => {
  const s = memoria();
  for (let i = 0; i < 12; i++) agregarAlHistorial(`texto ${i}`, { n: i }, s);
  const h = leerHistorial(s);
  assert.equal(h.length, MAX_ENTRADAS);
  assert.equal(h[0].extracto, 'texto 11');
  assert.equal(h[9].extracto, 'texto 2');
});

test('borrar y datos corruptos', () => {
  const s = memoria();
  agregarAlHistorial('x', {}, s);
  borrarHistorial(s);
  assert.deepEqual(leerHistorial(s), []);
  s.setItem('detector-noticias:historial:v1', '{no es json');
  assert.deepEqual(leerHistorial(s), []);
});
