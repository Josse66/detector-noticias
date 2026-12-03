import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { charWbNgrams, prepararCharModel, predecirChar } from '../public/js/charmodel.js';

test('charWbNgrams reproduce char_wb de scikit-learn', () => {
  // sklearn: TfidfVectorizer(analyzer='char_wb', ngram_range=(2,3)).build_analyzer()('Hola  yo')
  assert.deepEqual(charWbNgrams('Hola  yo', 2, 3),
    [' h', 'ho', 'ol', 'la', 'a ', ' ho', 'hol', 'ola', 'la ', ' y', 'yo', 'o ', ' yo', 'yo ']);
  assert.deepEqual(charWbNgrams('a', 2, 4), [' a', 'a ', ' a ']);
});

test('la predicción en JS coincide con Python (21 textos)', () => {
  const modelo = prepararCharModel(JSON.parse(fs.readFileSync(new URL('../training/char-model.json', import.meta.url))));
  const muestras = JSON.parse(fs.readFileSync(new URL('./fixtures/muestras_char.json', import.meta.url)));
  for (const m of muestras) {
    const { p } = predecirChar(modelo, m.texto);
    assert.ok(Math.abs(p - m.p) < 1e-4, `esperado ${m.p}, obtenido ${p} en: ${m.texto.slice(0, 40)}`);
  }
});
