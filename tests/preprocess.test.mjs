import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  normalize, tokenize, buildVocab, vectorize, withBigrams, features, countWords, hashString,
} from '../public/js/preprocess.js';

test('normalize: minúsculas y sin acentos', () => {
  assert.equal(normalize('CANCIÓN Él Árbol'), 'cancion el arbol');
});

test('normalize: conserva la ñ (mayúscula y minúscula)', () => {
  assert.equal(normalize('Niño AÑO mañana'), 'niño año mañana');
});

test('normalize: quita diéresis pero no la ñ', () => {
  assert.equal(normalize('pingüino ñandú'), 'pinguino ñandu');
});

test('normalize: elimina URLs y correos', () => {
  assert.equal(normalize('Ve a https://ejemplo.com/a?b=1 o www.sitio.mx y escribe a hola@correo.com ya'),
    've a o y escribe a ya');
});

test('normalize: elimina HTML y entidades', () => {
  assert.equal(normalize('<script>alert(1)</script> <b>Hola</b>&nbsp;mundo'), 'alert num hola mundo');
});

test('normalize: emojis y signos se vuelven espacio', () => {
  assert.equal(normalize('¡¡Urgente!! 😱🔥 ¿Qué pasó?'), 'urgente que paso');
});

test('normalize: dígitos → num', () => {
  assert.equal(normalize('Murieron 1,500 personas en 2024'), 'murieron num personas en num');
});

test('normalize: entrada no válida devuelve cadena vacía', () => {
  assert.equal(normalize(null), '');
  assert.equal(normalize(undefined), '');
});

test('tokenize: quita stopwords y tokens cortos', () => {
  assert.deepEqual(tokenize('El presidente de México dijo que la economía crece y x'),
    ['presidente', 'mexico', 'economia', 'crece']);
});

test('tokenize: texto vacío → []', () => {
  assert.deepEqual(tokenize('   '), []);
  assert.deepEqual(tokenize('!!! ??? 😀'), []);
});

test('withBigrams agrega pares consecutivos', () => {
  assert.deepEqual(withBigrams(['a', 'b', 'c']), ['a', 'b', 'c', 'a_b', 'b_c']);
  assert.deepEqual(features('gobierno federal anuncia', { bigrams: true }),
    ['gobierno', 'federal', 'anuncia', 'gobierno_federal', 'federal_anuncia']);
});

test('buildVocab: respeta minDf, maxSize y es determinista', () => {
  const docs = [['a', 'b', 'c'], ['a', 'b'], ['a', 'd'], ['e']];
  const { vocab, idf } = buildVocab(docs, 2, 2);
  assert.deepEqual(vocab, { a: 0, b: 1 });
  assert.equal(idf.length, 2);
  assert.ok(idf[0] < idf[1], 'el token más frecuente tiene menor idf');
});

test('vectorize: longitud correcta y norma L2 = 1', () => {
  const { vocab, idf } = buildVocab([['a', 'b'], ['a', 'c'], ['b', 'c']], 3000, 1);
  const v = vectorize(['a', 'a', 'b', 'zzz'], vocab, idf, 3000);
  assert.ok(v instanceof Float32Array);
  assert.equal(v.length, 3000);
  const norm = Math.sqrt(v.reduce((s, x) => s + x * x, 0));
  assert.ok(Math.abs(norm - 1) < 1e-5);
});

test('vectorize: tokens fuera del vocabulario → vector en ceros', () => {
  const { vocab, idf } = buildVocab([['a'], ['a']], 10, 1);
  const v = vectorize(['hello', 'world'], vocab, idf);
  assert.ok(v.every((x) => x === 0));
});

test('countWords cuenta palabras visibles', () => {
  assert.equal(countWords('  hola   mundo \n otra '), 3);
  assert.equal(countWords(''), 0);
});

test('hashString es estable y distingue textos', () => {
  assert.equal(hashString('hola'), hashString('hola'));
  assert.notEqual(hashString('hola'), hashString('hola.'));
});
