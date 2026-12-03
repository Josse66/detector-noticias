import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  validarEntrada, vectorVacio, recortarPalabras, coberturaVocabulario, LIMITES, MENSAJES, MIN_COBERTURA,
} from '../public/js/validation.js';

const palabras = (n, w = 'palabra') => Array.from({ length: n }, (_, i) => `${w}${i}`).join(' ');

test('vacío o solo espacios → bloqueado', () => {
  for (const t of ['', '   ', '\n\t  ', null, undefined]) {
    const r = validarEntrada(t);
    assert.equal(r.ok, false);
    assert.equal(r.codigo, 'vacio');
    assert.equal(r.mensaje, MENSAJES.vacio);
  }
});

test('menos de 15 palabras → bloqueado', () => {
  const r = validarEntrada(palabras(14));
  assert.equal(r.ok, false);
  assert.equal(r.codigo, 'corto');
  assert.match(r.mensaje, /15 palabras/);
});

test('exactamente 15 palabras → permitido pero incompleto', () => {
  const r = validarEntrada(palabras(15));
  assert.equal(r.ok, true);
  assert.equal(r.incompleto, true);
  assert.ok(r.avisos.includes(MENSAJES.incompleto));
});

test('39 palabras → incompleto; 40 → completo', () => {
  assert.equal(validarEntrada(palabras(39)).incompleto, true);
  const r = validarEntrada(palabras(40));
  assert.equal(r.incompleto, false);
  assert.deepEqual(r.avisos, []);
});

test('más de 5000 palabras → recortado a 5000 con aviso', () => {
  const r = validarEntrada(palabras(5200, 'p'));
  assert.equal(r.ok, true);
  assert.equal(r.recortado, true);
  assert.equal(r.palabras, LIMITES.maxPalabras);
  assert.ok(r.avisos.includes(MENSAJES.recortado));
});

test('más de 30 000 caracteres → recortado', () => {
  const largo = 'palabralarguisima '.repeat(2500); // 45 000 caracteres, 2500 palabras
  const r = validarEntrada(largo);
  assert.equal(r.recortado, true);
  assert.ok(r.texto.length <= LIMITES.maxCaracteres);
});

test('recortarPalabras conserva el formato original', () => {
  assert.equal(recortarPalabras('uno  dos\ntres cuatro', 3), 'uno  dos\ntres');
  assert.equal(recortarPalabras('uno dos', 5), 'uno dos');
});

test('HTML y emojis no bloquean la validación (se sanitizan después)', () => {
  const r = validarEntrada(`<script>alert("x")</script> 😱 ${palabras(20)}`);
  assert.equal(r.ok, true);
});

test('coberturaVocabulario y umbral para otro idioma', () => {
  const vocab = { gobierno: 0, salud: 1, the: 2 };
  assert.equal(coberturaVocabulario([], vocab), 0);
  assert.equal(coberturaVocabulario(['gobierno', 'salud'], vocab), 1);
  const ingles = ['the', 'quick', 'brown', 'fox', 'jumps', 'over', 'lazy', 'dog'];
  assert.ok(coberturaVocabulario(ingles, vocab) < MIN_COBERTURA);
  // claves heredadas de Object.prototype no cuentan como vocabulario
  assert.equal(coberturaVocabulario(['constructor', 'tostring'], vocab), 0);
});

test('vectorVacio detecta vectores en ceros', () => {
  assert.equal(vectorVacio(new Float32Array(10)), true);
  const v = new Float32Array(10); v[3] = 0.2;
  assert.equal(vectorVacio(v), false);
});

test('proporcionEspanol distingue español de otros idiomas', async () => {
  const { proporcionEspanol, MIN_ESPANOL } = await import('../public/js/validation.js');
  assert.ok(proporcionEspanol('La Secretaría de Salud informó que el número de casos bajó en la última semana') > 0.3);
  assert.ok(proporcionEspanol('The quick brown fox jumps over the lazy dog while the weather remains sunny') < MIN_ESPANOL);
  assert.equal(proporcionEspanol('!!! ### 😀'), 0);
});
