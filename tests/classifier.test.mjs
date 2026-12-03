import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  combinar, categoriaPorProbabilidad, clasificar, explicar, nivelConfianza,
  UMBRAL_FALSA, UMBRAL_CONFIABLE, PESO_MODELO, PESO_HEURISTICAS,
} from '../public/js/classifier.js';

test('constantes: pesos elegidos con validación y umbrales del plan', () => {
  assert.equal(PESO_MODELO + PESO_HEURISTICAS, 1);
  assert.equal(PESO_MODELO, 1);
  assert.equal(PESO_HEURISTICAS, 0);
  assert.equal(UMBRAL_FALSA, 0.65);
  assert.equal(UMBRAL_CONFIABLE, 0.35);
});

test('combinar con los pesos actuales = probabilidad del modelo', () => {
  assert.equal(combinar(0.8, 1), 0.8);
  assert.equal(combinar(0.2, 0), 0.2);
});

test('combinar con pesos explícitos (p. ej. 0.75 / 0.25)', () => {
  const p = { modelo: 0.75, heuristicas: 0.25 };
  assert.equal(combinar(1, 0, p), 0.75);
  assert.equal(combinar(0, 1, p), 0.25);
  assert.equal(combinar(0.8, 0.4, p), 0.7);
});

test('bordes exactos de los umbrales', () => {
  assert.equal(categoriaPorProbabilidad(0.65).id, 'falsa');
  assert.equal(categoriaPorProbabilidad(0.6499).id, 'verificar');
  assert.equal(categoriaPorProbabilidad(0.35).id, 'confiable');
  assert.equal(categoriaPorProbabilidad(0.3501).id, 'verificar');
  assert.equal(categoriaPorProbabilidad(0).id, 'confiable');
  assert.equal(categoriaPorProbabilidad(1).id, 'falsa');
});

test('el redondeo evita errores de punto flotante en el borde', () => {
  // 0.75·0.6 + 0.25·0.8 = 0.65 exacto (en flotante daría 0.6499999…)
  assert.equal(combinar(0.6, 0.8, { modelo: 0.75, heuristicas: 0.25 }), 0.65);
  assert.equal(clasificar({ pModelo: 0.65, riesgoH: 0, palabras: 100 }).categoria.id, 'falsa');
  assert.equal(clasificar({ pModelo: 0.35, riesgoH: 1, palabras: 100 }).categoria.id, 'confiable');
});

test('las señales de redacción no cambian la categoría (peso 0)', () => {
  assert.equal(clasificar({ pModelo: 0.2, riesgoH: 1, palabras: 100 }).categoria.id, 'confiable');
  assert.equal(clasificar({ pModelo: 0.9, riesgoH: 0, palabras: 100 }).categoria.id, 'falsa');
});

test('menos de 40 palabras fuerza "Requiere verificación"', () => {
  const r = clasificar({ pModelo: 0.99, riesgoH: 1, palabras: 39 });
  assert.equal(r.categoria.id, 'verificar');
  assert.equal(r.forzada, true);
  assert.equal(r.confianza, 'baja');
  assert.equal(clasificar({ pModelo: 0.99, riesgoH: 1, palabras: 40 }).categoria.id, 'falsa');
  assert.equal(clasificar({ pModelo: 0.01, riesgoH: 0, palabras: 20 }).categoria.id, 'verificar');
});

test('nivel de confianza', () => {
  assert.equal(nivelConfianza(0.95), 'alta');
  assert.equal(nivelConfianza(0.1), 'alta');
  assert.equal(nivelConfianza(0.7), 'media');
  assert.equal(nivelConfianza(0.55), 'baja');
});

test('explicación: conclusión del modelo primero y luego indicadores', () => {
  const indicadores = [
    { id: 'sensacionalista', detectado: true, peso: 0.25, mensaje: "lenguaje sensacionalista ('urgente')" },
    { id: 'sinFuente', detectado: true, peso: 0.15, mensaje: 'ninguna fuente citada' },
    { id: 'fuenteOficial', detectado: false, peso: -0.15, mensaje: 'cita fuentes' },
  ];
  const e = explicar({ pModelo: 0.82, indicadores });
  assert.match(e.resumen, /^El modelo estima un 82 %/);
  assert.match(e.resumen, /lenguaje sensacionalista \('urgente'\) y ninguna fuente citada\./);
  assert.equal(e.riesgos.length, 2);
  assert.equal(e.positivos.length, 0);
});
