import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  combinar, categoriaPorProbabilidad, clasificar, explicar, nivelConfianza,
  UMBRAL_FALSA, UMBRAL_CONFIABLE, PESO_MODELO, PESO_HEURISTICAS,
} from '../public/js/classifier.js';

test('constantes del plan', () => {
  assert.equal(PESO_MODELO + PESO_HEURISTICAS, 1);
  assert.equal(UMBRAL_FALSA, 0.65);
  assert.equal(UMBRAL_CONFIABLE, 0.35);
});

test('combinar = 0.75·modelo + 0.25·heurísticas', () => {
  assert.equal(combinar(1, 0), 0.75);
  assert.equal(combinar(0, 1), 0.25);
  assert.equal(combinar(0.8, 0.4), 0.7);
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
  assert.equal(clasificar({ pModelo: 0.6, riesgoH: 0.8, palabras: 100 }).categoria.id, 'falsa');
  // 0.75·0.4 + 0.25·0.2 = 0.35
  assert.equal(clasificar({ pModelo: 0.4, riesgoH: 0.2, palabras: 100 }).categoria.id, 'confiable');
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
