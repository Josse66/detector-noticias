import { test } from 'node:test';
import assert from 'node:assert/strict';
import { analizarHeuristicas, riesgoHeuristico } from '../public/js/heuristics.js';

const det = (texto) => Object.fromEntries(analizarHeuristicas(texto).map((i) => [i.id, i.detectado]));

const CLICKBAIT = '¡¡URGENTE!! Lo que no quieren que sepas: un remedio MILAGRO cura todo en 3 días. '
  + 'Los medios ocultan la verdad. ¡Compártelo antes de que lo borren! ¡No lo vas a creer!';

const NEUTRAL = 'La Secretaría de Salud informó el 12 de marzo de 2024 que en Jalisco se aplicaron '
  + '1,250 dosis de la vacuna contra la influenza durante la última semana, de acuerdo con el boletín oficial.';

test('clickbait activa varios indicadores de riesgo', () => {
  const d = det(CLICKBAIT);
  assert.equal(d.mayusculas, true);
  assert.equal(d.exclamaciones, true);
  assert.equal(d.sensacionalista, true);
  assert.equal(d.compartir, true);
  assert.equal(d.sinFuente, true);
  assert.equal(d.tonoNeutral, false);
});

test('nota neutral activa indicadores positivos', () => {
  const d = det(NEUTRAL);
  assert.equal(d.sinFuente, false);
  assert.equal(d.fuenteOficial, true);
  assert.equal(d.datosConcretos, true);
  assert.equal(d.tonoNeutral, true);
  assert.equal(d.sensacionalista, false);
  assert.equal(d.sinDatos, false);
});

test('las siglas de instituciones no cuentan como mayúsculas excesivas', () => {
  const d = det('El IMSS y la UNAM firmaron un convenio, según informó el INEGI en su reporte anual de este año.');
  assert.equal(d.mayusculas, false);
});

test('una sigla desconocida repetida no cuenta como mayúsculas excesivas', () => {
  const d = det('Lo dio a conocer la SOGEM en sus redes sociales. La SOGEM lamentó el fallecimiento de la escritora a los 95 años.');
  assert.equal(d.mayusculas, false);
});

test('riesgo heurístico normalizado entre 0 y 1', () => {
  const rc = riesgoHeuristico(analizarHeuristicas(CLICKBAIT));
  const rn = riesgoHeuristico(analizarHeuristicas(NEUTRAL));
  assert.ok(rc > 0.6 && rc <= 1, `clickbait ${rc}`);
  assert.equal(rn, 0);
});

test('anotarTexto ubica las señales en el texto original sin perder caracteres', async () => {
  const { anotarTexto } = await import('../public/js/heuristics.js');
  const texto = '¡¡URGENTE!! Según la Secretaría de Salud, esto es increíble. ¡Compártelo ya! <b>x</b> 😱';
  const { segmentos, conteo } = anotarTexto(texto);
  assert.equal(segmentos.map((s) => s.texto).join(''), texto); // reconstruye el original exacto
  const marcas = segmentos.filter((s) => s.tipo).map((s) => `${s.tipo}:${s.texto}`);
  assert.ok(marcas.includes('alarma:URGENTE'));
  assert.ok(marcas.includes('alarma:increíble'));
  assert.ok(marcas.includes('compartir:Compártelo'));
  assert.ok(marcas.includes('fuente:Según'));
  assert.ok(marcas.includes('fuente:Secretaría'));
  assert.ok(marcas.includes('exclamacion:¡¡'));
  assert.ok(conteo.alarma >= 2);
});

test('anotarTexto respeta palabras completas', async () => {
  const { anotarTexto } = await import('../public/js/heuristics.js');
  const { segmentos } = anotarTexto('El secretario habló de la bombacha y de comparte-mente nada.');
  assert.equal(segmentos.filter((s) => s.tipo === 'alarma').length, 0); // "secreto" ≠ "secretario", "bomba" ≠ "bombacha"
});
