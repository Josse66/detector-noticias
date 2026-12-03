// model.js — Carga (singleton), warm-up, predicción y caché del modelo de ESTILO:
// n-gramas de caracteres (2 a 4) → TF-IDF → capa densa sigmoide, ejecutada con TensorFlow.js.
// Usa la variable global `tf` que se inyecta desde el CDN la primera vez que hace falta.
import { hashString } from './preprocess.js';
import { proporcionEspanol, MIN_ESPANOL } from './validation.js';
import { vectorDenso, formaCanonica } from './charmodel.js';

// Al reentrenar, subir este número: los archivos de /model/ se cachean como "immutable".
export const MODEL_VERSION = 3;
const BASE = './model/estilo/';
const MAX_CACHE = 100;

// Interruptores de depuración para medir el "antes" de las optimizaciones (PRUEBAS.md):
//   ?sinwarmup → no precalienta el modelo · ?sincache → no usa caché de resultados
const params = typeof location !== 'undefined' ? new URLSearchParams(location.search) : new URLSearchParams();
export const DEPURACION = { sinWarmup: params.has('sinwarmup'), sinCache: params.has('sincache') };

const estado = {
  fase: 'inactivo',          // inactivo | cargando | listo | error
  error: null,
  backend: null,
  tiempos: { carga: null, warmup: null },
  meta: null,                // métricas y configuración del modelo (vocab.json sin los n-gramas)
};
let promesa = null;
let modelo = null;
let estilo = null;           // { rango, idf, indice }
const oyentes = new Set();
const cache = new Map();

function emitir() { for (const fn of oyentes) fn({ ...estado }); }
export function alCambiarEstado(fn) { oyentes.add(fn); fn({ ...estado }); return () => oyentes.delete(fn); }
export function getEstado() { return { ...estado }; }

async function elegirBackend() {
  for (const b of ['webgl', 'cpu']) {
    try {
      if (await tf.setBackend(b)) { await tf.ready(); return tf.getBackend(); }
    } catch { /* probar el siguiente */ }
  }
  await tf.ready();
  return tf.getBackend();
}

// TensorFlow.js se inyecta desde el CDN solo cuando se necesita. Si falla, se puede reintentar.
export const TF_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
let promesaTF = null;
function asegurarTF() {
  if (typeof tf !== 'undefined') return Promise.resolve();
  if (promesaTF) return promesaTF;
  promesaTF = new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = TF_URL;
    s.async = true;
    s.crossOrigin = 'anonymous';
    s.onload = () => resolve();
    s.onerror = () => {
      s.remove();
      promesaTF = null;
      reject(new Error('No se pudo descargar TensorFlow.js. Revisa tu conexión a internet.'));
    };
    document.head.appendChild(s);
  });
  return promesaTF;
}

async function fetchJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status} al descargar ${url}`);
  return r.json();
}

/** Carga el modelo una sola vez. Llamadas repetidas devuelven la misma promesa. */
export function cargarModelo() {
  if (promesa) return promesa;
  promesa = (async () => {
    estado.fase = 'cargando'; estado.error = null; emitir();
    const t0 = performance.now();
    const v = `?v=${MODEL_VERSION}`;
    // El vocabulario se descarga en paralelo con TensorFlow.js.
    const vocabP = fetchJson(`${BASE}vocab.json${v}`);
    await asegurarTF();
    estado.backend = await elegirBackend();
    const [m, voc] = await Promise.all([
      tf.loadLayersModel(`${BASE}model.json${v}`, { weightUrlConverter: async (f) => `${BASE}${f}${v}` }),
      vocabP,
    ]);
    modelo = m;
    const indice = new Map();
    voc.ngramas.forEach((g, i) => indice.set(g, i));
    estilo = { rango: voc.rango, idf: voc.idf, indice };
    estado.tiempos.carga = performance.now() - t0;

    // Warm-up: la primera inferencia compila los kernels; la hacemos con un tensor de ceros.
    const t1 = performance.now();
    if (!DEPURACION.sinWarmup) tf.tidy(() => modelo.predict(tf.zeros([1, voc.idf.length])).dataSync());
    estado.tiempos.warmup = performance.now() - t1;

    const { ngramas, idf, ...meta } = voc;
    estado.meta = meta;
    estado.fase = 'listo';
    emitir();
    return estado;
  })().catch((err) => {
    console.error('[modelo]', err);
    estado.fase = 'error';
    estado.error = err.message || String(err);
    promesa = null; // permite reintentar
    emitir();
    throw err;
  });
  return promesa;
}

/**
 * Predice la probabilidad de "falsa" (0–1) según el estilo de redacción.
 * Usa una caché por hash de la forma canónica del texto (exactamente lo que ve el modelo).
 * @returns {Promise<{ pModelo: number|null, sinVocabulario: boolean, desdeCache: boolean,
 *                     tiempoMs: number, reconocidos: number, espanol: number }>}
 */
export async function predecir(texto) {
  await cargarModelo();
  const t0 = performance.now();
  const clave = hashString(formaCanonica(texto));
  if (!DEPURACION.sinCache && cache.has(clave)) {
    const r = cache.get(clave);
    cache.delete(clave); cache.set(clave, r); // LRU: mover al final
    return { ...r, desdeCache: true, tiempoMs: performance.now() - t0 };
  }

  const espanol = proporcionEspanol(texto);
  const { vector, reconocidos } = vectorDenso(estilo, texto);
  let r;
  if (reconocidos === 0 || espanol < MIN_ESPANOL) {
    r = { pModelo: null, sinVocabulario: true, reconocidos, espanol };
  } else {
    const p = tf.tidy(() => modelo.predict(tf.tensor2d(vector, [1, vector.length])).dataSync()[0]);
    r = { pModelo: p, sinVocabulario: false, reconocidos, espanol };
  }
  cache.set(clave, r);
  if (cache.size > MAX_CACHE) cache.delete(cache.keys().next().value);
  return { ...r, desdeCache: false, tiempoMs: performance.now() - t0 };
}

/** Para depuración desde la consola: número de tensores vivos. */
export function memoria() {
  return typeof tf !== 'undefined' ? tf.memory() : null;
}
