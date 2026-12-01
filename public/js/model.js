// model.js — Carga (singleton), warm-up, predicción y caché del modelo.
// Usa la variable global `tf` que carga el <script> de TensorFlow.js desde el CDN.
import { tokenize, withBigrams, normalize, vectorize, hashString } from './preprocess.js';
import { vectorVacio, coberturaVocabulario, MIN_COBERTURA } from './validation.js';

// Al reentrenar, subir este número: los archivos de /model/ se cachean como "immutable".
export const MODEL_VERSION = 2;
const BASE = './model/';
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
  meta: null,                // contenido de vocab.json (sin el vocabulario)
};
let promesa = null;
let modelo = null;
let vocabulario = null;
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

// TensorFlow.js se inyecta desde el CDN solo cuando se necesita (después del primer
// pintado), para que la página cargue rápido. Si falla, se puede reintentar.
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
    await asegurarTF();
    estado.backend = await elegirBackend();
    const v = `?v=${MODEL_VERSION}`;
    const [m, voc] = await Promise.all([
      tf.loadLayersModel(`${BASE}model.json${v}`, { weightUrlConverter: async (f) => `${BASE}${f}${v}` }),
      fetchJson(`${BASE}vocab.json${v}`),
    ]);
    modelo = m;
    vocabulario = voc;
    estado.tiempos.carga = performance.now() - t0;

    // Warm-up: la primera inferencia compila los kernels; la hacemos con un tensor de ceros.
    const t1 = performance.now();
    if (!DEPURACION.sinWarmup) tf.tidy(() => modelo.predict(tf.zeros([1, voc.maxSize])).dataSync());
    estado.tiempos.warmup = performance.now() - t1;

    const { vocab, idf, ...meta } = voc;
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
 * Predice la probabilidad de "falsa" (0–1).
 * Usa una caché por hash del texto normalizado para no volver a llamar al modelo.
 * @returns {Promise<{ pModelo: number|null, sinVocabulario: boolean, desdeCache: boolean,
 *                     tiempoMs: number, tokens: number }>}
 */
export async function predecir(texto) {
  await cargarModelo();
  const t0 = performance.now();
  const clave = hashString(normalize(texto));
  if (!DEPURACION.sinCache && cache.has(clave)) {
    const r = cache.get(clave);
    cache.delete(clave); cache.set(clave, r); // LRU: mover al final
    return { ...r, desdeCache: true, tiempoMs: performance.now() - t0 };
  }

  const unigramas = tokenize(texto);
  const toks = vocabulario.bigrams ? withBigrams(unigramas) : unigramas;
  const vec = vectorize(toks, vocabulario.vocab, vocabulario.idf, vocabulario.maxSize);
  const cobertura = coberturaVocabulario(unigramas, vocabulario.vocab);
  let r;
  if (vectorVacio(vec) || cobertura < MIN_COBERTURA) {
    r = { pModelo: null, sinVocabulario: true, tokens: toks.length, cobertura };
  } else {
    const p = tf.tidy(() => modelo.predict(tf.tensor2d(vec, [1, vocabulario.maxSize])).dataSync()[0]);
    r = { pModelo: p, sinVocabulario: false, tokens: toks.length, cobertura };
  }
  cache.set(clave, r);
  if (cache.size > MAX_CACHE) cache.delete(cache.keys().next().value);
  return { ...r, desdeCache: false, tiempoMs: performance.now() - t0 };
}

/** Para depuración desde la consola: número de tensores vivos. */
export function memoria() {
  return typeof tf !== 'undefined' ? tf.memory() : null;
}
