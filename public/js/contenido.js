// contenido.js — "Análisis profundo": un transformer en español (ELECTRA small, Electricidad)
// afinado con el corpus, cuantizado a int8 y ejecutado en el navegador con Transformers.js
// (ONNX Runtime en WebAssembly). Lee el SIGNIFICADO de las frases, no solo el estilo.
// Es opcional porque pesa ~20 MB la primera vez (después queda en la caché del navegador).

export const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
export const CONTENIDO_VERSION = 1;
const RUTA = './model/';
const NOMBRE = 'contenido';

const estado = { fase: 'inactivo', error: null, progreso: 0, tiempos: { carga: null } };
let promesa = null;
let clasificador = null;
const oyentes = new Set();
const cache = new Map();

function emitir() { for (const fn of oyentes) fn({ ...estado }); }
export function alCambiarContenido(fn) { oyentes.add(fn); fn({ ...estado }); return () => oyentes.delete(fn); }
export function estadoContenido() { return { ...estado }; }

/** Descarga y prepara el transformer una sola vez. */
export function cargarContenido() {
  if (promesa) return promesa;
  promesa = (async () => {
    estado.fase = 'cargando'; estado.error = null; estado.progreso = 0; emitir();
    const t0 = performance.now();
    const { pipeline, env } = await import(/* @vite-ignore */ TRANSFORMERS_URL);
    env.allowRemoteModels = false;          // nada se pide a servidores de terceros
    env.allowLocalModels = true;
    env.localModelPath = new URL(RUTA, location.href).href;
    const archivos = new Map();
    clasificador = await pipeline('text-classification', NOMBRE, {
      dtype: 'q8',
      progress_callback: (p) => {
        if (p.status === 'progress' && p.total) {
          archivos.set(p.file, [p.loaded, p.total]);
          let a = 0, b = 0;
          for (const [x, y] of archivos.values()) { a += x; b += y; }
          estado.progreso = b ? a / b : 0; emitir();
        }
      },
    });
    // Warm-up: la primera inferencia compila el grafo.
    await clasificador('Texto de prueba para preparar el modelo.', { top_k: null });
    estado.tiempos.carga = performance.now() - t0;
    estado.fase = 'listo'; estado.progreso = 1; emitir();
  })().catch((err) => {
    console.error('[contenido]', err);
    estado.fase = 'error'; estado.error = err.message || String(err);
    promesa = null; emitir();
    throw err;
  });
  return promesa;
}

/** Probabilidad de "falsa" según el contenido (0–1). Con caché por texto. */
export async function predecirContenido(texto, clave) {
  await cargarContenido();
  const t0 = performance.now();
  if (cache.has(clave)) return { ...cache.get(clave), desdeCache: true, tiempoMs: performance.now() - t0 };
  const salida = await clasificador(texto, { top_k: null, truncation: true });
  const falsa = salida.find((s) => s.label === 'falsa')?.score ?? 0;
  const r = { pContenido: falsa };
  cache.set(clave, r);
  if (cache.size > 50) cache.delete(cache.keys().next().value);
  return { ...r, desdeCache: false, tiempoMs: performance.now() - t0 };
}
