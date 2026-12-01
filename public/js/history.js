// history.js — Historial de las últimas 10 consultas en localStorage.
// Recibe el almacenamiento como parámetro para poder probarlo en Node.

export const CLAVE = 'detector-noticias:historial:v1';
export const MAX_ENTRADAS = 10;
export const LARGO_EXTRACTO = 80;

function getStorage(storage) {
  if (storage) return storage;
  try { return globalThis.localStorage ?? null; } catch { return null; }
}

export function extracto(texto, largo = LARGO_EXTRACTO) {
  const limpio = String(texto).replace(/\s+/g, ' ').trim();
  return limpio.length > largo ? `${limpio.slice(0, largo - 1).trimEnd()}…` : limpio;
}

export function leerHistorial(storage) {
  const s = getStorage(storage);
  if (!s) return [];
  try {
    const datos = JSON.parse(s.getItem(CLAVE) || '[]');
    return Array.isArray(datos) ? datos.slice(0, MAX_ENTRADAS) : [];
  } catch {
    return [];
  }
}

/** Agrega una entrada al inicio y conserva solo las últimas 10. Devuelve la lista nueva. */
export function agregarAlHistorial(texto, resultado, storage) {
  const s = getStorage(storage);
  const entrada = {
    id: `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`,
    fecha: new Date().toISOString(),
    extracto: extracto(texto),
    resultado,
  };
  const lista = [entrada, ...leerHistorial(s)].slice(0, MAX_ENTRADAS);
  if (s) {
    try { s.setItem(CLAVE, JSON.stringify(lista)); } catch { /* cuota llena o modo privado */ }
  }
  return lista;
}

export function borrarHistorial(storage) {
  const s = getStorage(storage);
  try { s?.removeItem(CLAVE); } catch { /* ignorar */ }
  return [];
}
