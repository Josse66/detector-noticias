// charmodel.js — Modelo de estilo: n-gramas de caracteres (2 a 4) + TF-IDF + regresión logística.
// Reproduce exactamente el analizador `char_wb` de scikit-learn con el que se entrenó
// (training/char_modelo.py), para que Python y el navegador den la misma probabilidad.
// Módulo puro: sirve en Node (pruebas) y en el navegador.

/** Quita HTML, entidades, URLs y correos (igual que limpiar() en training/char_modelo.py). */
export function limpiarTexto(t) {
  return String(t)
    .replace(/<[^>]*>/g, ' ')
    .replace(/&[a-zA-Z#0-9]+;/g, ' ')
    .replace(/(https?:\/\/|www\.)\S+/gi, ' ')
    .replace(/[^\s@]+@[^\s@]+\.[^\s@]+/g, ' ');
}

/** n-gramas `char_wb` de scikit-learn: por palabra, rodeada de espacios. */
export function charWbNgrams(texto, minN = 2, maxN = 4) {
  const t = String(texto).toLowerCase().replace(/\s\s+/g, ' ');
  const out = [];
  for (const palabra of t.split(/\s+/)) {
    if (!palabra) continue;
    const w = Array.from(` ${palabra} `); // por puntos de código, como Python
    const L = w.length;
    for (let n = minN; n <= maxN; n++) {
      let offset = 0;
      out.push(w.slice(0, n).join(''));
      while (offset + n < L) {
        offset += 1;
        out.push(w.slice(offset, offset + n).join(''));
      }
      if (offset === 0) break; // palabra más corta que n: se cuenta una sola vez
    }
  }
  return out;
}

/** Prepara el modelo exportado (mapa n-grama → índice). */
export function prepararCharModel(json) {
  const indice = new Map();
  json.ngramas.forEach((g, i) => indice.set(g, i));
  return { ...json, indice };
}

/** Lo que realmente ve el modelo: limpio, en minúsculas y con espacios colapsados (clave de caché). */
export function formaCanonica(texto) {
  return limpiarTexto(texto).toLowerCase().replace(/\s+/g, ' ').trim();
}

/**
 * Vector TF-IDF (tf sublineal × idf, normalizado L2) disperso: pares [índice, valor].
 * `modelo` necesita `rango`, `idf` e `indice` (Map n-grama → posición).
 */
export function vectorDisperso(modelo, texto) {
  const [minN, maxN] = modelo.rango;
  const conteo = new Map();
  for (const g of charWbNgrams(limpiarTexto(texto), minN, maxN)) {
    const i = modelo.indice.get(g);
    if (i !== undefined) conteo.set(i, (conteo.get(i) || 0) + 1);
  }
  const pares = [];
  let norma = 0;
  for (const [i, c] of conteo) {
    const v = (1 + Math.log(c)) * modelo.idf[i];
    pares.push([i, v]);
    norma += v * v;
  }
  norma = Math.sqrt(norma) || 1;
  for (const p of pares) p[1] /= norma;
  return pares;
}

/** Vector denso Float32Array para TensorFlow.js. */
export function vectorDenso(modelo, texto) {
  const v = new Float32Array(modelo.idf.length);
  const pares = vectorDisperso(modelo, texto);
  for (const [i, x] of pares) v[i] = x;
  return { vector: v, reconocidos: pares.length };
}

/** Probabilidad exacta en JS (sin TF.js), útil para pruebas: necesita `coef` e `intercepto`. */
export function predecirChar(modelo, texto) {
  const pares = vectorDisperso(modelo, texto);
  let z = modelo.intercepto;
  for (const [i, v] of pares) z += v * modelo.coef[i];
  return { p: 1 / (1 + Math.exp(-z)), reconocidos: pares.length };
}
