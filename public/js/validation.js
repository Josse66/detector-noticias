// validation.js — Reglas de entrada antes de llamar al modelo. Módulo puro.
import { countWords, normalize, STOPWORDS } from './preprocess.js';

export const LIMITES = {
  minPalabras: 15,        // por debajo se bloquea
  palabrasContexto: 40,   // entre 15 y 40 se permite, pero se fuerza "Requiere verificación"
  maxPalabras: 5000,      // se recorta a esta cantidad
  maxCaracteres: 30000,   // también es el maxlength del textarea
};

export const MENSAJES = {
  vacio: 'Escribe o pega el texto de una noticia.',
  corto: `El texto es muy corto. Escribe al menos ${LIMITES.minPalabras} palabras para poder analizarlo.`,
  incompleto: `El texto tiene menos de ${LIMITES.palabrasContexto} palabras: no hay contexto suficiente, así que el resultado se marca como "Requiere verificación".`,
  recortado: `El texto es demasiado extenso: se analizaron solo las primeras ${LIMITES.maxPalabras.toLocaleString('es-MX')} palabras (máximo ${LIMITES.maxCaracteres.toLocaleString('es-MX')} caracteres).`,
  sinVocabulario: 'No se pudo analizar: el texto no contiene suficiente vocabulario reconocible en español.',
  modelo: 'El modelo no se pudo cargar. Revisa tu conexión e inténtalo de nuevo.',
};

/** Recorta el texto a `max` palabras conservando el formato original. */
export function recortarPalabras(texto, max) {
  const re = /\S+/g;
  let n = 0, m, fin = texto.length;
  while ((m = re.exec(texto)) !== null) {
    if (++n === max) { fin = m.index + m[0].length; break; }
  }
  return texto.slice(0, fin);
}

/**
 * Valida el texto de entrada.
 * @returns {{ ok: boolean, codigo: string, mensaje?: string, texto: string,
 *             palabras: number, avisos: string[], incompleto: boolean, recortado: boolean }}
 */
export function validarEntrada(entrada) {
  const crudo = typeof entrada === 'string' ? entrada : '';
  const base = { texto: '', palabras: 0, avisos: [], incompleto: false, recortado: false };

  if (crudo.trim() === '') return { ...base, ok: false, codigo: 'vacio', mensaje: MENSAJES.vacio };

  let texto = crudo.trim();
  let recortado = false;
  if (texto.length > LIMITES.maxCaracteres) { texto = texto.slice(0, LIMITES.maxCaracteres); recortado = true; }
  if (countWords(texto) > LIMITES.maxPalabras) { texto = recortarPalabras(texto, LIMITES.maxPalabras); recortado = true; }

  const palabras = countWords(texto);
  if (palabras < LIMITES.minPalabras) {
    return { ...base, texto, palabras, ok: false, codigo: 'corto', mensaje: MENSAJES.corto };
  }

  const avisos = [];
  const incompleto = palabras < LIMITES.palabrasContexto;
  if (incompleto) avisos.push(MENSAJES.incompleto);
  if (recortado) avisos.push(MENSAJES.recortado);
  return { ok: true, codigo: 'ok', texto, palabras, avisos, incompleto, recortado };
}

// Detección de idioma ligera: en español, las palabras vacías ("de", "la", "que", "el"…)
// son una gran parte del texto. En el corpus (dev + test) el mínimo es 0.28 y la mediana 0.50;
// un texto en inglés da 0.00. Por debajo de 0.15 se rechaza.
export const MIN_ESPANOL = 0.15;

/** Proporción de palabras que son palabras vacías del español (0–1). */
export function proporcionEspanol(texto) {
  const palabras = normalize(texto).split(' ').filter(Boolean);
  if (!palabras.length) return 0;
  let n = 0;
  for (const p of palabras) if (STOPWORDS.has(p)) n++;
  return n / palabras.length;
}

// Proporción mínima de palabras (sin stopwords) que deben estar en el vocabulario.
// En el corpus de prueba el mínimo es 0.40; un texto en inglés da ~0.23.
export const MIN_COBERTURA = 0.3;

/** Proporción de tokens que existen en el vocabulario del modelo (0–1). */
export function coberturaVocabulario(tokens, vocab) {
  if (!tokens.length) return 0;
  let conocidos = 0;
  for (const t of tokens) if (Object.prototype.hasOwnProperty.call(vocab, t)) conocidos++;
  return conocidos / tokens.length;
}

/** true si el vector TF-IDF quedó en ceros (sin vocabulario reconocible). */
export function vectorVacio(vec) {
  for (let i = 0; i < vec.length; i++) if (vec[i] !== 0) return false;
  return true;
}
