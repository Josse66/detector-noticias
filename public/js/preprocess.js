// preprocess.js — Módulo COMPARTIDO entre el entrenamiento (Node) y el navegador.
// Es puro: no usa DOM ni APIs de Node, para que la tokenización sea idéntica
// al entrenar y al predecir.

const ENE = '';         // marcador temporal para conservar la ñ durante el NFD
const ENE_RE = new RegExp(ENE, 'g');

// Stopwords en español, ya normalizadas (sin acentos, en minúsculas).
export const STOPWORDS = new Set(`
a acuerdo al algo algun alguna algunas alguno algunos ante antes aqui asi aun
aunque bajo bien cada casi como con contra cual cuales cualquier cuando cuanto
de del desde donde dos e el ella ellas ello ellos en entre era eran eres es esa
esas ese eso esos esta estaba estaban estado estamos estan estar estas este esto
estos estoy fue fueron fui ha habia habian haber habra han has hasta hay he la
las le les lo los mas me mi mis mismo mucho muchos muy nada ni no nos nosotros
nuestra nuestro o os otra otras otro otros para pero poco por porque pues que
quien quienes se sea sean ser sera si sido siempre sin sino sobre solo son su
sus tal tambien tan tanto te tenemos tener tengo ti tiene tienen toda todas todo
todos tras tu tus un una unas uno unos usted ustedes va van vez y ya yo
cual luego mientras donde ademas segun hacia durante etc asimismo cuya cuyo
dicho dijo hacer hace hecho puede pueden parte despues ahora sus esa
`.trim().split(/\s+/));

/**
 * Normaliza un texto: minúsculas, sin acentos (conserva la ñ), sin URLs,
 * correos, HTML ni emojis; los números se vuelven " num " y los signos, espacios.
 */
export function normalize(text) {
  if (typeof text !== 'string') return '';
  let t = text.toLowerCase();
  t = t.replace(/<[^>]*>/g, ' ');                       // etiquetas HTML
  t = t.replace(/&[a-z#0-9]+;/g, ' ');                   // entidades HTML
  t = t.replace(/(https?:\/\/|www\.)\S+/g, ' ');         // URLs
  t = t.replace(/[^\s@]+@[^\s@]+\.[^\s@]+/g, ' ');       // correos
  t = t.replace(/ñ/g, ENE);                              // proteger la ñ
  t = t.normalize('NFD').replace(/[̀-ͯ]/g, ''); // quitar acentos
  t = t.replace(/\d+(?:[.,]\d+)*/g, ' num ');            // dígitos → num
  t = t.replace(new RegExp(`[^a-z${ENE}\\s]`, 'g'), ' '); // signos, emojis, símbolos
  t = t.replace(ENE_RE, 'ñ');
  return t.replace(/\s+/g, ' ').trim();
}

/** Normaliza y separa en tokens, sin stopwords ni tokens de menos de 2 caracteres. */
export function tokenize(text) {
  const norm = normalize(text);
  if (!norm) return [];
  return norm.split(' ').filter((w) => w.length >= 2 && !STOPWORDS.has(w));
}

/** Agrega bigramas ("a_b") a una lista de unigramas. */
export function withBigrams(tokens) {
  const out = tokens.slice();
  for (let i = 0; i < tokens.length - 1; i++) out.push(`${tokens[i]}_${tokens[i + 1]}`);
  return out;
}

/** Tokens que usa el modelo según su configuración (unigramas o + bigramas). */
export function features(text, { bigrams = false } = {}) {
  const toks = tokenize(text);
  return bigrams ? withBigrams(toks) : toks;
}

/**
 * Construye el vocabulario a partir de documentos ya tokenizados.
 * Ordena por frecuencia de documento (desc) y luego alfabéticamente, para que
 * el resultado sea determinista.
 * @returns {{ vocab: Record<string, number>, idf: number[] }}
 */
export function buildVocab(docs, maxSize = 3000, minDf = 2) {
  const df = new Map();
  for (const tokens of docs) {
    for (const tok of new Set(tokens)) df.set(tok, (df.get(tok) || 0) + 1);
  }
  const N = docs.length;
  const entries = [...df.entries()]
    .filter(([, c]) => c >= minDf)
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
    .slice(0, maxSize);

  const vocab = {};
  const idf = [];
  entries.forEach(([tok, c], i) => {
    vocab[tok] = i;
    idf.push(+(Math.log((1 + N) / (1 + c)) + 1).toFixed(6)); // idf suavizado
  });
  return { vocab, idf };
}

/**
 * Vector TF-IDF (tf sublineal 1 + ln(tf)) normalizado L2.
 * @returns {Float32Array} de longitud `size` (por defecto, el tamaño del vocabulario)
 */
export function vectorize(tokens, vocab, idf, size = idf.length) {
  const vec = new Float32Array(size);
  const counts = new Map();
  for (const tok of tokens) {
    const idx = vocab[tok];
    if (idx !== undefined && idx < size) counts.set(idx, (counts.get(idx) || 0) + 1);
  }
  let norm = 0;
  for (const [idx, c] of counts) {
    const v = (1 + Math.log(c)) * idf[idx];
    vec[idx] = v;
    norm += v * v;
  }
  if (norm > 0) {
    const inv = 1 / Math.sqrt(norm);
    for (const idx of counts.keys()) vec[idx] *= inv;
  }
  return vec;
}

/** Cuenta palabras "visibles" del texto original (para validación y reglas). */
export function countWords(text) {
  if (typeof text !== 'string') return 0;
  const m = text.trim().match(/\S+/g);
  return m ? m.length : 0;
}

/** Hash rápido (cyrb53) para usar como clave de caché. */
export function hashString(str, seed = 0) {
  let h1 = 0xdeadbeef ^ seed, h2 = 0x41c6ce57 ^ seed;
  for (let i = 0; i < str.length; i++) {
    const ch = str.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(36);
}
