// heuristics.js — Indicadores de redacción que explican el resultado. Módulo puro.
// Cada indicador devuelve { id, detectado, peso, mensaje, evidencias }.
// Peso positivo = sube el riesgo; peso negativo = lo baja.
import { normalize, countWords } from './preprocess.js';

// Las listas se escriben con acentos y se normalizan una vez al cargar el módulo.
// Se guarda la forma original de cada frase para mostrarla en la explicación.
const ORIGINAL = new Map();
const prep = (lista) => [...new Set(lista.map((f) => {
  const n = normalize(f);
  if (n && !ORIGINAL.has(n)) ORIGINAL.set(n, f);
  return n;
}).filter(Boolean))];
const mostrar = (n) => ORIGINAL.get(n) ?? n;

export const SENSACIONALISTAS = prep([
  'urgente', 'impactante', 'no lo vas a creer', 'no vas a creer', 'lo que no quieren que sepas',
  'milagro', 'milagroso', '100% comprobado', 'comprobado al 100%', 'los medios ocultan',
  'ocultan la verdad', 'increíble', 'escándalo', 'escandaloso', 'alarmante', 'última hora',
  'secreto', 'te sorprenderá', 'sorprendente', 'nadie te lo dice', 'la verdad sobre',
  'conspiración', 'cura definitiva', 'antes de que lo borren', 'viral', 'atención', 'aterrador',
  'terrible', 'bomba', 'exclusiva', 'insólito', 'brutal', 'desgarrador', 'polémico',
]);

export const COMPARTIR = prep([
  'comparte', 'compártelo', 'compartan', 'compártanlo', 'reenvía', 'reenvíalo', 'reenvíen',
  'difunde', 'difúndelo', 'difundan', 'pásalo', 'pasalo', 'que todos se enteren',
  'hazlo viral', 'compartir con todos tus contactos', 'manda a tus contactos',
]);

export const ATRIBUCION = prep([
  'según', 'de acuerdo con', 'de acuerdo a', 'informó', 'informa', 'declaró', 'señaló',
  'afirmó', 'explicó', 'indicó', 'precisó', 'detalló', 'aseguró', 'comunicado', 'en entrevista',
  'en conferencia', 'reportó', 'publicó', 'dio a conocer', 'fuentes', 'boletín', 'portavoz',
  'vocero', 'citado por',
]);

export const INSTITUCIONES = prep([
  'secretaría', 'gobierno', 'instituto', 'universidad', 'unam', 'ipn', 'imss', 'issste', 'inegi',
  'ssa', 'sep', 'sat', 'ine', 'cofepris', 'conagua', 'banxico', 'banco de méxico', 'pemex', 'cfe',
  'senado', 'cámara de diputados', 'congreso', 'suprema corte', 'scjn', 'fiscalía', 'ayuntamiento',
  'presidencia', 'oms', 'onu', 'unicef', 'ocde', 'fmi', 'banco mundial', 'protección civil',
  'servicio meteorológico', 'ministerio', 'policía', 'ejército', 'guardia nacional', 'tribunal',
  'juez', 'comisión nacional', 'conacyt', 'conahcyt', 'profeco', 'cndh',
]);

export const MEDIOS = prep([
  'reforma', 'el universal', 'milenio', 'la jornada', 'proceso', 'excélsior', 'el financiero',
  'el economista', 'animal político', 'aristegui', 'televisa', 'tv azteca', 'reuters', 'afp',
  'efe', 'associated press', 'bbc', 'cnn', 'el país', 'notimex', 'forbes', 'infobae',
]);

const MESES = prep(['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto',
  'septiembre', 'setiembre', 'octubre', 'noviembre', 'diciembre', 'lunes', 'martes', 'miércoles',
  'jueves', 'viernes', 'sábado', 'domingo', 'ayer', 'hoy']);

export const LUGARES = prep([
  'méxico', 'ciudad de méxico', 'cdmx', 'jalisco', 'guadalajara', 'nuevo león', 'monterrey',
  'puebla', 'veracruz', 'oaxaca', 'chiapas', 'guerrero', 'michoacán', 'sonora', 'sinaloa',
  'chihuahua', 'coahuila', 'tamaulipas', 'yucatán', 'mérida', 'quintana roo', 'cancún', 'tabasco',
  'campeche', 'hidalgo', 'querétaro', 'guanajuato', 'zacatecas', 'durango', 'nayarit', 'colima',
  'aguascalientes', 'morelos', 'tlaxcala', 'baja california', 'tijuana', 'san luis potosí',
  'estado de méxico', 'toluca', 'estados unidos', 'washington', 'españa', 'madrid', 'argentina',
  'colombia', 'chile', 'perú', 'venezuela', 'cuba', 'brasil', 'china', 'rusia', 'europa', 'alcaldía',
  'municipio', 'estado de', 'ciudad de', 'colonia', 'calle', 'avenida',
]);

/** Busca frases (ya normalizadas) dentro de un texto normalizado, respetando palabras completas. */
export function buscar(norm, lista) {
  const padded = ` ${norm} `;
  return lista.filter((f) => padded.includes(` ${f} `));
}

const SIGLAS = new Set([...INSTITUCIONES, ...MEDIOS, 'cdmx', 'eeuu', 'covid', 'pri', 'pan', 'prd', 'morena']);

function contarMayusculas(texto) {
  // Las siglas conocidas (IMSS, UNAM, INEGI…) no cuentan ni en el porcentaje ni como "gritos".
  const palabrasTexto = (texto.match(/\p{L}+/gu) || []).filter((w) => !SIGLAS.has(normalize(w)));
  let letras = 0, mayus = 0;
  const gritos = [];
  for (const w of palabrasTexto) {
    letras += w.length;
    const up = (w.match(/\p{Lu}/gu) || []).length;
    mayus += up;
    if (w.length >= 4 && up === w.length) gritos.push(w);
  }
  // Palabras distintas: una sigla desconocida repetida ("SOGEM … SOGEM") no es "gritar".
  return { ratio: letras ? mayus / letras : 0, letras, palabras: [...new Set(gritos)] };
}

/** Analiza el texto y devuelve la lista de indicadores. */
export function analizarHeuristicas(texto) {
  const norm = normalize(texto);
  const palabras = countWords(texto);

  const may = contarMayusculas(texto);
  const exclam = (texto.match(/[!¡]/g) || []).length;
  const dobles = /!!|\?!|!\?|¡¡|¿¡|¡¿/.test(texto);
  const sens = buscar(norm, SENSACIONALISTAS);
  const comp = buscar(norm, COMPARTIR);
  const atrib = buscar(norm, ATRIBUCION);
  const inst = buscar(norm, INSTITUCIONES);
  const medios = buscar(norm, MEDIOS);
  const fechas = buscar(norm, MESES).length > 0 || /\b(19|20)\d{2}\b|\b\d{1,2}\/\d{1,2}\/\d{2,4}\b/.test(texto);
  const cifras = /\d/.test(texto);
  const lugares = buscar(norm, LUGARES);

  const mayusExcesivas = (may.letras >= 20 && may.ratio > 0.15) || may.palabras.length >= 2;
  const exclamaciones = exclam > 2 || dobles;
  const sinFuente = atrib.length === 0 && inst.length === 0 && medios.length === 0;
  const sinDatos = !fechas && !cifras && lugares.length === 0;
  const tonoNeutral = !mayusExcesivas && !exclamaciones && sens.length === 0 && comp.length === 0;

  const cita = (arr) => arr.slice(0, 4).map((s) => `'${mostrar(s)}'`).join(', ');

  return [
    {
      id: 'mayusculas', peso: 0.15, detectado: mayusExcesivas,
      mensaje: may.palabras.length >= 2
        ? `uso excesivo de mayúsculas (${may.palabras.slice(0, 3).join(', ')})`
        : `uso excesivo de mayúsculas (${Math.round(may.ratio * 100)} % de las letras)`,
      evidencias: may.palabras.slice(0, 5),
    },
    {
      id: 'exclamaciones', peso: 0.15, detectado: exclamaciones,
      mensaje: `exclamaciones o interrogaciones repetidas (${exclam} signos de exclamación)`,
      evidencias: [],
    },
    {
      id: 'sensacionalista', peso: 0.25, detectado: sens.length > 0,
      mensaje: `lenguaje sensacionalista (${cita(sens)})`, evidencias: sens,
    },
    {
      id: 'sinFuente', peso: 0.15, detectado: sinFuente,
      mensaje: 'ninguna fuente citada (no menciona instituciones, medios ni quién lo informó)',
      evidencias: [],
    },
    {
      id: 'sinDatos', peso: 0.1, detectado: sinDatos,
      mensaje: 'sin datos verificables (no hay fechas, cifras ni lugares concretos)', evidencias: [],
    },
    {
      id: 'compartir', peso: 0.2, detectado: comp.length > 0,
      mensaje: `un llamado a compartir (${cita(comp)})`, evidencias: comp,
    },
    {
      id: 'corto', peso: 0.05, detectado: palabras < 40,
      mensaje: `texto muy corto (${palabras} palabras)`, evidencias: [],
    },
    // ---- Indicadores positivos: bajan el riesgo ----
    {
      id: 'fuenteOficial', peso: -0.15, detectado: inst.length > 0 || medios.length > 0,
      mensaje: `cita fuentes oficiales o medios (${cita([...inst, ...medios])})`,
      evidencias: [...inst, ...medios],
    },
    {
      id: 'datosConcretos', peso: -0.1, detectado: fechas && cifras,
      mensaje: 'incluye fechas y cifras concretas', evidencias: [],
    },
    {
      id: 'tonoNeutral', peso: -0.1, detectado: tonoNeutral,
      mensaje: 'tono neutral, sin exclamaciones ni lenguaje alarmista', evidencias: [],
    },
  ];
}

const MAX_RIESGO = 1.05; // suma de los pesos positivos

/** Convierte los indicadores en un puntaje de riesgo normalizado entre 0 y 1. */
export function riesgoHeuristico(indicadores) {
  let suma = 0;
  for (const ind of indicadores) if (ind.detectado) suma += ind.peso;
  const r = suma / MAX_RIESGO;
  return Math.round(Math.min(1, Math.max(0, r)) * 10000) / 10000;
}

// ---------------------------------------------------------------------------
// Texto anotado: ubica las señales en el texto ORIGINAL para resaltarlas.
// Devuelve segmentos { texto, tipo } (tipo null = texto normal). Se pintan con
// textContent, así que nunca se interpreta HTML del usuario.
// ---------------------------------------------------------------------------

/** Normaliza carácter por carácter SIN cambiar la longitud (índices = texto original). */
function normalizarPosiciones(texto) {
  let out = '';
  for (let i = 0; i < texto.length; i++) {
    const c = texto[i];
    if (c === 'ñ' || c === 'Ñ') { out += 'ñ'; continue; }
    const n = c.toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '');
    out += n.length === 1 && /[a-z0-9]/.test(n) ? n : ' ';
  }
  return out;
}

const esLetra = (ch) => ch !== undefined && ch !== ' ';

function buscarRangos(norm, lista, tipo, rangos) {
  for (const frase of lista) {
    if (/\bnum\b/.test(frase)) continue; // frases con cifras ("100% comprobado") no se ubican
    let i = norm.indexOf(frase);
    while (i !== -1) {
      const fin = i + frase.length;
      if (!esLetra(norm[i - 1]) && !esLetra(norm[fin])) rangos.push({ inicio: i, fin, tipo });
      i = norm.indexOf(frase, i + 1);
    }
  }
}

export const TIPOS_MARCA = {
  alarma: 'Lenguaje alarmista',
  compartir: 'Pide que lo compartas',
  grito: 'Mayúsculas',
  exclamacion: 'Exclamaciones',
  fuente: 'Fuente o dato verificable',
};

/** @returns {{ segmentos: {texto: string, tipo: string|null}[], conteo: Record<string, number> }} */
export function anotarTexto(texto, indicadores = analizarHeuristicas(texto)) {
  const det = Object.fromEntries(indicadores.map((i) => [i.id, i.detectado]));
  const norm = normalizarPosiciones(texto);
  const rangos = [];
  buscarRangos(norm, SENSACIONALISTAS, 'alarma', rangos);
  buscarRangos(norm, COMPARTIR, 'compartir', rangos);
  if (det.mayusculas) {
    for (const m of texto.matchAll(/\p{Lu}{4,}/gu)) {
      if (!SIGLAS.has(normalize(m[0]))) rangos.push({ inicio: m.index, fin: m.index + m[0].length, tipo: 'grito' });
    }
  }
  if (det.exclamaciones) {
    for (const m of texto.matchAll(/[¡!¿?]*[¡!][¡!¿?]*/g)) rangos.push({ inicio: m.index, fin: m.index + m[0].length, tipo: 'exclamacion' });
  }
  buscarRangos(norm, [...ATRIBUCION, ...INSTITUCIONES, ...MEDIOS], 'fuente', rangos);

  // Las señales de riesgo tienen prioridad sobre las de fuente; luego, la más larga.
  const prioridad = { alarma: 0, compartir: 0, grito: 1, exclamacion: 1, fuente: 2 };
  rangos.sort((a, b) => prioridad[a.tipo] - prioridad[b.tipo] || (b.fin - b.inicio) - (a.fin - a.inicio));
  const elegidos = [];
  for (const r of rangos) {
    if (!elegidos.some((e) => r.inicio < e.fin && e.inicio < r.fin)) elegidos.push(r);
  }
  elegidos.sort((a, b) => a.inicio - b.inicio);

  const segmentos = [];
  const conteo = {};
  let pos = 0;
  for (const r of elegidos) {
    if (r.inicio > pos) segmentos.push({ texto: texto.slice(pos, r.inicio), tipo: null });
    segmentos.push({ texto: texto.slice(r.inicio, r.fin), tipo: r.tipo });
    conteo[r.tipo] = (conteo[r.tipo] || 0) + 1;
    pos = r.fin;
  }
  if (pos < texto.length) segmentos.push({ texto: texto.slice(pos), tipo: null });
  return { segmentos, conteo };
}
