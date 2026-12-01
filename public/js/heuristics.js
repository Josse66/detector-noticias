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
