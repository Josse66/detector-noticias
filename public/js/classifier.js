// classifier.js — Combina la predicción del modelo con las heurísticas y decide
// una de tres categorías. Módulo puro (sin DOM ni TensorFlow).

// Pesos elegidos con el conjunto de VALIDACIÓN (búsqueda en rejilla de 0 a 1, paso 0.05):
// las señales de redacción solas aciertan el 52 % en el corpus (casi azar), y cualquier peso
// mayor que 0 bajaba la accuracy en validación. Por eso explican el resultado pero no lo mueven.
export const PESO_MODELO = 1;
export const PESO_HEURISTICAS = 0;
export const UMBRAL_FALSA = 0.65;      // pFinal >= → Posiblemente falsa
export const UMBRAL_CONFIABLE = 0.35;  // pFinal <= → Posiblemente confiable
export const MIN_PALABRAS_CONTEXTO = 40;

export const CATEGORIAS = {
  confiable: { id: 'confiable', etiqueta: 'Posiblemente confiable', icono: '✓' },
  falsa: { id: 'falsa', etiqueta: 'Posiblemente falsa', icono: '✕' },
  verificar: { id: 'verificar', etiqueta: 'Requiere verificación', icono: '?' },
};

const r4 = (x) => Math.round(x * 10000) / 10000;

/** pFinal = PESO_MODELO · pModelo + PESO_HEURISTICAS · riesgoH (redondeado a 4 decimales). */
export function combinar(pModelo, riesgoH, pesos = { modelo: PESO_MODELO, heuristicas: PESO_HEURISTICAS }) {
  return r4(pesos.modelo * pModelo + pesos.heuristicas * riesgoH);
}

/** Categoría a partir de la probabilidad final. */
export function categoriaPorProbabilidad(pFinal) {
  if (pFinal >= UMBRAL_FALSA) return CATEGORIAS.falsa;
  if (pFinal <= UMBRAL_CONFIABLE) return CATEGORIAS.confiable;
  return CATEGORIAS.verificar;
}

/** Nivel de confianza según qué tan lejos está pFinal del centro (0.5). */
export function nivelConfianza(pFinal, forzada = false) {
  if (forzada) return 'baja';
  const d = Math.abs(pFinal - 0.5) * 2;
  if (d >= 0.6) return 'alta';
  if (d >= 0.3) return 'media';
  return 'baja';
}

/**
 * Clasifica en tres clases.
 * @param {{ pModelo: number, riesgoH: number, palabras: number }} p
 */
export function clasificar({ pModelo, riesgoH, palabras }) {
  const pFinal = combinar(pModelo, riesgoH);
  const forzada = palabras < MIN_PALABRAS_CONTEXTO;
  const categoria = forzada ? CATEGORIAS.verificar : categoriaPorProbabilidad(pFinal);
  return { categoria, pFinal, pModelo: r4(pModelo), riesgoH, forzada, confianza: nivelConfianza(pFinal, forzada) };
}

function unirLista(items) {
  if (items.length <= 1) return items.join('');
  return `${items.slice(0, -1).join(', ')} y ${items[items.length - 1]}`;
}

/**
 * Construye la explicación: primero la conclusión del modelo y luego los indicadores.
 * @returns {{ resumen: string, riesgos: string[], positivos: string[] }}
 */
export function explicar({ pModelo, indicadores, forzada = false, palabras = 0 }) {
  const pct = Math.round(pModelo * 100);
  const riesgos = indicadores.filter((i) => i.detectado && i.peso > 0 && i.id !== 'corto').map((i) => i.mensaje);
  const positivos = indicadores.filter((i) => i.detectado && i.peso < 0).map((i) => i.mensaje);

  let resumen = `El modelo estima un ${pct} % de probabilidad de que el texto tenga patrones de noticia falsa.`;
  if (riesgos.length) resumen += ` Además se detectó: ${unirLista(riesgos)}.`;
  else resumen += ' No se detectaron señales de alerta en la redacción.';
  if (positivos.length) resumen += ` A favor: ${unirLista(positivos)}.`;
  if (forzada) {
    resumen += ` Como el texto tiene solo ${palabras} palabras (menos de ${MIN_PALABRAS_CONTEXTO}), no hay contexto suficiente y se marca como "Requiere verificación".`;
  }
  return { resumen, riesgos, positivos };
}
