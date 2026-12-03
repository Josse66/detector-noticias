// app.js — Navegación por hash, eventos y render.
// Regla de seguridad: el texto del usuario SOLO se pinta con textContent (nunca innerHTML).
import { countWords, hashString } from './preprocess.js';
import { validarEntrada, MENSAJES, LIMITES } from './validation.js';
import { analizarHeuristicas, riesgoHeuristico, anotarTexto, TIPOS_MARCA } from './heuristics.js';
import { clasificar, explicar, CATEGORIAS } from './classifier.js';
import { cargarModelo, predecir, alCambiarEstado, memoria, DEPURACION } from './model.js';
import { leerHistorial, agregarAlHistorial, borrarHistorial } from './history.js';

const $ = (sel) => document.querySelector(sel);
const el = (tag, props = {}, ...hijos) => {
  const n = Object.assign(document.createElement(tag), props);
  for (const h of hijos) if (h != null) n.append(h);
  return n;
};

const ui = {
  form: $('#form-analisis'),
  texto: $('#texto'),
  contador: $('#contador'),
  error: $('#error-texto'),
  analizar: $('#btn-analizar'),
  limpiar: $('#btn-limpiar'),
  resultados: $('#resultados'),
  estado: $('#estado-modelo'),
  estadoTexto: $('#estado-texto'),
  reintentar: $('#btn-reintentar'),
  fuenteEjemplo: $('#fuente-ejemplo'),
  listaHist: $('#lista-historial'),
  histVacio: $('#historial-vacio'),
  borrarHist: $('#btn-borrar-historial'),
  metricas: $('#metricas'),
  tpl: $('#tpl-resultado'),
};

const pct = (x) => `${Math.round(x * 100)} %`;
const ms = (x) => (x < 1 ? `${x.toFixed(2)} ms` : `${x.toFixed(1)} ms`);
const fmtNum = new Intl.NumberFormat('es-MX');

// ======================= Navegación =======================
const RUTAS = ['inicio', 'analisis', 'historial', 'acerca'];

function navegar() {
  const ruta = RUTAS.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'inicio';
  document.documentElement.dataset.ruta = ruta;
  for (const s of document.querySelectorAll('[data-seccion]')) s.hidden = s.dataset.seccion !== ruta;
  for (const a of document.querySelectorAll('.nav [data-ruta]')) {
    if (a.dataset.ruta === ruta) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
  document.title = `${{ inicio: 'Inicio', analisis: 'Revisar', historial: 'Historial', acerca: 'Cómo funciona' }[ruta]} | Detector de Noticias`;
  if (ruta === 'historial') pintarHistorial();
  // Si se llegó aquí desde otra sección, el usuario ya mostró intención: cargar el modelo.
  // Si es la primera vista (enlace directo a #analisis), esperar al primer gesto.
  if (ruta === 'analisis' && navegar.yaInicio) iniciarCarga();
  // Mover el foco al título de la sección para lectores de pantalla (no en la primera carga).
  if (navegar.yaInicio) $(`#t-${ruta}`)?.focus({ preventScroll: true });
  navegar.yaInicio = true;
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', navegar);

// ======================= Estado del modelo =======================
alCambiarEstado((e) => {
  ui.estado.dataset.fase = e.fase;
  ui.reintentar.hidden = e.fase !== 'error';
  if (e.fase === 'cargando') ui.estadoTexto.textContent = 'Cargando el modelo en tu navegador…';
  else if (e.fase === 'listo') {
    ui.estadoTexto.textContent = `Modelo listo en tu navegador (cargó en ${ms(e.tiempos.carga)})`;
    ui.estado.title = `Backend ${e.backend.toUpperCase()}; warm-up de ${ms(e.tiempos.warmup)}`;
    pintarMetricas(e.meta);
    console.info('[modelo] listo', { backend: e.backend, ...e.tiempos, tensores: memoria()?.numTensors });
  } else if (e.fase === 'error') ui.estadoTexto.textContent = `Error: ${e.error}`;
});

function iniciarCarga() { cargarModelo().catch(() => { /* el estado ya muestra el error */ }); }
ui.reintentar.addEventListener('click', iniciarCarga);

// ======================= Contador (debounce 300 ms) =======================
let temporizador = null;
function actualizarContador() {
  const v = ui.texto.value;
  const n = countWords(v);
  const lleno = v.length >= LIMITES.maxCaracteres;
  ui.contador.textContent = `${fmtNum.format(v.length)} caracteres, ${fmtNum.format(n)} palabras`
    + (lleno ? `. Llegaste al límite de ${fmtNum.format(LIMITES.maxCaracteres)} caracteres` : '');
  ui.contador.classList.toggle('limite', lleno);
}
ui.texto.addEventListener('input', () => {
  clearTimeout(temporizador);
  temporizador = setTimeout(actualizarContador, 300);
  ui.fuenteEjemplo.hidden = true; // el texto ya no es el ejemplo original
  if (ui.error.textContent) { ui.error.textContent = ''; ui.texto.removeAttribute('aria-invalid'); }
});

// ======================= Ejemplos =======================
let ejemplos = null;
for (const b of document.querySelectorAll('[data-ejemplo]')) {
  b.addEventListener('click', async () => {
    ejemplos ??= (await import('./ejemplos.js')).EJEMPLOS;
    const ej = ejemplos[b.dataset.ejemplo];
    ui.texto.value = ej.texto;
    actualizarContador();
    ui.fuenteEjemplo.hidden = false;
    ui.fuenteEjemplo.textContent = `Ejemplo tomado del Spanish Fake News Corpus, publicado por ${ej.fuente} y etiquetado como ${ej.etiquetaCorpus === 'True' ? 'verdadero' : 'falso'}. No se usó para entrenar el modelo.`;
    ui.texto.focus();
  });
}

ui.limpiar.addEventListener('click', () => {
  ui.texto.value = '';
  ui.error.textContent = '';
  ui.texto.removeAttribute('aria-invalid');
  ui.resultados.replaceChildren();
  ui.fuenteEjemplo.hidden = true;
  actualizarContador();
  ui.texto.focus();
});

// ======================= Análisis =======================
let procesando = false;
const cacheResultados = new Map();

function mostrarError(msg) {
  ui.error.textContent = msg;
  ui.texto.setAttribute('aria-invalid', 'true');
  ui.texto.focus();
}

function mensajeBloque(titulo, texto, conReintento = false) {
  const caja = el('div', { className: 'mensaje-bloque', role: 'alert' }, el('strong', { textContent: titulo }), el('p', { textContent: texto }));
  if (conReintento) {
    const b = el('button', { className: 'boton', type: 'button', textContent: 'Reintentar carga del modelo' });
    b.addEventListener('click', () => { iniciarCarga(); caja.remove(); });
    caja.append(b);
  }
  ui.resultados.replaceChildren(caja);
}

ui.form.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  if (procesando) return; // evita dobles clics y Enter repetido

  const v = validarEntrada(ui.texto.value);
  if (!v.ok) { mostrarError(v.mensaje); return; }
  ui.error.textContent = '';
  ui.texto.removeAttribute('aria-invalid');

  procesando = true;
  ui.analizar.disabled = true;
  ui.analizar.setAttribute('aria-busy', 'true');
  ui.analizar.textContent = 'Revisando…';
  try {
    const t0 = performance.now();
    // Caché de nivel 1: resultado completo para el texto exacto (incluye heurísticas).
    const clave = hashString(v.texto);
    const previo = DEPURACION.sinCache ? null : cacheResultados.get(clave);
    if (previo) {
      const r = { ...previo, desdeCache: true, tiempoInferencia: 0, tiempoTotal: performance.now() - t0 };
      pintarResultado(r);
      agregarAlHistorial(v.texto, paraHistorial(r));
      return;
    }
    // Caché de nivel 2 (dentro de model.js): probabilidad por texto normalizado.
    const pred = await predecir(v.texto);
    if (pred.sinVocabulario) {
      mensajeBloque('No se pudo analizar', MENSAJES.sinVocabulario);
      return;
    }
    const indicadores = analizarHeuristicas(v.texto);
    const riesgoH = riesgoHeuristico(indicadores);
    const c = clasificar({ pModelo: pred.pModelo, riesgoH, palabras: v.palabras });
    const exp = explicar({ pModelo: pred.pModelo, indicadores, forzada: c.forzada, palabras: v.palabras });
    const total = performance.now() - t0;

    const resultado = {
      categoria: c.categoria.id,
      pFinal: c.pFinal,
      pModelo: c.pModelo,
      riesgoH,
      confianza: c.confianza,
      forzada: c.forzada,
      explicacion: exp,
      avisos: v.avisos,
      palabras: v.palabras,
      tiempoInferencia: pred.tiempoMs,
      tiempoTotal: total,
      desdeCache: pred.desdeCache,
      anotado: anotarTexto(v.texto, indicadores),
    };
    cacheResultados.set(clave, resultado);
    if (cacheResultados.size > 50) cacheResultados.delete(cacheResultados.keys().next().value);
    pintarResultado(resultado);
    agregarAlHistorial(v.texto, paraHistorial(resultado));
    if (window.__DEPURAR) console.debug('[análisis]', resultado, 'tensores:', memoria()?.numTensors);
  } catch (err) {
    console.error(err);
    mensajeBloque('El modelo no está disponible', MENSAJES.modelo, true);
  } finally {
    procesando = false;
    ui.analizar.disabled = false;
    ui.analizar.removeAttribute('aria-busy');
    ui.analizar.textContent = 'Revisar';
  }
});

// Ctrl/Cmd + Enter para analizar desde el textarea
ui.texto.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) ui.form.requestSubmit();
});

// ======================= Render del resultado =======================
// En el historial solo se guarda el texto anotado si es corto (localStorage es limitado).
function paraHistorial(r) {
  const largo = r.anotado?.segmentos.reduce((s, x) => s + x.texto.length, 0) ?? 0;
  return largo > 6000 ? { ...r, anotado: null } : r;
}

const mayuscula = (t) => t[0].toUpperCase() + t.slice(1);
const RIESGO = new Set(['alarma', 'compartir', 'grito', 'exclamacion']);

function pintarResultado(r, { desdeHistorial = false } = {}) {
  const cat = CATEGORIAS[r.categoria];
  const n = ui.tpl.content.firstElementChild.cloneNode(true);
  n.dataset.cat = cat.id;
  n.querySelector('.insignia').textContent = cat.icono;
  n.querySelector('.veredicto__etiqueta').textContent = cat.etiqueta;
  n.querySelector('.veredicto__dato').textContent = `${pct(r.pFinal)} de probabilidad de ser falsa`
    + (desdeHistorial ? ', resultado guardado en tu historial' : '');
  const aguja = n.querySelector('.escala__aguja');
  aguja.style.setProperty('--p', '0%');

  const avisos = n.querySelector('.avisos-resultado');
  for (const a of r.avisos) avisos.append(el('li', { textContent: a }));
  n.querySelector('.resumen').textContent = r.explicacion.resumen;

  // Texto anotado: cada señal es un <mark> creado con textContent (sin HTML del usuario).
  const anotado = n.querySelector('.anotado');
  if (r.anotado) {
    const caja = n.querySelector('.anotado__texto');
    let i = 0;
    for (const s of r.anotado.segmentos) {
      if (!s.tipo) { caja.append(s.texto); continue; }
      const m = el('mark', { className: `m ${RIESGO.has(s.tipo) ? 'm--riesgo' : 'm--fuente'}`, textContent: s.texto, title: TIPOS_MARCA[s.tipo] });
      m.style.setProperty('--retraso', `${Math.min(i++, 14) * 0.06}s`);
      caja.append(m);
    }
    caja.tabIndex = 0;
    caja.setAttribute('aria-label', 'Texto revisado con las señales resaltadas');
    const leyenda = n.querySelector('.leyenda');
    for (const [tipo, total] of Object.entries(r.anotado.conteo)) {
      const muestra = el('mark', { className: `m pintado ${RIESGO.has(tipo) ? 'm--riesgo' : 'm--fuente'}`, textContent: TIPOS_MARCA[tipo] });
      leyenda.append(el('li', {}, muestra, ` ${total}`));
    }
    if (!leyenda.children.length) leyenda.append(el('li', { textContent: 'No se encontraron frases para resaltar.' }));
  } else {
    anotado.remove();
  }

  const lista = n.querySelector('.senales__lista');
  lista.append(el('li', { className: 'modelo', textContent: `El modelo estima ${pct(r.pModelo)} de probabilidad de patrones de noticia falsa.` }));
  for (const t of r.explicacion.riesgos) lista.append(el('li', { className: 'riesgo', textContent: mayuscula(t) }));
  for (const t of r.explicacion.positivos) lista.append(el('li', { className: 'positivo', textContent: mayuscula(t) }));

  n.querySelector('.dato-confianza').textContent = mayuscula(r.confianza);
  n.querySelector('.dato-modelo').textContent = pct(r.pModelo);
  n.querySelector('.dato-heuristicas').textContent = pct(r.riesgoH);
  const dt = n.querySelector('.dato-tiempo');
  dt.textContent = ms(r.tiempoTotal);
  dt.title = `Preprocesamiento e inferencia: ${ms(r.tiempoInferencia)}`;
  if (r.desdeCache) dt.append(el('span', { className: 'etiqueta-cache', textContent: 'desde caché' }));

  ui.resultados.replaceChildren(n);
  // Un solo momento de movimiento: la aguja llega a su lugar y los resaltados se pintan en orden.
  requestAnimationFrame(() => requestAnimationFrame(() => {
    aguja.style.setProperty('--p', `${(r.pFinal * 100).toFixed(1)}%`);
    for (const m of n.querySelectorAll('.anotado__texto .m')) m.classList.add('pintado');
  }));
  if (matchMedia('(max-width: 60rem)').matches) {
    n.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
  }
}

// ======================= Historial =======================
const fmtFecha = new Intl.DateTimeFormat('es-MX', { dateStyle: 'medium', timeStyle: 'short' });

function pintarHistorial() {
  const lista = leerHistorial();
  ui.histVacio.hidden = lista.length > 0;
  ui.borrarHist.disabled = lista.length === 0;
  ui.listaHist.replaceChildren(...lista.map((e) => {
    const cat = CATEGORIAS[e.resultado?.categoria] ?? CATEGORIAS.verificar;
    const ver = el('button', { className: 'boton boton--chico', type: 'button', textContent: 'Ver otra vez' });
    ver.addEventListener('click', () => {
      location.hash = '#analisis';
      pintarResultado(e.resultado, { desdeHistorial: true });
    });
    const li = el('li', {},
      el('span', { className: 'insignia', textContent: cat.icono, ariaHidden: 'true' }),
      el('p', { className: 'historial__cat', textContent: `${cat.etiqueta}, ${pct(e.resultado?.pFinal ?? 0)}` }),
      el('p', { className: 'historial__extracto', textContent: e.extracto }),
      el('div', { className: 'historial__pie' },
        el('time', { dateTime: e.fecha, textContent: fmtFecha.format(new Date(e.fecha)) }),
        ver));
    li.dataset.cat = cat.id;
    return li;
  }));
}

ui.borrarHist.addEventListener('click', () => {
  if (!confirm('¿Borrar todo el historial de consultas?')) return;
  borrarHistorial();
  pintarHistorial();
});

// ======================= Acerca de: métricas reales =======================
function pintarMetricas(meta) {
  const t = meta?.metrics?.test;
  if (!t) return;
  const caja = (valor, nombre) => el('div', { className: 'metrica' }, el('strong', { textContent: valor }), el('span', { textContent: nombre }));
  const c = t.confusion;
  const tabla = el('table', { className: 'tabla-confusion' },
    el('caption', { className: 'ayuda', textContent: `Matriz de confusión en el conjunto de prueba (${t.n} noticias)` }),
    el('tr', {}, el('th', { textContent: '' }), el('th', { textContent: 'Predicha confiable' }), el('th', { textContent: 'Predicha falsa' })),
    el('tr', {}, el('th', { textContent: 'Real confiable' }), el('td', { textContent: c.verdaderosNegativos }), el('td', { textContent: c.falsosPositivos })),
    el('tr', {}, el('th', { textContent: 'Real falsa' }), el('td', { textContent: c.falsosNegativos }), el('td', { textContent: c.verdaderosPositivos })));
  const cfg = meta.metrics.config;
  ui.metricas.replaceChildren(
    caja(pct(t.accuracy), 'Accuracy'),
    caja(pct(t.precision), 'Precisión (falsas)'),
    caja(pct(t.recall), 'Recall (falsas)'),
    caja(t.f1.toFixed(2), 'F1'),
    tabla,
    el('p', { className: 'ayuda', textContent:
      `Entrenado el ${fmtFecha.format(new Date(meta.fechaEntrenamiento))} con ${fmtNum.format(meta.metrics.tamanos.train + (cfg.full ? meta.metrics.tamanos.development : 0))} noticias${cfg.full ? ' (entrenamiento + validación)' : ''}. `
      + `${cfg.modelo ?? ''}${cfg.ngramas ? ` (${fmtNum.format(cfg.ngramas)} n-gramas)` : ''}. `
      + ((meta.metrics.validacion ?? meta.metrics.validacionSeleccion)
        ? `Accuracy en validación (al elegir la configuración): ${pct((meta.metrics.validacion ?? meta.metrics.validacionSeleccion).accuracy)}. `
        : '')
      + 'En el conjunto de prueba hay temas y países que no aparecen en el entrenamiento, por eso su accuracy es menor.' }),
  );
}

// ======================= Arranque =======================
navegar();
actualizarContador();
// El modelo (TF.js ≈ 1.4 MB + pesos) se carga una sola vez y en segundo plano, pero solo
// cuando hace falta: al abrir Análisis, o antes, en cuanto el usuario muestra intención de
// ir ahí (pasa el puntero, toca o enfoca un enlace a #analisis). Así Inicio carga ligero.
for (const a of document.querySelectorAll('a[href="#analisis"]')) {
  for (const ev of ['pointerenter', 'touchstart', 'focus']) a.addEventListener(ev, iniciarCarga, { once: true, passive: true });
}
// Primer gesto dentro de Revisar (útil al entrar directo por URL).
for (const ev of ['focus', 'pointerdown']) ui.texto.addEventListener(ev, iniciarCarga, { once: true, passive: true });
for (const b of document.querySelectorAll('[data-ejemplo]')) b.addEventListener('pointerenter', iniciarCarga, { once: true, passive: true });

// Herramientas de depuración en consola: __detector.memoria().numTensors
window.__detector = { memoria };
