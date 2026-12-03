# Detector de Noticias

> Diariamente miles de personas reciben noticias por WhatsApp, Facebook y otras redes sociales sin saber si lo que leen es real. Muchas de estas noticias se comparten sin verificar, con titulares alarmistas y sin fuentes, y en pocas horas llegan a familias enteras. Detenerse a revisar cada mensaje cuesta tiempo, y casi nadie tiene a la mano una herramienta que ayude a decidir si conviene desconfiar.

**Detector de Noticias** es una página web que recibe el texto de una noticia y, con una red neuronal que se ejecuta en el propio navegador, la clasifica como:

- ✓ **Posiblemente confiable**
- ✕ **Posiblemente falsa**
- ? **Requiere verificación**

Además explica por qué: qué probabilidad estimó el modelo y qué señales de redacción encontró (lenguaje sensacionalista, falta de fuentes, llamados a compartir, etc.).

🔗 **Enlace público:** **https://detector-noticias.vercel.app**

---

## Objetivo

Práctica 1 del Tema 4, *Despliegue de Aplicaciones Inteligentes*: integrar un modelo de inteligencia artificial en una aplicación web (4.1), optimizar su rendimiento (4.2), probarla y depurarla (4.3) y desplegarla en la nube (4.4).

## Funcionalidades (6 módulos)

| Módulo | Qué hace |
|---|---|
| **Inicio** | Un mensaje reenviado de ejemplo con sus señales de alerta marcadas, la escala que explica las tres categorías y un aviso de que es una herramienta de apoyo. |
| **Revisar** (análisis) | Área de texto con contador de caracteres y palabras, botones *Revisar* y *Limpiar*, ejemplos de noticia real y falsa, e indicador del estado del modelo. |
| **Inteligencia artificial** | `model.js` + `classifier.js`: carga el modelo una sola vez, lo precalienta, predice y combina el resultado con indicadores de redacción. |
| **Resultados** | Veredicto con color, ícono y texto, aguja sobre la escala de probabilidad, explicación, **el texto del usuario con las señales resaltadas**, nivel de confianza, tiempo de análisis y aviso de si vino de caché. |
| **Historial** | Últimas 10 consultas guardadas en `localStorage`, con opción de volver a ver el resultado o borrar el historial. |
| **Cómo funciona** (acerca de) | Pipeline paso a paso, métricas reales del modelo, dataset, límites, tecnologías y autores. |

## Cómo funciona el modelo

```
texto ─► normalizar ─► tokenizar ─► TF-IDF ─► red neuronal ─► pModelo ─┐
      └────────────► indicadores de redacción ─────────────► riesgoH ──┴─► pFinal ─► categoría
```

1. **Preprocesamiento** (`public/js/preprocess.js`, compartido entre Node y el navegador): minúsculas, sin acentos (conserva la ñ), sin URLs/correos/HTML/emojis, números → `num`, sin stopwords.
2. **TF-IDF**: vector del tamaño del vocabulario aprendido con el conjunto de entrenamiento, normalizado L2.
3. **Red neuronal** (TensorFlow.js): `Input(5000) → Dense(32, relu, L2) → Dropout(0.4) → Dense(1, sigmoid)`. La configuración se eligió con early stopping según `val_loss` y después se reentrenó con train + development. Los pesos se guardan en float16.
4. **Indicadores** (`heuristics.js`): mayúsculas, exclamaciones, lenguaje sensacionalista, falta de fuente, falta de datos, llamado a compartir y, en sentido contrario, fuente oficial, fechas y cifras y tono neutral.
5. **Decisión** (`classifier.js`): `pFinal = 0.75 · pModelo + 0.25 · riesgoH`. Con 0.65 o más es *posiblemente falsa*, con 0.35 o menos es *posiblemente confiable* y en medio *requiere verificación*. Con menos de 40 palabras siempre se marca *requiere verificación*.

**Dataset:** [Spanish Fake News Corpus](https://github.com/jpposadas/FakeNewsCorpusSpanish) (Posadas-Durán et al., 2019; Gómez-Adorno et al., 2021), licencia CC BY 4.0. Las métricas y el proceso de elección del modelo están en [`docs/PRUEBAS.md`](docs/PRUEBAS.md).

## Tecnologías

- HTML, CSS y JavaScript (ES modules), sin frameworks
- TensorFlow.js 4.22 (entrenamiento en Node.js y ejecución en el navegador, desde jsDelivr)
- SheetJS (`xlsx`) para leer el corpus
- `node:test` para las pruebas unitarias
- Vercel para el despliegue estático

## Estructura

```
public/          ← lo único que se despliega
  index.html, css/, img/
  js/            app, preprocess, model, heuristics, classifier, validation, history, ejemplos
  model/         model.json, weights.bin, vocab.json
training/        train.mjs, fp16.mjs, metrics.json, experimentos/  (data/ no se sube)
tests/           pruebas unitarias y casos/ de prueba funcional
docs/            PRUEBAS.md y capturas/
```

## Instalación local

Requiere Node.js 18 o superior.

```bash
npm install
# Descargar train.xlsx, development.xlsx y test.xlsx de
# https://github.com/jpposadas/FakeNewsCorpusSpanish en training/data/
npm run train        # entrena y exporta a public/model/
npx serve public     # abre http://localhost:3000
```

`npm run train` acepta opciones: `--vocab 5000`, `--bigrams`, `--dropout 0.5`, `--units 32`, `--full <épocas>` (reentrena con train + development) y `--fp16` (guarda los pesos en float16).

## Pruebas

```bash
npm test
```

Ejecuta las pruebas unitarias de preprocesamiento, validación, heurísticas, clasificador, historial y cuantización. Las pruebas funcionales (12 casos), la bitácora de errores y las mediciones de rendimiento están en [`docs/PRUEBAS.md`](docs/PRUEBAS.md).

## Despliegue

El sitio es estático y se publica en Vercel con `vercel.json` (carpeta de salida `public`, caché de un año para `/model/*` y headers de seguridad).

1. Subir el repositorio a GitHub.
2. En vercel.com: **Add New → Project**, importar el repositorio, Framework *Other*, Output Directory `public`.
3. Cada `git push` vuelve a desplegar.

Como los archivos del modelo se sirven como `immutable`, al reentrenar hay que subir `MODEL_VERSION` en `public/js/model.js` (y `version` en `training/train.mjs`), para que los navegadores descarguen los pesos nuevos.

## Resultados

| | Valor |
|---|---|
| Accuracy en test (572 noticias) | **0.677** (meta del plan: 0.75, no alcanzada; ver el análisis en `docs/PRUEBAS.md`) |
| Precisión / recall / F1 (clase falsa) | 0.785 / 0.486 / 0.600 |
| Accuracy en validación (selección del modelo) | 0.797 |
| Tamaño del modelo | 313 KB de pesos (float16) + 119 KB de vocabulario |
| Tiempo de análisis | 5–12 ms por análisis (primera predicción incluida, gracias al warm-up) y menos de 1 ms desde caché |
| Lighthouse (producción) | 100 / 100 / 100 en Inicio y Revisar, móvil y escritorio |
| Pruebas unitarias | 45 de 45 |

## Limitaciones

- El modelo detecta **patrones de redacción** aprendidos de un corpus de alrededor de mil noticias. **No verifica hechos** ni consulta fuentes en tiempo real; por eso los resultados dicen “posiblemente”.
- Una noticia falsa bien redactada puede pasar como confiable, y una verdadera con tono alarmista puede marcarse como falsa.
- Con temas o países distintos a los del corpus su precisión baja de forma notable (ver métricas en test).
- Funciona solo en español.
- **Siempre hay que contrastar** con medios confiables o con verificadores: [Verificado MX](https://verificado.com.mx), [El Sabueso de Animal Político](https://www.animalpolitico.com/sabueso) y [AFP Factual](https://factual.afp.com).

## Autor

**Cid González José Armando** · DAWI 2026
