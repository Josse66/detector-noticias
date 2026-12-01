# Pruebas, depuración y rendimiento

Bitácora de la Práctica 1 (Tema 4.3 Pruebas y depuración · 4.2 Optimización del rendimiento).

🔗 Producción: **https://detector-noticias.vercel.app** · Código: https://github.com/Josse66/detector-noticias

---

## 1. Métricas del modelo

Corpus: Spanish Fake News Corpus. Train: 676 noticias (338 falsas) · development: 295 (142 falsas) · test: 572 (286 falsas). Clase positiva = falsa. Umbral 0.5.

**Proceso:** la configuración se eligió por accuracy en **validación** (development), no por test, para no sobreajustar a la evaluación final. Después se reentrenó con train + development durante el número de épocas que eligió el early stopping.

| Corrida | Vocab | Bigramas | Dropout | Entrenado con | Acc. validación | Acc. test | Precisión | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| A · base del plan | 3000 | no | 0.4 | train | 0.780 | 0.650 | 0.759 | 0.441 | 0.558 |
| B · + bigramas | 3000 | sí | 0.4 | train | 0.770 | 0.656 | 0.735 | 0.486 | 0.585 |
| C · vocabulario 5000 | 5000 | no | 0.4 | train | **0.797** | 0.654 | 0.765 | 0.444 | 0.562 |
| D · bigramas + 5000 | 5000 | sí | 0.4 | train | 0.783 | 0.666 | 0.749 | 0.500 | 0.600 |
| E · D + dropout 0.5 | 5000 | sí | 0.5 | train | 0.790 | 0.673 | 0.754 | 0.514 | 0.611 |
| F · A reentrenado | 3000 | no | 0.4 | train + dev (18 ép.) | — | 0.654 | 0.747 | 0.465 | 0.573 |
| **Final · C reentrenado, float16** | 5000 | no | 0.4 | train + dev (19 ép.) | 0.797* | **0.677** | **0.785** | 0.486 | 0.600 |

\* Validación de la corrida C, con la que se eligió la configuración.

**Matriz de confusión del modelo final (test, 572 noticias):**

| | Predicha confiable | Predicha falsa |
|---|---|---|
| **Real confiable** | 248 | 38 |
| **Real falsa** | 147 | 139 |

**Resultado respecto a la meta (≥ 0.75): no se alcanzó.** La accuracy real en test es **0.677**. En validación, la misma red llega a ~0.80. La diferencia se debe a un **cambio de dominio**: el conjunto de test es el de FakeDeS 2021 e incluye noticias de España, Ecuador y Colombia y temas de COVID-19 que casi no aparecen en train. El modelo es **conservador**: cuando dice “falsa” acierta el 78.5 % de las veces, pero deja pasar alrededor de la mitad de las falsas (recall 0.486). Por eso la app combina el modelo con indicadores de redacción y usa una zona intermedia de “Requiere verificación”.

**Archivos exportados:** `model.json` 1.7 KB · `weights.bin` **313 KB** (float16; en float32 eran ~625 KB) · `vocab.json` 119 KB. La recarga con `tf.loadLayersModel` da una diferencia máxima de 3.6 × 10⁻⁵ y **0 de 572** predicciones cambian por la cuantización.

Detalle por época de cada corrida: `training/experimentos/*.log` y `*.json`.

## 2. Pruebas unitarias

`npm test` → `node --test "tests/**/*.test.mjs"`

**45 pruebas, 45 pasan** (≈ 0.4 s).

| Archivo | Pruebas | Qué cubre |
|---|---|---|
| `preprocess.test.mjs` | 16 | acentos, ñ, diéresis, URLs, correos, HTML, emojis, dígitos, stopwords, bigramas, vocabulario determinista, longitud y norma L2 del vector, hash |
| `validation.test.mjs` | 10 | vacío, < 15 palabras, 15/39/40 palabras, > 5000 palabras, > 30 000 caracteres, recorte, HTML/emojis, cobertura de vocabulario, vector en ceros |
| `classifier.test.mjs` | 7 | pesos 0.75/0.25, bordes exactos 0.35 y 0.65, error de punto flotante en el borde, regla de < 40 palabras, confianza, plantilla de explicación |
| `heuristics.test.mjs` | 7 | clickbait vs. nota neutral, siglas, sigla repetida, riesgo normalizado, texto anotado (posiciones exactas y palabras completas) |
| `history.test.mjs` | 3 | extracto de 80 caracteres, máximo 10 entradas, borrar y datos corruptos |
| `fp16.test.mjs` | 2 | bits IEEE 754 de float16, tamaño a la mitad |

## 3. Pruebas funcionales (12 casos)

Probados en local (Chrome, backend WebGL) con el modelo final. Textos en `tests/casos/` (fuentes en `tests/casos/FUENTES.md`).

| # | Caso | Esperado | Obtenido | Modelo / indicadores / pFinal | Tiempo | ✔ |
|---|---|---|---|---|---|---|
| 1 | verdadera_1 (Milenio) | Confiable o verificar | **Posiblemente confiable** | 8 % / 0 % / 6 % | 12.8 ms | ✅ |
| 2 | verdadera_2 (El Universal) | Confiable o verificar | **Posiblemente confiable** | 24 % / 5 % / 19 % | 9.9 ms | ✅ |
| 3 | verdadera_3 (El Universal) | Confiable o verificar | **Posiblemente confiable** | 11 % / 0 % / 8 % | 16.1 ms | ✅ |
| 4 | falsa_1 (impuesto a WhatsApp) | Falsa o verificar | **Posiblemente falsa** | 81 % / 57 % / 75 % | 9.0 ms | ✅ |
| 5 | falsa_2 (cura milagrosa) | Falsa o verificar | **Posiblemente falsa** | 94 % / 95 % / 94 % | 10.7 ms | ✅ |
| 6 | falsa_3 (apagón) | Falsa o verificar | **Posiblemente falsa** | 88 % / 52 % / 79 % | 7.3 ms | ✅ |
| 7 | incompleto (1 frase, 22 palabras) | Verificar + aviso | **Requiere verificación** + aviso de < 40 palabras (sin la regla habría sido “falsa”: pFinal 72 %) | 89 % / 19 % / 72 % | 4.3 ms | ✅ |
| 8 | extenso (6121 palabras, 36 180 caracteres) | Recorte + aviso, sin congelar | Recortado a 5000 palabras con aviso; **Posiblemente confiable**. El `textarea` limita a 30 000 caracteres al pegar | 9 % / 0 % / 7 % | 40.6 ms | ✅ |
| 9 | especiales (`<script>`, `onerror`, emojis, ©®™, ñÑáü) | Sin XSS, análisis normal | **Posiblemente confiable**; el `<script>` y el `onerror` **no se ejecutaron** (`window.__xss` sin definir, 0 `<img>` insertadas) | 45 % / 0 % / 33 % | 6.5 ms | ✅ |
| 10 | Vacío / solo espacios | Bloqueado con mensaje | “Escribe o pega el texto de una noticia.” y el modelo no se llama | — | — | ✅ |
| 11 | otro_idioma (inglés + símbolos) | Vocabulario insuficiente | “No se pudo analizar: el texto no contiene suficiente vocabulario reconocible en español.” (cobertura 0.23 < 0.30) | — | — | ✅ |
| 12 | Mismo texto dos veces | Segunda vez desde caché | “desde caché” en **0.00–0.40 ms** | igual al primero | < 1 ms | ✅ |

**Fugas de memoria:** `tf.memory().numTensors` = 4 (los pesos del modelo) al iniciar y **4** después de más de 20 análisis seguidos.

**Repetidos en producción** (https://detector-noticias.vercel.app, Chrome, WebGL, textos leídos del repositorio en GitHub): los 12 casos dan el mismo resultado que en local. La única diferencia es el caso 2, que bajó de 19 % a 18 % por la corrección del error 13. Los tiempos fueron de 5 a 11.5 ms por análisis, 26 ms para el texto extenso y 0.00–0.10 ms desde caché. TF.js no se descarga en Inicio, y `tf.min.js`, `model.json`, `weights.bin` y `vocab.json` se piden **una sola vez**. Tensores estables en 4.

**Capturas:** `docs/capturas/produccion-movil-inicio.jpg` y `produccion-movil-revisar.jpg` (tomadas por Lighthouse). Las capturas por caso las toma el equipo para la entrega.

## 4. Bitácora de errores

Solo errores **reales** ocurridos durante el desarrollo.

| # | Prueba | Error observado | Causa | Solución implementada | Estado |
|---|---|---|---|---|---|
| 1 | `npm test` (Node 22) | `MODULE_NOT_FOUND` en `…/tests` | En Node 22, `node --test tests/` interpreta la carpeta como un archivo a ejecutar | Script cambiado a un patrón glob: `node --test "tests/**/*.test.mjs"` | ✅ Resuelto |
| 2 | Instalación de dependencias | `npm install` terminó sin `node_modules` y el entrenamiento falló con `Cannot find package 'xlsx'` | Error de red (`npm error network`) oculto porque la salida se filtró con `tail`, que devuelve código 0 | Reinstalación con `--fetch-retries=6` y verificación explícita del código de salida | ✅ Resuelto |
| 3 | Descarga del corpus | `train.xlsx` de 604 KB y `development`/`test` ausentes (`curl: (56) Connection was reset`) | Conexión inestable: archivo truncado | Descarga con `--retry 5 --retry-all-errors` y comparación del tamaño con la API de GitHub (748 241, 362 324 y 923 248 bytes) | ✅ Resuelto |
| 4 | Evaluación en test | Accuracy 0.874 con **0 noticias falsas** en test (286 de 572 filas) | `test.xlsx` usa columnas en MAYÚSCULAS y la categoría `TRUE/FALSE`, que SheetJS convierte en booleano; las filas `false` se descartaban | Columnas buscadas sin distinguir mayúsculas y mapeo `false → falsa`. Accuracy real: 0.650 | ✅ Resuelto |
| 5 | Prueba unitaria de heurísticas | Un texto con “IMSS”, “UNAM” e “INEGI” se marcaba con mayúsculas excesivas | Las siglas subían el porcentaje de mayúsculas por encima del 15 % | Las siglas conocidas se excluyen del porcentaje y del conteo de palabras en mayúsculas | ✅ Resuelto |
| 6 | Análisis del ejemplo falso | La explicación mostraba `'conspiracion'` (sin acento) | Se mostraba la frase normalizada usada para buscar | Se guarda la forma original de cada frase y se muestra esa | ✅ Resuelto |
| 7 | Caso 11: texto en inglés | Se analizaba y daba “Requiere verificación” en vez de rechazarse | El vocabulario contiene palabras en inglés (“the”, “fox”, nombres), así que el vector TF-IDF **no** quedaba en ceros | Nueva regla de **cobertura de vocabulario**: si menos del 30 % de las palabras están en el vocabulario, se rechaza. En el corpus de prueba el mínimo es 0.40 y el texto en inglés da 0.23 | ✅ Resuelto |
| 8 | Caso 12: caché | La segunda vez marcaba “desde caché” pero tardaba ~1.0 ms (meta: < 1 ms) | La caché evitaba el modelo, pero las heurísticas se recalculaban | Caché de dos niveles: resultado completo por hash del texto exacto (en `app.js`) y probabilidad por texto normalizado (en `model.js`) | ✅ Resuelto |
| 9 | Resultado en pantalla | Al hacer scroll al resultado, el encabezado fijo tapaba su parte superior | `scrollIntoView` no consideraba la barra `sticky` | `scroll-margin-top: 5.5rem` en `.resultado` | ✅ Resuelto |
| 10 | Cargar ejemplo y editar | La nota “Ejemplo del conjunto de prueba…” seguía visible después de modificar el texto | La nota solo se ocultaba con *Limpiar* | Se oculta en el evento `input` | ✅ Resuelto |
| 11 | Meta de accuracy ≥ 0.75 | Accuracy en test de 0.650 con la configuración base | Cambio de dominio: el test (FakeDeS 2021) tiene temas y países (España, Ecuador, Colombia, COVID-19) que no están en train. En validación la misma red llega a 0.78 | Se probó la escalera del plan (bigramas, vocabulario 5000, dropout) y el reentrenamiento con train + development. Ver sección 1 | ⚠️ Documentado |
| 12 | Reentrenar y recargar | Tras reentrenar, el navegador seguía con los pesos anteriores | `/model/*` se sirve como `immutable` y la URL `?v=1` no cambió | `MODEL_VERSION = 2` en `model.js`, `?v=2` en el `preload` y `version` en `vocab.json` (también se añade a los pesos con `weightUrlConverter`) | ✅ Resuelto |
| 13 | Caso 2 (verdadera_2) | Se marcaba “uso excesivo de mayúsculas (SOGEM, SOGEM)” | Una sigla desconocida repetida contaba como dos palabras en mayúsculas | Se cuentan palabras **distintas**; prueba unitaria agregada | ✅ Resuelto |
| 14 | Métricas en “Acerca de” | Con `--full` la “accuracy en validación” sería ~99 % | development ya forma parte del entrenamiento | Con `--full` se guarda `validacion: null` y se muestra la validación de la corrida de selección | ✅ Resuelto |
| 15 | Lighthouse móvil | Performance 70 con Total Blocking Time de 5.1 s | Aunque TF.js se cargaba después de `load`, descargarlo, iniciar WebGL y hacer el warm-up ocurría dentro de la ventana de medición (con CPU limitada 4×) | El modelo se carga **al abrir Análisis** o antes, al apuntar, tocar o enfocar un enlace a `#analisis` (precarga por intención). Se quitó el `preload` de `vocab.json`. Resultado: 98 en móvil y 100 en escritorio | ✅ Resuelto |
| 16 | Lighthouse accesibilidad | Contraste 3.61:1 en el enlace activo del menú (modo oscuro) | Fondo blanco translúcido sobre el verde aclaraba el fondo del texto blanco | Fondo oscurecido `rgb(0 0 0 / .28)` y subrayado (no depende solo del color). Accessibility 100 | ✅ Resuelto |
| 17 | Despliegue | La URL pública daba 404 después de “importar” en la web | El proyecto no llegó a crearse en Vercel | Despliegue con `vercel deploy --prod` y `.vercelignore` para subir solo `public/` y `vercel.json`; después el repo quedó conectado y cada `git push` despliega solo | ✅ Resuelto |
| 18 | Rediseño: texto anotado | Las marcas contiguas (`¡¡` `URGENTE` `!!`) se veían como cajas separadas | El degradado del resaltado dejaba bordes transparentes | Relleno sólido; las marcas vecinas se ven como un solo trazo | ✅ Resuelto |
| 19 | Rediseño en móvil | El encabezado fijo (dos filas en móvil) tapaba el veredicto al hacer scroll | `scroll-margin-top` calculado para la barra de escritorio | `scroll-margin-top: 8rem` | ✅ Resuelto |
| 20 | Lighthouse en producción, Revisar abierto directo | Performance 72 (móvil), TBT 2.1 s y CLS 0.153 (escritorio) | El HTML pintaba Inicio y luego JS cambiaba a Revisar (salto). Además, el punto de estado animado sin parar generaba trabajo de render | Un script mínimo en `<head>` marca la ruta antes del primer pintado, y el punto solo late mientras carga. Resultado: 100 / 100 / 100 | ✅ Resuelto |
| 21 | Lighthouse accesibilidad tras la corrección 20 | `aria-current="page"` aparecía en `<html>` (Accessibility 95) | El selector `[data-ruta]` de los enlaces también encontraba `<html data-ruta>` | Selector limitado a `.nav [data-ruta]` | ✅ Resuelto |

## 5. Rendimiento: antes y después

Medido en local con Chrome y WebGL, texto `verdadera_1` (159 palabras). El “antes” se reproduce con los interruptores `?sinwarmup&sincache`.

| Medición | Antes | Después | Optimización |
|---|---|---|---|
| Primera predicción | **88.7 ms** | **8.8 ms** | Warm-up con un tensor de ceros al cargar (≈ 90 ms en segundo plano, antes del primer clic) |
| Predicciones siguientes | 9.2 ms | 8.8–9.4 ms | — |
| Mismo texto repetido | 9.2 ms (vuelve a calcular) | **0.00–0.40 ms** | Caché de dos niveles (`Map` por hash) |
| Texto extenso (5000 palabras) | — | 40.6 ms | Recorte a 5000 palabras; la página no se congela |
| Carga del modelo | 214–937 ms | 238 ms (con caché HTTP) | Singleton: una sola carga; `Cache-Control: immutable` en `/model/*` |
| Tamaño de `weights.bin` | ~625 KB (float32) | **313 KB** (float16) | Cuantización al exportar, sin cambio en predicciones |
| Peticiones del modelo | — | 1 por archivo (`model.json`, `weights.bin`, `vocab.json`) | Verificado con `performance.getEntriesByType('resource')` |
| Tensores vivos después de 20+ análisis | — | 4 (estable) | `tf.tidy()` en cada predicción y en el warm-up |

Otras optimizaciones: TF.js (jsDelivr, versión fija 4.22.0) se inyecta **después del evento `load`**, así no bloquea el primer pintado; backend `webgl` con respaldo a `cpu`; botón desactivado mientras procesa (evita dobles clics); validación antes de llamar al modelo; debounce de 300 ms en el contador; fuente del sistema (sin Google Fonts); única imagen en SVG de 0.4 KB; ejemplos cargados con `import()` solo al pedirlos.

## 6. Lighthouse

Lighthouse 13.6 (Chrome headless).

**Evolución en local (página de inicio):**

| Versión | Dispositivo | Performance | Accessibility | Best Practices | FCP | LCP | TBT | CLS |
|---|---|---|---|---|---|---|---|---|
| v1, TF.js al terminar `load` | Móvil | **70** | 96 | 100 | 0.8 s | 0.8 s | 5 100 ms | 0 |
| v1, carga por intención | Móvil | **98** | **100** | 100 | 0.8 s | 0.8 s | 170 ms | 0 |
| v1, carga por intención | Escritorio | **100** | **100** | 100 | 0.2 s | 0.2 s | 0 ms | 0 |

**Producción final (https://detector-noticias.vercel.app, interfaz v2):**

| Página | Dispositivo | Performance | Accessibility | Best Practices | FCP | LCP | TBT | CLS |
|---|---|---|---|---|---|---|---|---|
| Inicio | Móvil | **100** | **100** | **100** | 1.0 s | 1.0 s | 30 ms | 0 |
| Inicio | Escritorio | **100** | **100** | **100** | 0.3 s | 0.3 s | 0 ms | 0 |
| Revisar | Móvil | **100** | **100** | **100** | 0.9 s | 0.9 s | 70 ms | 0 |
| Revisar | Escritorio | **100** | **100** | **100** | 0.3 s | 0.3 s | 30 ms | 0 |

Reportes en `docs/capturas/`: `lighthouse-produccion-*.html` (producción) y `lighthouse-local-*-v1*.html` (primera versión). Capturas de la vista final en móvil: `produccion-movil-inicio.jpg` y `produccion-movil-revisar.jpg`.

Avisos que quedan (no afectan la puntuación de forma importante): CSS y JS sin minificar (opcional en el plan; ~25 KB en total) y la cadena de peticiones de los ES modules.
