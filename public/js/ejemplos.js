// ejemplos.js — Textos de ejemplo tomados del conjunto de PRUEBA del Spanish Fake News Corpus
// (Posadas-Durán et al., licencia CC BY 4.0). No se usaron para entrenar el modelo.
export const EJEMPLOS = {
  "verdadera": {
    "texto": "Segundo año de pandemia \"podría ser incluso más duro\", advierte la OMS. En el último reporte de la OMS se demuestra que en la última semana se registraron cinco millones de casos nuevos de covid-19. De acuerdo con la Organización Mundial de la Salud (OMS), el segundo año de la pandemia de covid-19 podría sea más duro que el primero; teniendo en cuenta cómo se está propagando el coronavirus en el hemisferio norte, además de que empiezan a circular variantes más infecciosas. \"Entrar en un segundo año podría ser incluso más duro debido a algunas dinámicas de la transmisión\", dijo Mike Ryan de la OMS durante un evento en redes sociales. En la última actualización epidemiológica de la OMS, emitida durante la noche, se indicó que tras dos semanas de reportes de menores casos, en la última semana se registraron cinco millones de casos nuevos. \"Tras las festividades, la situación empeorará mucho en algunos países antes de mejorar\", dijo Maria Van Kerkhove, jefa técnica de la OMS para el covid-19.",
    "fuente": "Milenio",
    "enlace": "https://www.milenio.com/internacional/coronavirus-2021-ano-pandemia-duro-oms",
    "etiquetaCorpus": "True"
  },
  "falsa": {
    "texto": "Internacional – Nanorobot encontrado en la prueba de PCR. De nuevo se hizo realidad una teoría de la conspiración. En el teatro que se hacía en torno a las pruebas masivas, y sobre todo con qué vehemencia (incluso en las escuelas, sin el consentimiento de los padres, etc.)\nEra muy claro esperar que no se tratara solo de los números positivos de prueba requeridos.\n\nHasta donde se sabe, estas piezas tienen un tamaño de 2,5 nano. (0,006 mm). Nuestros glóbulos rojos tienen un tamaño de 8000 nano. Esto significa que esta “cosa diminuta” es lo suficientemente pequeña como para atravesar fácilmente la barrera hematoencefálica.\n\nSe agradece por la información a la Dra. Patricia Callisperis.",
    "fuente": "AFPFactual",
    "enlace": "https://textossalta.com/internacionales/internacional-nanorobot-encontrado-en-la-prueba-de-pcr/",
    "etiquetaCorpus": "Fake"
  }
};
