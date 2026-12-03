// export_char_tfjs.mjs — Convierte el modelo de estilo (regresión logística entrenada con
// scikit-learn en training/char_modelo.py) en un modelo de TensorFlow.js:
//   Input(20000) → Dense(1, sigmoid)   con los mismos coeficientes.
// Uso: node training/export_char_tfjs.mjs <char-model.json> <carpeta-salida>
import fs from 'node:fs';
import path from 'node:path';
import * as tf from '@tensorflow/tfjs';
import { cuantizarFloat16 } from './fp16.mjs';
import { prepararCharModel, predecirChar, charWbNgrams } from '../public/js/charmodel.js';

const [, , ENTRADA, SALIDA] = process.argv;
const json = JSON.parse(fs.readFileSync(ENTRADA, 'utf8'));
const N = json.ngramas.length;
fs.mkdirSync(SALIDA, { recursive: true });

const model = tf.sequential({ layers: [tf.layers.dense({ inputShape: [N], units: 1, activation: 'sigmoid' })] });
model.layers[0].setWeights([tf.tensor2d(json.coef, [N, 1]), tf.tensor1d([json.intercepto])]);

await model.save(tf.io.withSaveHandler(async (a) => {
  const buf = Array.isArray(a.weightData) ? tf.io.concatenateArrayBuffers(a.weightData) : a.weightData;
  const { data, specs } = cuantizarFloat16(buf, a.weightSpecs);
  fs.writeFileSync(path.join(SALIDA, 'weights.bin'), Buffer.from(data));
  fs.writeFileSync(path.join(SALIDA, 'model.json'), JSON.stringify({
    format: 'layers-model', generatedBy: `TensorFlow.js v${tf.version.tfjs}`, convertedBy: 'training/export_char_tfjs.mjs',
    modelTopology: a.modelTopology, weightsManifest: [{ paths: ['weights.bin'], weights: specs }],
  }));
  return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } };
}));
// Vocabulario de n-gramas + idf (lo necesario para vectorizar en el navegador)
const { coef, intercepto, ...vocab } = json;
fs.writeFileSync(path.join(SALIDA, 'vocab.json'), JSON.stringify(vocab));

// Verificación: el modelo de TF.js (float16) frente al cálculo exacto en JS
const mj = JSON.parse(fs.readFileSync(path.join(SALIDA, 'model.json')));
const wb = fs.readFileSync(path.join(SALIDA, 'weights.bin'));
const recargado = await tf.loadLayersModel(tf.io.fromMemory({ modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest[0].weights, weightData: wb.buffer.slice(wb.byteOffset, wb.byteOffset + wb.byteLength) }));
const exacto = prepararCharModel(json);
const textos = ['¡¡URGENTE!! Compártelo con todos antes de que lo borren', 'La Secretaría de Salud informó el lunes que se aplicaron 1,250 vacunas en Jalisco.'];
let maxDif = 0;
for (const t of textos) {
  const idx = new Map(json.ngramas.map((g, i) => [g, i]));
  const conteo = new Map();
  for (const g of charWbNgrams(t)) { const i = idx.get(g); if (i !== undefined) conteo.set(i, (conteo.get(i) || 0) + 1); }
  const v = new Float32Array(N); let n = 0;
  for (const [i, c] of conteo) { v[i] = (1 + Math.log(c)) * json.idf[i]; n += v[i] ** 2; }
  n = Math.sqrt(n) || 1; for (const i of conteo.keys()) v[i] /= n;
  const p = recargado.predict(tf.tensor2d(v, [1, N])).dataSync()[0];
  maxDif = Math.max(maxDif, Math.abs(p - predecirChar(exacto, t).p));
}
const kb = (f) => (fs.statSync(path.join(SALIDA, f)).size / 1024).toFixed(1);
console.log(`model.json ${kb('model.json')} KB, weights.bin ${kb('weights.bin')} KB, vocab.json ${kb('vocab.json')} KB; diferencia float16 vs exacto: ${maxDif.toExponential(2)}`);
