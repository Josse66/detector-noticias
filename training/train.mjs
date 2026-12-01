// train.mjs — Entrena la red y exporta el modelo a public/model/.
// Uso: node training/train.mjs [--vocab 3000] [--bigrams] [--dropout 0.4] [--units 32]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as XLSX from 'xlsx';
import * as tf from '@tensorflow/tfjs';
import { features, buildVocab, vectorize } from '../public/js/preprocess.js';
import { cuantizarFloat16 } from './fp16.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA = path.join(__dirname, 'data');
const OUT = path.join(__dirname, '..', 'public', 'model');
const SEED = 42;

// ---------- Argumentos ----------
const args = process.argv.slice(2);
const arg = (name, def) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : def;
};
const CFG = {
  maxSize: Number(arg('vocab', 3000)),
  minDf: Number(arg('mindf', 2)),
  bigrams: args.includes('--bigrams'),
  dropout: Number(arg('dropout', 0.4)),
  units: Number(arg('units', 32)),
  // --full N: después de elegir hiperparámetros con development, reentrenar con
  // train + development durante N épocas fijas (la mejor época encontrada en validación).
  full: args.includes('--full') ? Number(arg('full')) : 0,
  fp16: args.includes('--fp16'),   // guardar pesos en float16 (mitad de tamaño)
  l2: 1e-4,
  lr: 0.001,
  epochs: 30,
  batchSize: 32,
  patience: 4,
};

// ---------- Utilidades ----------
function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(SEED);
function shuffle(arr) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// ---------- Lectura del corpus ----------
function findKey(row, candidates) {
  const keys = Object.keys(row);
  return keys.find((k) => candidates.includes(k.trim().toLowerCase()));
}

function readSplit(name) {
  const file = path.join(DATA, `${name}.xlsx`);
  if (!fs.existsSync(file)) return null;
  const wb = XLSX.read(fs.readFileSync(file), { type: 'buffer' });
  const rows = XLSX.utils.sheet_to_json(wb.Sheets[wb.SheetNames[0]], { defval: '' });
  if (!rows.length) throw new Error(`${name}.xlsx está vacío`);
  const kCat = findKey(rows[0], ['category', 'categoria', 'label']);
  const kHead = findKey(rows[0], ['headline', 'titulo', 'title']);
  const kText = findKey(rows[0], ['text', 'texto', 'body']);
  console.log(`[${name}] ${rows.length} filas · columnas: ${Object.keys(rows[0]).join(', ')}`);
  if (!kCat || !kText) throw new Error(`No se encontraron las columnas Category/Text en ${name}.xlsx`);
  return rows
    .map((r) => {
      // En train/development la categoría es "Fake"/"True" (texto), pero en test.xlsx
      // viene como TRUE/FALSE y SheetJS la convierte en booleano: false = falsa.
      const cat = String(r[kCat]).trim().toLowerCase();
      const label = ['fake', 'false'].includes(cat) ? 1 : cat === 'true' ? 0 : null;
      const head = kHead ? String(r[kHead]).trim() : '';
      const body = String(r[kText]).trim();
      return { text: head ? `${head}. ${body}` : body, label };
    })
    .filter((r) => r.label !== null && r.text.length > 0);
}

let train = readSplit('train');
let dev = readSplit('development');
const test = readSplit('test');
if (!train || !test) throw new Error('Faltan train.xlsx o test.xlsx en training/data/');
if (!dev) {
  const sh = shuffle(train);
  const n = Math.round(sh.length * 0.15);
  dev = sh.slice(0, n);
  train = sh.slice(n);
  console.log('Sin development: se separó el 15 % de train como validación.');
}
if (CFG.full) {
  train = [...train, ...dev];
  console.log(`Modo --full: train + development (${train.length}) durante ${CFG.full} épocas fijas.`);
}
const dist = (s) => `${s.length} (falsas ${s.filter((r) => r.label === 1).length})`;
console.log(`train ${dist(train)} · dev ${dist(dev)} · test ${dist(test)}`);

// ---------- Vectorización ----------
const featOpts = { bigrams: CFG.bigrams };
const trainTokens = train.map((r) => features(r.text, featOpts));
const { vocab, idf } = buildVocab(trainTokens, CFG.maxSize, CFG.minDf); // SOLO con train
const SIZE = idf.length;
console.log(`Vocabulario: ${SIZE} términos (max ${CFG.maxSize}, minDf ${CFG.minDf}, bigramas ${CFG.bigrams})`);

function toTensors(split, tokensList) {
  const X = new Float32Array(split.length * SIZE);
  split.forEach((r, i) => {
    const toks = tokensList ? tokensList[i] : features(r.text, featOpts);
    X.set(vectorize(toks, vocab, idf, SIZE), i * SIZE);
  });
  return {
    xs: tf.tensor2d(X, [split.length, SIZE]),
    ys: tf.tensor2d(split.map((r) => r.label), [split.length, 1]),
  };
}
const tr = toTensors(train, trainTokens);
const va = toTensors(dev);
const te = toTensors(test);

// ---------- Modelo ----------
const model = tf.sequential({
  layers: [
    tf.layers.dense({
      inputShape: [SIZE], units: CFG.units, activation: 'relu',
      kernelRegularizer: tf.regularizers.l2({ l2: CFG.l2 }),
      kernelInitializer: tf.initializers.glorotUniform({ seed: SEED }),
    }),
    tf.layers.dropout({ rate: CFG.dropout, seed: SEED }),
    tf.layers.dense({
      units: 1, activation: 'sigmoid',
      kernelInitializer: tf.initializers.glorotUniform({ seed: SEED + 1 }),
    }),
  ],
});
model.compile({ optimizer: tf.train.adam(CFG.lr), loss: 'binaryCrossentropy', metrics: ['accuracy'] });

// ---------- Entrenamiento con early stopping manual ----------
let best = { loss: Infinity, epoch: -1, weights: null };
let waited = 0;
const t0 = Date.now();
const totalEpocas = CFG.full || CFG.epochs;
for (let epoch = 1; epoch <= totalEpocas; epoch++) {
  const h = await model.fit(tr.xs, tr.ys, {
    epochs: 1, batchSize: CFG.batchSize, shuffle: true, validationData: [va.xs, va.ys], verbose: 0,
  });
  const loss = h.history.loss[0];
  const acc = h.history.acc?.[0] ?? h.history.accuracy?.[0];
  const vLoss = h.history.val_loss[0];
  const vAcc = h.history.val_acc?.[0] ?? h.history.val_accuracy?.[0];
  console.log(`época ${String(epoch).padStart(2)} · loss ${loss.toFixed(4)} acc ${acc.toFixed(3)} · val_loss ${vLoss.toFixed(4)} val_acc ${vAcc.toFixed(3)}`);
  if (CFG.full) {
    // En modo --full development está dentro del entrenamiento: no hay early stopping.
    if (epoch === totalEpocas) best = { loss: vLoss, acc: vAcc, epoch, weights: model.getWeights().map((w) => w.clone()) };
    continue;
  }
  if (vLoss < best.loss - 1e-4) {
    best.weights?.forEach((w) => w.dispose());
    best = { loss: vLoss, acc: vAcc, epoch, weights: model.getWeights().map((w) => w.clone()) };
    waited = 0;
  } else if (++waited >= CFG.patience) {
    console.log(`Early stopping: sin mejora en ${CFG.patience} épocas.`);
    break;
  }
}
model.setWeights(best.weights);
console.log(`Mejor época: ${best.epoch} (val_loss ${best.loss.toFixed(4)}) · ${((Date.now() - t0) / 1000).toFixed(1)} s`);

// ---------- Evaluación ----------
function evaluate(split) {
  const probs = tf.tidy(() => model.predict(split.xs).dataSync());
  const y = split.ys.dataSync();
  let tp = 0, tn = 0, fp = 0, fn = 0;
  probs.forEach((p, i) => {
    const pred = p >= 0.5 ? 1 : 0;
    if (pred === 1 && y[i] === 1) tp++;
    else if (pred === 0 && y[i] === 0) tn++;
    else if (pred === 1) fp++;
    else fn++;
  });
  const r4 = (x) => Math.round(x * 10000) / 10000;
  const precision = tp / (tp + fp || 1);
  const recall = tp / (tp + fn || 1);
  return {
    n: y.length,
    accuracy: r4((tp + tn) / y.length),
    precision: r4(precision),
    recall: r4(recall),
    f1: r4((2 * precision * recall) / (precision + recall || 1)),
    // filas = real, columnas = predicho; clase positiva = falsa
    confusion: { verdaderosPositivos: tp, verdaderosNegativos: tn, falsosPositivos: fp, falsosNegativos: fn },
  };
}
const metrics = {
  config: { ...CFG, vocabSize: SIZE },
  mejorEpoca: best.epoch,
  // Con --full, development se usó para entrenar: su accuracy no es una validación real.
  validacion: CFG.full ? null : evaluate(va),
  test: evaluate(te),
  tamanos: { train: train.length, development: dev.length, test: test.length },
  fecha: new Date().toISOString(),
};
console.log('\nMétricas en test:', JSON.stringify(metrics.test, null, 2));
fs.writeFileSync(path.join(__dirname, 'metrics.json'), JSON.stringify(metrics, null, 2));

// ---------- Exportación (formato estándar de tf.loadLayersModel) ----------
fs.mkdirSync(OUT, { recursive: true });
await model.save(tf.io.withSaveHandler(async (artifacts) => {
  const wd = artifacts.weightData;
  let buf = Array.isArray(wd) ? tf.io.concatenateArrayBuffers(wd) : wd;
  let specs = artifacts.weightSpecs;
  if (CFG.fp16) ({ data: buf, specs } = cuantizarFloat16(buf, specs));
  fs.writeFileSync(path.join(OUT, 'weights.bin'), Buffer.from(buf));
  const modelJson = {
    format: 'layers-model',
    generatedBy: `TensorFlow.js tfjs-layers v${tf.version.tfjs}`,
    convertedBy: null,
    modelTopology: artifacts.modelTopology,
    weightsManifest: [{ paths: ['weights.bin'], weights: specs }],
  };
  fs.writeFileSync(path.join(OUT, 'model.json'), JSON.stringify(modelJson));
  return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } };
}));

const vocabJson = {
  version: 2, // debe coincidir con MODEL_VERSION en public/js/model.js
  maxSize: SIZE,
  bigrams: CFG.bigrams,
  vocab,
  idf,
  fechaEntrenamiento: metrics.fecha,
  metrics: { test: metrics.test, validacion: metrics.validacion, tamanos: metrics.tamanos, config: metrics.config },
};
fs.writeFileSync(path.join(OUT, 'vocab.json'), JSON.stringify(vocabJson));

const kb = (f) => (fs.statSync(path.join(OUT, f)).size / 1024).toFixed(1) + ' KB';
console.log(`\nExportado a public/model/: model.json ${kb('model.json')}, weights.bin ${kb('weights.bin')}, vocab.json ${kb('vocab.json')}`);

// ---------- Verificación: recargar los archivos exportados ----------
const mj = JSON.parse(fs.readFileSync(path.join(OUT, 'model.json'), 'utf8'));
const wbin = fs.readFileSync(path.join(OUT, 'weights.bin'));
const reloaded = await tf.loadLayersModel(tf.io.fromMemory({
  modelTopology: mj.modelTopology,
  weightSpecs: mj.weightsManifest[0].weights,
  weightData: wbin.buffer.slice(wbin.byteOffset, wbin.byteOffset + wbin.byteLength),
}));
const a = tf.tidy(() => model.predict(te.xs).dataSync());
const b = tf.tidy(() => reloaded.predict(te.xs).dataSync());
const yTest = te.ys.dataSync();
let maxDiff = 0, cambios = 0, aciertos = 0;
a.forEach((v, i) => {
  maxDiff = Math.max(maxDiff, Math.abs(v - b[i]));
  if ((v >= 0.5) !== (b[i] >= 0.5)) cambios++;
  if ((b[i] >= 0.5 ? 1 : 0) === yTest[i]) aciertos++;
});
console.log(`Recarga verificada con tf.loadLayersModel${CFG.fp16 ? ' (pesos float16)' : ''}: `
  + `diferencia máxima ${maxDiff.toExponential(2)}, predicciones que cambian ${cambios}/${a.length}, `
  + `accuracy del modelo exportado ${(aciertos / a.length).toFixed(4)}`);
