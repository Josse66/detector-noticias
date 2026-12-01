// fp16.mjs — Cuantiza pesos float32 a float16 para reducir weights.bin a la mitad.
// tf.loadLayersModel los decodifica solo gracias a `quantization: { dtype: 'float16' }`.

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** Convierte un float32 a los 16 bits de un float16 (IEEE 754, redondeo al más cercano). */
export function aFloat16(valor) {
  f32[0] = valor;
  const x = u32[0];
  const signo = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (((x >>> 23) & 0xff) === 0xff) return signo | 0x7c00 | (mant ? 0x200 : 0); // Inf / NaN
  if (exp <= 0) {                                   // subnormal o cero
    if (exp < -10) return signo;
    mant = (mant | 0x800000) >> (1 - exp);
    return signo | ((mant + 0x1000) >> 13);
  }
  if (exp >= 31) return signo | 0x7c00;             // desbordamiento → infinito
  return signo | ((exp << 10) + ((mant + 0x1000) >> 13)); // la suma propaga el acarreo al exponente
}

/**
 * @param {ArrayBuffer} weightData  pesos concatenados en float32
 * @param {Array} weightSpecs        especificaciones de tf.io
 * @returns {{ data: ArrayBuffer, specs: Array }}
 */
export function cuantizarFloat16(weightData, weightSpecs) {
  const src = new Float32Array(weightData);
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = aFloat16(src[i]);
  const specs = weightSpecs.map((s) => {
    if (s.dtype !== 'float32') throw new Error(`Solo se cuantizan pesos float32 (${s.name} es ${s.dtype})`);
    return { ...s, quantization: { dtype: 'float16' } };
  });
  return { data: out.buffer, specs };
}
