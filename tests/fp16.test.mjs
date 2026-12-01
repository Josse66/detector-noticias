import { test } from 'node:test';
import assert from 'node:assert/strict';
import { aFloat16, cuantizarFloat16 } from '../training/fp16.mjs';

test('aFloat16 produce los bits IEEE 754 correctos', () => {
  assert.equal(aFloat16(0), 0x0000);
  assert.equal(aFloat16(1), 0x3c00);
  assert.equal(aFloat16(-2), 0xc000);
  assert.equal(aFloat16(0.5), 0x3800);
  assert.equal(aFloat16(0.1), 0x2e66);
  assert.equal(aFloat16(65504), 0x7bff);
  assert.equal(aFloat16(1e6), 0x7c00);   // desborda a infinito
  assert.equal(aFloat16(1e-9), 0x0000);  // subdesborda a cero
});

test('cuantizarFloat16 reduce el tamaño a la mitad y marca las specs', () => {
  const datos = new Float32Array([0.25, -1, 3]).buffer;
  const { data, specs } = cuantizarFloat16(datos, [{ name: 'k', shape: [3], dtype: 'float32' }]);
  assert.equal(data.byteLength, 6);
  assert.deepEqual(specs[0].quantization, { dtype: 'float16' });
});
