"""Exporta el transformer afinado a ONNX y lo cuantiza a int8 para Transformers.js.
Uso: py -I export_onnx.py <dir_modelo_afinado> <dir_salida> <data_dir> <maxlen>
Estructura de salida (la que espera Transformers.js):
  config.json, tokenizer.json, tokenizer_config.json, special_tokens_map.json, onnx/model_quantized.onnx"""
import sys, os, shutil, json
import numpy as np, pandas as pd, torch, onnxruntime as ort
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from onnxruntime.quantization import quantize_dynamic, QuantType
from sklearn.metrics import accuracy_score

SRC, OUT, D, MAXLEN = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.makedirs(f'{OUT}/onnx', exist_ok=True)
tok = AutoTokenizer.from_pretrained(SRC)
tok.model_max_length = MAXLEN  # Transformers.js trunca con este valor: igual que al entrenar
model = AutoModelForSequenceClassification.from_pretrained(SRC).eval()
model.config.id2label = {0: 'confiable', 1: 'falsa'}; model.config.label2id = {'confiable': 0, 'falsa': 1}
model.config.save_pretrained(OUT); tok.save_pretrained(OUT)

class Envoltorio(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, input_ids, attention_mask, token_type_ids): return s.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits

ej = tok(['texto de ejemplo para exportar'], return_tensors='pt', return_token_type_ids=True)
fp32 = f'{OUT}/onnx/model.onnx'
torch.onnx.export(Envoltorio(model), (ej['input_ids'], ej['attention_mask'], ej['token_type_ids']), fp32,
                  input_names=['input_ids', 'attention_mask', 'token_type_ids'], output_names=['logits'],
                  dynamic_axes={k: {0: 'batch', 1: 'seq'} for k in ['input_ids', 'attention_mask', 'token_type_ids']} | {'logits': {0: 'batch'}},
                  opset_version=17, dynamo=False)
q8 = f'{OUT}/onnx/model_quantized.onnx'
quantize_dynamic(fp32, q8, weight_type=QuantType.QUInt8)
print('tamaños MB: fp32', round(os.path.getsize(fp32) / 1e6, 1), 'int8', round(os.path.getsize(q8) / 1e6, 1))

# Verificación en test: torch fp32 vs ONNX int8
df = pd.read_excel(f'{D}/test.xlsx'); df.columns = [c.strip().lower() for c in df.columns]
y = df['category'].astype(str).str.lower().map({'fake': 1, 'false': 1, 'true': 0}).astype(int).values
X = (df['headline'].fillna('').astype(str).str.strip() + '. ' + df['text'].fillna('').astype(str).str.strip()).tolist()
sess = ort.InferenceSession(q8)
p_t, p_q = [], []
for i in range(0, len(X), 16):
    enc = tok(X[i:i + 16], truncation=True, max_length=MAXLEN, padding=True, return_tensors='np', return_token_type_ids=True)
    with torch.no_grad():
        p_t.append(torch.softmax(model(**{k: torch.tensor(v) for k, v in enc.items()}).logits, -1)[:, 1].numpy())
    lg = sess.run(None, {k: enc[k].astype(np.int64) for k in ['input_ids', 'attention_mask', 'token_type_ids']})[0]
    p_q.append((np.exp(lg) / np.exp(lg).sum(-1, keepdims=True))[:, 1])
p_t, p_q = np.concatenate(p_t), np.concatenate(p_q)
print('test acc fp32', round(accuracy_score(y, p_t >= .5), 4), '| int8', round(accuracy_score(y, p_q >= .5), 4),
      '| máx dif', round(float(np.abs(p_t - p_q).max()), 4), '| cambian', int(((p_t >= .5) != (p_q >= .5)).sum()))
np.save(f'{OUT}/../p_test_int8.npy', p_q)
os.remove(fp32)  # solo se publica el cuantizado
