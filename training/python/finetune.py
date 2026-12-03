"""Fine-tuning de un transformer en español para noticias falsas (CPU).
Uso: py -I finetune.py <data_dir> <modelo_hf> <salida> [maxlen] [lr] [epocas] [batch] [--full N]
La época se elige con development; test solo se reporta."""
import sys, os, json, time, random
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

D, MODELO, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MAXLEN = int(sys.argv[4]) if len(sys.argv) > 4 else 384
LR = float(sys.argv[5]) if len(sys.argv) > 5 else 5e-5
EPOCAS = int(sys.argv[6]) if len(sys.argv) > 6 else 4
BS = int(sys.argv[7]) if len(sys.argv) > 7 else 16
FULL = int(sys.argv[sys.argv.index('--full') + 1]) if '--full' in sys.argv else 0
torch.manual_seed(42); random.seed(42); np.random.seed(42)
torch.set_num_threads(os.cpu_count())
os.makedirs(OUT, exist_ok=True)

def leer(nombre):
    df = pd.read_excel(f'{D}/{nombre}.xlsx'); df.columns = [c.strip().lower() for c in df.columns]
    y = df['category'].astype(str).str.strip().str.lower().map({'fake': 1, 'false': 1, 'true': 0})
    t = df['headline'].fillna('').astype(str).str.strip() + '. ' + df['text'].fillna('').astype(str).str.strip()
    m = y.notna(); return t[m].tolist(), y[m].astype(int).tolist()

Xtr, ytr = leer('train'); Xdv, ydv = leer('development'); Xte, yte = leer('test')
if FULL: Xtr, ytr = Xtr + Xdv, ytr + ydv
tok = AutoTokenizer.from_pretrained(MODELO)
model = AutoModelForSequenceClassification.from_pretrained(MODELO, num_labels=2)

def lotes(X, y, shuffle):
    enc = tok(X, truncation=True, max_length=MAXLEN, padding=False)
    idx = list(range(len(X)))
    if shuffle: random.shuffle(idx)
    for i in range(0, len(idx), BS):
        b = idx[i:i + BS]
        feats = [{'input_ids': enc['input_ids'][j], 'attention_mask': enc['attention_mask'][j]} for j in b]
        pad = tok.pad(feats, return_tensors='pt')
        yield pad, torch.tensor([y[j] for j in b])

def predecir(X, y):
    model.eval(); ps = []
    with torch.no_grad():
        for pad, _ in lotes(X, y, False):
            ps.append(torch.softmax(model(**pad).logits, -1)[:, 1].numpy())
    model.train(); return np.concatenate(ps)

def metr(y, p):
    q = (p >= 0.5).astype(int)
    return dict(acc=round(accuracy_score(y, q), 4), f1_fake=round(f1_score(y, q), 4), f1_macro=round(f1_score(y, q, average='macro'), 4),
                prec=round(precision_score(y, q), 4), rec=round(recall_score(y, q), 4))

pasos = EPOCAS * ((len(Xtr) + BS - 1) // BS)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sch = get_linear_schedule_with_warmup(opt, int(0.1 * pasos), pasos)
mejor = dict(acc=-1); hist = []
t0 = time.time()
for ep in range(1, EPOCAS + 1):
    perdida = 0; n = 0
    for pad, yb in lotes(Xtr, ytr, True):
        out = model(**pad, labels=yb); out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad(); perdida += out.loss.item(); n += 1
    pdv = predecir(Xdv, ydv); m = metr(ydv, pdv)
    hist.append(dict(epoca=ep, loss=round(perdida / n, 4), **{'dev_' + k: v for k, v in m.items()}, seg=round(time.time() - t0)))
    print(json.dumps(hist[-1]), flush=True)
    criterio = m['acc'] if not FULL else ep  # con --full se queda la última época
    if criterio > mejor['acc']:
        mejor = dict(acc=criterio, epoca=ep)
        model.save_pretrained(f'{OUT}/mejor'); tok.save_pretrained(f'{OUT}/mejor')
        np.save(f'{OUT}/p_dev.npy', pdv)

model = AutoModelForSequenceClassification.from_pretrained(f'{OUT}/mejor')
pte = predecir(Xte, yte); np.save(f'{OUT}/p_test.npy', pte)
res = dict(modelo=MODELO, maxlen=MAXLEN, lr=LR, epocas=EPOCAS, bs=BS, full=FULL, mejor_epoca=mejor['epoca'], historial=hist,
           test=metr(yte, pte), minutos=round((time.time() - t0) / 60, 1))
json.dump(res, open(f'{OUT}/metricas.json', 'w'), indent=2)
print('TEST', json.dumps(res['test']), 'mejor época', mejor['epoca'], 'min', res['minutos'])
