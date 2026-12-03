"""Modelo de n-gramas de caracteres (char_wb 2-4, TF-IDF sublineal, regresión logística).
- Guarda p_dev / p_test del modelo entrenado SOLO con train (para elegir pesos del ensamble).
- Exporta a JSON el modelo final (entrenado con train + dev) para ejecutarlo en el navegador."""
import sys, json
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

D, OUT, JSON_OUT = sys.argv[1], sys.argv[2], sys.argv[3]
C, MAXF = 10, 20000

def leer(nombre):
    df = pd.read_excel(f'{D}/{nombre}.xlsx'); df.columns = [c.strip().lower() for c in df.columns]
    y = df['category'].astype(str).str.strip().str.lower().map({'fake': 1, 'false': 1, 'true': 0})
    t = df['headline'].fillna('').astype(str).str.strip() + '. ' + df['text'].fillna('').astype(str).str.strip()
    m = y.notna(); return t[m].tolist(), y[m].astype(int).tolist()

import re
# Limpieza idéntica a limpiarTexto() de public/js/charmodel.js
def limpiar(t):
    t = re.sub(r'<[^>]*>', ' ', t)
    t = re.sub(r'&[a-zA-Z#0-9]+;', ' ', t)
    t = re.sub(r'(https?://|www\.)\S+', ' ', t, flags=re.I)
    t = re.sub(r'[^\s@]+@[^\s@]+\.[^\s@]+', ' ', t)
    return t

Xtr, ytr = leer('train'); Xdv, ydv = leer('development'); Xte, yte = leer('test')
Xtr, Xdv, Xte = [limpiar(t) for t in Xtr], [limpiar(t) for t in Xdv], [limpiar(t) for t in Xte]
nuevo = lambda: TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), sublinear_tf=True, min_df=2, max_features=MAXF, lowercase=True, dtype=np.float32)

def metr(y, p):
    q = (p >= 0.5).astype(int)
    return dict(acc=round(accuracy_score(y, q), 4), f1_fake=round(f1_score(y, q), 4), f1_macro=round(f1_score(y, q, average='macro'), 4),
                prec=round(precision_score(y, q), 4), rec=round(recall_score(y, q), 4))

v = nuevo(); A = v.fit_transform(Xtr); clf = LogisticRegression(C=C, max_iter=5000).fit(A, ytr)
pdv = clf.predict_proba(v.transform(Xdv))[:, 1]; pte = clf.predict_proba(v.transform(Xte))[:, 1]
np.save(f'{OUT}/p_dev.npy', pdv); np.save(f'{OUT}/p_test.npy', pte)
print('solo train  dev', metr(ydv, pdv), '\n            test', metr(yte, pte))

# Modelo final: train + dev
vf = nuevo(); Af = vf.fit_transform(Xtr + Xdv); cf = LogisticRegression(C=C, max_iter=5000).fit(Af, ytr + ydv)
pfin = cf.predict_proba(vf.transform(Xte))[:, 1]; np.save(f'{OUT}/p_test_full.npy', pfin)
print('train+dev   test', metr(yte, pfin))

from datetime import datetime, timezone
from sklearn.metrics import confusion_matrix
tn, fp, fn, tp = confusion_matrix(yte, (pfin >= 0.5).astype(int)).ravel()
mt = metr(yte, pfin); mt.update(n=len(yte), accuracy=mt['acc'], precision=mt['prec'], recall=mt['rec'], f1=mt['f1_fake'],
     confusion=dict(verdaderosPositivos=int(tp), verdaderosNegativos=int(tn), falsosPositivos=int(fp), falsosNegativos=int(fn)))
mv = metr(ydv, pdv); mv.update(accuracy=mv['acc'])
vocab = sorted(vf.vocabulary_.items(), key=lambda kv: kv[1])
modelo = dict(version=3, tipo='char_wb', rango=[2, 4], ngramas=[k for k, _ in vocab],
              idf=[round(float(x), 5) for x in vf.idf_], coef=[round(float(x), 5) for x in cf.coef_[0]],
              intercepto=round(float(cf.intercept_[0]), 6),
              fechaEntrenamiento=datetime.now(timezone.utc).isoformat(timespec='seconds'),
              metrics=dict(test=mt, validacionSeleccion=mv,
                           tamanos=dict(train=len(Xtr), development=len(Xdv), test=len(Xte)),
                           config=dict(modelo='n-gramas de caracteres 2-4 + TF-IDF + regresión logística', ngramas=MAXF, C=C, full=True)))
json.dump(modelo, open(JSON_OUT, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))

# Muestras para verificar que la implementación en JS da lo mismo
muestras = [dict(texto=t, p=round(float(p), 6)) for t, p in zip(Xte[:20], pfin[:20])]
raro = '¡¡URGENTE!! Compártelo YA 😱 <b>x</b> https://ejemplo.com/a?b=1 hola@correo.mx &nbsp; ñandú  Pingüino'
muestras.append(dict(texto=raro, p=round(float(cf.predict_proba(vf.transform([limpiar(raro)]))[0, 1]), 6)))
json.dump(muestras, open(f'{OUT}/muestras_char.json', 'w', encoding='utf-8'), ensure_ascii=False)
print('exportado', len(modelo['ngramas']), 'n-gramas')
