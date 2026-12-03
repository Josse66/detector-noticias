"""Elige los pesos del ensamble con development y reporta test.
Uso: py -I ensamble.py <res_dir> <transformer_dir|-> """
import sys, json, itertools
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, log_loss

R = sys.argv[1]; T = sys.argv[2] if len(sys.argv) > 2 else '-'
h = json.load(open(f'{R}/heur.json'))
ydv, yte = np.array(h['dev']['y']), np.array(h['test']['y'])
fuentes = {'char': (np.load(f'{R}/char/p_dev.npy'), np.load(f'{R}/char/p_test.npy')),
           'heur': (np.array(h['dev']['riesgo']), np.array(h['test']['riesgo']))}
if T != '-':
    fuentes['trf'] = (np.load(f'{T}/p_dev.npy'), np.load(f'{T}/p_test.npy'))

def metr(y, p):
    q = (p >= 0.5).astype(int)
    return dict(acc=round(accuracy_score(y, q), 4), f1_fake=round(f1_score(y, q), 4), f1_macro=round(f1_score(y, q, average='macro'), 4),
                prec=round(precision_score(y, q), 4), rec=round(recall_score(y, q), 4), auc=round(roc_auc_score(y, p), 4))

for k, (d, t) in fuentes.items():
    print(f'{k:5s} dev', metr(ydv, d), '\n      test', metr(yte, t))

nombres = list(fuentes)
pasos = np.round(np.arange(0, 1.0001, 0.05), 2)
mejor = None
for w in itertools.product(pasos, repeat=len(nombres)):
    if abs(sum(w) - 1) > 1e-6: continue
    pd_ = sum(wi * fuentes[n][0] for wi, n in zip(w, nombres))
    acc = accuracy_score(ydv, (pd_ >= 0.5).astype(int)); ll = log_loss(ydv, np.clip(pd_, 1e-6, 1 - 1e-6))
    clave = (round(acc, 4), -ll)
    if mejor is None or clave > mejor[0]: mejor = (clave, dict(zip(nombres, map(float, w))))
pesos = mejor[1]
pdv = sum(pesos[n] * fuentes[n][0] for n in nombres); pte = sum(pesos[n] * fuentes[n][1] for n in nombres)
print('PESOS elegidos con dev:', pesos)
print('ENSAMBLE dev ', metr(ydv, pdv))
print('ENSAMBLE test', metr(yte, pte))
# Zonas de 3 clases con umbrales 0.35 / 0.65
def zonas(y, p):
    f = p >= 0.65; c = p <= 0.35; v = ~(f | c)
    return dict(falsa=int(f.sum()), acierto_falsa=round(float(y[f].mean()) if f.any() else 0, 3),
                confiable=int(c.sum()), acierto_confiable=round(float(1 - y[c].mean()) if c.any() else 0, 3), verificar=int(v.sum()))
print('ZONAS test', zonas(yte, pte))
json.dump(dict(pesos=pesos, dev=metr(ydv, pdv), test=metr(yte, pte), zonas_test=zonas(yte, pte)), open(f'{R}/ensamble.json', 'w'), indent=2)
