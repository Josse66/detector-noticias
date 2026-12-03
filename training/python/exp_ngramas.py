"""Experimento: n-gramas de caracteres/palabras + modelos lineales.
Selección SOLO con development; test solo para reportar al final."""
import sys, json, itertools
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_union
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

D = sys.argv[1]

def leer(nombre):
    df = pd.read_excel(f'{D}/{nombre}.xlsx')
    df.columns = [c.strip().lower() for c in df.columns]
    cat = df['category'].astype(str).str.strip().str.lower()
    y = cat.map({'fake': 1, 'false': 1, 'true': 0})
    txt = (df['headline'].fillna('').astype(str).str.strip() + '. ' + df['text'].fillna('').astype(str).str.strip())
    m = y.notna()
    return txt[m].tolist(), y[m].astype(int).tolist()

Xtr, ytr = leer('train'); Xdv, ydv = leer('development'); Xte, yte = leer('test')
print('tam', len(Xtr), len(Xdv), len(Xte))

def metr(y, p):
    return dict(acc=round(accuracy_score(y, p), 4), f1_fake=round(f1_score(y, p), 4),
                f1_macro=round(f1_score(y, p, average='macro'), 4),
                prec=round(precision_score(y, p), 4), rec=round(recall_score(y, p), 4))

def vec(tipo, rango, maxf):
    if tipo == 'char':
        return TfidfVectorizer(analyzer='char_wb', ngram_range=rango, sublinear_tf=True, min_df=2, max_features=maxf, lowercase=True)
    if tipo == 'word':
        return TfidfVectorizer(analyzer='word', ngram_range=rango, sublinear_tf=True, min_df=2, max_features=maxf, lowercase=True, token_pattern=r'(?u)\b\w+\b')
    return make_union(vec('char', (2, 5), maxf), vec('word', (1, 2), maxf))

resultados = []
for tipo, rango, maxf, clf_n, C in itertools.product(
        ['char', 'word', 'ambos'], [(1, 2), (2, 4), (2, 5), (3, 5)], [20000, 50000], ['lr', 'svm'], [0.3, 1, 3, 10]):
    if tipo == 'word' and rango not in [(1, 2)]: continue
    if tipo == 'ambos' and rango != (2, 5): continue
    if tipo == 'char' and rango == (1, 2): continue
    v = vec(tipo, rango, maxf)
    A = v.fit_transform(Xtr); B = v.transform(Xdv)
    clf = LogisticRegression(C=C, max_iter=3000) if clf_n == 'lr' else LinearSVC(C=C / 10)
    clf.fit(A, ytr)
    m = metr(ydv, clf.predict(B))
    resultados.append(dict(tipo=tipo, rango=rango, maxf=maxf, clf=clf_n, C=C, **{f'dev_{k}': v_ for k, v_ in m.items()}))

resultados.sort(key=lambda r: -r['dev_acc'])
for r in resultados[:8]: print('DEV', r)
mejor = resultados[0]
print('ELEGIDO por dev:', mejor)

# Reentrenar con train+dev y evaluar en test
v = vec(mejor['tipo'], mejor['rango'], mejor['maxf'])
A = v.fit_transform(Xtr + Xdv)
clf = LogisticRegression(C=mejor['C'], max_iter=3000) if mejor['clf'] == 'lr' else LinearSVC(C=mejor['C'] / 10)
clf.fit(A, ytr + ydv)
print('TEST (train+dev):', metr(yte, clf.predict(v.transform(Xte))))
# también: solo train, para comparar con la línea base
v2 = vec(mejor['tipo'], mejor['rango'], mejor['maxf']); A2 = v2.fit_transform(Xtr)
clf2 = LogisticRegression(C=mejor['C'], max_iter=3000) if mejor['clf'] == 'lr' else LinearSVC(C=mejor['C'] / 10)
clf2.fit(A2, ytr)
print('TEST (solo train):', metr(yte, clf2.predict(v2.transform(Xte))))
